// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of reduce, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

//! the first value of an accumulation: SUM2's square, unfused as the CPU's OpSqr
__device__ inline float reduceFirst(int op, float v)
{
    return op == REDUCE_OP_SUM2 ? __fmul_rn(v, v) : v;
}

//! one more element @p v: the CPU's OpAdd, OpMax (std::max), OpMin (std::min) or OpAddSqr
__device__ inline float reduceNext(int op, float acc, float v)
{
    switch (op)
    {
    case REDUCE_OP_MAX: return acc < v ? v : acc;
    case REDUCE_OP_MIN: return v < acc ? v : acc;
    case REDUCE_OP_SUM2: return mulThenAdd(v, v, acc);
    default: return acc + v;
    }
}

//! two partial results: sums add, extremes compare
struct ReduceCombine
{
    int op;
    __device__ float operator()(float a, float b) const
    {
        return op == REDUCE_OP_MAX ? (a < b ? b : a) : op == REDUCE_OP_MIN ? (b < a ? b : a) : a + b;
    }
};

//! the value a thread without elements contributes to a block's partial results
__device__ inline float reduceIdentity(int op)
{
    return op == REDUCE_OP_MAX ? -INFINITY : op == REDUCE_OP_MIN ? INFINITY : 0.f;
}

//! where output @p o begins in @p a.src, and how far apart the elements it reduces are
__device__ inline const unsigned char* reduceLine(const ReduceArgs& a, int o, size_t& stride)
{
    stride = a.dim == 0 ? a.sstep : (size_t)a.cn * sizeof(float);
    return a.dim == 0 ? a.src + (size_t)o * a.cn * sizeof(float) : a.src + (size_t)o * a.sstep;
}

template<int CN>
__device__ inline void reduceStore(const ReduceArgs& a, int o, const float* v)
{
    float* out = a.dim == 0 ? (float*)a.dst + (size_t)o * CN : (float*)(a.dst + (size_t)o * a.dstep);
    for (int c = 0; c < CN; c++)
        out[c] = a.op == REDUCE_OP_AVG ? v[c] * a.scale : v[c];
}

// a thread per output element, accumulating in the CPU's order
template<int CN>
__global__ void reduceThreads(ReduceArgs a)
{
    const int outputs = a.dim == 0 ? a.cols : a.rows, n = a.dim == 0 ? a.rows : a.cols;
    const unsigned o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= (unsigned)outputs)
        return;
    size_t stride = 0;
    const unsigned char* line = reduceLine(a, (int)o, stride);
    float acc[CN];
    for (int c = 0; c < CN; c++)
        acc[c] = reduceFirst(a.op, ((const float*)line)[c]);
    for (int i = 1; i < n; i++)
    {
        const float* q = (const float*)(line + (size_t)i * stride);
        for (int c = 0; c < CN; c++)
            acc[c] = reduceNext(a.op, acc[c], q[c]);
    }
    reduceStore<CN>(a, (int)o, acc);
}

// a block per output element: its threads accumulate strided elements, then combine in shared memory
template<int CN>
__global__ void reduceBlocks(ReduceArgs a)
{
    extern __shared__ float partial[];
    const int n = a.dim == 0 ? a.rows : a.cols;
    const int o = blockIdx.x;
    size_t stride = 0;
    const unsigned char* line = reduceLine(a, o, stride);
    float acc[CN];
    for (int c = 0; c < CN; c++)
        acc[c] = reduceIdentity(a.op);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const float* q = (const float*)(line + (size_t)i * stride);
        for (int c = 0; c < CN; c++)
            acc[c] = i == (int)threadIdx.x ? reduceFirst(a.op, q[c]) : reduceNext(a.op, acc[c], q[c]);
    }
    for (int c = 0; c < CN; c++)
        partial[threadIdx.x * CN + c] = acc[c];
    const ReduceCombine combine = { a.op };
    blockReduce<CN>(partial, combine);
    if (threadIdx.x == 0)
        reduceStore<CN>(a, o, partial);
}

template<int CN, int ALGO> struct ReduceFunction;
template<int CN> struct ReduceFunction<CN, REDUCE_THREAD>
{ static const void* get() { return (const void*)reduceThreads<CN>; } };
template<int CN> struct ReduceFunction<CN, REDUCE_BLOCK>
{ static const void* get() { return (const void*)reduceBlocks<CN>; } };

// reduce as launchVariant() takes it
template<int CN>
struct ReduceInstances : ReduceKernel
{
    typedef ReduceArgs Args;
    template<typename Config> static const void* function() { return ReduceFunction<CN, Config::ALGO>::get(); }
};

template<int CN>
CV_GPU(Error_t) reduceN(const ReduceArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                        CV_GPU(Stream_t) s)
{
    const CV_GPU(Error_t) r = launchVariant<ReduceInstances<CN> >(c, w, a, s);
    submitted = r == CV_GPU(Success);
    return r;
}

} // namespace

CV_GPU(Error_t) reduce(const ReduceArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                       CV_GPU(Stream_t) s)
{
    submitted = 0;
    if (a.rows <= 0 || a.cols <= 0)
        return CV_GPU(Success);
    switch (a.cn)
    {
    case 1: return reduceN<1>(a, c, w, submitted, s);
    case 2: return reduceN<2>(a, c, w, submitted, s);
    case 3: return reduceN<3>(a, c, w, submitted, s);
    case 4: return reduceN<4>(a, c, w, submitted, s);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

bool reduceResources(int type, int id, int device, KernelResources& r)
{
    switch (channelsOf(type))
    {
    case 1: return variantResources<ReduceInstances<1> >(id, device, r);
    case 2: return variantResources<ReduceInstances<2> >(id, device, r);
    case 3: return variantResources<ReduceInstances<3> >(id, device, r);
    case 4: return variantResources<ReduceInstances<4> >(id, device, r);
    default: return false;
    }
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_KERNELS_HPP
