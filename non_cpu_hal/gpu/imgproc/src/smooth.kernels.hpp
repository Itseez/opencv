// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of GaussianBlur, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

// GaussianBlur's arithmetic per depth: taps K, row results W (the buffer), column sums A. For 8U
// and 16U it is the CPU's fixed point (smooth.simd.hpp): exact integer sums rounded once at the end
template<typename T> struct Blur { typedef float K; typedef float W; typedef float A; };
template<> struct Blur<unsigned char> { typedef unsigned short K; typedef unsigned short W; typedef unsigned A; };
template<> struct Blur<unsigned short> { typedef unsigned K; typedef unsigned W; typedef unsigned long long A; };

template<typename K> struct Taps { K v[GAUSSIAN_MAX_TAPS]; int n; };

//! one pass of GaussianBlur: @p src filtered with @p k along rows or columns into @p dst
template<typename K>
struct BlurPassArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols;
    Taps<K> k;
    int border;
};

//! a column sum back to T: the fixed-point ones carry 16 (8U) or 32 (16U) fraction bits
template<typename T> __device__ inline T blurResult(typename Blur<T>::A a) { return saturate<T>(a); }
template<> __device__ inline unsigned char blurResult<unsigned char>(unsigned a)
{
    const unsigned v = (a + (1u << 15)) >> 16;
    return (unsigned char)(v < 255u ? v : 255u);
}
template<> __device__ inline unsigned short blurResult<unsigned short>(unsigned long long a)
{
    const unsigned long long v = (a + (1ull << 31)) >> 32;
    return (unsigned short)(v < 65535ull ? v : 65535ull);
}

/* The taps @p k along @p lines of M lines @p lineStep bytes apart: N outputs each from @p i0 of @p len pixels @p stride
   bytes apart. Input t feeds output i through tap t - i, so each is read once; BORDER_CONSTANT adds zeros. */
template<typename A, int M, int N, int CN, typename K, typename S>
__device__ inline void convolve(const Taps<K>& k, int i0, int len, int border, const S* base, size_t stride,
                                size_t lineStep, int lines, A (&acc)[M][N][CN])
{
#pragma unroll
    for (int m = 0; m < M; m++)
    {
#pragma unroll
        for (int i = 0; i < N; i++)
            for (int c = 0; c < CN; c++)
                acc[m][i][c] = 0;
    }
    for (int t = 0; t < k.n + N - 1; t++)
    {
        const int p = borderIndex(i0 + t - k.n / 2, len, border);
        if (p < 0)
            continue;
#pragma unroll
        for (int m = 0; m < M; m++)
        {
            if (m >= lines)
                break;
            const S* q = (const S*)((const unsigned char*)base + (size_t)p * stride + m * lineStep);
            S v[CN];
            for (int c = 0; c < CN; c++)
                v[c] = q[c];
#pragma unroll
            for (int i = 0; i < N; i++)
            {
                const int j = t - i;
                if (j >= 0 && j < k.n)
                    for (int c = 0; c < CN; c++)
                        acc[m][i][c] += (A)k.v[j] * v[c];
            }
        }
    }
}

// a thread filters PX pixels along each of PY rows
template<typename T, int CN, typename Config>
__global__ void blurRows(BlurPassArgs<typename Blur<T>::K> a)
{
    const int PX = Config::PX, PY = Config::PY;
    const int rows = a.rows, cols = a.cols;     // copies: stores through out would make the compiler reload a
    typedef typename Blur<T>::W W;
    const int x0 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * PX;
    if (x0 >= cols)
        return;
    for (unsigned y0 = (blockIdx.y * blockDim.y + threadIdx.y) * PY; y0 < (unsigned)rows; y0 += gridDim.y * blockDim.y * PY)
    {
        const int lines = min(PY, rows - (int)y0);
        W acc[PY][PX][CN];
        convolve(a.k, x0, cols, a.border, (const T*)(a.src + (size_t)y0 * a.sstep), CN * sizeof(T), a.sstep, lines, acc);
#pragma unroll
        for (int m = 0; m < PY; m++)
        {
            if (m >= lines)
                break;
            W* out = (W*)(a.dst + (size_t)(y0 + m) * a.dstep) + x0 * CN;
#pragma unroll
            for (int i = 0; i < PX; i++)
                if (x0 + i < cols)
                    for (int c = 0; c < CN; c++)
                        out[i * CN + c] = acc[m][i][c];
        }
    }
}

// a thread filters PY pixels down each of PX columns
template<typename T, int CN, typename Config>
__global__ void blurCols(BlurPassArgs<typename Blur<T>::K> a)
{
    const int PX = Config::PX, PY = Config::PY;
    const int rows = a.rows, cols = a.cols;     // copies: stores through out would make the compiler reload a
    typedef typename Blur<T>::W W;
    typedef typename Blur<T>::A A;
    const int x0 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * PX;
    if (x0 >= cols)
        return;
    const int lines = min(PX, cols - x0);
    for (unsigned y0 = (blockIdx.y * blockDim.y + threadIdx.y) * PY; y0 < (unsigned)rows; y0 += gridDim.y * blockDim.y * PY)
    {
        A acc[PX][PY][CN];
        convolve(a.k, (int)y0, rows, a.border, (const W*)a.src + x0 * CN, a.sstep, CN * sizeof(W), lines, acc);
#pragma unroll
        for (int i = 0; i < PY; i++)
        {
            if (y0 + i >= (unsigned)rows)
                break;
            T* out = (T*)(a.dst + (size_t)(y0 + i) * a.dstep) + x0 * CN;
#pragma unroll
            for (int m = 0; m < PX; m++)
                if (m < lines)
                    for (int c = 0; c < CN; c++)
                        out[m * CN + c] = blurResult<T>(acc[m][i][c]);
        }
    }
}

// the instances of the two passes for T and CN
template<typename T, int CN>
struct BlurRowsInstances : BlurRowsKernel
{
    typedef BlurPassArgs<typename Blur<T>::K> Args;
    template<typename Config> static const void* function() { return (const void*)blurRows<T, CN, Config>; }
};

template<typename T, int CN>
struct BlurColsInstances : BlurColsKernel
{
    typedef BlurPassArgs<typename Blur<T>::K> Args;
    template<typename Config> static const void* function() { return (const void*)blurCols<T, CN, Config>; }
};

//! the arguments of one pass: @p src filtered with the @p n taps @p k into @p dst
template<typename K>
BlurPassArgs<K> blurPass(const GaussianBlurArgs& a, const unsigned char* src, size_t sstep, unsigned char* dst,
                         size_t dstep, const void* k, int n)
{
    BlurPassArgs<K> p;
    p.src = src;
    p.sstep = sstep;
    p.dst = dst;
    p.dstep = dstep;
    p.rows = a.rows;
    p.cols = a.cols;
    p.border = a.border;
    p.k.n = n;
    memcpy(p.k.v, k, n * sizeof(K));
    return p;
}

template<typename T, int CN>
CV_GPU(Error_t) gaussianBlurN(const GaussianBlurArgs& a, const KernelChoice& rowPass, const KernelChoice& colPass,
                              const Workload& w, int& submitted, CV_GPU(Stream_t) s)
{
    typedef typename Blur<T>::K K;
    const BlurPassArgs<K> rows = blurPass<K>(a, a.src, a.sstep, a.buf, a.bstep, a.kx, a.kxn);
    const BlurPassArgs<K> cols = blurPass<K>(a, a.buf, a.bstep, a.dst, a.dstep, a.ky, a.kyn);
    ResolvedLaunch rowLaunch, colLaunch;
    CV_GPU(Error_t) r = resolveVariant<BlurRowsInstances<T, CN> >(rowPass, w, rowLaunch);
    if (r == CV_GPU(Success))
        r = resolveVariant<BlurColsInstances<T, CN> >(colPass, w, colLaunch);
    if (r == CV_GPU(Success))
        r = launchResolved(rowLaunch, &rows, s);
    if (r != CV_GPU(Success))
        return r;
    submitted = 1;
    r = launchResolved(colLaunch, &cols, s);
    if (r == CV_GPU(Success))
        submitted = 2;
    return r;
}

} // namespace

CV_GPU(Error_t) gaussianBlur(const GaussianBlurArgs& a, const KernelChoice& rowPass, const KernelChoice& colPass,
                             const Workload& w, int& submitted, CV_GPU(Stream_t) s)
{
    submitted = 0;
    if (a.rows <= 0 || a.cols <= 0)
        return CV_GPU(Success);
    if (a.kxn < 1 || a.kxn > GAUSSIAN_MAX_TAPS || a.kyn < 1 || a.kyn > GAUSSIAN_MAX_TAPS)
        return CV_GPU(ErrorInvalidValue);
    const int cn = a.cn;
    switch (a.depth)
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN(gaussianBlurN, unsigned char, a, rowPass, colPass, w, submitted, s)
    case CV_16U: CV_ACCEL_GPU_BY_CN(gaussianBlurN, unsigned short, a, rowPass, colPass, w, submitted, s)
    case CV_16S: CV_ACCEL_GPU_BY_CN(gaussianBlurN, short, a, rowPass, colPass, w, submitted, s)
    case CV_32F: CV_ACCEL_GPU_BY_CN(gaussianBlurN, float, a, rowPass, colPass, w, submitted, s)
    default: return CV_GPU(ErrorInvalidValue);
    }
}

template<typename T, int CN>
bool blurRowsResourcesN(int id, int device, KernelResources& r)
{
    return variantResources<BlurRowsInstances<T, CN> >(id, device, r);
}

template<typename T, int CN>
bool blurColsResourcesN(int id, int device, KernelResources& r)
{
    return variantResources<BlurColsInstances<T, CN> >(id, device, r);
}

bool blurRowsResources(int type, int id, int device, KernelResources& r)
{
    const int cn = channelsOf(type);
    switch (CV_MAT_DEPTH(type))
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN_BOOL(blurRowsResourcesN, unsigned char, id, device, r)
    case CV_16U: CV_ACCEL_GPU_BY_CN_BOOL(blurRowsResourcesN, unsigned short, id, device, r)
    case CV_16S: CV_ACCEL_GPU_BY_CN_BOOL(blurRowsResourcesN, short, id, device, r)
    case CV_32F: CV_ACCEL_GPU_BY_CN_BOOL(blurRowsResourcesN, float, id, device, r)
    default: return false;
    }
}

bool blurColsResources(int type, int id, int device, KernelResources& r)
{
    const int cn = channelsOf(type);
    switch (CV_MAT_DEPTH(type))
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN_BOOL(blurColsResourcesN, unsigned char, id, device, r)
    case CV_16U: CV_ACCEL_GPU_BY_CN_BOOL(blurColsResourcesN, unsigned short, id, device, r)
    case CV_16S: CV_ACCEL_GPU_BY_CN_BOOL(blurColsResourcesN, short, id, device, r)
    case CV_32F: CV_ACCEL_GPU_BY_CN_BOOL(blurColsResourcesN, float, id, device, r)
    default: return false;
    }
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP
