// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
#define OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP

// Non-CPU HAL, GPU: device helpers the kernels of every module share (kernels.hpp). Helpers join this file when a
// kernel needs them.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

//! the block and thread a kernel body runs as: its __global__ wrapper passes the built-ins, a fused kernel may pass
//! its own share of the grid
struct ThreadContext2D
{
    unsigned blockX, blockY;
    unsigned threadX, threadY;
    unsigned blockSizeX, blockSizeY;
    unsigned gridSizeX, gridSizeY;
};

#ifndef CV_ACCEL_GPU_JIT_HOST
__device__ __forceinline__ ThreadContext2D currentThreadContext2D()
{
    return { blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, blockDim.x, blockDim.y, gridDim.x, gridDim.y };
}

#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE
inline long long blocksFor(long long n, long long per)
{
    return n <= 0 || per <= 0 ? 1 : (n + per - 1) / per;
}

//! the blocks covering @p rows x @p cols items, @p bx x @p by per block; taller grids loop over y
static inline dim3 grid(int rows, int cols, long long bx, long long by)
{
    const long long gy = blocksFor(rows, by);
    return dim3((unsigned)blocksFor(cols, bx), (unsigned)(gy < MAX_GRID_Y ? gy : MAX_GRID_Y));
}

#endif

//! the largest power of two dividing @p n, up to 16
__host__ __device__ constexpr int elemAlign(int n)
{
    return n % 16 == 0 ? 16 : n % 8 == 0 ? 8 : n % 4 == 0 ? 4 : n % 2 == 0 ? 2 : 1;
}
// one element of N bytes, aligned as far as N allows, so a copy is one wide load and store
template<int N> struct alignas(elemAlign(N)) Elem { unsigned char b[N]; };
// the same bytes at any alignment, for rows whose start or step is not a multiple of that
template<int N> struct Bytes { unsigned char b[N]; };

#ifndef CV_ACCEL_GPU_JIT_DEVICE
//! whether both rows and their steps are multiples of @p a bytes
inline bool aligned(const void* src, size_t sstep, const void* dst, size_t dstep, size_t a)
{
    return (((size_t)src | sstep | (size_t)dst | dstep) & (a - 1)) == 0;
}

#endif

// the helpers of the imgproc kernels, which only the HIP backend has
#if !defined(CV_ACCEL_GPU_JIT_HOST) && defined(CV_ACCEL_GPU_HIP)

//! saturate_cast<T>(v): rounded half to even as cvRound, clamped to the range of T
template<typename T> __device__ inline T saturate(float v);
template<> __device__ inline float saturate<float>(float v) { return v; }
template<> __device__ inline unsigned char saturate<unsigned char>(float v)
{ return (unsigned char)fminf(fmaxf(rintf(v), 0.f), 255.f); }
template<> __device__ inline unsigned short saturate<unsigned short>(float v)
{ return (unsigned short)fminf(fmaxf(rintf(v), 0.f), 65535.f); }
template<> __device__ inline short saturate<short>(float v)
{ return (short)fminf(fmaxf(rintf(v), -32768.f), 32767.f); }

#endif // !CV_ACCEL_GPU_JIT_HOST && CV_ACCEL_GPU_HIP

} // namespace

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
