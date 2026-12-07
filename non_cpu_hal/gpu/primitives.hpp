// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
#define OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP

// Non-CPU HAL, GPU: device helpers the kernels of every module share (kernels.hpp). What differs between the runtimes
// and their GPUs is in ArchTraits and behind CV_ACCEL_GPU_HIP here, not in the kernels. Helpers join this file when
// a kernel needs them.

#include <math.h>

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

/** @brief What differs between the runtimes' compilers and GPUs, for the helpers below to choose from. */
struct ArchTraits
{
#ifdef CV_ACCEL_GPU_HIP
    //! 64-bit remainders: 32-bit ones made the gfx1151 kernels 2-18% slower
    static const bool wideRemainders = true;
#else
    //! 32-bit remainders: nvcc emulates 64-bit division, about 3 times the instructions
    static const bool wideRemainders = false;
#endif
};

//! the blocks covering @p rows x @p cols items, @p bx x @p by per block; taller grids loop over y
static inline dim3 grid(int rows, int cols, long long bx, long long by)
{
    const long long gy = blocksFor(rows, by);
    return dim3((unsigned)blocksFor(cols, bx), (unsigned)(gy < MAX_GRID_Y ? gy : MAX_GRID_Y));
}

//! the largest power of two dividing @p n, up to 16
constexpr int elemAlign(int n)
{
    return n % 16 == 0 ? 16 : n % 8 == 0 ? 8 : n % 4 == 0 ? 4 : n % 2 == 0 ? 2 : 1;
}
// one element of N bytes, aligned as far as N allows, so a copy is one wide load and store
template<int N> struct alignas(elemAlign(N)) Elem { unsigned char b[N]; };
// the same bytes at any alignment, for rows whose start or step is not a multiple of that
template<int N> struct Bytes { unsigned char b[N]; };

//! whether both rows and their steps are multiples of @p a bytes
inline bool aligned(const void* src, size_t sstep, const void* dst, size_t dstep, size_t a)
{
    return (((size_t)src | sstep | (size_t)dst | dstep) & (a - 1)) == 0;
}

// cv::BorderTypes; the kernels do not include core's C++ headers
enum { BORDER_CONSTANT = 0, BORDER_REPLICATE = 1, BORDER_REFLECT = 2, BORDER_WRAP = 3, BORDER_REFLECT_101 = 4 };

//! @p p mod @p m in [0, m), in the width ArchTraits prefers; @p m is positive and below 2^31
__device__ inline int positiveRemainder(int p, long long m)
{
    if (ArchTraits::wideRemainders)
    {
        const long long r = (long long)p % m;
        return (int)(r < 0 ? r + m : r);
    }
    const unsigned um = (unsigned)m;
    // a negative p from its mirror -(p + 1), which cannot overflow
    return (int)(p >= 0 ? (unsigned)p % um : um - 1 - (unsigned)(-(p + 1)) % um);
}

//! cv::borderInterpolate in O(1): the index position @p p of a line of @p len reads, -1 for BORDER_CONSTANT
__device__ inline int borderIndex(int p, int len, int border)
{
    if ((unsigned)p < (unsigned)len)
        return p;
    if (border == BORDER_REPLICATE)
        return p < 0 ? 0 : len - 1;
    if (border == BORDER_WRAP)
        return positiveRemainder(p, len);
    if (border == BORDER_REFLECT || border == BORDER_REFLECT_101)
    {
        if (len == 1)
            return 0;
        const int delta = border == BORDER_REFLECT_101;
        const long long period = 2 * ((long long)len - delta);
        const int r = positiveRemainder(p, period);
        return r < len ? r : (int)(period - 1 + delta - r);
    }
    return -1;
}

//! saturate_cast<T>(v): rounded half to even as cvRound, clamped to the range of T
template<typename T> __device__ inline T saturate(float v);
template<> __device__ inline float saturate<float>(float v) { return v; }
template<> __device__ inline unsigned char saturate<unsigned char>(float v)
{ return (unsigned char)fminf(fmaxf(rintf(v), 0.f), 255.f); }
template<> __device__ inline unsigned short saturate<unsigned short>(float v)
{ return (unsigned short)fminf(fmaxf(rintf(v), 0.f), 65535.f); }
template<> __device__ inline short saturate<short>(float v)
{ return (short)fminf(fmaxf(rintf(v), -32768.f), 32767.f); }

//! a * b + c rounded twice, never contracted into an fma
__device__ inline float mulThenAdd(float a, float b, float c)
{
#ifdef CV_ACCEL_GPU_HIP     // not __clang__: nvcc's device pass under a clang host defines it too
#pragma clang fp contract(off)
    return a * b + c;       // HIP's __fmul_rn and __fadd_rn are plain operators
#else
    return __fadd_rn(__fmul_rn(a, b), c);
#endif
}

/** @brief Combines the @p CN values per thread in @p partial (blockDim.x x CN floats of shared memory, filled) into
the first thread's with @p combine; blockDim.x is a power of two. Every thread of the block calls it. */
template<int CN, typename Combine>
__device__ inline void blockReduce(float* partial, const Combine& combine)
{
    __syncthreads();
    for (unsigned half = blockDim.x / 2; half > 0; half /= 2)
    {
        if (threadIdx.x < half)
            for (int c = 0; c < CN; c++)
                partial[threadIdx.x * CN + c] = combine(partial[threadIdx.x * CN + c],
                                                        partial[(threadIdx.x + half) * CN + c]);
        __syncthreads();
    }
}

} // namespace

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
