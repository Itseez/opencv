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

// cv::BorderTypes; the kernels do not include core's C++ headers
enum { BORDER_CONSTANT = 0, BORDER_REPLICATE = 1, BORDER_REFLECT = 2, BORDER_WRAP = 3, BORDER_REFLECT_101 = 4 };

//! @p p mod @p m in [0, m), @p m positive and below 2^31; in 64 bits, as 32-bit remainders made the gfx1151 kernels
//! 2-18% slower
__device__ inline int positiveRemainder(int p, long long m)
{
    const long long r = (long long)p % m;
    return (int)(r < 0 ? r + m : r);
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

//! @p c plus the products of the four bytes of @p a with those of @p b: v_dot4_u32_u8 through the device library where
//! the GPU has it (the plain expression lost it once zero bytes of @p b simplified it)
__device__ __forceinline__ unsigned dot4u8(unsigned a, unsigned b, unsigned c)
{
    typedef unsigned char U8x4 __attribute__((ext_vector_type(4)));
    return __ockl_udot4(__builtin_bit_cast(U8x4, a), __builtin_bit_cast(U8x4, b), c, false);
}

//! the four bytes of the little-endian sequence @p b that start at byte @p o
template<int N>
__device__ __forceinline__ unsigned bytesAt(const unsigned (&b)[N], int o)
{
    const int w = o / 4, s = o % 4;
    return s == 0 ? b[w] : (b[w] >> (8 * s)) | (b[w + 1] << (32 - 8 * s));
}

//! the CN values of one pixel as a kernel computes them, before they are stored
template<int CN> struct Pixel { float v[CN]; };

//! @p p saturated to T into the pixel at @p out; callers keep the row's address, as computing it per pixel costs
//! instructions
template<typename T, int CN>
__device__ __forceinline__ void storePixel(T* out, const Pixel<CN>& p)
{
    for (int c = 0; c < CN; c++)
        out[c] = saturate<T>(p.v[c]);
}

//! a * b + c rounded twice, never contracted into an fma (HIP's __fmul_rn and __fadd_rn are plain operators)
__device__ inline float mulThenAdd(float a, float b, float c)
{
#pragma clang fp contract(off)
    return a * b + c;
}

#endif // !CV_ACCEL_GPU_JIT_HOST && CV_ACCEL_GPU_HIP

} // namespace

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
