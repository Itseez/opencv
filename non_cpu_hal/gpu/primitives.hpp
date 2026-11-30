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

} // namespace

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_PRIMITIVES_HPP
