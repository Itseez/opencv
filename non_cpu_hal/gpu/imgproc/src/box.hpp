// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_HPP

// Non-CPU HAL, GPU: boxFilter, in one pass of tiles whose row sums stay in shared memory: what its kernels and its
// operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

/** @brief boxFilter of the @p rows x @p cols image @p src into @p dst, of CV_8U, CV_16U, CV_16S or CV_32F with 1 to 4
channels, which must not overlap: output pixel (x, y) sums the @p kw x @p kh window whose input (x - ax, y - ay) is its
top left, divided by the window's area when @p normalize, with the CPU's integer sums and rounding. */
CV_GPU(Error_t) boxFilter(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep, int rows, int cols,
                          int depth, int cn, int kw, int kh, int ax, int ay, bool normalize, int border,
                          CV_GPU(Stream_t) s, JitCache* jit = 0);
//! the dynamic shared memory a block takes, for images of @p depth and @p cn and windows @p kh rows tall
size_t boxFilterTileBytes(int depth, int cn, int kh);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_HPP
