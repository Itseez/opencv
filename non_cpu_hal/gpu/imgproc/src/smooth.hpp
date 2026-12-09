// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP

// Non-CPU HAL, GPU: GaussianBlur, in one pass of tiles or in a row pass into a buffer and then a column pass: what
// its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

/** @brief GaussianBlur's work: @p src filtered along rows with the @p kxn taps @p kx and down columns with the @p kyn
taps @p ky into @p dst, @p rows x @p cols of CV_8U, CV_16U, CV_16S or CV_32F with 1 to 4 channels. The taps are CV_16U
for CV_8U images, CV_32U for CV_16U (fixed point, as the CPU's), CV_32F otherwise, at most GAUSSIAN_MAX_TAPS of them.

Without a row buffer (@p buf NULL) it runs in one pass of tiles, for which @p src and @p dst must not overlap. With
one, @p rows rows @p bstep bytes apart of the taps' depth and @p cn channels, it runs in two passes through it. */
struct GaussianBlurArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols, depth, cn;
    const void* kx;
    int kxn;
    const void* ky;
    int kyn;
    int border;
    unsigned char* buf;
    size_t bstep;
};

//! GaussianBlur as @p a says; when its second pass fails, the first is already queued
CV_GPU(Error_t) gaussianBlur(const GaussianBlurArgs& a, CV_GPU(Stream_t) s, JitCache* jit = 0);
//! the dynamic shared memory a block of the one-pass kernel takes, for images of @p depth and @p cn and @p kyn taps
//! down the columns
size_t gaussianBlurTileBytes(int depth, int cn, int kyn);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
