// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_HPP

// Non-CPU HAL, GPU: resize, a thread per output pixel computing the CPU's coordinates and weights itself: what its
// kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! the CPU's resize kernel that a call takes (createResizeKernel() in resize.cpp)
enum ResizeKind
{
    RESIZE_NEAREST,     // INTER_NEAREST: floor(dst * src/dst), clamped
    RESIZE_LINEAR,      // the separable INTER_LINEAR
    RESIZE_AREA_UP,     // INTER_AREA enlarging along an axis: separable, two taps with area weights
    RESIZE_CUBIC,       // the separable INTER_CUBIC
    RESIZE_AREA_FAST    // INTER_AREA at an integer decimation factor on both axes
};

/** @brief resize of the @p srows x @p scols image @p src into the @p drows x @p dcols image @p dst, of CV_8U, CV_16U,
CV_16S or CV_32F with 1 to 4 channels, which must not overlap, as the CPU's kernel @p kind does it. @p invScaleX and
@p invScaleY are dst/src along each axis; @p ix and @p iy the integer factors of RESIZE_AREA_FAST. */
CV_GPU(Error_t) resize(const unsigned char* src, size_t sstep, int srows, int scols, unsigned char* dst, size_t dstep,
                       int drows, int dcols, int depth, int cn, ResizeKind kind, double invScaleX, double invScaleY,
                       int ix, int iy, CV_GPU(Stream_t) s, JitCache* jit = 0);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_HPP
