// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_HPP

// Non-CPU HAL, GPU: bilateralFilter, a thread per output pixel with the weight tables in shared memory: what its
// kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

/** @brief bilateralFilter of the @p rows x @p cols image @p src into @p dst, of CV_8U or CV_32F with 1 or 3 channels,
which must not overlap. Output pixel p is the mean of the inputs q within @p radius of it, read through @p border, each
weighted by exp(|q - p|^2 * spaceCoeff) * exp(c^2 * colorCoeff), c the sum of their channels' absolute differences,
in the CPU's order (bilateral_filter.simd.hpp). As there, CV_8U looks the color weight up in a table and CV_32F leaves
p itself and NaN inputs out of the sum and adds p with weight 1; the CPU interpolates that weight in a table, the GPU
computes it. */
CV_GPU(Error_t) bilateralFilter(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep, int rows,
                                int cols, int depth, int cn, int radius, float colorCoeff, double spaceCoeff,
                                int border, CV_GPU(Stream_t) s, JitCache* jit = 0);
//! the dynamic shared memory a block takes for its weight tables
size_t bilateralFilterTableBytes(int depth, int cn, int radius);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_HPP
