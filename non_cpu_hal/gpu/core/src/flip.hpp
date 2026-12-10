// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_HPP

// Non-CPU HAL, GPU: flip, out of place and in place: what its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! OpenCV's flip codes: 0 around the x axis, > 0 around the y axis, < 0 both
CV_GPU(Error_t) flip(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                     int rows, int cols, int esz, int mode, CV_GPU(Stream_t) s, JitCache* jit = 0);
//! flip of @p data in place: every element trades places with its mirror image
CV_GPU(Error_t) flipInplace(unsigned char* data, size_t step, int rows, int cols, int esz, int mode,
                            CV_GPU(Stream_t) s, JitCache* jit = 0);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_HPP
