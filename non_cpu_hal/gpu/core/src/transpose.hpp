// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_HPP

// Non-CPU HAL, GPU: transpose, out of place and of a square matrix in place: what its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! @p rows x @p cols in, cols x rows out
CV_GPU(Error_t) transpose(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                          int rows, int cols, int esz, CV_GPU(Stream_t) s, JitCache* jit = 0);
//! transpose of the square @p n x @p n matrix @p data in place
CV_GPU(Error_t) transposeInplace(unsigned char* data, size_t step, int n, int esz, CV_GPU(Stream_t) s, JitCache* jit = 0);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_HPP
