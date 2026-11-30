// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_COMMON_HPP
#define OPENCV_NON_CPU_HAL_GPU_COMMON_HPP

// Non-CPU HAL, GPU: the kernels and operations of the CUDA and HIP backends, one folder per module laid out as the
// CPU HAL's. A family of a module has three files in its src/: <family>.hpp, what its kernels and its operation
// share; <family>.kernels.hpp, its kernels, compiled in a translation unit of their own on the runtime (core's
// src/cuda/accel_<module>_<family>.cu and src/hip/accel_<module>_<family>.hip); and <family>.ops.hpp, its operation,
// compiled with core's GPU backend. This file is what all of them share (src/accel/gpu/runtime.hpp first);
// kernels.hpp adds what the kernels share, ops.hpp what the operations share. A module's GPU code is built only
// when the module is.

#include "opencv2/opencv_modules.hpp"
#include <stddef.h>

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

const int BLOCK_X = 32, BLOCK_Y = 8;

// gridDim.y is at most 65535: kernels that need more loop over y
const long long MAX_GRID_Y = 65535;

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#include "tuning.hpp"
#include "core/src/common.hpp"
#ifdef HAVE_OPENCV_IMGPROC
#include "imgproc/src/common.hpp"
#endif

#endif // OPENCV_NON_CPU_HAL_GPU_COMMON_HPP
