// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP

// Non-CPU HAL, GPU, imgproc: what its kernels and operations share, the declarations of each family. Images are of
// @p depth (CV_8U, ...) with @p cn channels, rows @p sstep / @p dstep bytes apart; borders are cv::BorderTypes.

#include "opencv2/core/hal/interface.h"

#include "box.hpp"
#include "bilateral.hpp"

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP
