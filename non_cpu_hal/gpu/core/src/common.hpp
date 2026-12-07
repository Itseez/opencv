// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_COMMON_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_COMMON_HPP

// Non-CPU HAL, GPU, core: what its kernels and operations share, the declarations of each family. Flip and transpose
// move elements of @p esz bytes as opaque groups of bytes, so one kernel serves every type of the same element size;
// rows are @p sstep / @p dstep / @p step bytes apart.

#include "flip.hpp"
#include "transpose.hpp"
#include "reduce.hpp"

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_COMMON_HPP
