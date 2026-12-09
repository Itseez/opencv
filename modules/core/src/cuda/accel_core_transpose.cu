// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: the transpose kernels of the CUDA backend, the same source as HIP's.
#include "../accel/gpu/runtime.hpp"
#include "gpu/kernels.hpp"   // non_cpu_hal/
#include "gpu/core/src/kernels.hpp"
#include "gpu/core/src/transpose.kernels.hpp"
