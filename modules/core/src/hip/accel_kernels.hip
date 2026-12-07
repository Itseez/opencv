// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: what the kernel translation units of the HIP backend share, the same source as CUDA's; each family of
// kernels has one of its own, accel_<module>_<family>.hip.
#define CV_ACCEL_GPU_HIP
#include "../accel/gpu/runtime.hpp"
#include "gpu/kernels.hpp"   // non_cpu_hal/

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

std::atomic<int>& launchFailureCountdown()
{
    static std::atomic<int> n(0);
    return n;
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels
