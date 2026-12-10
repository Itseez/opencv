// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_OPS_HPP

// Non-CPU HAL, GPU: the operations of every module, which core's GPU backend includes at its end; each module
// are constructed directly here.

#include "common.hpp"

#include "core/src/ops.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS { namespace {
void createModuleOps(std::map<std::string, Ptr<Ops> >& ops)
{
    ops["core"] = makePtr<GpuCoreOps>();
}
}}}}

#endif // OPENCV_NON_CPU_HAL_GPU_OPS_HPP
