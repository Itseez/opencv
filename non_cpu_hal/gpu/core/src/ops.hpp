// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_OPS_HPP

// Non-CPU HAL, GPU, core: what its operations share, then the operations, one mixin per family, and their
// registration as the module's operations.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace kernels {

//! the element sizes the kernels move (CV_ACCEL_GPU_BY_SIZE)
inline bool supportedElementSize(int esz)
{
    switch (esz)
    {
    case 1: case 2: case 3: case 4: case 6: case 8: case 12: case 16: case 24: case 32:
        return true;
    default:
        return false;
    }
}

} // namespace kernels

namespace {

/* Whether the kernels can run on @p src and @p dst: 2-D, an element size they move, no Mat view
   alive (UMat::handle() needs that), and either separate buffers or the same view (in place).
   Other views of one buffer may overlap, which the kernels do not handle. */
bool runnable(const UMat& src, const UMat& dst)
{
    return src.dims == 2 && kernels::supportedElementSize((int)src.elemSize()) &&
           src.u->refcount == 0 && dst.u->refcount == 0 &&
           (src.u != dst.u || (src.offset == dst.offset && src.step[0] == dst.step[0]));
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "flip.ops.hpp"
#include "transpose.ops.hpp"
#include "reduce.cost.hpp"
#include "reduce.ops.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the core operations: one mixin per family
class GpuCoreOps CV_FINAL : public GpuReduceOps<GpuTransposeOps<GpuFlipOps<CoreOps> > > {};

Ptr<Ops> createCoreOps()
{
    return makePtr<GpuCoreOps>();
}

const ModuleOpsRegistration coreOps("core", &createCoreOps);

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_OPS_HPP
