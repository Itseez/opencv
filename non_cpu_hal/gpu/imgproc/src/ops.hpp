// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP

// Non-CPU HAL, GPU, imgproc: what its operations share, then the operations, one mixin per family, and their
// registration as the module's operations.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the longest image side the kernels take, so their positions and border arithmetic stay within int
const int MAX_IMAGE_SIDE = 1 << 30;

//! a 2-D image of up to 4 channels, sides up to MAX_IMAGE_SIDE, and no Mat view alive (UMat::handle() needs that)
bool usableImage(const UMat& m)
{
    return m.dims == 2 && m.channels() <= 4 && m.rows <= MAX_IMAGE_SIDE && m.cols <= MAX_IMAGE_SIDE &&
           m.u->refcount == 0;
}

//! the run-time parameters of the patch kernels (kernels::PATCH_LOOPY)
const kernels::Param PATCH_RUNTIME_PARAMS[] = { { "loopy", 1, 1, 1 << 30, 0, 0 } };

//! the patch kernels run on 2-D blocks
bool patchLaunchAccepted(const kernels::KernelChoice& c, const DeviceInfo&, const kernels::Workload&)
{
    return c.launch.blockZ == 1;
}

//! a patch kernel of @p Kernel as tunings name it, with its run-time parameters
template<typename Kernel>
TunableKernel patchTunable(const char* name, bool (*resources)(int, int, int, kernels::KernelResources&))
{
    return tunableKernel<Kernel>(name, PATCH_RUNTIME_PARAMS, 1, resources, &patchLaunchAccepted);
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "smooth.ops.hpp"
#include "warp.ops.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the imgproc operations: one mixin per family
class GpuImgprocOps CV_FINAL : public GpuWarpOps<GpuSmoothOps<ImgprocOps> > {};

Ptr<Ops> createImgprocOps()
{
    return makePtr<GpuImgprocOps>();
}

const ModuleOpsRegistration imgprocOps("imgproc", &createImgprocOps);

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
