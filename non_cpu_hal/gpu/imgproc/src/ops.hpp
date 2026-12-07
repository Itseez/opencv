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

/** @brief The run-time configurations the heuristic prices for a patch kernel: blocks of 64 to 512 threads in the
shapes that win somewhere in sweeps, each covering one or two patches down the image per thread. */
int patchCandidates(const DeviceInfo&, const kernels::Workload&, kernels::LaunchConfig* out, int capacity)
{
    static const int blocks[][2] = { { 32, 8 }, { 16, 16 }, { 8, 32 }, { 32, 4 }, { 16, 8 }, { 64, 4 }, { 64, 2 },
                                     { 128, 1 }, { 64, 8 }, { 32, 16 }, { 16, 32 }, { 128, 2 } };
    int n = 0;
    for (int loopy = 1; loopy <= 2; loopy++)
        for (size_t i = 0; i < sizeof(blocks) / sizeof(blocks[0]) && n < capacity; i++)
        {
            kernels::LaunchConfig l;
            l.blockX = blocks[i][0];
            l.blockY = blocks[i][1];
            l.params[kernels::PATCH_LOOPY] = loopy;
            out[n++] = l;
        }
    return n;
}

//! a patch kernel of @p Kernel as tunings name it, with its run-time parameters, priced by @p Cost for the heuristic
template<typename Kernel, typename Cost>
TunableKernel patchTunable(const char* name, bool (*resources)(int, int, int, kernels::KernelResources&))
{
    TunableKernel k = tunableKernel<Kernel>(name, PATCH_RUNTIME_PARAMS, 1, resources, &patchLaunchAccepted);
    k.cost = &variantCost<Kernel, Cost>;
    k.candidates = &patchCandidates;
    return k;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "smooth.cost.hpp"
#include "warp.cost.hpp"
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
