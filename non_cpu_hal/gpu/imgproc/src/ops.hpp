// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP

// Non-CPU HAL, GPU, imgproc: what its operations share, then the operations, one mixin per family, combined into the
// module's operations.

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

//! the shared memory a block may take on @p device
size_t sharedBytesPerBlock(int device)
{
    int v = 0;
    check(CV_GPU(DeviceGetAttribute)(&v, CV_GPU_ATTR_MAX_SHARED_PER_BLOCK, device), "DeviceGetAttribute");
    return (size_t)v;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "box.ops.hpp"
#include "bilateral.ops.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the imgproc operations: one mixin per family
class GpuImgprocOps CV_FINAL : public GpuBilateralOps<GpuBoxOps<ImgprocOps> > {};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
