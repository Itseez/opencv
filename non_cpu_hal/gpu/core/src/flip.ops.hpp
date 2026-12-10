// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP

// Non-CPU HAL, GPU: the operation of flip, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! flip, one of the CoreOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuFlipOps : Base
{
    bool flip(const UMat& src, UMat& dst, int flipCode, Stream& stream) CV_OVERRIDE;
};

template<typename Base>
bool GpuFlipOps<Base>::flip(const UMat& src, UMat& dst, int flipCode, Stream& stream)
{
    if (!runnable(src, dst))
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    const unsigned char* sp = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const int esz = (int)src.elemSize();
    const CV_GPU(Error_t) r = src.u == dst.u
          ? kernels::flipInplace(dp, dst.step[0], src.rows, src.cols, esz, flipCode, s.s_, s.jit_.get())
          : kernels::flip(sp, src.step[0], dp, dst.step[0], src.rows, src.cols, esz, flipCode, s.s_, s.jit_.get());
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: nothing was queued, the CPU runs it
    }
    check(r, "flip");
    stream.retain({ src, dst });
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP
