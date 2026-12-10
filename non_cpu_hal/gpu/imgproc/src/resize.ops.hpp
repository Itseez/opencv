// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_OPS_HPP

// Non-CPU HAL, GPU: the operation of resize, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! resize, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuResizeOps : Base
{
    // cv::InterpolationFlags, which core does not see
    enum { INTER_NEAREST = 0, INTER_LINEAR = 1, INTER_CUBIC = 2, INTER_AREA = 3 };

    bool resize(const UMat& src, UMat& dst, double inv_scale_x, double inv_scale_y, int interpolation,
                Stream& stream) CV_OVERRIDE;
};

/* The CPU's kernel for the call, chosen as createResizeKernel() in resize.cpp chooses it for the classic parameters:
   INTER_LINEAR at exactly half size averages 2 x 2 blocks, INTER_AREA shrinking by integer factors averages blocks,
   enlarging it is separable. Left to the CPU: INTER_NEAREST_EXACT, INTER_LINEAR_EXACT, INTER_LANCZOS4 and INTER_AREA
   shrinking by other factors. An output in the input's buffer gets a copy of the input first. */
template<typename Base>
bool GpuResizeOps<Base>::resize(const UMat& src, UMat& dst, double inv_scale_x, double inv_scale_y, int interpolation,
                                Stream& stream)
{
    const int depth = src.depth(), cn = src.channels();
    if (!usableImage(src) || !usableImage(dst) || dst.type() != src.type() ||
        (depth != CV_8U && depth != CV_16U && depth != CV_16S && depth != CV_32F) ||
        !(inv_scale_x > 0) || !(inv_scale_y > 0))
        return false;
    const Size ssize = src.size(), dsize = dst.size();
    if (ssize == dsize)
    {
        // as cv::resize: a copy, here on the device; an overlapping one is left to the CPU
        if (src.u == dst.u)
            return src.offset == dst.offset;
        src.copyTo(dst);
        return true;
    }
    const double scale_x = 1. / inv_scale_x, scale_y = 1. / inv_scale_y;
    const int iscale_x = saturate_cast<int>(scale_x), iscale_y = saturate_cast<int>(scale_y);
    const bool areaFast = std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON;
    const bool blocksInside = (int64)dsize.width * 2 <= (int64)ssize.width + 1 &&
                              (int64)dsize.height * 2 <= (int64)ssize.height + 1;
    kernels::ResizeKind kind;
    if (interpolation == INTER_NEAREST)
        kind = kernels::RESIZE_NEAREST;
    else if (interpolation == INTER_CUBIC)
        kind = kernels::RESIZE_CUBIC;
    else if (interpolation == INTER_LINEAR || interpolation == INTER_AREA)
    {
        if (interpolation == INTER_AREA || (areaFast && iscale_x == 2 && iscale_y == 2 && blocksInside))
        {
            if (scale_x >= 1 && scale_y >= 1)
            {
                if (!areaFast)
                    return false;
                kind = kernels::RESIZE_AREA_FAST;
            }
            else
                kind = kernels::RESIZE_AREA_UP;
        }
        else
            kind = kernels::RESIZE_LINEAR;
    }
    else
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    UMat in;
    if (src.u == dst.u)
    {
        // the output in the input's buffer: the input is copied to memory only the kernels touch
        in.createOn(getDevice(src), ssize, src.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
        src.copyTo(in);
    }
    else
        in = src;
    const unsigned char* sp = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const CV_GPU(Error_t) r = kernels::resize(sp, in.step[0], ssize.height, ssize.width, dp, dst.step[0], dsize.height,
                                              dsize.width, depth, cn, kind, inv_scale_x, inv_scale_y, iscale_x,
                                              iscale_y, s.s_, s.jit_.get());
    stream.retain({ in, dst });     // the copy of an input in the output's buffer is queued already
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: the resize was not queued, the CPU runs it
    }
    check(r, "resize");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_OPS_HPP
