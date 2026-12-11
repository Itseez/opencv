// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_OPS_HPP

// Non-CPU HAL, GPU: the operation of boxFilter, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! boxFilter, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuBoxOps : Base
{
    bool boxFilter(const UMat& src, UMat& dst, Size ksize, Point anchor, bool normalize, int borderType,
                   Stream& stream) CV_OVERRIDE;
};

// The window and anchor resolved as the CPU resolves them. Left to the CPU: BORDER_WRAP, which its filters reject, a
// region without BORDER_ISOLATED, which reads its parent beyond its edges, 16-bit windows over the CPU's 32-bit sums,
// and a window whose tile does not fit the shared memory of a block. An output in the input's buffer gets a copy of
// the input first.
template<typename Base>
bool GpuBoxOps<Base>::boxFilter(const UMat& src, UMat& dst, Size ksize, Point anchor, bool normalize, int borderType,
                                Stream& stream)
{
    const bool isolated = (borderType & BORDER_ISOLATED) != 0;
    if (src.isSubmatrix() && !isolated)
        return false;
    borderType &= ~BORDER_ISOLATED;
    const int depth = src.depth(), cn = src.channels();
    if (!usableImage(src) || !usableImage(dst) || dst.depth() != depth || borderType == BORDER_WRAP ||
        borderType > BORDER_REFLECT_101 || (depth != CV_8U && depth != CV_16U && depth != CV_16S && depth != CV_32F))
        return false;
    if (normalize && isolated)
    {
        // as cv::boxFilter, whose test against BORDER_CONSTANT sees the flag: one row or column is read once
        if (src.rows == 1)
            ksize.height = 1;
        if (src.cols == 1)
            ksize.width = 1;
    }
    if (anchor.x < 0)
        anchor.x = ksize.width / 2;
    if (anchor.y < 0)
        anchor.y = ksize.height / 2;
    const long long area = (long long)ksize.width * ksize.height;
    if (ksize.width > 257 || anchor.x >= ksize.width || anchor.y >= ksize.height ||    // the CPU reports the anchor
        (depth == CV_16U && area > (1 << 15)) || (depth == CV_16S && area > (1 << 16)))
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    if (kernels::boxFilterTileBytes(depth, cn, ksize.height) > sharedBytesPerBlock(s.device_))
        return false;
    UMat in;
    if (src.u == dst.u)
    {
        // the output in the input's buffer: the input is copied to memory only the kernels touch
        in.createOn(getDevice(src), src.size(), src.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
        src.copyTo(in);
    }
    else
        in = src;
    const unsigned char* sp = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const CV_GPU(Error_t) r = kernels::boxFilter(sp, in.step[0], dp, dst.step[0], src.rows, src.cols, depth, cn,
                                                 ksize.width, ksize.height, anchor.x, anchor.y, normalize, borderType,
                                                 s.s_, s.jit_.get());
    stream.retain({ in, dst });     // the copy of an input in the output's buffer is queued already
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: the filter was not queued, the CPU runs it
    }
    check(r, "boxFilter");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_OPS_HPP
