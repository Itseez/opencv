// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_OPS_HPP

// Non-CPU HAL, GPU: the operation of bilateralFilter, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! bilateralFilter, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuBilateralOps : Base
{
    bool bilateralFilter(const UMat& src, UMat& dst, int d, double sigmaColor, double sigmaSpace, int borderType,
                         Stream& stream) CV_OVERRIDE;
};

// The types the CPU filters, with its radius and coefficients (bilateral_filter.dispatch.cpp). Left to the CPU: a
// region without BORDER_ISOLATED, which reads its parent beyond its edges, an output that is the input, which it
// refuses, and a radius whose weight table does not fit the shared memory of a block. An output elsewhere in the
// input's buffer gets a copy of the input first.
template<typename Base>
bool GpuBilateralOps<Base>::bilateralFilter(const UMat& src, UMat& dst, int d, double sigmaColor, double sigmaSpace,
                                            int borderType, Stream& stream)
{
    if (src.isSubmatrix() && !(borderType & BORDER_ISOLATED))
        return false;
    borderType &= ~BORDER_ISOLATED;
    const int depth = src.depth(), cn = src.channels();
    if (!usableImage(src) || !usableImage(dst) || dst.type() != src.type() || (depth != CV_8U && depth != CV_32F) ||
        (cn != 1 && cn != 3) || borderType > BORDER_REFLECT_101 || (src.u == dst.u && src.offset == dst.offset) ||
        (d <= 0 && !(sigmaSpace * 1.5 < 1 << 14)))
        return false;
    const int radius = std::max(d <= 0 ? cvRound(sigmaSpace * 1.5) : d / 2, 1);
    // CV_8U keeps both coefficients in float, CV_32F the space one in double
    const float colorCoeff = (float)(-0.5 / (sigmaColor * sigmaColor));
    const double spaceCoeff = depth == CV_8U ? (double)(float)(-0.5 / (sigmaSpace * sigmaSpace))
                                             : -0.5 / (sigmaSpace * sigmaSpace);
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    if (kernels::bilateralFilterTableBytes(depth, cn, radius) > sharedBytesPerBlock(s.device_))
        return false;
    UMat in;
    if (src.u == dst.u)
    {
        // the output elsewhere in the input's buffer: the input is copied to memory only the kernels touch
        in.createOn(getDevice(src), src.size(), src.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
        src.copyTo(in);
    }
    else
        in = src;
    const unsigned char* sp = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const CV_GPU(Error_t) r = kernels::bilateralFilter(sp, in.step[0], dp, dst.step[0], src.rows, src.cols, depth, cn,
                                                       radius, colorCoeff, spaceCoeff, borderType, s.s_,
                                                       s.jit_.get());
    stream.retain({ in, dst });     // the copy of an input in the output's buffer is queued already
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: the filter was not queued, the CPU runs it
    }
    check(r, "bilateralFilter");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_OPS_HPP
