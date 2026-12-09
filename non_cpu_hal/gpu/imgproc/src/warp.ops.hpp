// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP

// Non-CPU HAL, GPU: the operation of warpAffine, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

// cv::InterpolationFlags and cv::WarpPolynomial values that core does not see
enum { INTER_NEAREST = 0, INTER_LINEAR = 1, INTER_AREA = 3, INTER_MAX = 7, WARP_INVERSE_MAP = 16 };

//! warpAffine, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuWarpOps : Base
{
    bool warpAffine(const UMat& src, UMat& dst, InputArray M0, int flags, int borderType,
                    const Scalar& borderValue, Stream& stream) CV_OVERRIDE;
};

// the types the CPU warps in floating point (warp_kernels.simd.hpp), which the GPU follows, with M
// inverted as cv::warpAffine inverts it; an output that is the input gets a copy of it first
template<typename Base>
bool GpuWarpOps<Base>::warpAffine(const UMat& src, UMat& dst, InputArray M0, int flags, int borderType,
                                  const Scalar& borderValue, Stream& stream)
{
    const Mat m0 = M0.getMat();
    int interpolation = flags & INTER_MAX;
    if (interpolation == INTER_AREA)
        interpolation = INTER_LINEAR;
    const int depth = src.depth(), cn = src.channels();
    if (m0.size() != Size(3, 2) || (m0.type() != CV_32F && m0.type() != CV_64F) ||   // the CPU reports it
        !usableImage(src) || !usableImage(dst) || cn == 2 ||
        (depth != CV_8U && depth != CV_16U && depth != CV_32F) ||
        (interpolation != INTER_NEAREST && interpolation != INTER_LINEAR) || borderType > BORDER_REFLECT_101)
        return false;
    double M[6];
    Mat matM(2, 3, CV_64F, M);
    m0.convertTo(matM, CV_64F);
    if (!(flags & WARP_INVERSE_MAP))
    {
        double D = M[0]*M[4] - M[1]*M[3];
        D = D != 0 ? 1./D : 0;
        double A11 = M[4]*D, A22 = M[0]*D;
        M[0] = A11; M[1] *= -D;
        M[3] *= -D; M[4] = A22;
        double b1 = -M[0]*M[2] - M[1]*M[5];
        double b2 = -M[3]*M[2] - M[4]*M[5];
        M[2] = b1; M[5] = b2;
    }
    float fM[6], bval[4];
    for (int i = 0; i < 6; i++)
        fM[i] = (float)M[i];
    for (int c = 0; c < 4; c++)
        bval[c] = depth == CV_8U ? saturate_cast<uchar>(borderValue[c])
                : depth == CV_16U ? saturate_cast<ushort>(borderValue[c]) : (float)borderValue[c];
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    UMat in;
    if (src.u == dst.u)
    {
        // in place: the input is copied to memory only the kernels touch
        in.createOn(getDevice(src), src.size(), src.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
        src.copyTo(in);
    }
    else
        in = src;
    const unsigned char* sp = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const CV_GPU(Error_t) r = kernels::warpAffine(sp, in.step[0], in.rows, in.cols, dp, dst.step[0], dst.rows, dst.cols,
                                                  depth, cn, fM, bval, interpolation, borderType, s.s_, s.jit_.get());
    stream.retain({ in, dst });     // the copy of an in-place input is queued already
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: the warp was not queued, the CPU runs it
    }
    check(r, "warpAffine");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP
