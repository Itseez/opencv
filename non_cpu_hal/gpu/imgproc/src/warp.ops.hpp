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
enum { INTER_AREA = 3, INTER_MAX = 7, WARP_INVERSE_MAP = 16 };

//! warpAffine's kernel, as tunings name it
const TunableKernel& warpAffineTunable()
{
    static const TunableKernel k = patchTunable<kernels::WarpAffineKernel, WarpAffineCost>("warpAffine", &kernels::warpAffineResources);
    return k;
}

//! warpAffine, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuWarpOps : Base
{
    GpuWarpOps()
    {
        registerKernel(warpAffineTunable());
    }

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
        interpolation = kernels::INTER_LINEAR;
    const int depth = src.depth(), cn = src.channels();
    if (m0.size() != Size(3, 2) || (m0.type() != CV_32F && m0.type() != CV_64F) ||   // the CPU reports it
        !usableImage(src) || !usableImage(dst) || cn == 2 ||
        (depth != CV_8U && depth != CV_16U && depth != CV_32F) ||
        (interpolation != kernels::INTER_NEAREST && interpolation != kernels::INTER_LINEAR) || borderType > BORDER_REFLECT_101)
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
    kernels::WarpAffineArgs a;
    for (int i = 0; i < 6; i++)
        a.M[i] = (float)M[i];
    for (int c = 0; c < 4; c++)
        a.bval[c] = depth == CV_8U ? saturate_cast<uchar>(borderValue[c])
                  : depth == CV_16U ? saturate_cast<ushort>(borderValue[c]) : (float)borderValue[c];
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    kernels::WarpWork work = { interpolation, borderType, src.rows, src.cols, { 0, 0, 0, 0 } };
    const int entries[] = { 0, 1, 3, 4 };
    for (int i = 0; i < 4; i++)
        work.step[i] = (int)std::min(std::abs(M[entries[i]]) * 8 + 0.5, 1024.);
    kernels::Workload w;
    w.rows = dst.rows;
    w.cols = dst.cols;
    w.type = src.type();
    w.detail = &work;
    w.detailBytes = (int)sizeof(work);
    kernels::KernelChoice c;
    if (!selectLaunch(currentTuning(), warpAffineTunable(), s.device_, w, c))
        return false;
    const UMat in = src.u == dst.u ? src.clone() : src;
    a.src = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    a.sstep = in.step[0];
    a.srows = in.rows;
    a.scols = in.cols;
    a.dst = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    a.dstep = dst.step[0];
    a.drows = dst.rows;
    a.dcols = dst.cols;
    a.depth = depth;
    a.cn = cn;
    a.interpolation = interpolation;
    a.border = borderType;
    clearStaleError();
    int submitted = 0;
    const CV_GPU(Error_t) r = kernels::warpAffine(a, c, w, submitted, s.s_);
    if (!finished(r, submitted, s, "warpAffine"))
        return false;
    stream.retain({ in, dst });
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP
