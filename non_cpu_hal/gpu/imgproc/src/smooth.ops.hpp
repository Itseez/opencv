// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP

// Non-CPU HAL, GPU: the operation of GaussianBlur, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! a kernel GaussianBlur passes: CV_64F, centred, of an odd length the GPU takes
bool validKernel(const Mat& k)
{
    const int n = (int)k.total();
    return k.type() == CV_64F && k.isContinuous() && n % 2 == 1 && n <= kernels::GAUSSIAN_MAX_TAPS;
}

/* The CPU's fixed-point taps (getGaussianKernelFixedPoint_ED() in smooth.dispatch.cpp): rounded with
   the error carried from tap to tap, the centre taking the rest. Scaling by 2^bits is exact, so the
   double arithmetic gives the CPU's softdouble results. */
template<typename T>
void fixedPointTaps(const double* k, int n, int bits, T* taps)
{
    const int64 one = (int64)1 << bits;
    double err = 0;
    int64 sum = 0;
    for (int i = 0; i < n / 2; i++)
    {
        const double v = k[i] * (double)one + err;
        const int64 r = cvRound(v);
        err = v - (double)r;
        taps[i] = taps[n - 1 - i] = (T)r;
        sum += r;
    }
    taps[n / 2] = (T)(one - 2 * sum);
}

//! the taps the CPU uses for @p depth: CV_16U with 8 fraction bits for CV_8U, CV_32U with 16 for CV_16U, else CV_32F
Mat cpuTaps(const Mat& k, int depth)
{
    const int n = (int)k.total();
    Mat taps;
    if (depth == CV_8U)
        fixedPointTaps(k.ptr<double>(), n, 8, (ushort*)(taps = Mat(1, n, CV_16U)).ptr());
    else if (depth == CV_16U)
        fixedPointTaps(k.ptr<double>(), n, 16, (unsigned*)(taps = Mat(1, n, CV_32U)).ptr());
    else
        k.reshape(1, 1).convertTo(taps, CV_32F);
    return taps;
}

//! the row buffer both passes use: an image of the taps' depth
size_t blurBufferBytes(const kernels::KernelChoice&, const kernels::Workload& w)
{
    const int depth = CV_MAT_DEPTH(w.type);
    const int bufType = CV_MAKETYPE(depth == CV_8U ? CV_16U : depth == CV_16U ? CV_32U : CV_32F, CV_MAT_CN(w.type));
    return (size_t)w.rows * w.cols * CV_ELEM_SIZE(bufType);
}

TunableKernel makeBlurRowsTunable()
{
    TunableKernel k = patchTunable<kernels::BlurRowsKernel, BlurRowsCost>("blurRows", &kernels::blurRowsResources);
    k.workspace = &blurBufferBytes;
    return k;
}

//! GaussianBlur's row pass, as tunings name it
const TunableKernel& blurRowsTunable()
{
    static const TunableKernel k = makeBlurRowsTunable();
    return k;
}

//! GaussianBlur's column pass, as tunings name it
const TunableKernel& blurColsTunable()
{
    static const TunableKernel k = patchTunable<kernels::BlurColsKernel, BlurColsCost>("blurCols", &kernels::blurColsResources);
    return k;
}

TunableKernel makeBlurTiledTunable()
{
    TunableKernel k = patchTunable<kernels::BlurTiledKernel, BlurTiledCost>("blurTiled", &kernels::blurTiledResources);
    k.defaults.launch.blockX = k.defaults.launch.blockY = 16;      // tiles of 32x64 pixels
    return k;
}

//! GaussianBlur's one pass of tiles, as tunings name it
const TunableKernel& blurTiledTunable()
{
    static const TunableKernel k = makeBlurTiledTunable();
    return k;
}

/* What GaussianBlur's algorithm @p id runs for @p w (detail: GaussianBlurWork), for the heuristic: the tiled pass,
   which cannot write the input's buffer, or both passes and their row buffer. */
bool gaussianBlurPlan(int id, const kernels::Workload& w, AlgorithmPlan& out)
{
    const kernels::GaussianBlurWork* g = (const kernels::GaussianBlurWork*)w.detail;
    if (!g)
        return false;
    if (kernels::variantInfo(kernels::BlurAlgorithms(), id).params[0].value == kernels::BLUR_TILED)
    {
        const kernels::BlurTiledWork taps = { g->kxn, g->kyn };
        if (g->inPlace)
            return false;
        out.add(blurTiledTunable(), w, taps);
        return true;
    }
    const kernels::BlurPassWork rows = { g->kxn }, cols = { g->kyn };
    out.add(blurRowsTunable(), w, rows);
    out.add(blurColsTunable(), w, cols);
    out.workspaceBytes = blurBufferBytes(kernels::KernelChoice(), w);
    return true;
}

TunableKernel makeGaussianBlurTunable()
{
    TunableKernel k = tunableKernel<kernels::GaussianBlurAlgorithm>("gaussianBlur", 0, 0, 0, 0);
    k.defaults.variant = kernels::BLUR_TILED;
    k.plan = &gaussianBlurPlan;
    return k;
}

//! GaussianBlur's choice of algorithm (kernels::BlurAlgorithms), as tunings name it
const TunableKernel& gaussianBlurTunable()
{
    static const TunableKernel k = makeGaussianBlurTunable();
    return k;
}

//! gaussianBlur, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuSmoothOps : Base
{
    GpuSmoothOps()
    {
        registerKernel(gaussianBlurTunable());
        registerKernel(blurTiledTunable());
        registerKernel(blurRowsTunable());
        registerKernel(blurColsTunable());
    }

    bool gaussianBlur(const UMat& src, UMat& dst, const Mat& kx64, const Mat& ky64, int borderType,
                      Stream& stream) CV_OVERRIDE;

private:
    //! GaussianBlur in one pass of tiles; false, for two passes, when its tile does not fit the device or nothing
    //! was queued
    bool runTiled(const UMat& src, const UMat& dst, kernels::GaussianBlurArgs& a, const TuningSnapshot& tuning,
                  kernels::Workload w, GpuStream& s, Stream& stream);
};

// one pass of tiles where the output is another buffer, else two passes through a row buffer, which let
// the output alias the input in any way; BORDER_WRAP is left to the CPU, whose floating-point filters
// reject it, and so is a region without BORDER_ISOLATED, which reads its parent beyond its edges
template<typename Base>
bool GpuSmoothOps<Base>::gaussianBlur(const UMat& src, UMat& dst, const Mat& kx64, const Mat& ky64, int borderType,
                                      Stream& stream)
{
    if (src.isSubmatrix() && !(borderType & BORDER_ISOLATED))
        return false;
    borderType &= ~BORDER_ISOLATED;
    const int depth = src.depth();
    if (!usableImage(src) || !usableImage(dst) || borderType == BORDER_WRAP || borderType > BORDER_REFLECT_101 ||
        (depth != CV_8U && depth != CV_16U && depth != CV_16S && depth != CV_32F) ||
        !validKernel(kx64) || !validKernel(ky64))
        return false;
    const Mat kx = cpuTaps(kx64, depth), ky = cpuTaps(ky64, depth);
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    const TuningSnapshot& tuning = currentTuning();     // one view for every launch
    kernels::Workload w;
    w.rows = src.rows;
    w.cols = src.cols;
    w.type = src.type();
    kernels::GaussianBlurArgs a;
    a.rows = src.rows;
    a.cols = src.cols;
    a.depth = depth;
    a.cn = src.channels();
    a.kx = kx.ptr();
    a.kxn = (int)kx.total();
    a.ky = ky.ptr();
    a.kyn = (int)ky.total();
    a.border = borderType;
    const kernels::GaussianBlurWork blur = { a.kxn, a.kyn, src.u == dst.u };
    w.detail = &blur;
    w.detailBytes = (int)sizeof(blur);
    kernels::KernelChoice algorithm;
    if (selectLaunch(tuning, gaussianBlurTunable(), s.device_, w, algorithm) && src.u != dst.u &&
        kernels::variantInfo(kernels::BlurAlgorithms(), algorithm.variant).params[0].value == kernels::BLUR_TILED &&
        runTiled(src, dst, a, tuning, w, s, stream))
        return true;
    const kernels::BlurPassWork rowWork = { a.kxn }, colWork = { a.kyn };
    w.detail = &rowWork;
    w.detailBytes = (int)sizeof(rowWork);
    kernels::KernelChoice rowPass, colPass;
    if (!selectLaunch(tuning, blurRowsTunable(), s.device_, w, rowPass))
        return false;
    w.detail = &colWork;
    if (!selectLaunch(tuning, blurColsTunable(), s.device_, w, colPass))
        return false;
    const size_t bufBytes = blurBufferBytes(rowPass, w);
    const Workspace buf(s, getDevice(src), src.rows, bufBytes / src.rows);
    a.src = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    a.sstep = src.step[0];
    a.buf = buf.data();
    a.bstep = bufBytes / src.rows;
    a.dst = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    a.dstep = dst.step[0];
    clearStaleError();
    int submitted = 0;
    const CV_GPU(Error_t) r = kernels::gaussianBlur(a, rowPass, colPass, w, submitted, s.s_);
    if (!finished(r, submitted, s, "GaussianBlur"))
        return false;
    buf.keepUntilDone(stream);
    stream.retain({ src, dst });
    return true;
}

template<typename Base>
bool GpuSmoothOps<Base>::runTiled(const UMat& src, const UMat& dst, kernels::GaussianBlurArgs& a,
                                  const TuningSnapshot& tuning, kernels::Workload w, GpuStream& s, Stream& stream)
{
    const kernels::BlurTiledWork taps = { a.kxn, a.kyn };
    w.detail = &taps;
    w.detailBytes = (int)sizeof(taps);
    kernels::KernelChoice c;
    if (!selectLaunch(tuning, blurTiledTunable(), s.device_, w, c))
        return false;
    a.src = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    a.sstep = src.step[0];
    a.buf = 0;
    a.bstep = 0;
    a.dst = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    a.dstep = dst.step[0];
    clearStaleError();
    int submitted = 0;
    const CV_GPU(Error_t) r = kernels::gaussianBlurTiled(a, c, w, submitted, s.s_);
    if (!finished(r, submitted, s, "GaussianBlur"))
        return false;
    stream.retain({ src, dst });
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP
