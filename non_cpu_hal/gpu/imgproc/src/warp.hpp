// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP

// Non-CPU HAL, GPU: warpAffine with nearest and linear interpolation, in the CPU's float arithmetic: what its
// kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! cv::InterpolationFlags, which core does not see
enum { INTER_NEAREST = 0, INTER_LINEAR = 1 };

// the patch shapes of warpAffine that win on an RTX 4080 or a gfx1151; the first is the default
typedef VariantList<PatchConfig<1, 1>, PatchConfig<2, 1> > WarpAffineVariants;

/** @brief warpAffine's work, which its kernel takes as it is: the inverse map @p M (2x3), INTER_NEAREST or
INTER_LINEAR, and @p bval, the BORDER_CONSTANT pixel already in the range of @p depth. */
struct WarpAffineArgs
{
    const unsigned char* src;
    size_t sstep;
    int srows, scols;
    unsigned char* dst;
    size_t dstep;
    int drows, dcols, depth, cn;
    float M[6];         // output (x, y) -> input
    float bval[4];
    int interpolation, border;
};

/** @brief What warpAffine's selection knows of the work (Workload::detail): the interpolation, the border, the
input's size, and how far the inverse map moves in the input per output step, |M[0]|, |M[1]|, |M[3]| and |M[4]| in
eighths, which a repeated transform keeps the same. */
struct WarpWork
{
    int interpolation, border, srows, scols;
    int step[4];
};

/** @brief warpAffine as selection and its launch see it: a patch kernel over the output (Workload: the output). */
struct WarpAffineKernel
{
    typedef WarpAffineVariants Variants;
    template<typename Config> static LaunchShape shape(const Workload& w, const LaunchConfig& l)
    { return patchShape<Config>(w, l); }
};

//! warpAffine, run as @p c chose for the output @p w; @p submitted is 1 when its kernel was queued
CV_GPU(Error_t) warpAffine(const WarpAffineArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                           CV_GPU(Stream_t) s);
//! what variant @p id of warpAffine's instance for images of @p type takes on @p device, the current one
bool warpAffineResources(int type, int id, int device, KernelResources& r);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP
