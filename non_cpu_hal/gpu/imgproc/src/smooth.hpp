// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP

// Non-CPU HAL, GPU: GaussianBlur, a row pass into a buffer, then a column pass: what its kernels and its operation
// share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! the longest GaussianBlur kernel, in taps
const int GAUSSIAN_MAX_TAPS = 63;

// the patch shapes of the two passes that win on an RTX 4080 or a gfx1151; the first is the default
typedef VariantList<PatchConfig<1, 1>, PatchConfig<1, 4> > BlurRowsVariants;
typedef VariantList<PatchConfig<1, 1>, PatchConfig<4, 1>, PatchConfig<2, 2>, PatchConfig<1, 4> > BlurColsVariants;

/** @brief GaussianBlur's work: a row pass from @p src into @p buf, then a column pass into @p dst. @p kx, @p ky
and @p buf are CV_16U for CV_8U images, CV_32U for CV_16U (fixed point, as the CPU's), CV_32F otherwise. */
struct GaussianBlurArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* buf;
    size_t bstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols, depth, cn;
    const void* kx;
    int kxn;
    const void* ky;
    int kyn;
    int border;
};

/** @brief The passes as selection and their launches see them: patch kernels over the image (Workload: the image). */
struct BlurRowsKernel
{
    typedef BlurRowsVariants Variants;
    template<typename Config> static LaunchShape shape(const Workload& w, const LaunchConfig& l)
    { return patchShape<Config>(w, l); }
};

struct BlurColsKernel
{
    typedef BlurColsVariants Variants;
    template<typename Config> static LaunchShape shape(const Workload& w, const LaunchConfig& l)
    { return patchShape<Config>(w, l); }
};

/** @brief GaussianBlur over the image @p w, its row pass run as @p rowPass chose and its column pass as @p colPass.
Both passes are resolved before either is queued; @p submitted says how many were queued when it fails. */
CV_GPU(Error_t) gaussianBlur(const GaussianBlurArgs& a, const KernelChoice& rowPass, const KernelChoice& colPass,
                             const Workload& w, int& submitted, CV_GPU(Stream_t) s);
//! what variant @p id of the row pass's instance for images of @p type takes on @p device, the current one
bool blurRowsResources(int type, int id, int device, KernelResources& r);
//! the same for the column pass
bool blurColsResources(int type, int id, int device, KernelResources& r);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
