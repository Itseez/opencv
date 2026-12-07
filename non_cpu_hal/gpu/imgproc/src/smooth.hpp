// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP

// Non-CPU HAL, GPU: GaussianBlur, in one pass of tiles or in a row pass into a buffer and then a column pass: what
// its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! the longest GaussianBlur kernel, in taps
const int GAUSSIAN_MAX_TAPS = 63;

// the patch shapes of the two passes that win on an RTX 4080 or a gfx1151; the first is the default
typedef VariantList<PatchConfig<1, 1>, PatchConfig<1, 4> > BlurRowsVariants;
typedef VariantList<PatchConfig<1, 1>, PatchConfig<4, 1>, PatchConfig<2, 2>, PatchConfig<1, 4> > BlurColsVariants;

/** @brief GaussianBlur's work: @p src filtered along rows with @p kx and along columns with @p ky into @p dst, through
the row buffer @p buf when it runs in two passes. @p kx, @p ky and @p buf are CV_16U for CV_8U images, CV_32U for
CV_16U (fixed point, as the CPU's), CV_32F otherwise. */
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

//! GaussianBlur's algorithms: two passes through a row buffer in device memory, or one pass of tiles kept in shared
//! memory, which needs no buffer but does not run in place
enum { BLUR_TWO_PASS = 0, BLUR_TILED = 1 };

/** @brief The algorithm of GaussianBlur, an enumerated parameter of the "gaussianBlur" selection. */
template<int ALGO_>
struct BlurAlgorithm
{
    enum { ALGO = ALGO_ };
    static VariantInfo info()
    {
        static const char* const labels[] = { "twopass", "tiled" };
        static const Param params[] = { { "algo", ALGO, 0, 0, labels, 2 } };
        const VariantInfo v = { params, 1 };
        return v;
    }
};

typedef VariantList<BlurAlgorithm<BLUR_TWO_PASS>, BlurAlgorithm<BLUR_TILED> > BlurAlgorithms;

/** @brief GaussianBlur's choice of algorithm as selection sees it: no kernel of its own, so nothing to launch. */
struct GaussianBlurAlgorithm
{
    typedef BlurAlgorithms Variants;
    template<typename Config> static LaunchShape shape(const Workload&, const LaunchConfig& l)
    {
        LaunchShape s;
        s.block[0] = (unsigned)l.blockX;
        s.block[1] = (unsigned)l.blockY;
        s.block[2] = (unsigned)l.blockZ;
        return s;
    }
};

// the patches of the tiled pass, PX x PY output pixels per thread, that win on an RTX 4080 or a gfx1151; the first,
// with 16x16 blocks, is the default
typedef VariantList<PatchConfig<2, 4>, PatchConfig<1, 4>, PatchConfig<2, 2>, PatchConfig<1, 8> > BlurTiledVariants;

/** @brief What the tiled pass's selection knows of the work (Workload::detail): the taps of both directions. */
struct BlurTiledWork
{
    int kxn, kyn;
};

/** @brief What a pass's selection knows of the work (Workload::detail): its taps. */
struct BlurPassWork
{
    int taps;
};

/** @brief What the choice of algorithm knows of the work (Workload::detail): the taps, and whether the output is the
input's buffer, which the tiled pass cannot write. */
struct GaussianBlurWork
{
    int kxn, kyn, inPlace;
};

/** @brief The tiled pass as selection and its launch see it: a block filters a tile of blockDim.x * PX x blockDim.y * PY
output pixels. It keeps the tile's rows, filtered along x, in dynamic shared memory, with as many rows above and below
as the y taps reach, in the depth of the row buffer (CV_16U for CV_8U, else 32 bits). */
struct BlurTiledKernel
{
    typedef BlurTiledVariants Variants;
    template<typename Config> static LaunchShape shape(const Workload& w, const LaunchConfig& l)
    {
        LaunchShape s = patchShape<Config>(w, l);
        const BlurTiledWork* taps = (const BlurTiledWork*)w.detail;
        const long long rows = (long long)l.blockY * Config::PY + 2 * ((taps ? taps->kyn : GAUSSIAN_MAX_TAPS) / 2);
        const size_t bytes = CV_MAT_DEPTH(w.type) == CV_8U ? 2 : 4;
        s.sharedBytes = (size_t)(rows * l.blockX * Config::PX * channelsOf(w.type)) * bytes;
        return s;
    }
};

/** @brief GaussianBlur over the image @p w, its row pass run as @p rowPass chose and its column pass as @p colPass.
Both passes are resolved before either is queued; @p submitted says how many were queued when it fails. */
CV_GPU(Error_t) gaussianBlur(const GaussianBlurArgs& a, const KernelChoice& rowPass, const KernelChoice& colPass,
                             const Workload& w, int& submitted, CV_GPU(Stream_t) s);
/** @brief GaussianBlur over the image @p w in one pass of tiles, run as @p c chose (@p a.buf unused); @p src and @p dst
must not overlap. @p submitted is 1 when its kernel was queued. */
CV_GPU(Error_t) gaussianBlurTiled(const GaussianBlurArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                                  CV_GPU(Stream_t) s);
//! what variant @p id of the row pass's instance for images of @p type takes on @p device, the current one
bool blurRowsResources(int type, int id, int device, KernelResources& r);
//! the same for the column pass
bool blurColsResources(int type, int id, int device, KernelResources& r);
//! the same for the tiled pass
bool blurTiledResources(int type, int id, int device, KernelResources& r);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_HPP
