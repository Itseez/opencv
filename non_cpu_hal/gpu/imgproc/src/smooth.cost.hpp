// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_COST_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_COST_HPP

// Non-CPU HAL, GPU: what a launch of GaussianBlur's kernels costs (KernelCost), for the selection heuristic (compiled
// with the GPU backend). Each follows its kernel in smooth.kernels.hpp: its loads, stores, shared-memory traffic and
// multiply-adds per output, the halo it filters twice, and the partial patches and tiles at the edges.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

/** @brief GaussianBlur's arithmetic for an image type, as Blur<T> in smooth.kernels.hpp: element and row buffer
bytes per channel, and the instructions of a multiply-add of each pass, integer for the fixed point of 8U and 16U. */
struct BlurArithmetic
{
    double cn, elem, buf;
    bool integer;           // multiply-adds and results in integers
    double colMac;          // instructions of a column multiply-add: 64-bit for 16U
};

inline BlurArithmetic blurArithmetic(int type)
{
    const int depth = CV_MAT_DEPTH(type);
    BlurArithmetic a;
    a.cn = CV_MAT_CN(type);
    a.elem = CV_ELEM_SIZE1(type);
    a.buf = depth == CV_8U ? 2 : 4;
    a.integer = depth == CV_8U || depth == CV_16U;
    a.colMac = depth == CV_16U ? 4 : 1;
    return a;
}

//! instructions of a border-checked index and its address, per tap and line
const double BLUR_TAP_INDEX_OPS = 4;
//! instructions that turn a sum into an output element
const double BLUR_RESULT_OPS = 4;

/** @brief blurRows: a thread filters PX pixels along each of PY rows, reading kx + PX - 1 inputs per row once. */
struct BlurRowsCost
{
    template<typename Config>
    static KernelCost cost(const kernels::Workload& w, const kernels::LaunchConfig& l, const kernels::LaunchShape&,
                           const DeviceInfo& d)
    {
        const int PX = Config::PX, PY = Config::PY;
        const BlurArithmetic a = blurArithmetic(w.type);
        const double k = ((const kernels::BlurPassWork*)w.detail)->taps;
        const double rows = w.rows, cols = w.cols, threadRows = std::ceil(cols / PX) * rows;
        const double iters = k + PX - 1, warp = d.warpSize;
        const double loads = threadRows * iters * a.cn, stores = threadRows * PX * a.cn;
        const double macs = rows * cols * a.cn * k;
        KernelCost c;
        c.memInstructions = loads + stores;
        c.cacheBytes = loads / warp * warpAccessBytes(warp, a.elem, PX * a.cn * a.elem, l.blockX) +
                       stores / warp * warpAccessBytes(warp, a.buf, PX * a.cn * a.buf, l.blockX);
        c.dramBytes = rows * cols * a.cn * (a.elem + a.buf);
        c.intOps = threadRows * iters * BLUR_TAP_INDEX_OPS + (a.integer ? macs : 0);
        c.fpOps = a.integer ? 0 : macs;
        c.bytesInFlight = PY * a.cn * a.elem;
        c.serialLoads = iters;
        return c;
    }
};

/** @brief blurCols: a thread filters PY pixels down each of PX adjacent columns of the row buffer. */
struct BlurColsCost
{
    template<typename Config>
    static KernelCost cost(const kernels::Workload& w, const kernels::LaunchConfig& l, const kernels::LaunchShape&,
                           const DeviceInfo& d)
    {
        const int PX = Config::PX, PY = Config::PY;
        const BlurArithmetic a = blurArithmetic(w.type);
        const double k = ((const kernels::BlurPassWork*)w.detail)->taps;
        const double rows = w.rows, cols = w.cols;
        const double rowLanes = l.blockX;
        const double threads = std::ceil(cols / PX) * std::ceil(rows / PY), iters = k + PY - 1, warp = d.warpSize;
        const double loads = threads * iters * PX * a.cn, stores = rows * cols * a.cn;
        const double macs = rows * cols * a.cn * k;
        KernelCost c;
        c.memInstructions = loads + stores;
        c.cacheBytes = loads / warp * warpAccessBytes(warp, a.buf, PX * a.cn * a.buf, rowLanes) +
                       stores / warp * warpAccessBytes(warp, a.elem, PX * a.cn * a.elem, rowLanes);
        c.dramBytes = rows * cols * a.cn * (a.buf + a.elem);
        c.intOps = threads * iters * BLUR_TAP_INDEX_OPS + (a.integer ? macs * a.colMac + stores * BLUR_RESULT_OPS : 0);
        c.fpOps = a.integer ? 0 : macs + stores * BLUR_RESULT_OPS;
        c.bytesInFlight = PX * a.cn * a.buf;
        c.serialLoads = iters;
        return c;
    }
};

/** @brief blurTiled: a block per tile of blockDim times PX x PY pixels filters the tile's rows and the halo of ky - 1
rows into shared memory, 4 neighbours per thread, then down the columns from there. */
struct BlurTiledCost
{
    template<typename Config>
    static KernelCost cost(const kernels::Workload& w, const kernels::LaunchConfig& l, const kernels::LaunchShape& s,
                           const DeviceInfo& d)
    {
        const int PX = Config::PX, PY = Config::PY, RX = 4;
        const BlurArithmetic a = blurArithmetic(w.type);
        const kernels::BlurTiledWork* t = (const kernels::BlurTiledWork*)w.detail;
        const double kx = t->kxn, ky = t->kyn, warp = d.warpSize;
        const double tw = (double)l.blockX * PX, th = (double)l.blockY * PY;
        const double tiles = std::ceil(w.cols / tw) * std::ceil(w.rows / th);
        const double midRows = th + 2 * (t->kyn / 2), groups = std::ceil(tw / RX);
        const double items = tiles * midRows * groups;                      // the row stage's 4 neighbours each
        const double rowLoads = items * (kx + RX - 1) * a.cn;
        const double colThreads = tiles * l.blockX * l.blockY, colIters = ky + PY - 1;
        const double outputs = tiles * tw * th * a.cn;                      // partial tiles filtered in full
        const double rowMacs = items * RX * kx * a.cn, colMacs = outputs * ky;
        const double blocks = (double)s.grid[0] * s.grid[1] * s.grid[2];
        KernelCost c;
        c.memInstructions = rowLoads + outputs;
        // the row stage's lanes take the tile's groups row by row; the column stage's run along blockDim.x
        c.cacheBytes = rowLoads / warp * warpAccessBytes(warp, a.elem, RX * a.cn * a.elem, groups) +
                       outputs / warp * warpAccessBytes(warp, a.elem, a.cn * a.elem, l.blockX);
        c.dramBytes = (double)w.rows * w.cols * a.cn * a.elem * 2;
        c.sharedBytes = items * RX * a.cn * a.buf * bankConflicts(RX * a.cn * a.buf) +
                        colThreads * PX * colIters * a.cn * a.buf * bankConflicts(a.cn * a.buf);
        c.intOps = items * ((kx + RX - 1) * BLUR_TAP_INDEX_OPS + 30) + colThreads * PX * colIters * 2 +
                   (a.integer ? rowMacs + colMacs * a.colMac + outputs * BLUR_RESULT_OPS : 0);
        c.fpOps = a.integer ? 0 : rowMacs + colMacs + outputs * BLUR_RESULT_OPS;
        c.barriersPerBlock = 2 * tiles / blocks;
        c.bytesInFlight = 2 * a.cn * a.elem;     // a tap's channels, the next tap's overlapping
        c.serialLoads = std::ceil(midRows * groups / (l.blockX * l.blockY)) * (kx + RX - 1) / 2 * tiles / blocks;
        return c;
    }
};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_COST_HPP
