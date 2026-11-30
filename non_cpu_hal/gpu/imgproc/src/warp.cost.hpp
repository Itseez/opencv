// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_COST_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_COST_HPP

// Non-CPU HAL, GPU: what a launch of warpAffine costs (KernelCost), for the selection heuristic (compiled with the GPU
// backend). Its gathers are priced by the input rows a warp covers, from how far the map steps in the input per output
// step (WarpWork::step).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

/* warpAffine: a thread maps PX adjacent output pixels, each gathering 1 (nearest) or 4 (linear) input pixels and
   interpolating in float as the CPU does. A warp's gathers fall on the input rows its outputs map to: a block narrower
   than a warp folds the warp over several output rows, which a rotation maps to fewer input rows than one long row. */
struct WarpAffineCost
{
    //! the bytes of the cache lines one gather of a warp touches: a line per input row it covers, more for long ones
    static double gatherBytes(const kernels::WarpWork& work, double warp, double rowLanes, double px, double elem,
                              bool linear)
    {
        const double lanes = std::min(std::max(rowLanes, 1.), warp), rows = std::ceil(warp / lanes);
        const double dx = lanes * px, ext = linear ? 1 : 0;
        const double m0 = work.step[0] / 8., m1 = work.step[1] / 8., m3 = work.step[2] / 8., m4 = work.step[3] / 8.;
        const double inRows = std::min(warp, dx * m3 + rows * m4 + ext) + 1;
        const double inCols = dx * m0 + rows * m1 + ext + 1;
        return inRows * std::ceil(inCols / inRows * elem / 128) * 128;
    }

    template<typename Config>
    static KernelCost cost(const kernels::Workload& w, const kernels::LaunchConfig& l, const kernels::LaunchShape&,
                           const DeviceInfo& d)
    {
        const int PX = Config::PX;
        const kernels::WarpWork* work = (const kernels::WarpWork*)w.detail;
        const double cn = CV_MAT_CN(w.type), elem = CV_ELEM_SIZE1(w.type), warp = d.warpSize;
        const bool linear = work->interpolation == kernels::INTER_LINEAR;
        const double outputs = (double)w.rows * w.cols, taps = linear ? 4 : 1;
        const double gathers = outputs * cn;        // one per channel and output; a tap's 2x2 share their lines
        KernelCost c;
        c.memInstructions = gathers * taps + outputs * cn;
        c.cacheBytes = gathers / warp * gatherBytes(*work, warp, l.blockX, PX, elem * cn, linear) * (linear ? 2 : 1) +
                       outputs * cn / warp * warpAccessBytes(warp, elem, PX * cn * elem, l.blockX);
        c.dramBytes = ((double)work->srows * work->scols + outputs) * cn * elem;
        c.fpOps = outputs * (8 + (linear ? 4 + 6 * cn : 0) + 3 * cn);
        c.intOps = outputs * (10 + 4 * taps) + gathers * taps * 2;
        c.bytesInFlight = PX * taps * cn * elem;
        c.serialLoads = (double)l.params[kernels::PATCH_LOOPY];
        return c;
    }
};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_COST_HPP
