// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_COST_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_COST_HPP

// Non-CPU HAL, GPU: what a launch of reduce costs (KernelCost), the run-time configurations worth pricing and which
// algorithms agree, for the selection heuristic (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

/** @brief reduce: a thread per output element walks its row or column; or a block per element strides along it and
combines its threads' partial results in a tree of barriers. Reading down a column, a warp's lanes sit on different
rows: those loads coalesce only for the thread algorithm into a row. */
struct ReduceCost
{
    template<typename Config>
    static KernelCost cost(const kernels::Workload& w, const kernels::LaunchConfig& l, const kernels::LaunchShape&,
                           const DeviceInfo& d)
    {
        const kernels::ReduceWork* work = (const kernels::ReduceWork*)w.detail;
        const double cn = CV_MAT_CN(w.type), warp = d.warpSize, length = work->length;
        const double outputs = (double)w.rows * w.cols, loads = outputs * length * cn;
        const bool block = (int)Config::ALGO == (int)kernels::REDUCE_BLOCK;
        // lanes read adjacent elements when they walk along a row together, else a line each
        const bool coalesced = block ? work->dim == 1 : work->dim == 0;
        KernelCost c;
        c.memInstructions = loads + outputs * cn;
        c.cacheBytes = loads / warp * warpAccessBytes(warp, 4, coalesced ? cn * 4 : 1 << 20, warp) + outputs * cn * 4;
        c.dramBytes = (loads + outputs * cn) * 4;
        c.fpOps = loads * (work->op == kernels::REDUCE_OP_SUM2 ? 2 : 1);
        c.intOps = outputs * length * 2;
        c.bytesInFlight = 4 * cn * 4;   // the loop over the length, unrolled
        c.serialLoads = length / 4 / (block ? l.blockX : 1);
        if (block)
        {
            const double steps = std::log2((double)l.blockX);
            c.sharedBytes = outputs * l.blockX * cn * 4 * 3;
            c.fpOps += outputs * l.blockX * cn;
            c.barriersPerBlock = steps + 1;
        }
        return c;
    }
};

//! 1-D blocks of 32 to 1024 threads
inline int reduceCandidates(const DeviceInfo& d, const kernels::Workload&, kernels::LaunchConfig* out, int capacity)
{
    int n = 0;
    for (int threads = 32; threads <= d.maxThreadsPerBlock && n < capacity; threads *= 2)
    {
        kernels::LaunchConfig l;
        l.blockX = threads;
        l.blockY = 1;
        out[n++] = l;
    }
    return n;
}

//! the thread and the block algorithm add in different orders
inline bool reduceSameResults(int a, int b)
{
    return a == b;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_COST_HPP
