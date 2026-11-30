// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_COST_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_COST_HPP

// Non-CPU HAL, GPU: what a kernel family tells the selection heuristic about its work (compiled with the GPU
// backend). A family estimates the work of a launch (KernelCost) and, for a choice of algorithm, what each algorithm
// runs (AlgorithmPlan); the performance model (model.hpp) prices them on a device and the policy (policy.hpp) ranks.

#include <cmath>
#include <string.h>

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

struct TunableKernel;
struct DeviceInfo;

/** @brief The work of one launch, summed over its threads, as its family estimates it from the variant, the run-time
configuration and the work. Instructions count per thread, so a warp instruction counts warpSize times. */
struct KernelCost
{
    double fpOps = 0;               // floating-point arithmetic instructions
    double intOps = 0;              // integer arithmetic, addressing and control instructions
    double memInstructions = 0;     // global loads and stores
    double cacheBytes = 0;          // bytes of the cache lines they touch (warpAccessBytes())
    double dramBytes = 0;           // distinct bytes read and written: the DRAM traffic when nothing stays cached
    double sharedBytes = 0;         // shared-memory traffic
    double barriersPerBlock = 0;    // __syncthreads() each block passes
    double bytesInFlight = 4;       // bytes of independent global loads a thread issues before it waits for one
    double serialLoads = 0;         // rounds of global loads a thread waits for one after another: its latency chain
};

/** @brief What a warp instruction costs the caches, as the bytes of the 128-byte lines it touches, when its lanes
access @p bytes each, @p rowLanes of them along a row @p stride bytes apart and the next @p rowLanes on another row.
A cache serves a warp a line at a time, so lanes spread over rows cost a line per row however few bytes each takes. */
inline double warpAccessBytes(double warpSize, double bytes, double stride, double rowLanes)
{
    const double LINE = 128;
    const double lanes = rowLanes < 1 ? 1 : rowLanes > warpSize ? warpSize : rowLanes;
    const double span = (lanes - 1) * stride + bytes;
    // with a stride of a line or more, each lane takes its own line
    const double lines = stride >= LINE ? lanes * std::ceil(bytes / LINE) : std::ceil(span / LINE);
    return std::ceil(warpSize / lanes) * lines * LINE;
}

//! @p Model::cost<Config>() of the variant @p id of @p Kernel (its Variants)
template<typename Kernel, typename Model>
struct CostOf
{
    const kernels::Workload& work;
    const kernels::LaunchConfig& launch;
    const kernels::LaunchShape& shape;
    const DeviceInfo& device;
    KernelCost out;
    template<typename Config> void run() { out = Model::template cost<Config>(work, launch, shape, device); }
};

/** @brief TunableKernel::cost of a kernel whose family estimates each variant with @p Model::cost<Config>(w, l, s, d),
as Kernel::shape<Config>() describes its launch. */
template<typename Kernel, typename Model>
KernelCost variantCost(int id, const kernels::Workload& w, const kernels::LaunchConfig& l,
                       const kernels::LaunchShape& s, const DeviceInfo& d)
{
    CostOf<Kernel, Model> c = { w, l, s, d, KernelCost() };
    kernels::runVariant(typename Kernel::Variants(), id, c);
    return c.out;
}

//! how many lanes of a warp share a shared-memory bank when lane i accesses 4 or fewer bytes at i * @p stride bytes
inline double bankConflicts(double stride)
{
    const int words = (int)(stride / 4);
    if (stride < 4 || words * 4 != (int)stride)
        return 1;
    int a = words, b = 32;      // the greatest common divisor of the stride in words and the 32 banks
    while (b)
    {
        const int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

enum { MAX_PLAN_STAGES = 4, MAX_STAGE_DETAIL = 32 };

/** @brief What one algorithm of an operation runs: its launches in order, each a tunable kernel over its own work,
and the temporary memory they share. A family fills it (TunableKernel::plan) in place, as each work's detail points
into it, so the heuristic prices whole algorithms. */
struct AlgorithmPlan
{
    int stages = 0;
    const TunableKernel* kernel[MAX_PLAN_STAGES] = {};
    kernels::Workload work[MAX_PLAN_STAGES];
    size_t workspaceBytes = 0;

    AlgorithmPlan() {}

    //! adds a launch of @p k over @p w with a copy of @p detail as its work's detail
    template<typename Detail>
    void add(const TunableKernel& k, const kernels::Workload& w, const Detail& detail)
    {
        static_assert(sizeof(Detail) <= MAX_STAGE_DETAIL, "a stage's detail must fit AlgorithmPlan");
        CV_Assert(stages < MAX_PLAN_STAGES);
        memcpy(details_[stages], &detail, sizeof(Detail));
        kernel[stages] = &k;
        work[stages] = w;
        work[stages].detail = details_[stages];
        work[stages].detailBytes = (int)sizeof(Detail);
        stages++;
    }

private:
    AlgorithmPlan(const AlgorithmPlan&);
    AlgorithmPlan& operator=(const AlgorithmPlan&);

    alignas(8) unsigned char details_[MAX_PLAN_STAGES][MAX_STAGE_DETAIL];
};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_HEURISTIC_COST_HPP
