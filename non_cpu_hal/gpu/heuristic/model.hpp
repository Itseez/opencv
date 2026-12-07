// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_MODEL_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_MODEL_HPP

// Non-CPU HAL, GPU: the performance model of the selection heuristic (compiled with the GPU backend). A device's
// profile, its theoretical throughputs scaled by the calibrated efficiencies of its architecture (profiles.hpp), and
// a launch's residency turn the work a family estimates (KernelCost) into a time. It is a roofline: the slowest of
// DRAM, cache, load/store, shared-memory and arithmetic time, softened so the others still count, slowed where too
// few warps hide the latencies, by blocks spread unevenly over the units and by idle units, then the slowest thread's
// chain of loads, the launch, the blocks' starts and the barriers. It ranks configurations; it is not cycle-accurate.
// calibration/calibrate.py repeats predict() exactly.

#include <cmath>

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

/** @brief The calibrated efficiencies of an architecture: shares of the theoretical throughputs, and the costs the
model cannot derive. An entry of profiles.hpp, fitted offline to measurements; the first, for an unknown GPU, holds
conservative guesses. */
struct Calibration
{
    const char* arch;                           // "sm_89", "gfx1151"; "cuda" or "hip" for an unknown GPU
    double dram, cache, memInstr, shared, fp, integer;
    double launchUs, barrierCycles, blockCycles, workspaceUs;     // blockCycles: a unit's cost of starting a block
    double latencyCycles;                       // a global load's latency, which a thread's chain of loads waits
    double cacheMB;                             // what stays cached across launches, 0 for the device's L2
    double latencyKB;                           // load bytes in flight a compute unit needs to hide memory latency
    double issueWarps;                          // warps it needs to keep its pipelines issuing
    double tailWeight;                          // the share of the last partial wave's idle time a launch pays
    double overlap;                             // the p of the norm combining the times: 1 adds them, large is max
    const char* trusted;                        // the kernels it chooses for, "kernel,kernel,..."; the rest keep
                                                // their defaults, as the model did not beat them on held-out work
};

//! whether @p c trusts the heuristic with the kernel @p name
inline bool trustedKernel(const Calibration& c, const char* name)
{
    const std::string list = std::string(",") + c.trusted + ",";
    return list.find(std::string(",") + name + ",") != std::string::npos;
}

/** @brief A device's theoretical throughputs, from its properties and its architecture's lanes per compute unit. */
struct DeviceBasis
{
    double clockHz, dramBytesPerSec, cacheBytesPerSec, memInstrPerSec, sharedBytesPerSec, fpOpsPerSec, intOpsPerSec;
    double cacheBytes;
};

//! FP32 and INT32 lanes per compute unit of @p d's architecture
inline void archLanes(const DeviceInfo& d, double& fp, double& integer)
{
#ifdef CV_ACCEL_GPU_HIP
    // RDNA 3 and later (gfx11+) issue two FP32 operations per lane and clock
    const bool dualIssue = d.arch.compare(0, 4, "gfx1") == 0 && d.arch.size() >= 6 && d.computeMajor >= 11;
    fp = dualIssue ? 128 : 64;
    integer = 64;
#else
    // sm_86 and later: 128 FP32 lanes per multiprocessor, half of them also integer
    const bool doubleFp = d.computeMajor > 8 || (d.computeMajor == 8 && d.computeMinor >= 6);
    fp = doubleFp ? 128 : 64;
    integer = 64;
#endif
}

inline DeviceBasis deviceBasis(const DeviceInfo& d)
{
    DeviceBasis b;
    double fpLanes = 64, intLanes = 64;
    archLanes(d, fpLanes, intLanes);
    const double units = d.computeUnits > 0 ? d.computeUnits : 1;
    b.clockHz = d.clockKHz > 0 ? d.clockKHz * 1e3 : 1.5e9;
    b.dramBytesPerSec = d.memoryClockKHz > 0 && d.memoryBusBits > 0
                      ? 2. * d.memoryClockKHz * 1e3 * d.memoryBusBits / 8 : d.integrated ? 100e9 : 400e9;
    b.cacheBytesPerSec = units * 64 * b.clockHz;
    b.memInstrPerSec = units * 32 * b.clockHz;
    b.sharedBytesPerSec = units * 128 * b.clockHz;
    b.fpOpsPerSec = units * fpLanes * b.clockHz;
    b.intOpsPerSec = units * intLanes * b.clockHz;
    b.cacheBytes = d.l2CacheBytes > 0 ? (double)d.l2CacheBytes : 4. * (1 << 20);
    return b;
}

/** @brief The throughputs and costs the model uses for one device: its basis scaled by a calibration. */
struct DeviceProfile
{
    DeviceBasis basis;
    Calibration cal;
    double dram, cache, memInstr, shared, fp, integer;     // per second
    double launch, barrier, block, workspace, latency;       // seconds
    double cacheBytes;
};

inline DeviceProfile deviceProfile(const DeviceInfo& d, const Calibration& c)
{
    DeviceProfile p;
    p.basis = deviceBasis(d);
    p.cal = c;
    p.dram = p.basis.dramBytesPerSec * c.dram;
    p.cache = p.basis.cacheBytesPerSec * c.cache;
    p.memInstr = p.basis.memInstrPerSec * c.memInstr;
    p.shared = p.basis.sharedBytesPerSec * c.shared;
    p.fp = p.basis.fpOpsPerSec * c.fp;
    p.integer = p.basis.intOpsPerSec * c.integer;
    p.launch = c.launchUs * 1e-6;
    p.barrier = c.barrierCycles / p.basis.clockHz;
    p.block = c.blockCycles / p.basis.clockHz;
    p.latency = c.latencyCycles / p.basis.clockHz;
    p.workspace = c.workspaceUs * 1e-6;
    p.cacheBytes = c.cacheMB > 0 ? c.cacheMB * (1 << 20) : p.basis.cacheBytes;
    return p;
}

/** @brief How a launch occupies a device: the blocks a compute unit holds at once, as threads, registers, shared
memory and the hardware allow; the warps active on a unit while it runs; the waves of blocks; the share of the units
that get a block; how evenly the blocks spread over the units, as the average unit's share of the busiest's; and the
share of each warp's lanes that does work. */
struct Residency
{
    double warpSize = 32, blocks = 0, blocksPerUnit = 0, warpsPerBlock = 0, activeWarps = 0, waves = 0;
    double busiestBlocks = 0;       // the blocks the busiest unit starts
    double unitUtilization = 1, tailEfficiency = 1, laneEfficiency = 1;
};

//! @p r NULL when the compiled instance's resources are unknown
inline Residency residency(const kernels::LaunchShape& s, const kernels::KernelResources* r, const DeviceInfo& d)
{
    Residency z;
    const double warp = d.warpSize > 0 ? d.warpSize : 32;
    z.warpSize = warp;
    const double threads = (double)s.block[0] * s.block[1] * s.block[2];
    z.warpsPerBlock = std::ceil(threads / warp);
    z.laneEfficiency = threads / (z.warpsPerBlock * warp);
    const double maxWarps = d.maxThreadsPerComputeUnit > 0 ? d.maxThreadsPerComputeUnit / warp : 32;
    double perUnit = std::floor(maxWarps / z.warpsPerBlock);
    if (d.maxBlocksPerComputeUnit > 0)
        perUnit = std::min(perUnit, (double)d.maxBlocksPerComputeUnit);
    if (r && r->registers > 0 && d.registersPerComputeUnit > 0)
    {
        const double regsPerWarp = std::ceil(r->registers * warp / 256) * 256;     // allocated per warp in 256s
        perUnit = std::min(perUnit, std::floor(d.registersPerComputeUnit / (regsPerWarp * z.warpsPerBlock)));
    }
    const double shared = (double)s.sharedBytes + (r ? (double)r->staticSharedBytes : 0.);
    if (shared > 0 && d.sharedMemPerComputeUnit > 0)
        perUnit = std::min(perUnit, std::floor((double)d.sharedMemPerComputeUnit / shared));
    z.blocksPerUnit = std::max(perUnit, 1.);
    z.blocks = (double)s.grid[0] * s.grid[1] * s.grid[2];
    const double units = d.computeUnits > 0 ? d.computeUnits : 1;
    const double slots = z.blocksPerUnit * units;
    z.waves = std::ceil(z.blocks / slots);
    // the busiest unit runs ceil(blocks / units) blocks however many it holds at once, so it sets the pace
    const double share = z.blocks / units;
    z.unitUtilization = std::min(1., share);
    z.busiestBlocks = std::ceil(share);
    z.tailEfficiency = share > 1 ? share / std::ceil(share) : 1;
    z.activeWarps = std::min(z.blocksPerUnit, std::ceil(z.blocks / units)) * z.warpsPerBlock;
    return z;
}

/** @brief A predicted launch: its time and the parts it is made of, in seconds. */
struct Prediction
{
    double seconds = 0, launch = 0, dram = 0, cache = 0, memInstr = 0, shared = 0, compute = 0, body = 0, sync = 0;
    double blocks = 0, chain = 0;
    double memEfficiency = 1, issueEfficiency = 1;
};

/** @brief The time of a launch that does the work @p c in the residency @p z on a device of profile @p p, its body
scaled by the calibrated efficiency @p variant of the kernel's variant (profiles.hpp). */
inline Prediction predict(const KernelCost& c, const Residency& z, const DeviceProfile& p, double variant = 1)
{
    const Calibration& k = p.cal;
    Prediction t;
    t.memEfficiency = std::min(1., z.activeWarps * z.warpSize * c.bytesInFlight / (k.latencyKB * 1024));
    t.issueEfficiency = std::min(1., z.activeWarps / k.issueWarps) * z.laneEfficiency;
    // what a launch's distinct bytes leave in the caches serves the next one in proportion
    const double dramTraffic = c.dramBytes * std::min(1., c.dramBytes / p.cacheBytes);
    t.dram = dramTraffic / (p.dram * t.memEfficiency);
    t.cache = c.cacheBytes / (p.cache * t.memEfficiency);
    t.memInstr = c.memInstructions / (p.memInstr * t.issueEfficiency);
    t.shared = c.sharedBytes / (p.shared * t.issueEfficiency);
    t.compute = (c.fpOps / p.fp + c.intOps / p.integer) / t.issueEfficiency;
    const double parts[] = { t.dram, t.cache, t.memInstr, t.shared, t.compute };
    double sum = 0;
    for (double x : parts)
        sum += std::pow(x, k.overlap);
    // units without a block add nothing: the throughputs are the device's, shared by the busy units
    t.body = std::pow(sum, 1. / k.overlap) * (1 + k.tailWeight * (1 / z.tailEfficiency - 1)) / z.unitUtilization *
             variant;
    // however many units help, a thread's own chain of loads takes its latency
    t.chain = c.serialLoads * p.latency;
    t.body = std::pow(std::pow(t.body, k.overlap) + std::pow(t.chain, k.overlap), 1. / k.overlap);
    t.sync = c.barriersPerBlock * z.waves * p.barrier;
    t.blocks = z.busiestBlocks * p.block;
    t.launch = p.launch;
    t.seconds = t.launch + t.body + t.sync + t.blocks;
    return t;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_HEURISTIC_MODEL_HPP
