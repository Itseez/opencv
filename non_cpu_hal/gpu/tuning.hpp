// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_TUNING_HPP
#define OPENCV_NON_CPU_HAL_GPU_TUNING_HPP

// Non-CPU HAL, GPU: what a tunable kernel, its launch (tuning.kernels.hpp) and its selection (tuning.ops.hpp)
// share. A kernel is compiled ahead of time for a short list of compile-time configurations, its variants. At run
// time a manual tuning, else a selection policy, else the kernel's default picks one of them and its run-time
// configuration. Nothing here knows a kernel: each family describes and registers its own.
//
// The parameters of a launch: compile-time tunables (the variant's configuration type), run-time tunables
// (LaunchConfig: the block and the kernel's own parameters), derived ones (LaunchShape: grid, block, dynamic shared
// memory), the work (the kernel's argument struct, which selection sees as a Workload) and the device's properties.

#include "opencv2/core/hal/interface.h"
#include <atomic>
#include <stddef.h>

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! the most run-time parameters of its own a kernel has (LaunchConfig::params)
enum { MAX_RUNTIME_PARAMS = 8 };

/** @brief The run-time configuration of a launch: threads per block, and the kernel's own run-time parameters in the
order it declares them (TunableKernel::runtimeParams). */
struct LaunchConfig
{
    int blockX = BLOCK_X, blockY = BLOCK_Y, blockZ = 1;
    int params[MAX_RUNTIME_PARAMS] = { 0, 0, 0, 0, 0, 0, 0, 0 };
};

/** @brief A named parameter: of a compiled variant (its value), or of a kernel's run-time configuration (its default
and its range). A parameter with @p labels is an enumeration, such as an algorithm, whose values are 0 to
labelCount - 1; a boolean is one of 0 and 1. */
struct Param
{
    const char* name;
    int value;                  // a variant's value, or a run-time parameter's default
    int minValue, maxValue;     // the range of a run-time parameter
    const char* const* labels;  // NULL, or the names of the values from 0
    int labelCount;
};

/** @brief The compile-time parameters of a variant, as many as its configuration type has. */
struct VariantInfo
{
    const Param* params;
    int count;
};

/** @brief The variants a kernel is compiled for: compile-time configuration types, each with a host function
`static VariantInfo info()`, the one description of its parameters. A variant's id is its position in this build
and the first is the kernel's default; TunableKernel::version names a list across builds. A variant is an instance
per type and channel count, so a kernel lists only the ones that win somewhere. */
template<typename... Configs> struct VariantList
{
    enum { size = (int)sizeof...(Configs) };
};

//! the parameters of variant @p id of the list
template<typename... Configs>
inline VariantInfo variantInfo(VariantList<Configs...>, int id)
{
    const VariantInfo all[] = { Configs::info()... };
    return all[id];
}

template<typename F> inline void runVariant(VariantList<>, int, F&) {}

//! calls @p f.run<Config>() for the variant @p id of the list, nothing when the list has no such variant
template<typename F, typename Config, typename... Rest>
inline void runVariant(VariantList<Config, Rest...>, int id, F& f)
{
    if (id == 0)
        f.template run<Config>();
    else
        runVariant(VariantList<Rest...>(), id - 1, f);
}

/** @brief How one launch runs: a compiled variant and its run-time configuration. */
struct KernelChoice
{
    int variant = 0;
    LaunchConfig launch;
};

/** @brief What a launch computes, as its selection sees it: the size and type of its output, and @p detail, the
kernel's own description of the work (the family says which type), NULL when it has none. */
struct Workload
{
    int rows = 0, cols = 0, type = -1;
    const void* detail = 0;
    int detailBytes = 0;        // sizeof(*detail), so selection can tell two works apart; 0 when unknown
};

/** @brief The derived parameters of a launch: its grid and block, and its dynamic shared memory per block. */
struct LaunchShape
{
    unsigned grid[3] = { 1, 1, 1 }, block[3] = { 1, 1, 1 };
    size_t sharedBytes = 0;
};

//! the channels of @p type, as CV_MAT_CN (cvdef.h, which the kernels do not include)
inline int channelsOf(int type)
{
    return ((type & ((CV_CN_MAX - 1) << CV_CN_SHIFT)) >> CV_CN_SHIFT) + 1;
}

//! the blocks of @p per items that cover @p n items, at least 1; in 64 bits, as the factors are validated
inline long long blocksFor(long long n, long long per)
{
    return n <= 0 || per <= 0 ? 1 : (n + per - 1) / per;
}

/** @brief What a compiled instance needs and allows on a device, from its runtime's function attributes. */
struct KernelResources
{
    int maxThreadsPerBlock = 0;     // as its registers allow
    int registers = 0;              // per thread
    size_t staticSharedBytes = 0;
    int maxDynamicSharedBytes = 0;
};

//! @p Kernel::shape<Config>() of the variant @p id; Kernel names the kernel and its Variants
template<typename Kernel>
struct ShapeOf
{
    const Workload& work;
    const LaunchConfig& launch;
    LaunchShape out;
    template<typename Config> void run() { out = Kernel::template shape<Config>(work, launch); }
};

template<typename Kernel>
LaunchShape variantShape(int id, const Workload& w, const LaunchConfig& l)
{
    ShapeOf<Kernel> s = { w, l, LaunchShape() };
    runVariant(typename Kernel::Variants(), id, s);
    return s.out;
}

//! for tests: the launches left before one fails as an unsupported launch would, 0 for none (accel_kernels.cu)
std::atomic<int>& launchFailureCountdown();

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_TUNING_HPP
