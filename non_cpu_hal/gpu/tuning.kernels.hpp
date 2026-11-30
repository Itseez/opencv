// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_TUNING_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_TUNING_KERNELS_HPP

// Non-CPU HAL, GPU: how a kernel translation unit turns a selected choice into the launch of its compiled instance,
// and what that instance needs. A family describes its instances as a struct with Variants, Args (the one struct the
// kernel takes), shape<Config>() (tuning.hpp) and function<Config>(), the instance.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

/** @brief A launch ready to be queued: the instance of the chosen variant and its shape. */
struct ResolvedLaunch
{
    const void* function = 0;
    LaunchShape shape;
};

template<typename Instances>
struct VariantResolve
{
    const Workload& work;
    const LaunchConfig& launch;
    ResolvedLaunch& out;
    template<typename Config> void run()
    {
        out.function = Instances::template function<Config>();
        out.shape = Instances::template shape<Config>(work, launch);
    }
};

/** @brief The instance of @p Instances that @p c chose for @p w, and its shape; ErrorInvalidValue for a variant it does
not have. Nothing is queued, so an operation of several kernels resolves them all before queueing the first. */
template<typename Instances>
CV_GPU(Error_t) resolveVariant(const KernelChoice& c, const Workload& w, ResolvedLaunch& r)
{
    VariantResolve<Instances> v = { w, c.launch, r };
    r.function = 0;
    runVariant(typename Instances::Variants(), c.variant, v);
    return r.function ? CV_GPU(Success) : CV_GPU(ErrorInvalidValue);
}

// LaunchKernel returns the status of this launch, where GetLastError() after <<<>>> would
// return the oldest error left on the thread by any earlier call

//! queues @p r with @p args, the struct its kernel takes
inline CV_GPU(Error_t) launchResolved(const ResolvedLaunch& r, const void* args, CV_GPU(Stream_t) s)
{
    std::atomic<int>& countdown = launchFailureCountdown();
    int n = countdown.load();
    while (n > 0 && !countdown.compare_exchange_weak(n, n - 1))
        ;
    if (n == 1)
        return CV_GPU(ErrorLaunchFailure);  // injected by a test
    void* params[] = { const_cast<void*>(args) };
    const LaunchShape& sh = r.shape;
    return CV_GPU(LaunchKernel)(r.function, dim3(sh.grid[0], sh.grid[1], sh.grid[2]),
                                dim3(sh.block[0], sh.block[1], sh.block[2]), params, sh.sharedBytes, s);
}

//! resolves and queues the variant of @p Instances that @p c chose
template<typename Instances>
CV_GPU(Error_t) launchVariant(const KernelChoice& c, const Workload& w, const typename Instances::Args& args,
                              CV_GPU(Stream_t) s)
{
    ResolvedLaunch r;
    const CV_GPU(Error_t) e = resolveVariant<Instances>(c, w, r);
    return e == CV_GPU(Success) ? launchResolved(r, &args, s) : e;
}

//! the resources of the instance @p f on the current device; false when the runtime cannot tell (no code for this GPU)
inline bool queryResources(const void* f, KernelResources& r)
{
    CV_GPU(FuncAttributes) a;
    if (CV_GPU(FuncGetAttributes)(&a, f) != CV_GPU(Success))
    {
        (void)CV_GPU(GetLastError)();
        return false;
    }
    r.maxThreadsPerBlock = a.maxThreadsPerBlock;
    r.registers = a.numRegs;
    r.staticSharedBytes = a.sharedSizeBytes;
    r.maxDynamicSharedBytes = a.maxDynamicSharedSizeBytes;
    return true;
}

//! the devices whose instance resources are cached
enum { MAX_CACHED_DEVICES = 16 };

/* The resources of one instance per device, found once and read without locks. A failed query is not kept, so a
   later call asks again. */
template<typename Instances, typename Config>
struct ResourceCache
{
    static std::atomic<int> state[MAX_CACHED_DEVICES];     // 0 unknown, 1 being stored, 2 known
    static KernelResources value[MAX_CACHED_DEVICES];
};
template<typename I, typename C> std::atomic<int> ResourceCache<I, C>::state[MAX_CACHED_DEVICES];
template<typename I, typename C> KernelResources ResourceCache<I, C>::value[MAX_CACHED_DEVICES];

template<typename Instances>
struct ResourceQuery
{
    int device;
    KernelResources& out;
    bool found;
    template<typename Config> void run()
    {
        typedef ResourceCache<Instances, Config> Cache;
        const bool cached = device >= 0 && device < MAX_CACHED_DEVICES;
        if (cached && Cache::state[device].load(std::memory_order_acquire) == 2)
        {
            out = Cache::value[device];
            found = true;
            return;
        }
        found = queryResources(Instances::template function<Config>(), out);
        int unknown = 0;
        if (found && cached && Cache::state[device].compare_exchange_strong(unknown, 1))
        {
            Cache::value[device] = out;
            Cache::state[device].store(2, std::memory_order_release);
        }
    }
};

/** @brief The resources of the variant @p id of @p Instances on @p device, the current one; false when the runtime
cannot tell. */
template<typename Instances>
bool variantResources(int id, int device, KernelResources& r)
{
    ResourceQuery<Instances> q = { device, r, false };
    runVariant(typename Instances::Variants(), id, q);
    return q.found;
}

} // namespace

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_TUNING_KERNELS_HPP
