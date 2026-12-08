// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: device memory behind UMat. Copies and CPU access go through the calling thread's
// stream, so they come after the work that thread queued before.

#include "../precomp.hpp"
#include "../umatrix.hpp"
#include "accel_impl.hpp"

#include <atomic>

namespace cv { namespace accel { namespace detail {

namespace {

inline Device::Impl* deviceOf(const UMatData* u)
{
    return static_cast<Device::Impl*>(u->allocatorContext.get());
}

#if CV_SSE2
//! writes back and drops the lines of [@p begin, @p end) from the CPU caches, without a fence
inline void flushLines(const uchar* begin, const uchar* end)
{
    for (const uchar* q = (const uchar*)((size_t)begin & ~(size_t)63); q < end; q += 64)
        _mm_clflush(q);
}

// flushLines() in stripes: lines that several cores cache go about twice as fast
class FlushStripes CV_FINAL : public ParallelLoopBody
{
public:
    FlushStripes(const uchar* p, size_t n, size_t stripe) : p_(p), n_(n), stripe_(stripe) {}
    void operator()(const Range& r) const CV_OVERRIDE
    {
        flushLines(p_ + std::min(n_, (size_t)r.start * stripe_), p_ + std::min(n_, (size_t)r.end * stripe_));
        _mm_mfence();
    }
private:
    const uchar* p_;
    size_t n_, stripe_;
};
#endif

//! drops @p n bytes at @p p from the CPU caches; nothing where there is no instruction for it
void flushCpuCaches(const uchar* p, size_t n)
{
#if CV_SSE2
    const int stripes = n >= ((size_t)1 << 20) ? 8 : 1;
    const size_t stripe = ((n + stripes - 1) / stripes + 63) & ~(size_t)63;
    parallel_for_(Range(0, (int)((n + stripe - 1) / stripe)), FlushStripes(p, n, stripe), stripes);
#else
    CV_UNUSED(p); CV_UNUSED(n);
#endif
}

/* Copies @p n bytes into shared memory with stores that bypass the CPU caches, which is also faster than
   memcpy, and drops the few lines written through the caches (the unaligned head and tail). The caller
   fences once after its last copy. */
void copyPastCaches(uchar* dst, const uchar* src, size_t n)
{
    size_t head = n, tail = n;      // [0, head) and [tail, n) go through the caches
#if CV_SIMD && CV_SSE2
    if (n >= 256)
    {
        const size_t V = (size_t)VTraits<v_uint8>::vlanes();
        head = std::min(n, (V - (size_t)dst % V) % V);
        tail = head + (n - head) / V * V;
        for (size_t i = head; i < tail; i += V)
            v_store_aligned_nocache(dst + i, vx_load(src + i));
        vx_cleanup();
    }
#endif
    memcpy(dst, src, head);
    memcpy(dst + tail, src + tail, n - tail);
#if CV_SSE2
    flushLines(dst, dst + head);
    flushLines(dst + tail, dst + n);
#endif
}

// copyRows() in stripes: one stripe is STRIPE bytes of a single row, or rows of about that many bytes
class CopyStripes CV_FINAL : public ParallelLoopBody
{
public:
    enum { STRIPE = 256 << 10 };
    CopyStripes(uchar* dst, size_t dstPitch, const uchar* src, size_t srcPitch, size_t width, size_t rows,
                bool pastCaches)
        : dst_(dst), src_(src), dp_(dstPitch), sp_(srcPitch), width_(width), rows_(rows), pastCaches_(pastCaches),
          rowsPerStripe_(std::max((size_t)1, (size_t)STRIPE / width)) {}
    int stripes() const
    {
        return (int)(rows_ == 1 ? (width_ + STRIPE - 1) / STRIPE : (rows_ + rowsPerStripe_ - 1) / rowsPerStripe_);
    }
    void operator()(const Range& r) const CV_OVERRIDE
    {
        if (rows_ == 1)
        {
            const size_t begin = (size_t)r.start * STRIPE, end = std::min(width_, (size_t)r.end * STRIPE);
            copy(dst_ + begin, src_ + begin, end - begin);
        }
        else
        {
            const size_t end = std::min(rows_, (size_t)r.end * rowsPerStripe_);
            for (size_t y = (size_t)r.start * rowsPerStripe_; y < end; y++)
                copy(dst_ + y * dp_, src_ + y * sp_, width_);
        }
#if CV_SSE2
        if (pastCaches_)
            _mm_sfence();   // this thread's streaming stores land before the caller goes on
#endif
    }
private:
    void copy(uchar* dst, const uchar* src, size_t n) const
    {
        if (pastCaches_)
            copyPastCaches(dst, src, n);
        else
            memcpy(dst, src, n);
    }
    uchar* dst_;
    const uchar* src_;
    size_t dp_, sp_, width_, rows_;
    bool pastCaches_;
    size_t rowsPerStripe_;
};

/* Copies @p rows rows of @p width bytes, past the CPU caches when @p pastCaches, from 1 MiB on all threads:
   one core moves a fraction of what the memory can. The caller fences once after its last streaming copy. */
void copyRows(uchar* dst, size_t dstPitch, const uchar* src, size_t srcPitch, size_t width, size_t rows,
              bool pastCaches)
{
    if (dstPitch == width && srcPitch == width)
    {
        width *= rows;  // contiguous: one span
        rows = 1;
    }
    CopyStripes body(dst, dstPitch, src, srcPitch, width, rows, pastCaches);
    if (width * rows >= ((size_t)1 << 20))
        parallel_for_(Range(0, body.stripes()), body);
    else
        body(Range(0, body.stripes()));
}

/* GPU reads of lines the CPU caches are served from those caches, 2-3 times slower than from memory. The
   bytes the CPU wrote through Mat views since the last flush are flushed before the FLUSH_AT-th device access:
   data the device reads once or twice does not pay for a flush, data it reads more often is read at full
   speed. The GPUs see the CPU caches, so this is only for speed. */
enum { FLUSH_AT = 3 };

struct CpuWrites
{
    size_t begin = 0, end = 0;  // bytes the CPU wrote, as one range
    int deviceAccesses = 0;     // since the last CPU write
};

//! a header that keeps @p u alive, for Stream::retain()
UMat holderOf(UMatData* u)
{
    UMat m;
    m.u = u;
    m.addref();
    return m;
}

// calls fn(srcOffset, dstOffset, srcPitch, dstPitch, widthBytes, rows) per 2-D plane of an N-D
// region; as everywhere in MatAllocator, the last dimension's sizes and offsets are in bytes
template<typename Fn>
void forEachPlane(int dims, const size_t sz[], const size_t srcofs[], const size_t srcstep[],
                  const size_t dstofs[], const size_t dststep[], Fn fn)
{
    CV_Assert(dims >= 1 && dims <= CV_MAX_DIM);
    for (int i = 0; i < dims; i++)
        if (sz[i] == 0)
            return;
    size_t srcBase = 0, dstBase = 0;
    for (int i = 0; i < dims; i++)
    {
        if (srcofs)
            srcBase += srcofs[i] * (i < dims - 1 ? srcstep[i] : 1);
        if (dstofs)
            dstBase += dstofs[i] * (i < dims - 1 ? dststep[i] : 1);
    }
    const size_t width = sz[dims - 1];
    const size_t rows = dims >= 2 ? sz[dims - 2] : 1;
    const size_t srcPitch = dims >= 2 ? srcstep[dims - 2] : width;
    const size_t dstPitch = dims >= 2 ? dststep[dims - 2] : width;
    const int outer = dims - 2;     // dimensions iterated around the planes
    size_t idx[CV_MAX_DIM] = {0};
    for (;;)
    {
        size_t so = srcBase, dof = dstBase;
        for (int i = 0; i < outer; i++)
        {
            so += idx[i] * srcstep[i];
            dof += idx[i] * dststep[i];
        }
        fn(so, dof, srcPitch, dstPitch, width, rows);
        int i = outer - 1;
        for (; i >= 0; i--)
        {
            if (++idx[i] < sz[i])
                break;
            idx[i] = 0;
        }
        if (i < 0)
            break;
    }
}

} // namespace

UMatData* BackendAllocator::allocate(Device::Impl* dev, int dims, const int* sizes, int type, size_t* step) const
{
    size_t total = CV_ELEM_SIZE(type);
    for (int i = dims - 1; i >= 0; i--)
    {
        step[i] = total;
        total *= (size_t)sizes[i];
    }
    CV_Assert(total > 0);

    Backend& b = *dev->backend;
    void* handle = b.allocate(dev->index, total);
    if (!handle)
    {
        // memory kept for this thread's finished work is given back first
        Stream& s = threadStream(dev);
        s.synchronize();
        s.releaseFinished();
        handle = b.allocate(dev->index, total);
    }
    if (!handle)
        CV_Error_(Error::StsNoMem, ("accel: %s is out of memory (%llu bytes requested)",
                                    dev->name.c_str(), (unsigned long long)total));

    UMatData* u = new UMatData(this);
    u->flags |= UMatData::ACCEL_MEMORY;     // what getDevice() and UMat::getMat() test
    u->size = total;
    u->handle = handle;
    u->allocatorContext = std::shared_ptr<void>(dev, [](void*) {});    // devices live as long as the process
    u->data = u->origdata = (uchar*)b.hostAddress(dev->index, handle);
    if (!u->data)
        u->flags |= UMatData::COPY_ON_MAP;  // the host copy is made on the first CPU access
    return u;
}

UMatData* BackendAllocator::allocate(int, const int*, int, void*, size_t*, AccessFlag, UMatUsageFlags) const
{
    CV_Error(Error::StsNotImplemented, "accel: device data is created with UMat::createOn()");
}

bool BackendAllocator::allocate(UMatData*, AccessFlag, UMatUsageFlags) const
{
    return false;   // never takes over memory of another allocator (Mat::getUMat)
}

void BackendAllocator::deallocate(UMatData* u) const
{
    CV_Assert(u);
    CV_Assert(u->urefcount == 0);
    CV_Assert(u->refcount == 0 && "UMat deallocation error: some derived Mat is still alive");
    // device work using the memory holds references (Stream::retain), so it has finished
    Device::Impl* dev = deviceOf(u);
    if (u->copyOnMap())
        fastFree(u->data);
    delete static_cast<CpuWrites*>(u->userdata);
    u->userdata = 0;
    dev->backend->deallocate(dev->index, u->handle);
    u->handle = 0;
    u->data = u->origdata = 0;
    delete u;
}

void cpuWillWrite(UMatData* u, size_t begin, size_t end)
{
    if (u->copyOnMap() || begin >= end)
        return;
    UMatDataAutoLock lock(u);
    CpuWrites* w = static_cast<CpuWrites*>(u->userdata);
    if (!w)
        u->userdata = w = new CpuWrites();
    if (w->begin < w->end)
    {
        begin = std::min(begin, w->begin);
        end = std::max(end, w->end);
    }
    w->begin = begin;
    w->end = std::min(end, u->size);
    w->deviceAccesses = 0;
}

void beforeDeviceAccess(UMatData* u)
{
    UMatDataAutoLock lock(u);
    CpuWrites* w = static_cast<CpuWrites*>(u->userdata);
    if (!w || w->begin >= w->end || ++w->deviceAccesses < FLUSH_AT)
        return;
    flushCpuCaches(u->data + w->begin, w->end - w->begin);
    w->begin = w->end = 0;
}

void BackendAllocator::map(UMatData* u, AccessFlag accessFlags) const
{
    CV_Assert(u && u->handle);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap())
    {
        s.synchronize();    // the CPU uses the device's own bytes
        s.releaseFinished();
        return;
    }
    if (!u->data)
        u->data = u->origdata = (uchar*)fastMalloc(u->size);
    if (u->hostCopyObsolete())
    {
        dev->backend->copy(dev->index, COPY_DEVICE_TO_HOST, DeviceRef(u->data), u->size,
                           DeviceRef(u->handle), u->size, u->size, 1, s);
        u->markHostCopyObsolete(false);
        s.releaseFinished();    // the copy waited for the work before it
    }
    // getMat() maps every view, so a later write view marks it here
    if (!!(accessFlags & ACCESS_WRITE))
        u->markDeviceCopyObsolete(true);
}

void BackendAllocator::unmap(UMatData* u) const
{
    CV_Assert(u);
    if (u->refcount == 0 && u->copyOnMap() && u->deviceCopyObsolete())
    {
        UMatDataAutoLock lock(u);
        Device::Impl* dev = deviceOf(u);
        dev->backend->copy(dev->index, COPY_HOST_TO_DEVICE, DeviceRef(u->handle), u->size,
                           DeviceRef(u->data), u->size, u->size, 1, threadStream(dev));
        u->markDeviceCopyObsolete(false);
    }
    if (u->urefcount == 0 && u->refcount == 0)
        deallocate(u);
}

void BackendAllocator::download(UMatData* u, void* dst, int dims, const size_t sz[],
                                const size_t srcofs[], const size_t srcstep[],
                                const size_t dststep[]) const
{
    CV_Assert(u && dst);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap() || (u->data && !u->hostCopyObsolete()))
    {
        // the CPU reaches these bytes: shared memory or a current host copy
        if (!u->copyOnMap())
            s.synchronize();
        forEachPlane(dims, sz, srcofs, srcstep, 0, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            copyRows((uchar*)dst + dof, dp, u->data + so, sp, w, rows, false);
        });
        return;
    }
    forEachPlane(dims, sz, srcofs, srcstep, 0, dststep,
                 [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
        dev->backend->copy(dev->index, COPY_DEVICE_TO_HOST, DeviceRef(dst, dof), dp,
                           DeviceRef(u->handle, so), sp, w, rows, s);
    });
    s.releaseFinished();    // the copies waited for the work before them
}

void BackendAllocator::upload(UMatData* u, const void* src, int dims, const size_t sz[],
                              const size_t dstofs[], const size_t dststep[],
                              const size_t srcstep[]) const
{
    CV_Assert(u && src);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap() || u->refcount > 0)
    {
        // shared memory, or the host copy Mat views use; unmap() uploads it
        if (!u->copyOnMap())
            s.synchronize();
        const bool shared = !u->copyOnMap();
        forEachPlane(dims, sz, 0, srcstep, dstofs, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            copyRows(u->data + dof, dp, (const uchar*)src + so, sp, w, rows, shared);
        });
        if (shared)
            std::atomic_thread_fence(std::memory_order_seq_cst);   // the streaming stores land before later GPU work
        else
            u->markDeviceCopyObsolete(true);
        return;
    }
    forEachPlane(dims, sz, 0, srcstep, dstofs, dststep,
                 [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
        dev->backend->copy(dev->index, COPY_HOST_TO_DEVICE, DeviceRef(u->handle, dof), dp,
                           DeviceRef(src, so), sp, w, rows, s);
    });
    u->markHostCopyObsolete(true);
    u->markDeviceCopyObsolete(false);
}

void BackendAllocator::copy(UMatData* srcdata, UMatData* dstdata, int dims, const size_t sz[],
                            const size_t srcofs[], const size_t srcstep[],
                            const size_t dstofs[], const size_t dststep[], bool sync) const
{
    CV_Assert(srcdata && dstdata);
    Device::Impl* dev = deviceOf(srcdata);
    if (dev == deviceOf(dstdata) && srcdata->refcount == 0 && dstdata->refcount == 0)
    {
        UMatDataAutoLock lock(srcdata, dstdata);
        Stream& s = threadStream(dev);
        forEachPlane(dims, sz, srcofs, srcstep, dstofs, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            dev->backend->copy(dev->index, COPY_DEVICE_TO_DEVICE, DeviceRef(dstdata->handle, dof), dp,
                               DeviceRef(srcdata->handle, so), sp, w, rows, s);
        });
        s.retain({ holderOf(srcdata), holderOf(dstdata) });
        dstdata->markHostCopyObsolete(true);
        if (sync)
            s.synchronize();
        return;
    }
    // across devices, or with Mat views alive: through host memory
    size_t tmpstep[CV_MAX_DIM] = {0};
    size_t total = sz[dims - 1];
    tmpstep[dims - 1] = 1;
    for (int k = dims - 2; k >= 0; k--)
    {
        tmpstep[k] = total;
        total *= sz[k];
    }
    AutoBuffer<uchar> tmp(total);
    download(srcdata, tmp.data(), dims, sz, srcofs, srcstep, tmpstep);
    upload(dstdata, tmp.data(), dims, sz, dstofs, dststep, tmpstep);
}

}}} // namespace cv::accel::detail
