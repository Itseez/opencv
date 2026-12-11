// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Non-CPU HAL: Apple Metal backend.
// Unified-memory GPUs allocate MTLResourceStorageModeShared buffers for zero-copy UMat::getMat();
// discrete GPUs allocate MTLResourceStorageModePrivate buffers with pooled staging transfers.

#include "../precomp.hpp"
#include "accel_impl.hpp"

#ifdef HAVE_METAL

#if !__has_feature(objc_arc)
#  error "backend_metal.mm must be compiled with ARC enabled (-fobjc-arc)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>

#include "metal_kernels_core.hpp"
#include "opencv2/core/utils/logger.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cv { namespace accel { namespace metal_impl {

namespace {

// Must stay layout-compatible with metal/accel_kernels.metal.
struct FlipParams
{
    uint64_t srcOffset, sstep;
    uint64_t dstOffset, dstep;
    uint32_t rows, cols, flipRows, flipCols;
};
static_assert(sizeof(FlipParams) == 48, "FlipParams layout mismatch");

struct TransposeParams
{
    uint64_t srcOffset, sstep;
    uint64_t dstOffset, dstep;
    uint32_t rows, cols;
};
static_assert(sizeof(TransposeParams) == 40, "TransposeParams layout mismatch");

struct Copy2dParams
{
    uint64_t srcOffset, sstep;
    uint64_t dstOffset, dstep;
    uint64_t widthBytes;
    uint32_t rows, pad;
};
static_assert(sizeof(Copy2dParams) == 48, "Copy2dParams layout mismatch");

constexpr uint32_t kBlockX = 32;
constexpr uint32_t kBlockY = 8;
constexpr uint32_t kMaxGridDim = 65535;
constexpr size_t kBlitRowThreshold = 32;

inline bool viewsNonOverlappingOrSame(const UMat& a, const UMat& b)
{
    return a.u != b.u || (a.offset == b.offset && a.step[0] == b.step[0]);
}

inline size_t elemAlign(int esz)
{
    return esz % 16 == 0 ? 16 : esz % 8 == 0 ? 8 : esz % 4 == 0 ? 4 : esz % 2 == 0 ? 2 : 1;
}

inline bool supportedElementSize(int esz)
{
    switch (esz)
    {
    case 1: case 2: case 3: case 4: case 6: case 8: case 12: case 16: case 24: case 32:
        return true;
    default:
        return false;
    }
}

inline bool isAligned(size_t a, size_t b, size_t c, size_t d, size_t align)
{
    return ((a | b | c | d) & (align - 1)) == 0;
}

inline uint32_t clampedBlockY(id<MTLComputePipelineState> pso)
{
    const NSUInteger maxThreads = pso.maxTotalThreadsPerThreadgroup;
    return std::min<uint32_t>(kBlockY, std::max<uint32_t>(1u, (uint32_t)(maxThreads / kBlockX)));
}

MTLSize grid2d(uint64_t cols, uint64_t rows, uint32_t bx, uint32_t by)
{
    const uint64_t gx = std::max<uint64_t>(1, std::min<uint64_t>((cols + bx - 1u) / bx, kMaxGridDim));
    const uint64_t gy = std::max<uint64_t>(1, std::min<uint64_t>((rows + by - 1u) / by, kMaxGridDim));
    return MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1);
}

std::string nsErrorMessage(NSError* err)
{
    if (!err)
        return "unknown Metal error";
    NSString* desc = [err localizedDescription];
    const char* utf8 = desc ? [desc UTF8String] : nullptr;
    return utf8 ? std::string(utf8) : std::string("unknown Metal error");
}

std::string nsExceptionReason(NSException* ex)
{
    NSString* reason = ex ? (ex.reason ? ex.reason : ex.name) : nil;
    const char* utf8 = reason ? [reason UTF8String] : nullptr;
    return utf8 ? std::string(utf8) : std::string("NSException");
}

// Under Objective-C ARC, throwing across @autoreleasepool skips objc_autoreleasePoolPop();
// catch both C++ and Objective-C exceptions inside the pool so temporary Metal objects
// (and retained MTLBuffers) drain cleanly before rethrowing as C++/cv::Exception.
template <typename Fn>
auto withAutoreleasePool(Fn&& fn) -> decltype(fn())
{
    if constexpr (std::is_void_v<decltype(fn())>)
    {
        std::exception_ptr ep;
        bool caughtObjc = false;
        std::string objcErr;
        @autoreleasepool
        {
            @try
            {
                fn();
            }
            @catch (NSException* ex)
            {
                caughtObjc = true;
                try { objcErr = nsExceptionReason(ex); } catch (...) {}
            }
            @catch (id)
            {
                caughtObjc = true;
            }
            @catch (...)
            {
                ep = std::current_exception();
                if (!ep)
                    caughtObjc = true;
            }
        }
        if (ep)
            std::rethrow_exception(ep);
        if (caughtObjc)
            CV_Error_(Error::GpuApiCallError,
                      ("accel(metal): Objective-C exception: %s",
                       objcErr.empty() ? "unknown" : objcErr.c_str()));
    }
    else
    {
        using Ret = decltype(fn());
        Ret result{};
        withAutoreleasePool([&]() { result = fn(); });
        return result;
    }
}

id<MTLLibrary> compileLibraryImpl(id<MTLDevice> device, const char* mslSource, const char* label)
{
    return withAutoreleasePool([&]() -> id<MTLLibrary> {
        NSString* src = [NSString stringWithUTF8String:mslSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        // Disable fast-math so IEEE rounding and NaN semantics stay exact.
#if defined(__MAC_15_0) || defined(__IPHONE_18_0) || defined(__TVOS_18_0) || defined(__VISIONOS_2_0)
        if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *))
            opts.mathMode = MTLMathModeSafe;
        else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib)
            CV_Error_(Error::GpuApiCallError,
                      ("accel(metal): compiling %s shaders failed: %s",
                       label ? label : "", nsErrorMessage(err).c_str()));
        return lib;
    });
}

id<MTLComputePipelineState> createPipelineImpl(id<MTLDevice> device, id<MTLLibrary> lib, const char* fnName)
{
    return withAutoreleasePool([&]() -> id<MTLComputePipelineState> {
        NSString* name = [NSString stringWithUTF8String:fnName];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn)
            CV_Error_(Error::GpuApiCallError, ("accel(metal): missing compute kernel '%s'", fnName));
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso)
            CV_Error_(Error::GpuApiCallError,
                      ("accel(metal): creating pipeline '%s' failed: %s",
                       fnName, nsErrorMessage(err).c_str()));
        return pso;
    });
}

// Per-stream shared state: sequence-tagged in-flight command buffers and earliest sticky error.
// Shared via shared_ptr with MetalEvent so teardown order never leaves dangling references.
struct StreamState
{
    struct Entry
    {
        uint64_t seq;
        id<MTLCommandBuffer> cb;
    };

    std::mutex mutex;
    std::deque<Entry> inFlight;
    uint64_t nextSeq = 0;
    uint64_t stickyErrorSeq = UINT64_MAX;
    std::string stickyError;

    void recordErrorLocked(uint64_t seq, id<MTLCommandBuffer> cb, const char* what)
    {
        if (seq < stickyErrorSeq && cb && cb.status == MTLCommandBufferStatusError)
        {
            std::string msg = cv::format("accel(metal): %s failed: %s", what, nsErrorMessage(cb.error).c_str());
            stickyError = std::move(msg);
            stickyErrorSeq = seq;
        }
    }

    // Removes all completed/failed command buffers with seq <= maxSeq. Independent Metal command
    // buffers on a queue are guaranteed FIFO start, not FIFO completion, so scan all entries <= maxSeq.
    void drainCompletedLocked(uint64_t maxSeq, const char* what)
    {
        for (auto it = inFlight.begin(); it != inFlight.end() && it->seq <= maxSeq; )
        {
            const MTLCommandBufferStatus st = it->cb.status;
            if (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError)
            {
                if (st == MTLCommandBufferStatusError)
                    recordErrorLocked(it->seq, it->cb, what);
                it = inFlight.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    void drainForTeardownLocked(uint64_t targetSeq) noexcept
    {
        try
        {
            drainCompletedLocked(targetSeq, "teardown");
            if (!stickyError.empty())
                CV_LOG_WARNING(NULL, stickyError);
        }
        catch (...)
        {
        }
        inFlight.clear();
    }

    void snapshotUpToLocked(uint64_t maxSeq, std::vector<id<MTLCommandBuffer>>& out) const
    {
        for (const Entry& e : inFlight)
        {
            if (e.seq > maxSeq)
                break;
            out.push_back(e.cb);
        }
    }

    void throwIfStickyLocked(uint64_t maxSeq) const
    {
        if (!stickyError.empty() && stickyErrorSeq <= maxSeq)
            CV_Error(Error::GpuApiCallError, stickyError);
    }

    // Waits for all in-flight command buffers up to maxSeq (or nextSeq when maxSeq == UINT64_MAX),
    // falling back to waiting under lock if host heap is exhausted.
    void waitUpTo(uint64_t maxSeq, const char* what)
    {
        uint64_t targetSeq = maxSeq;
        std::vector<id<MTLCommandBuffer>> pending;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (targetSeq == UINT64_MAX)
                targetSeq = nextSeq;
            try
            {
                snapshotUpToLocked(targetSeq, pending);
            }
            catch (const std::bad_alloc&)
            {
                for (const Entry& e : inFlight)
                {
                    if (e.seq > targetSeq)
                        break;
                    [e.cb waitUntilCompleted];
                }
                drainCompletedLocked(targetSeq, what);
                throwIfStickyLocked(targetSeq);
                return;
            }
        }
        for (id<MTLCommandBuffer> cb : pending)
            [cb waitUntilCompleted];
        std::lock_guard<std::mutex> lock(mutex);
        drainCompletedLocked(targetSeq, what);
        throwIfStickyLocked(targetSeq);
    }

    void waitAllNoexcept(bool teardown) noexcept
    {
        @autoreleasepool
        {
            uint64_t targetSeq = 0;
            std::vector<id<MTLCommandBuffer>> pending;
            {
                std::lock_guard<std::mutex> lock(mutex);
                targetSeq = nextSeq;
                try
                {
                    snapshotUpToLocked(targetSeq, pending);
                }
                catch (const std::bad_alloc&)
                {
                    for (const Entry& e : inFlight)
                    {
                        @try { [e.cb waitUntilCompleted]; } @catch (...) {}
                    }
                    if (teardown)
                        drainForTeardownLocked(targetSeq);
                    else
                    {
                        try { drainCompletedLocked(targetSeq, "recovery"); } catch (...) {}
                    }
                    return;
                }
            }
            for (id<MTLCommandBuffer> cb : pending)
            {
                @try { [cb waitUntilCompleted]; } @catch (...) {}
            }
            std::lock_guard<std::mutex> lock(mutex);
            if (teardown)
                drainForTeardownLocked(targetSeq);
            else
            {
                try { drainCompletedLocked(targetSeq, "recovery"); } catch (...) {}
            }
        }
    }
};

// Bounded LRU reuse pool for MTLBuffers of one storage mode on a single MTLDevice.
struct BufferPool
{
    struct Entry
    {
        size_t size;
        id<MTLBuffer> buf;
    };

    std::mutex mutex;
    std::list<Entry> lru; // front = most recently released, back = oldest (evicted first)
    std::multimap<size_t, std::list<Entry>::iterator> bySize;
    size_t cachedBytes = 0;
    size_t maxCachedBytes = 0;

    id<MTLBuffer> acquire(size_t size)
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = bySize.lower_bound(size);
        if (it != bySize.end() && (it->first - size) <= size)
        {
            auto lit = it->second;
            id<MTLBuffer> buf = lit->buf;
            cachedBytes -= lit->size;
            bySize.erase(it);
            lru.erase(lit);
            return buf;
        }
        return nil;
    }

    // Never throws (called from Backend::deallocate() during UMat teardown). On host OOM, drops buf.
    void release(id<MTLBuffer> buf) noexcept
    {
        if (!buf)
            return;
        const size_t len = (size_t)buf.length;
        if (maxCachedBytes == 0 || len > maxCachedBytes)
            return;
        std::list<Entry> evicted;
        try
        {
            std::lock_guard<std::mutex> lock(mutex);
            lru.push_front(Entry{ len, buf });
            try
            {
                bySize.emplace(len, lru.begin());
            }
            catch (...)
            {
                lru.pop_front();
                throw;
            }
            cachedBytes += len;
            while (cachedBytes > maxCachedBytes && !lru.empty())
            {
                auto oldest = std::prev(lru.end());
                const size_t sz = oldest->size;
                auto range = bySize.equal_range(sz);
                for (auto mit = range.first; mit != range.second; ++mit)
                {
                    if (mit->second == oldest)
                    {
                        bySize.erase(mit);
                        break;
                    }
                }
                cachedBytes -= sz;
                evicted.splice(evicted.end(), lru, oldest); // noexcept node transfer
            }
        }
        catch (const std::bad_alloc&)
        {
            // Pool caching is optional; drop buf cleanly under host memory pressure.
        }
    }

    void clear() noexcept
    {
        std::list<Entry> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex);
            bySize.clear();
            dropped.swap(lru);
            cachedBytes = 0;
        }
    }
};

struct MetalDevice
{
    id<MTLDevice> device = nil;
    std::string description;
    bool shared = false;
    uint64_t maxBufferLength = 0;
    size_t maxThreadgroupMemory = 0;
    BufferPool pool;
    BufferPool stagingPool;

    std::mutex libMutex;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    id<MTLComputePipelineState> pipeline(const std::string& fnName)
    {
        std::lock_guard<std::mutex> lock(libMutex);
        auto it = pipelines.find(fnName);
        if (it != pipelines.end())
            return it->second;

        if (!library)
            library = compileLibraryImpl(device, core_kernels::accel_kernels_msl, "core");
        id<MTLComputePipelineState> pso = createPipelineImpl(device, library, fnName.c_str());
        pipelines.emplace(fnName, pso);
        return pso;
    }
};

class MetalEvent CV_FINAL : public Event
{
public:
    MetalEvent(uint64_t seq, std::shared_ptr<StreamState> state)
        : seq_(seq), state_(std::move(state))
    {}

    bool query() CV_OVERRIDE
    {
        return withAutoreleasePool([&]() -> bool {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->drainCompletedLocked(seq_, "command buffer");
            if (!state_->inFlight.empty() && state_->inFlight.front().seq <= seq_)
                return false;
            state_->throwIfStickyLocked(seq_);
            return true;
        });
    }

    void wait() CV_OVERRIDE
    {
        withAutoreleasePool([&]() {
            state_->waitUpTo(seq_, "command buffer");
        });
    }

private:
    uint64_t seq_;
    std::shared_ptr<StreamState> state_;
};

class MetalStream CV_FINAL : public Stream
{
public:
    MetalStream(int deviceIndex, id<MTLDevice> dev)
        : device_(deviceIndex), state_(std::make_shared<StreamState>())
    {
        withAutoreleasePool([&]() {
            queue_ = [dev newCommandQueue];
            if (!queue_)
                CV_Error(Error::GpuApiCallError, "accel(metal): newCommandQueue returned nil");
        });
    }

    ~MetalStream()
    {
        state_->waitAllNoexcept(true);
        queue_ = nil;
    }

    void waitAllForRecovery() noexcept
    {
        state_->waitAllNoexcept(false);
    }

    id<MTLCommandBuffer> newCommandBuffer()
    {
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        if (!cb)
            CV_Error(Error::GpuApiCallError, "accel(metal): commandBuffer returned nil");
        return cb;
    }

    void commit(id<MTLCommandBuffer> cb)
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->drainCompletedLocked(state_->nextSeq, "command buffer");
        const uint64_t seq = state_->nextSeq + 1;
        state_->inFlight.push_back(StreamState::Entry{ seq, cb });
        @try
        {
            [cb commit];
        }
        @catch (NSException* ex)
        {
            state_->inFlight.pop_back();
            CV_Error_(Error::GpuApiCallError,
                      ("accel(metal): command buffer commit failed: %s", nsExceptionReason(ex).c_str()));
        }
        @catch (id)
        {
            state_->inFlight.pop_back();
            CV_Error(Error::GpuApiCallError, "accel(metal): command buffer commit failed");
        }
        @catch (...)
        {
            state_->inFlight.pop_back();
            throw;
        }
        state_->nextSeq = seq;
    }

    Ptr<Event> record() CV_OVERRIDE
    {
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            seq = state_->nextSeq;
        }
        return makePtr<MetalEvent>(seq, state_);
    }

    void synchronize() CV_OVERRIDE
    {
        withAutoreleasePool([&]() {
            state_->waitUpTo(UINT64_MAX, "synchronize");
        });
    }

    const int device_;

private:
    id<MTLCommandQueue> queue_ = nil;
    std::shared_ptr<StreamState> state_;
};

MetalStream& metalStreamOf(Stream& s)
{
    MetalStream* ms = dynamic_cast<MetalStream*>(&s);
    CV_Assert(ms && "accel(metal): the stream belongs to another backend");
    return *ms;
}

inline id<MTLBuffer> bufferOf(void* handle)
{
    return (__bridge id<MTLBuffer>)handle;
}

void encodeCompute(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso,
                   const id<MTLBuffer>* bufs, size_t nBufs,
                   const void* params, size_t paramsSize,
                   MTLSize grid, MTLSize block, const char* what)
{
    id<MTLComputeCommandEncoder> enc = nil;
    bool ended = false;
    @try
    {
        enc = [cb computeCommandEncoder];
        if (!enc)
            CV_Error(Error::GpuApiCallError, "accel(metal): computeCommandEncoder returned nil");
        [enc setComputePipelineState:pso];
        for (size_t i = 0; i < nBufs; i++)
            [enc setBuffer:bufs[i] offset:0 atIndex:(NSUInteger)i];
        [enc setBytes:params length:(NSUInteger)paramsSize atIndex:(NSUInteger)nBufs];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:block];
        [enc endEncoding];
        ended = true;
    }
    @catch (NSException* ex)
    {
        if (enc && !ended)
        {
            @try { [enc endEncoding]; } @catch (...) {}
        }
        CV_Error_(Error::GpuApiCallError, ("accel(metal): %s failed: %s", what, nsExceptionReason(ex).c_str()));
    }
    @catch (id)
    {
        if (enc && !ended)
        {
            @try { [enc endEncoding]; } @catch (...) {}
        }
        CV_Error_(Error::GpuApiCallError, ("accel(metal): %s failed", what));
    }
    @catch (...)
    {
        if (enc && !ended)
        {
            @try { [enc endEncoding]; } @catch (...) {}
        }
        if (std::current_exception())
            throw;
        CV_Error_(Error::GpuApiCallError, ("accel(metal): %s failed", what));
    }
}

void dispatchCompute(MetalStream& s, id<MTLComputePipelineState> pso,
                     const id<MTLBuffer>* bufs, size_t nBufs,
                     const void* params, size_t paramsSize,
                     MTLSize grid, MTLSize block)
{
    id<MTLCommandBuffer> cb = s.newCommandBuffer();
    encodeCompute(cb, pso, bufs, nBufs, params, paramsSize, grid, block, "compute encoding");
    s.commit(cb);
}

bool runnable(const UMat& src, const UMat& dst)
{
    return src.u && dst.u && src.dims == 2 && dst.dims == 2 &&
           supportedElementSize((int)src.elemSize()) &&
           src.u->refcount == 0 && dst.u->refcount == 0 &&
           viewsNonOverlappingOrSame(src, dst);
}

std::string kernelTag(int esz, bool wide)
{
    const char prefix = (esz == 1 || esz == 3 || wide) ? 'a' : 'b';
    return cv::format("%c%d", prefix, esz);
}

void encodeNonOverlappingCopy2d(MetalDevice& dev, id<MTLCommandBuffer> cb,
                                id<MTLBuffer> srcBuf, size_t srcOff, size_t srcStep,
                                id<MTLBuffer> dstBuf, size_t dstOff, size_t dstStep,
                                size_t widthBytes, size_t rows)
{
    // Mac discrete GPUs require 4-byte aligned offsets and sizes on MTLBlitCommandEncoder.
    const bool blitAligned = ((srcOff | dstOff | widthBytes) & 3) == 0 &&
                             (rows == 1 || ((srcStep | dstStep) & 3) == 0);
    if (blitAligned && (rows == 1 || (srcStep == widthBytes && dstStep == widthBytes) || rows <= kBlitRowThreshold))
    {
        id<MTLBlitCommandEncoder> blit = nil;
        bool ended = false;
        @try
        {
            blit = [cb blitCommandEncoder];
            if (!blit)
                CV_Error(Error::GpuApiCallError, "accel(metal): blitCommandEncoder returned nil");
            if (rows == 1 || (srcStep == widthBytes && dstStep == widthBytes))
            {
                [blit copyFromBuffer:srcBuf sourceOffset:srcOff
                            toBuffer:dstBuf destinationOffset:dstOff
                                size:widthBytes * rows];
            }
            else
            {
                for (size_t r = 0; r < rows; r++)
                {
                    [blit copyFromBuffer:srcBuf sourceOffset:srcOff + r * srcStep
                                toBuffer:dstBuf destinationOffset:dstOff + r * dstStep
                                    size:widthBytes];
                }
            }
            [blit endEncoding];
            ended = true;
        }
        @catch (NSException* ex)
        {
            if (blit && !ended)
            {
                @try { [blit endEncoding]; } @catch (...) {}
            }
            CV_Error_(Error::GpuApiCallError,
                      ("accel(metal): blit copy encoding failed: %s", nsExceptionReason(ex).c_str()));
        }
        @catch (id)
        {
            if (blit && !ended)
            {
                @try { [blit endEncoding]; } @catch (...) {}
            }
            CV_Error(Error::GpuApiCallError, "accel(metal): blit copy encoding failed");
        }
        @catch (...)
        {
            if (blit && !ended)
            {
                @try { [blit endEncoding]; } @catch (...) {}
            }
            if (std::current_exception())
                throw;
            CV_Error(Error::GpuApiCallError, "accel(metal): blit copy encoding failed");
        }
        return;
    }

    const char* kname = "copy2d_u8";
    size_t widthUnits = widthBytes;
    const size_t alignBits = srcOff | srcStep | dstOff | dstStep | widthBytes;
    if ((alignBits & 15) == 0)
    {
        kname = "copy2d_u128";
        widthUnits = widthBytes >> 4;
    }
    else if ((alignBits & 3) == 0)
    {
        kname = "copy2d_u32";
        widthUnits = widthBytes >> 2;
    }

    id<MTLComputePipelineState> pso = dev.pipeline(kname);
    const uint32_t by = clampedBlockY(pso);
    Copy2dParams params = { srcOff, srcStep, dstOff, dstStep, widthBytes, (uint32_t)rows, 0 };
    id<MTLBuffer> bufs[2] = { srcBuf, dstBuf };
    encodeCompute(cb, pso, bufs, 2, &params, sizeof(params),
                  grid2d(widthUnits, rows, kBlockX, by), MTLSizeMake(kBlockX, by, 1),
                  "copy2d compute encoding");
}

// Encodes a 2D device-to-device copy, staging through a temporary buffer if same-buffer ranges overlap.
void encodeBufferCopy2d(MetalDevice& dev, id<MTLCommandBuffer> cb,
                        id<MTLBuffer> srcBuf, size_t srcOff, size_t srcStep,
                        id<MTLBuffer> dstBuf, size_t dstOff, size_t dstStep,
                        size_t widthBytes, size_t rows)
{
    if (widthBytes == 0 || rows == 0)
        return;
    if (rows > UINT32_MAX || widthBytes > SIZE_MAX / rows)
        CV_Error(Error::StsOutOfRange, "accel(metal): 2D copy dimensions exceed limits");
    if (rows > 1 &&
        (srcStep > (SIZE_MAX - widthBytes) / (rows - 1) ||
         dstStep > (SIZE_MAX - widthBytes) / (rows - 1)))
        CV_Error(Error::StsOutOfRange, "accel(metal): 2D copy stride overflow");
    const size_t srcSpan = (rows - 1) * srcStep + widthBytes;
    const size_t dstSpan = (rows - 1) * dstStep + widthBytes;
    if (srcOff > SIZE_MAX - srcSpan || dstOff > SIZE_MAX - dstSpan)
        CV_Error(Error::StsOutOfRange, "accel(metal): 2D copy offset overflow");

    if (srcBuf == dstBuf)
    {
        if (srcOff == dstOff && (rows == 1 || srcStep == dstStep))
            return;
        const bool overlaps = (srcOff < dstOff + dstSpan) && (dstOff < srcOff + srcSpan);
        if (overlaps)
        {
            const size_t total = widthBytes * rows;
            if (dev.maxBufferLength > 0 && total > dev.maxBufferLength)
                CV_Error(Error::StsNoMem, "accel(metal): temporary overlap buffer exceeds maxBufferLength");
            const MTLResourceOptions opts = dev.shared
                ? MTLResourceStorageModeShared
                : MTLResourceStorageModePrivate;
            id<MTLBuffer> tmp = [dev.device newBufferWithLength:total options:opts];
            if (!tmp)
            {
                dev.pool.clear();
                dev.stagingPool.clear();
                tmp = [dev.device newBufferWithLength:total options:opts];
            }
            if (!tmp)
                CV_Error(Error::StsNoMem, "accel(metal): temporary overlap buffer allocation failed");
            encodeNonOverlappingCopy2d(dev, cb, srcBuf, srcOff, srcStep, tmp, 0, widthBytes, widthBytes, rows);
            encodeNonOverlappingCopy2d(dev, cb, tmp, 0, widthBytes, dstBuf, dstOff, dstStep, widthBytes, rows);
            return;
        }
    }

    encodeNonOverlappingCopy2d(dev, cb, srcBuf, srcOff, srcStep, dstBuf, dstOff, dstStep, widthBytes, rows);
}

class MetalCoreOps CV_FINAL : public CoreOps
{
public:
    explicit MetalCoreOps(std::vector<std::unique_ptr<MetalDevice>>& devs) : devs_(devs) {}

    bool flip(const UMat& src, UMat& dst, int flipCode, Stream& stream) CV_OVERRIDE
    {
        if (!runnable(src, dst) || src.size() != dst.size() || src.type() != dst.type())
            return false;
        if (src.rows <= 0 || src.cols <= 0)
            return true;

        MetalStream& s = metalStreamOf(stream);
        MetalDevice& dev = *devs_[s.device_];
        const int esz = (int)src.elemSize();
        const bool inplace = (src.u == dst.u);
        const bool wide = isAligned(src.offset, src.step[0], dst.offset, dst.step[0], elemAlign(esz));
        const std::string kname = (inplace ? "flip_inplace_" : "flip_") + kernelTag(esz, wide);

        withAutoreleasePool([&]() {
            id<MTLComputePipelineState> pso = dev.pipeline(kname);
            const uint32_t by = clampedBlockY(pso);
            FlipParams params = {
                src.offset, src.step[0], dst.offset, dst.step[0],
                (uint32_t)src.rows, (uint32_t)src.cols,
                flipCode <= 0 ? 1u : 0u, flipCode != 0 ? 1u : 0u
            };

            if (inplace)
            {
                const uint32_t gridRows = params.flipRows ? ((params.rows + 1u) / 2u) : params.rows;
                const uint32_t gridCols = (!params.flipRows && params.flipCols) ? ((params.cols + 1u) / 2u) : params.cols;
                id<MTLBuffer> bufs[1] = { bufferOf(dst.handle(ACCESS_RW)) };
                dispatchCompute(s, pso, bufs, 1, &params, sizeof(params),
                                grid2d(gridCols, gridRows, kBlockX, by), MTLSizeMake(kBlockX, by, 1));
            }
            else
            {
                id<MTLBuffer> bufs[2] = { bufferOf(src.handle(ACCESS_READ)), bufferOf(dst.handle(ACCESS_WRITE)) };
                dispatchCompute(s, pso, bufs, 2, &params, sizeof(params),
                                grid2d(params.cols, params.rows, kBlockX, by), MTLSizeMake(kBlockX, by, 1));
            }
        });
        try
        {
            stream.retain(inplace ? std::vector<UMat>{ dst } : std::vector<UMat>{ src, dst });
        }
        catch (...)
        {
            s.waitAllForRecovery();
            throw;
        }
        return true;
    }

    bool transpose(const UMat& src, UMat& dst, Stream& stream) CV_OVERRIDE
    {
        if (!runnable(src, dst) || src.type() != dst.type() ||
            dst.rows != src.cols || dst.cols != src.rows)
            return false;
        if (src.rows <= 0 || src.cols <= 0)
            return true;

        MetalStream& s = metalStreamOf(stream);
        MetalDevice& dev = *devs_[s.device_];
        const int esz = (int)src.elemSize();
        const bool inplace = (src.u == dst.u);
        if (inplace && src.rows != src.cols)
            return false;

        const bool wide = isAligned(src.offset, src.step[0], dst.offset, dst.step[0], elemAlign(esz));
        const std::string tag = kernelTag(esz, wide);
        const uint32_t rows = (uint32_t)src.rows;
        const uint32_t cols = (uint32_t)src.cols;

        const bool dispatched = withAutoreleasePool([&]() -> bool {
            if (inplace)
            {
                const uint32_t tile = (esz <= 8) ? 16u : 8u;
                const uint64_t numTiles = ((uint64_t)rows + tile - 1u) / tile;
                if (numTiles > kMaxGridDim)
                    return false;
                const std::string kname = cv::format("transpose_inplace%u_%s", tile, tag.c_str());
                id<MTLComputePipelineState> pso = dev.pipeline(kname);
                if (pso.maxTotalThreadsPerThreadgroup < (NSUInteger)(tile * 8u))
                    return false;
                TransposeParams params = { dst.offset, dst.step[0], dst.offset, dst.step[0], rows, cols };
                id<MTLBuffer> bufs[1] = { bufferOf(dst.handle(ACCESS_RW)) };
                dispatchCompute(s, pso, bufs, 1, &params, sizeof(params),
                                MTLSizeMake((NSUInteger)numTiles, (NSUInteger)numTiles, 1),
                                MTLSizeMake(tile, 8, 1));
            }
            else
            {
                const bool useTile32 = (esz <= 8) || (esz == 12 && dev.maxThreadgroupMemory >= 32768);
                uint32_t tile = useTile32 ? 32u : 16u;
                id<MTLComputePipelineState> pso = dev.pipeline(cv::format("transpose%u_%s", tile, tag.c_str()));
                if (pso.maxTotalThreadsPerThreadgroup < (NSUInteger)(tile * 8u))
                {
                    if (tile == 32u && esz == 12)
                    {
                        tile = 16u;
                        pso = dev.pipeline(cv::format("transpose16_%s", tag.c_str()));
                    }
                    if (pso.maxTotalThreadsPerThreadgroup < (NSUInteger)(tile * 8u))
                        return false;
                }
                TransposeParams params = { src.offset, src.step[0], dst.offset, dst.step[0], rows, cols };
                id<MTLBuffer> bufs[2] = { bufferOf(src.handle(ACCESS_READ)), bufferOf(dst.handle(ACCESS_WRITE)) };
                dispatchCompute(s, pso, bufs, 2, &params, sizeof(params),
                                grid2d(cols, rows, tile, tile), MTLSizeMake(tile, 8, 1));
            }
            return true;
        });
        if (!dispatched)
            return false;
        try
        {
            stream.retain(inplace ? std::vector<UMat>{ dst } : std::vector<UMat>{ src, dst });
        }
        catch (...)
        {
            s.waitAllForRecovery();
            throw;
        }
        return true;
    }

private:
    std::vector<std::unique_ptr<MetalDevice>>& devs_;
};

void appendDevice(std::vector<std::unique_ptr<MetalDevice>>& out, id<MTLDevice> d, bool forceDiscrete)
{
    if (!d)
        return;
    std::unique_ptr<MetalDevice> md(new MetalDevice());
    md->device = d;
    NSString* devName = d.name;
    const char* nameUtf8 = devName ? [devName UTF8String] : nullptr;
    md->description = nameUtf8 ? nameUtf8 : "Apple Metal GPU";

    if (@available(macOS 10.14, iOS 12.0, tvOS 12.0, *))
        md->maxBufferLength = (uint64_t)d.maxBufferLength;
    if (@available(macOS 10.13, iOS 11.0, tvOS 11.0, *))
        md->maxThreadgroupMemory = (size_t)d.maxThreadgroupMemoryLength;
    else
        md->maxThreadgroupMemory = 16384;

    bool unified = false;
    if (@available(macOS 10.15, iOS 13.0, tvOS 13.0, *))
        unified = (d.hasUnifiedMemory == YES);
#if TARGET_OS_OSX
    else
        unified = (d.isLowPower == YES);
#else
    else
        unified = true;
#endif
#if TARGET_OS_OSX || (defined(TARGET_OS_MACCATALYST) && TARGET_OS_MACCATALYST)
    uint64_t workingSet = 0;
    if (@available(macOS 10.12, macCatalyst 13.0, *))
        workingSet = (uint64_t)d.recommendedMaxWorkingSetSize;
    md->pool.maxCachedBytes = workingSet > 0 ? (size_t)(workingSet / 4) : (256ull << 20);
#else
    md->pool.maxCachedBytes = (size_t)(32ull << 20);
#endif
    md->shared = forceDiscrete ? false : unified;
    md->stagingPool.maxCachedBytes = md->shared ? 0 : (64ull << 20);
    out.push_back(std::move(md));
}

class MetalBackend CV_FINAL : public Backend
{
public:
    explicit MetalBackend(bool forceDiscrete = false)
        : core_(devs_), name_(forceDiscrete ? "metal_discrete_test" : "metal")
    {
        withAutoreleasePool([&]() {
#if TARGET_OS_OSX
            id<MTLDevice> defaultDev = MTLCreateSystemDefaultDevice();
            NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
            if (defaultDev)
                appendDevice(devs_, defaultDev, forceDiscrete);
            for (id<MTLDevice> d in all)
            {
                bool sameAsDefault = false;
                if (defaultDev)
                {
                    if (@available(macOS 10.13, *))
                        sameAsDefault = (d.registryID == defaultDev.registryID);
                    else
                        sameAsDefault = ([d isEqual:defaultDev] == YES);
                }
                if (sameAsDefault)
                    continue;
                appendDevice(devs_, d, forceDiscrete);
            }
#else
            appendDevice(devs_, MTLCreateSystemDefaultDevice(), forceDiscrete);
#endif
        });
    }

    String name() const CV_OVERRIDE { return name_; }
    int deviceCount() const CV_OVERRIDE { return (int)devs_.size(); }
    String deviceDescription(int device) const CV_OVERRIDE
    {
        CV_Assert(device >= 0 && device < (int)devs_.size());
        return devs_[device]->description;
    }

    void* allocate(int device, size_t size) CV_OVERRIDE
    {
        CV_Assert(device >= 0 && device < (int)devs_.size());
        MetalDevice& d = *devs_[device];
        if (size == 0 || (d.maxBufferLength > 0 && size > d.maxBufferLength))
            return 0;

        return withAutoreleasePool([&]() -> void* {
            id<MTLBuffer> buf = d.pool.acquire(size);
            if (!buf)
            {
                const MTLResourceOptions opts = d.shared
                    ? MTLResourceStorageModeShared
                    : MTLResourceStorageModePrivate;
                buf = [d.device newBufferWithLength:size options:opts];
                if (!buf)
                {
                    d.pool.clear();
                    d.stagingPool.clear();
                    buf = [d.device newBufferWithLength:size options:opts];
                }
            }
            if (!buf)
                return 0;
            return (__bridge_retained void*)buf;
        });
    }

    void deallocate(int device, void* handle) CV_OVERRIDE
    {
        if (!handle)
            return;
        CV_Assert(device >= 0 && device < (int)devs_.size());
        @autoreleasepool
        {
            id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle;
            devs_[device]->pool.release(buf);
        }
    }

    void* hostAddress(int device, void* handle) CV_OVERRIDE
    {
        if (!handle)
            return 0;
        CV_Assert(device >= 0 && device < (int)devs_.size());
        MetalDevice& d = *devs_[device];
        if (!d.shared)
            return 0;
        return [(__bridge id<MTLBuffer>)handle contents];
    }

    void copy(int device, CopyKind kind, DeviceRef dst, size_t dstStep,
              DeviceRef src, size_t srcStep, size_t widthBytes, size_t rows,
              Stream& stream) CV_OVERRIDE
    {
        if (widthBytes == 0 || rows == 0)
            return;
        CV_Assert(device >= 0 && device < (int)devs_.size());
        MetalDevice& d = *devs_[device];
        MetalStream& s = metalStreamOf(stream);
        CV_Assert(s.device_ == device);

        withAutoreleasePool([&]() {
            if (kind == COPY_DEVICE_TO_DEVICE)
            {
                id<MTLBuffer> srcBuf = bufferOf(src.handle);
                id<MTLBuffer> dstBuf = bufferOf(dst.handle);
                if (srcBuf == dstBuf && src.offset == dst.offset && (rows == 1 || srcStep == dstStep))
                    return;
                id<MTLCommandBuffer> cb = s.newCommandBuffer();
                encodeBufferCopy2d(d, cb, srcBuf, src.offset, srcStep,
                                   dstBuf, dst.offset, dstStep, widthBytes, rows);
                s.commit(cb);
                return;
            }

            if (widthBytes > SIZE_MAX / rows || rows > UINT32_MAX)
                CV_Error(Error::StsNoMem, "accel(metal): staging buffer size overflow");
            const size_t total = widthBytes * rows;
            if (d.maxBufferLength > 0 && total > d.maxBufferLength)
                CV_Error(Error::StsNoMem, "accel(metal): staging transfer exceeds maxBufferLength");

            // Fast unified-memory path when host copy is invoked directly on a shared buffer.
            if (d.shared)
            {
                s.synchronize();
                uchar* dp = (kind == COPY_HOST_TO_DEVICE)
                    ? ((uchar*)[bufferOf(dst.handle) contents] + dst.offset)
                    : ((uchar*)dst.handle + dst.offset);
                const uchar* sp = (kind == COPY_HOST_TO_DEVICE)
                    ? ((const uchar*)src.handle + src.offset)
                    : ((const uchar*)[bufferOf(src.handle) contents] + src.offset);
                if (rows == 1 || (srcStep == widthBytes && dstStep == widthBytes))
                    std::memcpy(dp, sp, total);
                else
                    for (size_t r = 0; r < rows; r++)
                        std::memcpy(dp + r * dstStep, sp + r * srcStep, widthBytes);
                return;
            }

            id<MTLBuffer> stage = d.stagingPool.acquire(total);
            if (!stage)
            {
                stage = [d.device newBufferWithLength:total options:MTLResourceStorageModeShared];
                if (!stage)
                {
                    d.pool.clear();
                    d.stagingPool.clear();
                    stage = [d.device newBufferWithLength:total options:MTLResourceStorageModeShared];
                }
            }
            if (!stage)
                CV_Error_(Error::StsNoMem,
                          ("accel(metal): staging allocation failed (%llu bytes)",
                           (unsigned long long)total));

            bool committed = false;
            bool synced = false;
            try
            {
                if (kind == COPY_HOST_TO_DEVICE)
                {
                    uchar* stagePtr = (uchar*)[stage contents];
                    const uchar* hsrc = (const uchar*)src.handle + src.offset;
                    if (rows == 1 || srcStep == widthBytes)
                        std::memcpy(stagePtr, hsrc, total);
                    else
                        for (size_t r = 0; r < rows; r++)
                            std::memcpy(stagePtr + r * widthBytes, hsrc + r * srcStep, widthBytes);

                    id<MTLCommandBuffer> cb = s.newCommandBuffer();
                    encodeBufferCopy2d(d, cb, stage, 0, widthBytes,
                                       bufferOf(dst.handle), dst.offset, dstStep, widthBytes, rows);
                    s.commit(cb);
                    committed = true;
                    s.synchronize();
                    synced = true;
                }
                else
                {
                    id<MTLCommandBuffer> cb = s.newCommandBuffer();
                    encodeBufferCopy2d(d, cb, bufferOf(src.handle), src.offset, srcStep,
                                       stage, 0, widthBytes, widthBytes, rows);
                    s.commit(cb);
                    committed = true;
                    s.synchronize();
                    synced = true;

                    const uchar* stagePtr = (const uchar*)[stage contents];
                    uchar* hdst = (uchar*)dst.handle + dst.offset;
                    if (rows == 1 || dstStep == widthBytes)
                        std::memcpy(hdst, stagePtr, total);
                    else
                        for (size_t r = 0; r < rows; r++)
                            std::memcpy(hdst + r * dstStep, stagePtr + r * widthBytes, widthBytes);
                }
            }
            catch (...)
            {
                // Only recycle stage if no in-flight GPU command buffer may still access it.
                if (!committed || synced)
                    d.stagingPool.release(stage);
                throw;
            }
            d.stagingPool.release(stage);
        });
    }

    Ptr<Stream> createStream(int device) CV_OVERRIDE
    {
        CV_Assert(device >= 0 && device < (int)devs_.size());
        return makePtr<MetalStream>(device, devs_[device]->device);
    }

    Ops* ops(const char* module) CV_OVERRIDE
    {
        return (module && std::strcmp(module, "core") == 0) ? &core_ : 0;
    }

private:
    std::vector<std::unique_ptr<MetalDevice>> devs_;
    MetalCoreOps core_;
    String name_;
};

} // namespace

Ptr<Backend> createMetalBackend()
{
    Ptr<MetalBackend> b = makePtr<MetalBackend>(false);
    if (b->deviceCount() <= 0)
        return Ptr<Backend>();
    return b;
}

Ptr<Backend> createDiscreteBackendForTest()
{
    Ptr<MetalBackend> b = makePtr<MetalBackend>(true);
    return b->deviceCount() > 0 ? Ptr<Backend>(b) : Ptr<Backend>();
}

}}} // namespace cv::accel::metal_impl

#endif // HAVE_METAL
