// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include "opencv2/core/private/accel_backend.hpp"
#include "opencv2/core/utils/configuration.private.hpp"

// the emulated devices run their work on threads
#if !defined(OPENCV_DISABLE_THREAD_SUPPORT)

#ifdef HAVE_METAL
#include "../src/accel/accel_impl.hpp"
#include <limits>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

namespace opencv_test { namespace {

/* "emu", a test backend with three devices:
   emu:0  a discrete GPU: its memory sits at addresses the CPU cannot use, so OpenCV must copy;
   emu:1  memory the CPU addresses: device addresses are host addresses;
   emu:2  a second discrete GPU, for transfers between devices.
   Each stream runs its work on its own thread, after an optional delay, so a missing wait shows
   up as wrong data. Work on freed memory or on another device's memory is counted as a violation. */
enum { EMU_DISCRETE = 0, EMU_SHARED = 1, EMU_DISCRETE2 = 2, EMU_DEVICES = 3 };

class EmuEvent CV_FINAL : public accel::Event
{
public:
    bool query() CV_OVERRIDE
    {
        std::lock_guard<std::mutex> lock(m_);
        if (done_ && !error_.empty())
            CV_Error(Error::StsError, error_);
        return done_;
    }
    void wait() CV_OVERRIDE
    {
        waitQuiet();
        std::lock_guard<std::mutex> lock(m_);
        if (!error_.empty())
            CV_Error(Error::StsError, error_);
    }
    void waitQuiet()
    {
        std::unique_lock<std::mutex> lock(m_);
        cond_.wait(lock, [this] { return done_; });
    }
    void complete(const std::string& error)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            done_ = true;
            error_ = error;
        }
        cond_.notify_all();
    }
private:
    std::mutex m_;
    std::condition_variable cond_;
    bool done_ = false;
    std::string error_;
};

class EmuStream CV_FINAL : public accel::Stream
{
public:
    EmuStream(int device, const std::atomic<int>& delayUs)
        : device_(device), delayUs_(delayUs), stop_(false), worker_([this] { loop(); }) {}
    ~EmuStream()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        worker_.join();     // after the queued work
    }

    void enqueue(std::function<void()> task)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            queue_.push_back(std::move(task));
        }
        wake_.notify_all();
    }

    Ptr<accel::Event> record() CV_OVERRIDE
    {
        Ptr<EmuEvent> e = makePtr<EmuEvent>();
        enqueue([this, e] { e->complete(error()); });
        return e;
    }

    void synchronize() CV_OVERRIDE { record()->wait(); }

    //! from a task: the device failed; like CUDA's sticky errors, every later event reports it
    void fail(const std::string& message)
    {
        std::lock_guard<std::mutex> lock(m_);
        error_ = message;
    }
    void clearError()
    {
        std::lock_guard<std::mutex> lock(m_);
        error_.clear();
    }

    const int device_;

private:
    std::string error()
    {
        std::lock_guard<std::mutex> lock(m_);
        return error_;
    }

    void loop()
    {
        for (;;)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (queue_.empty())
                    return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            const int delay = delayUs_.load();
            if (delay > 0)
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
            task();
        }
    }

    const std::atomic<int>& delayUs_;   // EmuBackend::delayUs
    std::mutex m_;
    std::condition_variable wake_;
    std::deque<std::function<void()> > queue_;
    bool stop_;
    std::string error_;
    std::thread worker_;    // last: starts once everything above exists
};

EmuStream& emuStreamOf(accel::Stream& s)
{
    EmuStream* e = dynamic_cast<EmuStream*>(&s);
    CV_Assert(e);
    return *e;
}

class EmuBackend;

class EmuCoreOps CV_FINAL : public accel::CoreOps
{
public:
    explicit EmuCoreOps(EmuBackend* b) : b_(b) {}
    bool flip(const UMat& src, UMat& dst, int flipCode, accel::Stream& stream) CV_OVERRIDE;
    bool transpose(const UMat& src, UMat& dst, accel::Stream& stream) CV_OVERRIDE;
private:
    //! false for what the emulated devices decline: doubles, Mat views alive, overlapping views
    bool runnable(const UMat& src, const UMat& dst);
    //! queues fn(srcBytes, dstBytes) on @p stream, then keeps the arguments alive as backends do
    void launch(const UMat& src, UMat& dst, accel::Stream& stream,
                const std::function<void(const uchar*, uchar*)>& fn);

    EmuBackend* b_;
};

class EmuBackend CV_FINAL : public accel::Backend
{
public:
    EmuBackend() : core_(this), nextFake_((uintptr_t)0xDE << (sizeof(uintptr_t) * 8 - 8))
    {
        for (int i = 0; i < EMU_DEVICES; i++)
        {
            opsRun_[i] = 0;
            live_[i] = 0;
        }
    }

    String name() const CV_OVERRIDE { return "emu"; }
    int deviceCount() const CV_OVERRIDE { return EMU_DEVICES; }
    String deviceDescription(int d) const CV_OVERRIDE
    {
        static const char* const names[] = { "emulated discrete GPU",
                                             "emulated memory the CPU addresses",
                                             "emulated second discrete GPU" };
        return names[d];
    }

    void* allocate(int d, size_t size) CV_OVERRIDE
    {
        std::lock_guard<std::mutex> lock(mem_);
        Block* b = new Block();
        b->device = d;
        b->size = size;
        b->storage.resize(size);
        b->base = b->storage.data();
        if (d == EMU_SHARED)
            b->addr = (uintptr_t)b->base;   // the CPU and the device use the same address
        else
        {
            b->addr = nextFake_;            // an address the CPU cannot use
            nextFake_ += ((size >> 12) + 2) << 12;
        }
        blocks_[b->addr] = b;
        live_[d]++;
        return (void*)b->addr;
    }

    void deallocate(int d, void* handle) CV_OVERRIDE
    {
        std::lock_guard<std::mutex> lock(mem_);
        std::map<uintptr_t, Block*>::iterator it = blocks_.find((uintptr_t)handle);
        if (it == blocks_.end() || it->second->device != d)
        {
            violations_++;
            return;
        }
        live_[d]--;
        delete it->second;
        blocks_.erase(it);
    }

    void* hostAddress(int d, void* handle) CV_OVERRIDE
    {
        return d == EMU_SHARED ? handle : 0;
    }

    void copy(int d, accel::CopyKind kind, accel::DeviceRef dst, size_t dstStep,
              accel::DeviceRef src, size_t srcStep, size_t w, size_t rows, accel::Stream& stream) CV_OVERRIDE
    {
        EmuStream& s = emuStreamOf(stream);
        CV_Assert(s.device_ == d);
        (kind == accel::COPY_HOST_TO_DEVICE ? h2d_ : kind == accel::COPY_DEVICE_TO_HOST ? d2h_ : d2d_) += w * rows;
        // this backend's handles are addresses of its own making, so the offset folds into them
        const uintptr_t da = (uintptr_t)dst.handle + dst.offset;
        const uintptr_t sa = (uintptr_t)src.handle + src.offset;
        s.enqueue([this, d, kind, da, dstStep, sa, srcStep, w, rows] {
            std::lock_guard<std::mutex> lock(mem_);
            const uchar* sp = kind == accel::COPY_HOST_TO_DEVICE ? (const uchar*)sa : deviceBytes(d, sa, srcStep, w, rows);
            uchar* dp = kind == accel::COPY_DEVICE_TO_HOST ? (uchar*)da : deviceBytes(d, da, dstStep, w, rows);
            if (sp && dp)
                for (size_t r = 0; r < rows; r++)
                    memcpy(dp + r * dstStep, sp + r * srcStep, w);
        });
        if (kind != accel::COPY_DEVICE_TO_DEVICE)
            s.synchronize();    // copies to and from the host finish before returning
    }

    Ptr<accel::Stream> createStream(int d) CV_OVERRIDE
    {
        Ptr<EmuStream> s = makePtr<EmuStream>(d, delayUs);
        std::lock_guard<std::mutex> lock(mem_);
        streams_.push_back(std::weak_ptr<EmuStream>(s));
        streamsCreated_++;
        return s;
    }

    accel::Ops* ops(const char* module) CV_OVERRIDE
    {
        return strcmp(module, "core") == 0 ? &core_ : 0;
    }

    //! the bytes of [addr, addr + (rows-1)*step + width) in @p d's memory; NULL (a violation) if not there
    uchar* deviceBytes(int d, uintptr_t addr, size_t step, size_t width, size_t rows)
    {
        Block* b = find(addr, rows > 0 ? (rows - 1) * step + width : 0);
        if (!b || b->device != d)
        {
            violations_++;
            return 0;
        }
        return b->base + (addr - b->addr);
    }

    void reset()
    {
        delayUs = 0;
        throwNext = false;
        failNextAsync = false;
        violations_ = 0;
        resetCounters();
        clearErrors();
    }

    void resetCounters()
    {
        h2d_ = 0;
        d2h_ = 0;
        d2d_ = 0;
        for (int i = 0; i < EMU_DEVICES; i++)
            opsRun_[i] = 0;
    }

    //! bytes moved between host and device memory
    uint64 transferred() const { return h2d_.load() + d2h_.load(); }

    void clearErrors()
    {
        std::lock_guard<std::mutex> lock(mem_);
        for (size_t i = 0; i < streams_.size(); i++)
        {
            std::shared_ptr<EmuStream> s = streams_[i].lock();
            if (s)
                s->clearError();
        }
    }

    int live(int d)
    {
        std::lock_guard<std::mutex> lock(mem_);
        return live_[d];
    }

    std::atomic<int> delayUs{0};               // each stream waits this long before every task
    std::atomic<bool> throwNext{false};        // the next operation throws
    std::atomic<bool> failNextAsync{false};    // the next operation fails on the device, later
    std::atomic<int> violations_{0};
    std::atomic<int> streamsCreated_{0};
    std::atomic<uint64> h2d_{0}, d2h_{0}, d2d_{0};
    std::atomic<int> opsRun_[EMU_DEVICES];
    std::mutex mem_;    // held by every task while it touches device memory

private:
    struct Block
    {
        Block() : device(0), addr(0), size(0), base(0) {}
        int device;
        uintptr_t addr;
        size_t size;
        uchar* base;
        std::vector<uchar> storage;
    };

    Block* find(uintptr_t addr, size_t len)
    {
        std::map<uintptr_t, Block*>::iterator it = blocks_.upper_bound(addr);
        if (it == blocks_.begin())
            return 0;
        --it;
        Block* b = it->second;
        return (addr >= b->addr && addr + len <= b->addr + b->size) ? b : 0;
    }

    EmuCoreOps core_;
    std::map<uintptr_t, Block*> blocks_;
    uintptr_t nextFake_;
    int live_[EMU_DEVICES];
    std::vector<std::weak_ptr<EmuStream> > streams_;
};

bool EmuCoreOps::runnable(const UMat& src, const UMat& dst)
{
    if (src.depth() == CV_64F)
        return false;   // the emulated devices have no doubles: the CPU runs these calls
    if (b_->throwNext.exchange(false))
        CV_Error(Error::StsError, "emu: the operation failed");
    return src.dims == 2 && src.u->refcount == 0 && dst.u->refcount == 0 &&
           (src.u != dst.u || src.offset == dst.offset);
}

void EmuCoreOps::launch(const UMat& src, UMat& dst, accel::Stream& stream,
                        const std::function<void(const uchar*, uchar*)>& fn)
{
    EmuStream* s = &emuStreamOf(stream);
    b_->opsRun_[s->device_]++;
    const uintptr_t sa = (uintptr_t)src.handle(ACCESS_READ) + src.offset;
    const uintptr_t da = (uintptr_t)dst.handle(ACCESS_WRITE) + dst.offset;
    const size_t ss = src.step[0], ds = dst.step[0];
    const size_t sw = src.cols * src.elemSize(), dw = dst.cols * dst.elemSize();
    const int srows = src.rows, drows = dst.rows;
    const bool fail = b_->failNextAsync.exchange(false);
    EmuBackend* b = b_;
    s->enqueue([=] {
        if (fail)
        {
            s->fail("emu: the operation failed on the device");
            return;
        }
        std::lock_guard<std::mutex> lock(b->mem_);
        const uchar* sp = b->deviceBytes(s->device_, sa, ss, sw, srows);
        uchar* dp = b->deviceBytes(s->device_, da, ds, dw, drows);
        if (sp && dp)
            fn(sp, dp);
    });
    stream.retain({ src, dst });
}

bool EmuCoreOps::flip(const UMat& src, UMat& dst, int flipCode, accel::Stream& stream)
{
    if (!runnable(src, dst))
        return false;
    const size_t ss = src.step[0], ds = dst.step[0], esz = src.elemSize();
    const int rows = src.rows, cols = src.cols;
    launch(src, dst, stream, [=](const uchar* sp, uchar* dp) {
        // through a copy of the source, which makes an in-place call work too
        std::vector<uchar> tmp((size_t)rows * cols * esz);
        for (int y = 0; y < rows; y++)
            memcpy(&tmp[(size_t)y * cols * esz], sp + y * ss, cols * esz);
        const bool flipRows = flipCode <= 0, flipCols = flipCode != 0;
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                memcpy(dp + y * ds + x * esz,
                       &tmp[((size_t)(flipRows ? rows - 1 - y : y) * cols + (flipCols ? cols - 1 - x : x)) * esz], esz);
    });
    return true;
}

bool EmuCoreOps::transpose(const UMat& src, UMat& dst, accel::Stream& stream)
{
    if (!runnable(src, dst))
        return false;
    const size_t ss = src.step[0], ds = dst.step[0], esz = src.elemSize();
    const int rows = src.rows, cols = src.cols;
    launch(src, dst, stream, [=](const uchar* sp, uchar* dp) {
        std::vector<uchar> tmp((size_t)rows * cols * esz);
        for (int y = 0; y < rows; y++)
            memcpy(&tmp[(size_t)y * cols * esz], sp + y * ss, cols * esz);
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                memcpy(dp + x * ds + y * esz, &tmp[((size_t)y * cols + x) * esz], esz);
    });
    return true;
}

// registered once: backends stay registered for the life of the process
EmuBackend& emu()
{
    static EmuBackend* const backend = [] {
        Ptr<EmuBackend> b = makePtr<EmuBackend>();
        accel::registerBackend(b);
        return b.get();
    }();
    return *backend;
}

accel::Device emuDevice(int i)
{
    emu();
    return accel::Device::find(cv::format("emu:%d", i));
}

Mat toHost(const UMat& u)
{
    Mat m;
    u.copyTo(m);
    return m;
}

Mat randomMat(Size size, int type)
{
    Mat m(size, type);
    randu(m, 0, 255);
    return m;
}

class Core_Accel : public testing::Test
{
protected:
    void SetUp() CV_OVERRIDE
    {
        if (sizeof(void*) < 8)
            throw SkipTestException("the emulator needs 64-bit addresses");
        emu().reset();
    }
    void TearDown() CV_OVERRIDE
    {
        if (sizeof(void*) < 8)
            return;
        emu().delayUs = 0;
        for (int i = 0; i < EMU_DEVICES; i++)
            accel::synchronize(emuDevice(i));
        EXPECT_EQ(0, emu().violations_.load());
    }
};

TEST_F(Core_Accel, devices)
{
    const accel::Device d0 = emuDevice(EMU_DISCRETE), d1 = emuDevice(EMU_SHARED);
    ASSERT_FALSE(d0.empty());
    ASSERT_FALSE(d1.empty());
    EXPECT_EQ("emu:1", d1.name());
    EXPECT_EQ("emu", d1.backend());
    EXPECT_EQ(1, d1.index());
    EXPECT_EQ("emulated memory the CPU addresses", d1.description());
    EXPECT_EQ(d0, accel::Device::find("emu"));
    EXPECT_TRUE(accel::Device::find("emu:7").empty());
    EXPECT_TRUE(accel::Device::find("emu:x").empty());
    EXPECT_TRUE(accel::Device::find("nonexistent").empty());
    EXPECT_EQ("cpu", accel::Device().name());

    EXPECT_TRUE(d0.ops<accel::CoreOps>("core") != NULL);
    EXPECT_TRUE(d0.ops<accel::CoreOps>("imgproc") == NULL);
    EXPECT_TRUE(accel::Device().ops<accel::CoreOps>("core") == NULL);

    int found = 0;
    std::vector<accel::Device> all = accel::Device::enumerate();
    for (size_t i = 0; i < all.size(); i++)
        found += all[i].backend() == "emu";
    EXPECT_EQ(EMU_DEVICES, found);
}

TEST_F(Core_Accel, create_on_places_the_data)
{
    const accel::Device d0 = emuDevice(EMU_DISCRETE), d2 = emuDevice(EMU_DISCRETE2);
    UMat u;
    u.createOn(d0, Size(16, 8), CV_8UC3);
    EXPECT_EQ(d0, accel::getDevice(u));
    EXPECT_EQ(Size(16, 8), u.size());
    EXPECT_EQ(CV_8UC3, u.type());
    const UMatData* first = u.u;
    u.createOn(d0, MatShape({8, 16}), CV_8UC3);
    EXPECT_EQ(first, u.u) << "the same shape and type on the same device keep the buffer";
    u.createOn(d2, Size(16, 8), CV_8UC3);
    EXPECT_EQ(d2, accel::getDevice(u)) << "data on another device is released";
    u.createOn(accel::Device(), Size(16, 8), CV_8UC3);
    EXPECT_TRUE(accel::getDevice(u).empty());
    EXPECT_EQ(Size(16, 8), u.size());

    UMat nd;
    nd.createOn(d0, MatShape({3, 4, 5}), CV_32FC1);
    EXPECT_EQ(3, nd.dims);
    EXPECT_EQ(MatShape({3, 4, 5}), nd.shape());
    EXPECT_EQ(d0, accel::getDevice(nd));
}

TEST_F(Core_Accel, upload_and_read_back_on_every_device)
{
    const Mat src = randomMat(Size(53, 37), CV_8UC3);
    const uint64 bytes = src.total() * src.elemSize();
    for (int d = 0; d < EMU_DEVICES; d++)
    {
        emu().resetCounters();
        UMat u = src.upload(emuDevice(d));
        EXPECT_EQ(emuDevice(d), accel::getDevice(u));
        EXPECT_EQ(0, cvtest::norm(src, toHost(u), NORM_INF)) << "device " << d;
        if (d == EMU_SHARED)
            EXPECT_EQ(0u, emu().transferred()) << "the CPU uses the device's memory in place";
        else
        {
            EXPECT_EQ(bytes, emu().h2d_.load());
            EXPECT_EQ(bytes, emu().d2h_.load());
        }
    }
}

TEST_F(Core_Accel, mat_upload_has_read_the_matrix_when_it_returns)
{
    Mat src = randomMat(Size(32, 16), CV_8UC1);
    const Mat expected = src.clone();
    emu().delayUs = 10000;
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    src.setTo(Scalar::all(0));
    src.release();
    EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF));
}

TEST_F(Core_Accel, umat_upload_is_shallow_on_the_same_device)
{
    const Mat src = randomMat(Size(20, 10), CV_16UC2);
    const accel::Device d0 = emuDevice(EMU_DISCRETE), d2 = emuDevice(EMU_DISCRETE2);
    UMat u = src.upload(d0);
    EXPECT_EQ(u.u, u.upload(d0).u);

    UMat other = u.upload(d2);
    EXPECT_EQ(d2, accel::getDevice(other));
    EXPECT_NE(u.u, other.u);
    EXPECT_EQ(0, cvtest::norm(src, toHost(other), NORM_INF));

    UMat back = other.upload(accel::Device());
    EXPECT_TRUE(accel::getDevice(back).empty());
    EXPECT_EQ(0, cvtest::norm(src, toHost(back), NORM_INF));
    EXPECT_EQ(back.u, back.upload(accel::Device()).u);
}

TEST_F(Core_Accel, flip_runs_on_the_device_of_its_input)
{
    const Mat src = randomMat(Size(31, 17), CV_8UC3);
    for (int d = 0; d < EMU_DEVICES; d++)
    {
        for (int code = -1; code <= 1; code++)
        {
            UMat u = src.upload(emuDevice(d)), dst;
            emu().resetCounters();
            cv::flip(u, dst, code);
            EXPECT_EQ(1, emu().opsRun_[d].load());
            EXPECT_EQ(0u, emu().transferred());
            EXPECT_EQ(emuDevice(d), accel::getDevice(dst)) << "the output is created where the call ran";
            Mat expected;
            cv::flip(src, expected, code);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << "device " << d << ", code " << code;
        }
    }
}

TEST_F(Core_Accel, transpose_runs_on_the_device)
{
    const Mat src = randomMat(Size(29, 13), CV_32FC2);
    for (int d = 0; d < EMU_DEVICES; d++)
    {
        UMat u = src.upload(emuDevice(d)), dst;
        emu().resetCounters();
        cv::transpose(u, dst);
        EXPECT_EQ(1, emu().opsRun_[d].load());
        EXPECT_EQ(emuDevice(d), accel::getDevice(dst));
        EXPECT_EQ(Size(13, 29), dst.size());
        EXPECT_EQ(0, cvtest::norm(src.t(), toHost(dst), NORM_INF)) << "device " << d;
    }
}

TEST_F(Core_Accel, declined_call_runs_on_the_cpu_and_its_output_stays_on_the_device)
{
    const Mat src = randomMat(Size(20, 10), CV_64FC1);  // the emulator declines doubles
    UMat u = src.upload(emuDevice(EMU_DISCRETE)), dst;
    emu().resetCounters();
    cv::flip(u, dst, 1);
    EXPECT_EQ(0, emu().opsRun_[EMU_DISCRETE].load());
    EXPECT_EQ(emuDevice(EMU_DISCRETE), accel::getDevice(dst));
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_F(Core_Accel, cpu_fallback_does_not_upload_its_input_again)
{
    const Mat src = randomMat(Size(20, 10), CV_64FC1);
    const uint64 bytes = src.total() * src.elemSize();
    UMat u = src.upload(emuDevice(EMU_DISCRETE)), dst;
    emu().resetCounters();
    cv::flip(u, dst, 0);
    EXPECT_EQ(bytes, emu().d2h_.load()) << "the input is downloaded once";
    EXPECT_EQ(bytes, emu().h2d_.load()) << "only the output is uploaded; a new output is not downloaded";
}

TEST_F(Core_Accel, cpu_uses_memory_it_addresses_in_place)
{
    const Mat src = randomMat(Size(16, 8), CV_64FC1);
    UMat u = src.upload(emuDevice(EMU_SHARED));
    emu().resetCounters();
    {
        Mat view = u.getMat(ACCESS_READ);
        EXPECT_EQ((uchar*)u.u->handle + u.offset, view.data) << "the CPU reads the device's own bytes";
    }
    UMat dst;
    cv::flip(u, dst, 1);    // declined: the CPU runs it, on the same memory
    EXPECT_EQ(0u, emu().transferred());
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_F(Core_Accel, in_place_calls_run_on_the_device)
{
    const int devices[] = { EMU_DISCRETE, EMU_SHARED };
    for (int i = 0; i < 2; i++)
    {
        const int d = devices[i];
        const Mat rect = randomMat(Size(9, 6), CV_8UC3), square = randomMat(Size(7, 7), CV_16UC1);
        UMat u = rect.upload(emuDevice(d));
        emu().resetCounters();
        cv::flip(u, u, 1);
        cv::flip(u, u, -1);
        Mat expected;
        cv::flip(rect, expected, 0);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF)) << "device " << d;

        UMat v = square.upload(emuDevice(d));
        cv::transpose(v, v);
        EXPECT_EQ(0, cvtest::norm(square.t(), toHost(v), NORM_INF)) << "device " << d;

        cv::transpose(u, u);    // a new buffer: the shape changes
        EXPECT_EQ(Size(6, 9), u.size());
        EXPECT_EQ(emuDevice(d), accel::getDevice(u));
        EXPECT_EQ(0, cvtest::norm(expected.t(), toHost(u), NORM_INF)) << "device " << d;
        EXPECT_EQ(4, emu().opsRun_[d].load());
    }
}

TEST_F(Core_Accel, declined_in_place_calls_run_on_the_cpu)
{
    const Mat src = randomMat(Size(9, 4), CV_64FC1);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    cv::flip(u, u, -1);
    cv::transpose(u, u);
    EXPECT_EQ(0, emu().opsRun_[EMU_DISCRETE].load());
    EXPECT_EQ(emuDevice(EMU_DISCRETE), accel::getDevice(u));
    Mat expected;
    cv::flip(src, expected, -1);
    EXPECT_EQ(0, cvtest::norm(expected.t(), toHost(u), NORM_INF));
}

TEST_F(Core_Accel, output_on_another_device_moves_to_the_input)
{
    const Mat src = randomMat(Size(10, 6), CV_16UC1);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    UMat dst = Mat(Mat::zeros(6, 10, CV_16UC1)).upload(emuDevice(EMU_SHARED));
    cv::flip(u, dst, 1);
    EXPECT_EQ(emuDevice(EMU_DISCRETE), accel::getDevice(dst));
    EXPECT_EQ(1, emu().opsRun_[EMU_DISCRETE].load());
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_F(Core_Accel, region_output_on_the_device_is_written_in_place)
{
    const Mat src = randomMat(Size(8, 6), CV_8UC2);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    UMat big = Mat(Mat::zeros(20, 20, CV_8UC2)).upload(emuDevice(EMU_DISCRETE));
    cv::flip(u, big(Rect(4, 5, 8, 6)), 1);
    EXPECT_EQ(1, emu().opsRun_[EMU_DISCRETE].load());
    EXPECT_EQ(emuDevice(EMU_DISCRETE), accel::getDevice(big));
    Mat expected = Mat::zeros(20, 20, CV_8UC2), flipped;
    cv::flip(src, flipped, 1);
    flipped.copyTo(expected(Rect(4, 5, 8, 6)));
    EXPECT_EQ(0, cvtest::norm(expected, toHost(big), NORM_INF));
}

TEST_F(Core_Accel, region_output_elsewhere_stays_where_it_is)
{
    const Mat src = randomMat(Size(8, 6), CV_8UC1);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    UMat onShared = Mat(Mat::zeros(10, 12, CV_8UC1)).upload(emuDevice(EMU_SHARED));
    UMat onHost;
    Mat(Mat::zeros(10, 12, CV_8UC1)).copyTo(onHost);
    UMat bigs[] = { onShared, onHost };
    for (int i = 0; i < 2; i++)
    {
        const accel::Device where = accel::getDevice(bigs[i]);
        cv::flip(u, bigs[i](Rect(2, 3, 8, 6)), 0);
        UMat roi = bigs[i](Rect(1, 1, 8, 6));
        cv::flip(u, roi, 1);
        EXPECT_EQ(where, accel::getDevice(bigs[i])) << "a region cannot move";
        EXPECT_EQ(where, accel::getDevice(roi));
        Mat expected = Mat::zeros(10, 12, CV_8UC1);
        cv::flip(src, expected(Rect(2, 3, 8, 6)), 0);
        cv::flip(src, expected(Rect(1, 1, 8, 6)), 1);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(bigs[i]), NORM_INF)) << i;
    }
    EXPECT_EQ(0, emu().opsRun_[EMU_DISCRETE].load());
}

TEST_F(Core_Accel, transpose_into_another_region_of_the_same_buffer)
{
    Mat expected = randomMat(Size(10, 10), CV_8UC1);
    UMat big = expected.upload(emuDevice(EMU_DISCRETE));
    UMat roi = big(Rect(5, 5, 2, 3));
    cv::transpose(big(Rect(0, 0, 3, 2)), roi);
    cv::transpose(big(Rect(0, 4, 3, 2)), big(Rect(7, 0, 2, 3)));
    cv::transpose(expected(Rect(0, 0, 3, 2)), expected(Rect(5, 5, 2, 3)));
    cv::transpose(expected(Rect(0, 4, 3, 2)), expected(Rect(7, 0, 2, 3)));
    EXPECT_EQ(big.u, roi.u) << "the region is written in place";
    EXPECT_EQ(emuDevice(EMU_DISCRETE), accel::getDevice(big));
    EXPECT_EQ(0, cvtest::norm(expected, toHost(big), NORM_INF));
}

TEST_F(Core_Accel, mat_output_is_written_by_the_cpu)
{
    const Mat src = randomMat(Size(11, 7), CV_32FC1);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    Mat dst;
    cv::flip(u, dst, -1);
    Mat expected;
    cv::flip(src, expected, -1);
    EXPECT_EQ(0, cvtest::norm(expected, dst, NORM_INF));
}

TEST_F(Core_Accel, cpu_waits_for_the_work_of_its_thread)
{
    const Mat src = randomMat(Size(40, 30), CV_8UC4);
    Mat expected;
    cv::flip(src, expected, 1);
    for (int d = 0; d < 2; d++)
    {
        UMat u = src.upload(emuDevice(d)), dst;
        emu().delayUs = 20000;
        cv::flip(u, dst, 1);
        EXPECT_EQ(0, cvtest::norm(expected, dst.getMat(ACCESS_READ), NORM_INF)) << "device " << d;
        emu().delayUs = 0;
    }
}

TEST_F(Core_Accel, cpu_write_waits_for_device_reads)
{
    const Mat src = randomMat(Size(40, 30), CV_8UC1);
    Mat expected;
    cv::flip(src, expected, 0);
    for (int d = 0; d < 2; d++)
    {
        UMat u = src.upload(emuDevice(d)), dst;
        emu().delayUs = 20000;
        cv::flip(u, dst, 0);    // reads u later, on the device
        u.setTo(Scalar(7));     // on the CPU, after that read
        emu().delayUs = 0;
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << "device " << d;
        EXPECT_EQ(0, cvtest::norm(Mat(src.size(), CV_8UC1, Scalar(7)), toHost(u), NORM_INF)) << "device " << d;
    }
}

TEST_F(Core_Accel, released_buffers_outlive_the_device_work)
{
    const Mat src = randomMat(Size(64, 48), CV_8UC1);
    const accel::Device d = emuDevice(EMU_DISCRETE);
    accel::synchronize(d);
    const int before = emu().live(EMU_DISCRETE);
    UMat dst;
    emu().delayUs = 20000;
    {
        UMat u = src.upload(d);
        cv::flip(u, dst, 1);
    }   // u is released while the flip still reads it
    EXPECT_EQ(before + 2, emu().live(EMU_DISCRETE)) << "the stream keeps u until the flip is done";
    accel::synchronize(d);
    emu().delayUs = 0;
    EXPECT_EQ(before + 1, emu().live(EMU_DISCRETE)) << "only dst is left";
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_F(Core_Accel, device_error_surfaces_when_the_cpu_waits)
{
    const accel::Device d = emuDevice(EMU_DISCRETE);
    UMat u = randomMat(Size(8, 8), CV_8UC1).upload(d), dst;
    emu().failNextAsync = true;
    cv::flip(u, dst, 1);    // queued: the failure happens later, on the device
    EXPECT_THROW(toHost(dst), cv::Exception);
    EXPECT_THROW(accel::synchronize(d), cv::Exception) << "the error is sticky";
    emu().clearErrors();
}

TEST_F(Core_Accel, operation_errors_propagate)
{
    UMat u = randomMat(Size(8, 8), CV_8UC1).upload(emuDevice(EMU_DISCRETE)), dst;
    emu().throwNext = true;
    EXPECT_THROW(cv::flip(u, dst, 1), cv::Exception);
}

TEST_F(Core_Accel, copies_between_umats)
{
    const Mat src = randomMat(Size(15, 11), CV_8UC3);
    const uint64 bytes = src.total() * src.elemSize();
    UMat a = src.upload(emuDevice(EMU_DISCRETE));

    UMat same;
    same.createOn(emuDevice(EMU_DISCRETE), src.size(), src.type());
    emu().resetCounters();
    a.copyTo(same);
    EXPECT_EQ(0u, emu().transferred()) << "within one device";
    EXPECT_EQ(bytes, emu().d2d_.load());

    UMat other;
    other.createOn(emuDevice(EMU_DISCRETE2), src.size(), src.type());
    emu().resetCounters();
    a.copyTo(other);    // through the host
    EXPECT_EQ(bytes, emu().d2h_.load());
    EXPECT_EQ(bytes, emu().h2d_.load());
    EXPECT_EQ(emuDevice(EMU_DISCRETE2), accel::getDevice(other));
    EXPECT_EQ(0, cvtest::norm(src, toHost(same), NORM_INF));
    EXPECT_EQ(0, cvtest::norm(src, toHost(other), NORM_INF));
}

TEST_F(Core_Accel, cpu_read_is_not_uploaded_back)
{
    const Mat src = randomMat(Size(16, 16), CV_8UC1);
    UMat u = src.upload(emuDevice(EMU_DISCRETE));
    emu().resetCounters();
    {
        Mat a = u.getMat(ACCESS_READ), b = u.getMat(ACCESS_READ);
        EXPECT_EQ(0, cvtest::norm(src, a, NORM_INF));
    }
    EXPECT_EQ(src.total(), emu().d2h_.load());
    EXPECT_EQ(0u, emu().h2d_.load());
    {
        Mat r = u.getMat(ACCESS_READ), w = u.getMat(ACCESS_WRITE);
        w.setTo(Scalar(3));
    }
    EXPECT_EQ(src.total(), emu().h2d_.load()) << "a write view is uploaded when the views are released";
    EXPECT_EQ(0, cvtest::norm(Mat(src.size(), CV_8UC1, Scalar(3)), toHost(u), NORM_INF));
}

TEST_F(Core_Accel, opencl_declines_device_memory)
{
    if (!cv::ocl::haveOpenCL())
        throw SkipTestException("OpenCL is not available");
    const bool prev = cv::ocl::useOpenCL();
    cv::ocl::setUseOpenCL(true);
    const Mat src = randomMat(Size(20, 10), CV_64FC1);  // declined by the emulator: the call reaches the OpenCL branch
    UMat u = src.upload(emuDevice(EMU_DISCRETE)), dst;
#ifdef HAVE_OPENCL
    EXPECT_FALSE(cv::ocl::internal::isCLBuffer(u));    // defined only in OpenCL builds
#endif
    cv::flip(u, dst, 1);
    cv::ocl::setUseOpenCL(prev);
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_F(Core_Accel, opencl_image_declines_device_memory)
{
    if (!cv::ocl::haveOpenCL())
        throw SkipTestException("OpenCL is not available");
    const bool prev = cv::ocl::useOpenCL();
    cv::ocl::setUseOpenCL(true);
    UMat u = randomMat(Size(64, 64), CV_8UC1).upload(emuDevice(EMU_DISCRETE));
    EXPECT_FALSE(cv::ocl::Image2D::canCreateAlias(u)) << "the sampler path of cv::resize";
    EXPECT_THROW(cv::ocl::Image2D image(u), cv::Exception);
    cv::ocl::setUseOpenCL(prev);
}

TEST_F(Core_Accel, each_thread_has_its_own_stream)
{
    const accel::Device d = emuDevice(EMU_DISCRETE);
    accel::Stream* mine = &d.threadStream();
    EXPECT_EQ(mine, &d.threadStream());
    EXPECT_NE(mine, &emuDevice(EMU_DISCRETE2).threadStream());
    accel::Stream* other = 0;
    std::thread([&] { other = &d.threadStream(); }).join();
    EXPECT_NE(mine, other);
    EXPECT_THROW(accel::Device().threadStream(), cv::Exception);
}

TEST_F(Core_Accel, threads_share_a_device)
{
    const accel::Device d = emuDevice(EMU_DISCRETE);
    std::vector<std::thread> threads;
    std::atomic<int> failures(0);
    for (int t = 0; t < 4; t++)
    {
        threads.push_back(std::thread([&, t] {
            try
            {
                const Mat src = randomMat(Size(17 + t, 9), CV_8UC1);
                UMat u = src.upload(d), a, b;
                for (int i = 0; i < 10; i++)
                {
                    cv::flip(u, a, i % 3 - 1);
                    cv::flip(a, b, i % 3 - 1);
                    if (cvtest::norm(src, toHost(b), NORM_INF) != 0)
                        failures++;
                }
            }
            catch (...)
            {
                failures++;
            }
        }));
    }
    for (size_t i = 0; i < threads.size(); i++)
        threads[i].join();
    EXPECT_EQ(0, failures.load());
}

TEST_F(Core_Accel, synchronize_hands_the_data_to_another_thread)
{
    const accel::Device d = emuDevice(EMU_DISCRETE);
    const Mat src = randomMat(Size(32, 24), CV_8UC1);
    UMat u = src.upload(d), dst;
    std::mutex m;
    std::condition_variable cv_;
    bool queued = false, read = false;
    std::thread producer([&] {
        emu().delayUs = 20000;
        cv::flip(u, dst, 1);
        accel::synchronize(d);      // without it, the reader's stream would not wait for this one
        emu().delayUs = 0;
        {
            std::lock_guard<std::mutex> lock(m);
            queued = true;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lock(m);
        cv_.wait(lock, [&] { return read; });   // alive until the reader is done
    });
    Mat got;
    {
        std::unique_lock<std::mutex> lock(m);
        cv_.wait(lock, [&] { return queued; });
    }
    got = toHost(dst);
    {
        std::lock_guard<std::mutex> lock(m);
        read = true;
    }
    cv_.notify_all();
    producer.join();
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, got, NORM_INF));
}

TEST_F(Core_Accel, thread_exit_finishes_its_work_and_releases_its_buffers)
{
    const accel::Device d = emuDevice(EMU_DISCRETE);
    const Mat src = randomMat(Size(32, 24), CV_8UC1);
    accel::synchronize(d);
    const int before = emu().live(EMU_DISCRETE);
    UMat result;
    std::thread([&] {
        emu().delayUs = 20000;
        UMat u = src.upload(d), dst;
        cv::flip(u, dst, 0);
        result = dst;
    }).join();
    emu().delayUs = 0;
    EXPECT_EQ(before + 1, emu().live(EMU_DISCRETE)) << "u is released once the flip is done";
    Mat expected;
    cv::flip(src, expected, 0);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(result), NORM_INF));
}

TEST_F(Core_Accel, mat_calls_are_not_affected)
{
    UMat onDevice = Mat(Mat::ones(2, 2, CV_8UC1)).upload(emuDevice(EMU_DISCRETE));
    const Mat src = randomMat(Size(10, 10), CV_8UC1);
    Mat dst;
    emu().resetCounters();
    cv::flip(src, dst, 1);
    cv::transpose(src, dst);
    for (int d = 0; d < EMU_DEVICES; d++)
        EXPECT_EQ(0, emu().opsRun_[d].load());
    EXPECT_EQ(0u, emu().transferred());
}

void checkFlipTransposeEveryElementSize(const accel::Device& d)
{
    for (int bytes : { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 })
        for (bool oddOffset : { false, true })
        {
            SCOPED_TRACE(cv::format("bytes=%d oddOffset=%d", bytes, oddOffset));
            const Mat src = randomMat(Size(37, 37), CV_8UC(bytes));
            UMat u, storage;
            if (oddOffset)
            {
                // The odd row step misaligns the view; the column offset remains a whole element
                // so UMat::ndoffset() can describe it without rounding away a byte offset.
                storage.createOn(d, Size(38 * bytes + 1, 39), CV_8UC1);
                u = storage(Rect(bytes, 1, 37 * bytes, 37)).reshape(bytes);
                src.copyTo(u);
            }
            else
                u = src.upload(d);
            for (int code = -1; code <= 1; ++code)
            {
                UMat output;
                Mat expected;
                cv::flip(src, expected, code);
                cv::flip(u, output, code);
                EXPECT_TRUE(output.u->hostCopyObsolete());
                EXPECT_EQ(0, cvtest::norm(expected, toHost(output), NORM_INF));
                cv::flip(u, u, code);
                EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF));
                src.copyTo(u);
            }
            UMat output;
            cv::transpose(u, output);
            EXPECT_TRUE(output.u->hostCopyObsolete());
            EXPECT_EQ(0, cvtest::norm(src.t(), toHost(output), NORM_INF));
            cv::transpose(u, u);
            EXPECT_EQ(0, cvtest::norm(src.t(), toHost(u), NORM_INF));
        }
}

TEST_F(Core_Accel, flip_transpose_every_element_size)
{
    checkFlipTransposeEveryElementSize(emuDevice(EMU_DISCRETE));
    checkFlipTransposeEveryElementSize(emuDevice(EMU_SHARED));
}

#if defined(HAVE_CUDA) || defined(HAVE_HIP) || defined(HAVE_METAL)

accel::Device gpuDevice(const std::string& backend)
{
    accel::Device d = accel::Device::find(backend + ":0");
    if (d.empty())
        throw SkipTestException("no " + backend + " device");
    return d;
}

//! a kernel wrote @p m (UMat::handle(ACCESS_WRITE)); the CPU path leaves the host copy current.
//! The host copy is marked stale before the launch, so where the CPU addresses the memory in place,
//! a kernel that falls back to the CPU still counts as written by the device.
bool writtenByDevice(const UMat& m)
{
    return m.u->hostCopyObsolete();
}

typedef testing::TestWithParam<std::string> Core_Accel_GPU;

TEST_P(Core_Accel_GPU, kernels_are_launched)
{
    const accel::Device device = gpuDevice(GetParam());
    accel::CoreOps* ops = device.ops<accel::CoreOps>("core");
    ASSERT_TRUE(ops != 0);
    Mat src = randomMat(Size(97, 129), CV_8UC4), expected;
    UMat input = src.upload(device), flipped, transposed;
    flipped.createOn(device, src.size(), src.type());
    transposed.createOn(device, Size(src.rows, src.cols), src.type());
    // The direct backend result is true only after a successful GPU launch. UMat flags
    // alone cannot distinguish a launch from fallback on a shared-memory APU.
    ASSERT_TRUE(ops->flip(input, flipped, 1, device.threadStream()));
    ASSERT_TRUE(ops->transpose(input, transposed, device.threadStream()));
    accel::synchronize(device);
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(flipped), NORM_INF));
    EXPECT_EQ(0, cvtest::norm(src.t(), toHost(transposed), NORM_INF));
}

TEST_P(Core_Accel_GPU, flip_transpose_every_element_size)
{
    checkFlipTransposeEveryElementSize(gpuDevice(GetParam()));
}

TEST_P(Core_Accel_GPU, failed_jit_runs_on_the_cpu)
{
#ifndef OPENCV_TEST_ACCEL_CUDA_JIT
    if (GetParam() == "cuda") throw SkipTestException("CUDA HAL uses AOT in this build");
#endif
#ifndef OPENCV_TEST_ACCEL_HIP_JIT
    if (GetParam() == "hip") throw SkipTestException("HIP HAL uses AOT in this build");
#endif
    if (GetParam() == "metal") throw SkipTestException("Metal HAL uses embedded MSL compilation");
    const char* key = GetParam() == "hip" ? "OPENCV_ACCEL_HIPRTC_LIBRARY" : "OPENCV_ACCEL_NVRTC_LIBRARY";
    const String path = utils::getConfigurationParameterString(key, "");
    if (path.find("/nonexistent/") != 0)
        throw SkipTestException("run in a fresh JIT-enabled process with a /nonexistent/ compiler library override");
    const accel::Device d = gpuDevice(GetParam());
    const Mat src = randomMat(Size(31, 29), CV_8UC3);
    UMat u = src.upload(d);
    // Call the real GPU operation directly: it must decline before any launch, not throw.
    accel::CoreOps* ops = d.ops<accel::CoreOps>("core");
    ASSERT_TRUE(ops != 0);
    for (int repeat = 0; repeat < 3; ++repeat)
    {
        UMat output;
        output.createOn(d, src.size(), src.type());
        EXPECT_FALSE(ops->flip(u, output, 1, d.threadStream()));
        Mat expected;
        cv::flip(src, expected, 1);
        EXPECT_NO_THROW(cv::flip(u, output, 1));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(output), NORM_INF));
        EXPECT_NO_THROW(cv::transpose(u, output));
        EXPECT_EQ(0, cvtest::norm(src.t(), toHost(output), NORM_INF));
    }
}

TEST_P(Core_Accel_GPU, flip_and_transpose)
{
    const accel::Device d = gpuDevice(GetParam());
    const int types[] = { CV_8UC1, CV_8UC3, CV_16UC2, CV_32FC1, CV_32FC4, CV_64FC3 };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        const Mat src = randomMat(Size(1923, 1081), types[t]);
        UMat u = src.upload(d), f, tr;
        cv::flip(u, f, -1);
        cv::transpose(u, tr);
        EXPECT_EQ(d, accel::getDevice(f));
        EXPECT_EQ(d, accel::getDevice(tr));
        EXPECT_TRUE(writtenByDevice(f));
        EXPECT_TRUE(writtenByDevice(tr));
        Mat ef, et;
        cv::flip(src, ef, -1);
        cv::transpose(src, et);
        EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF)) << typeToString(types[t]);
        EXPECT_EQ(0, cvtest::norm(et, toHost(tr), NORM_INF)) << typeToString(types[t]);
    }
}

TEST_P(Core_Accel_GPU, in_place)
{
    const accel::Device d = gpuDevice(GetParam());
    const int types[] = { CV_8UC1, CV_8UC3, CV_32FC1, CV_64FC3 };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        const Mat rect = randomMat(Size(333, 117), types[t]), square = randomMat(Size(101, 101), types[t]);
        for (int code = -1; code <= 1; code++)
        {
            UMat u = rect.upload(d);
            cv::flip(u, u, code);
            EXPECT_TRUE(writtenByDevice(u));
            Mat expected;
            cv::flip(rect, expected, code);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF)) << typeToString(types[t]) << ", code " << code;
        }
        UMat v = square.upload(d), w = rect.upload(d);
        cv::transpose(v, v);
        cv::transpose(w, w);
        EXPECT_EQ(d, accel::getDevice(w));
        EXPECT_TRUE(writtenByDevice(v));
        EXPECT_TRUE(writtenByDevice(w));
        EXPECT_EQ(0, cvtest::norm(square.t(), toHost(v), NORM_INF)) << typeToString(types[t]);
        EXPECT_EQ(0, cvtest::norm(rect.t(), toHost(w), NORM_INF)) << typeToString(types[t]);
    }
}

TEST_P(Core_Accel_GPU, unsupported_element_size_falls_back)
{
    const accel::Device d = gpuDevice(GetParam());
    const Mat src = randomMat(Size(33, 21), CV_8UC(5));    // 5-byte elements: no kernel
    UMat u = src.upload(d), dst;
    cv::flip(u, dst, 1);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_FALSE(writtenByDevice(dst));
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST_P(Core_Accel_GPU, region_and_chain)
{
    const accel::Device d = gpuDevice(GetParam());
    const Mat src = randomMat(Size(640, 480), CV_8UC3);
    UMat u = src.upload(d), a, b;
    UMat big = Mat(Mat::zeros(500, 700, CV_8UC3)).upload(d);
    for (int i = 0; i < 20; i++)
    {
        cv::flip(u, a, 1);
        cv::flip(a, b, 1);
    }
    cv::flip(b, big(Rect(30, 10, 640, 480)), 0);
    Mat expected = Mat::zeros(500, 700, CV_8UC3);
    cv::flip(src, expected(Rect(30, 10, 640, 480)), 0);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(big), NORM_INF));
}

TEST_P(Core_Accel_GPU, unaligned_region)
{
    const accel::Device d = gpuDevice(GetParam());
    const int types[] = { CV_8UC1, CV_8UC3, CV_16UC1, CV_32FC3, CV_64FC1 };
    const Rect r(3, 1, 101, 67);    // odd offsets and sizes, partial tiles on every side
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        const Mat src = randomMat(Size(109, 71), types[t]);
        UMat u = src.upload(d), f, tr;
        UMat big = Mat(Mat::zeros(src.size(), types[t])).upload(d);
        cv::flip(u(r), f, -1);
        cv::transpose(u(r), tr);
        cv::flip(u(r), big(r), 1);
        Mat ef, et, eb = Mat::zeros(src.size(), types[t]);
        cv::flip(src(r), ef, -1);
        cv::transpose(src(r), et);
        cv::flip(src(r), eb(r), 1);
        EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF)) << typeToString(types[t]);
        EXPECT_EQ(0, cvtest::norm(et, toHost(tr), NORM_INF)) << typeToString(types[t]);
        EXPECT_EQ(0, cvtest::norm(eb, toHost(big), NORM_INF)) << typeToString(types[t]);
    }
}

TEST_P(Core_Accel_GPU, tall_image)
{
    const accel::Device d = gpuDevice(GetParam());
    // taller than 65535 blocks of 8 rows, the most one launch covers without its loop over y
    const Mat src = randomMat(Size(3, 65535 * 8 + 13), CV_8UC1);
    UMat u = src.upload(d), f, tr;
    cv::flip(u, f, 0);
    cv::transpose(u, tr);
    cv::flip(u, u, -1);
    Mat ef, eu;
    cv::flip(src, ef, 0);
    cv::flip(src, eu, -1);
    EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF));
    EXPECT_EQ(0, cvtest::norm(src.t(), toHost(tr), NORM_INF));
    EXPECT_EQ(0, cvtest::norm(eu, toHost(u), NORM_INF));
}

void flipOnDevice(const accel::Device& d, int seed, std::string& error, int& mismatches)
{
    try
    {
        const Mat src = randomMat(Size(517 + seed, 389), CV_8UC3);
        UMat u = src.upload(d), a, b, tr;
        for (int i = 0; i < 20; i++)
        {
            cv::flip(u, a, i % 3 - 1);
            cv::flip(a, b, i % 3 - 1);
            cv::transpose(b, tr);
            if (cvtest::norm(src.t(), toHost(tr), NORM_INF) != 0)
                mismatches++;
        }
    }
    catch (const std::exception& e)
    {
        error = e.what();
    }
    catch (...)
    {
        error = "unknown exception";
    }
}

TEST_P(Core_Accel_GPU, two_threads)
{
    const accel::Device d = gpuDevice(GetParam());
    std::string errors[2];
    int mismatches[2] = { 0, 0 };
    std::thread t0(flipOnDevice, std::cref(d), 0, std::ref(errors[0]), std::ref(mismatches[0]));
    std::thread t1(flipOnDevice, std::cref(d), 1, std::ref(errors[1]), std::ref(mismatches[1]));
    t0.join();
    t1.join();
    for (int t = 0; t < 2; t++)
    {
        EXPECT_EQ(std::string(), errors[t]) << "thread " << t;
        EXPECT_EQ(0, mismatches[t]) << "thread " << t;
    }
}

#ifdef HAVE_CUDA
INSTANTIATE_TEST_CASE_P(CUDA, Core_Accel_GPU, testing::Values(std::string("cuda")));
#endif
#ifdef HAVE_HIP
INSTANTIATE_TEST_CASE_P(HIP, Core_Accel_GPU, testing::Values(std::string("hip")));
#endif
#ifdef HAVE_METAL
INSTANTIATE_TEST_CASE_P(Metal, Core_Accel_GPU, testing::Values(std::string("metal")));
#endif

#ifdef HAVE_METAL

TEST(Core_Accel_Metal, device_enumeration)
{
    const accel::Device d = gpuDevice("metal");
    EXPECT_EQ("metal", d.backend());
    EXPECT_EQ(0, d.index());
    EXPECT_EQ("metal:0", d.name());
    EXPECT_FALSE(d.description().empty());
    EXPECT_EQ(d, accel::Device::find("metal"));
    EXPECT_TRUE(d.ops<accel::CoreOps>("core") != NULL);
    EXPECT_TRUE(d.ops<accel::CoreOps>("imgproc") == NULL);
}

TEST(Core_Accel_Metal, flip_and_transpose_all_element_sizes)
{
    const accel::Device d = gpuDevice("metal");
    // Covers every supported element size: 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 bytes.
    const int types[] = {
        CV_8UC1, CV_16UC1, CV_8UC3, CV_32FC1, CV_16UC3,
        CV_64FC1, CV_32FC3, CV_32FC4, CV_64FC3, CV_64FC4
    };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        const Mat src = randomMat(Size(197, 113), types[t]);
        UMat u = src.upload(d), tr;
        for (int code = -1; code <= 1; code++)
        {
            UMat f;
            cv::flip(u, f, code);
            EXPECT_EQ(d, accel::getDevice(f));
            EXPECT_TRUE(writtenByDevice(f)) << typeToString(types[t]) << ", code " << code;
            Mat ef;
            cv::flip(src, ef, code);
            EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF)) << typeToString(types[t]) << ", code " << code;
        }
        cv::transpose(u, tr);
        EXPECT_EQ(d, accel::getDevice(tr));
        EXPECT_TRUE(writtenByDevice(tr)) << typeToString(types[t]);
        Mat et;
        cv::transpose(src, et);
        EXPECT_EQ(0, cvtest::norm(et, toHost(tr), NORM_INF)) << typeToString(types[t]);
    }
}

TEST(Core_Accel_Metal, edge_and_grid_stride_shapes)
{
    const accel::Device d = gpuDevice("metal");
    const Size sizes[] = { Size(1, 1), Size(1, 513), Size(513, 1) };
    const int types[] = { CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC4 };
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
        {
            const Mat src = randomMat(sizes[s], types[t]);
            UMat u = src.upload(d), f, tr;
            cv::flip(u, f, -1);
            cv::transpose(u, tr);
            EXPECT_TRUE(writtenByDevice(f));
            EXPECT_TRUE(writtenByDevice(tr));
            Mat ef, et;
            cv::flip(src, ef, -1);
            cv::transpose(src, et);
            EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF)) << sizes[s] << " " << typeToString(types[t]);
            EXPECT_EQ(0, cvtest::norm(et, toHost(tr), NORM_INF)) << sizes[s] << " " << typeToString(types[t]);
        }
    }

    // Exercise grid-stride loops beyond kMaxGridDim (65535 * 32 for flip X / transpose32).
    const Size gridStrideSizes[] = { Size(1, 2100000), Size(2100000, 1) };
    for (size_t s = 0; s < sizeof(gridStrideSizes) / sizeof(gridStrideSizes[0]); s++)
    {
        const Mat src = randomMat(gridStrideSizes[s], CV_8UC1);
        UMat u = src.upload(d), f, tr;
        cv::flip(u, f, -1);
        cv::transpose(u, tr);
        EXPECT_TRUE(writtenByDevice(f));
        EXPECT_TRUE(writtenByDevice(tr));
        Mat ef, et;
        cv::flip(src, ef, -1);
        cv::transpose(src, et);
        EXPECT_EQ(0, cvtest::norm(ef, toHost(f), NORM_INF)) << gridStrideSizes[s];
        EXPECT_EQ(0, cvtest::norm(et, toHost(tr), NORM_INF)) << gridStrideSizes[s];
    }
}

TEST(Core_Accel_Metal, in_place_all_element_sizes)
{
    const accel::Device d = gpuDevice("metal");
    // Remaining element sizes (2, 6, 8, 12, 16, 32 bytes) beyond Core_Accel_GPU.in_place.
    const int types[] = { CV_16UC1, CV_16UC3, CV_64FC1, CV_32FC3, CV_32FC4, CV_64FC4 };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        const Mat rect = randomMat(Size(133, 77), types[t]), square = randomMat(Size(73, 73), types[t]);
        for (int code = -1; code <= 1; code++)
        {
            UMat u = rect.upload(d);
            cv::flip(u, u, code);
            EXPECT_TRUE(writtenByDevice(u));
            Mat expected;
            cv::flip(rect, expected, code);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF)) << typeToString(types[t]) << ", code " << code;
        }
        UMat v = square.upload(d), w = rect.upload(d);
        cv::transpose(v, v);
        cv::transpose(w, w);
        EXPECT_EQ(d, accel::getDevice(w));
        EXPECT_TRUE(writtenByDevice(v));
        EXPECT_TRUE(writtenByDevice(w));
        EXPECT_EQ(0, cvtest::norm(square.t(), toHost(v), NORM_INF)) << typeToString(types[t]);
        EXPECT_EQ(0, cvtest::norm(rect.t(), toHost(w), NORM_INF)) << typeToString(types[t]);
    }
}

TEST(Core_Accel_Metal, unaligned_roi_offsets_and_steps)
{
    const accel::Device d = gpuDevice("metal");
    // Slice odd byte offsets and odd byte steps from a CV_8UC1 parent and reshape to CV_8UC(esz),
    // exercising the unaligned Bytes<N> (b2..b32) flip, transpose, and in-place transpose kernels.
    const int elemSizes[] = { 2, 4, 6, 8, 12, 16, 24, 32 };
    for (size_t i = 0; i < sizeof(elemSizes) / sizeof(elemSizes[0]); i++)
    {
        const int esz = elemSizes[i];
        const int cols = 29, rows = 23, sq = 25;
        const int rawW = std::max(cols, sq) * esz + 7; // odd byte step (esz is even)
        const int rawH = std::max(rows, cols) + 11;
        const Mat rawBase = randomMat(Size(rawW, rawH), CV_8UC1);
        const Rect byteRoi(1, 2, cols * esz, rows);       // 2 * odd + 1 -> odd byte offset
        const Rect dstByteRoi(3, 4, cols * esz, rows);    // 4 * odd + 3 -> odd byte offset
        const Rect trByteRoi(3, 2, rows * esz, cols);     // 2 * odd + 3 -> odd byte offset
        const Rect sqByteRoi(1, 2, sq * esz, sq);         // 2 * odd + 1 -> odd byte offset for square in-place

        UMat dRaw = rawBase.upload(d);
        UMat dSrc = dRaw(byteRoi).reshape(esz, 0);
        ASSERT_EQ(1u, dSrc.offset & 1u);
        ASSERT_EQ(1u, dSrc.step[0] & 1u);
        Mat hSrc = rawBase(byteRoi).reshape(esz, 0);

        UMat dFlipParent = Mat(Mat::zeros(rawBase.size(), CV_8UC1)).upload(d);
        UMat dFlipDst = dFlipParent(dstByteRoi).reshape(esz, 0);
        cv::flip(dSrc, dFlipDst, -1);
        EXPECT_TRUE(writtenByDevice(dFlipDst)) << "unaligned flip esz=" << esz;
        Mat hFlipParent = Mat::zeros(rawBase.size(), CV_8UC1);
        Mat hFlipRef;
        cv::flip(hSrc.clone(), hFlipRef, -1);
        hFlipRef.copyTo(hFlipParent(dstByteRoi).reshape(esz, 0));
        EXPECT_EQ(0, cvtest::norm(hFlipParent, toHost(dFlipParent), NORM_INF)) << "flip esz=" << esz;

        UMat dTrParent = Mat(Mat::zeros(rawBase.size(), CV_8UC1)).upload(d);
        UMat dTrDst = dTrParent(trByteRoi).reshape(esz, 0);
        cv::transpose(dSrc, dTrDst);
        EXPECT_TRUE(writtenByDevice(dTrDst)) << "unaligned transpose esz=" << esz;
        Mat hTrParent = Mat::zeros(rawBase.size(), CV_8UC1);
        // Compute CPU references on contiguous clones so CPU SIMD/typed paths do not hit
        // misaligned-pointer UB or step truncation on odd-byte-offset CV_8UC(esz) views.
        Mat hTrRef;
        cv::transpose(hSrc.clone(), hTrRef);
        hTrRef.copyTo(hTrParent(trByteRoi).reshape(esz, 0));
        EXPECT_EQ(0, cvtest::norm(hTrParent, toHost(dTrParent), NORM_INF)) << "transpose esz=" << esz;

        // In-place flip and in-place square transpose on unaligned ROIs preserve surrounding bytes.
        UMat dIpFlip = rawBase.upload(d);
        UMat dIpFlipRoi = dIpFlip(byteRoi).reshape(esz, 0);
        cv::flip(dIpFlipRoi, dIpFlipRoi, 1);
        EXPECT_TRUE(writtenByDevice(dIpFlipRoi)) << "unaligned inplace flip esz=" << esz;
        Mat hIpFlip = rawBase.clone();
        Mat hIpFlipRef;
        cv::flip(hIpFlip(byteRoi).reshape(esz, 0).clone(), hIpFlipRef, 1);
        hIpFlipRef.copyTo(hIpFlip(byteRoi).reshape(esz, 0));
        EXPECT_EQ(0, cvtest::norm(hIpFlip, toHost(dIpFlip), NORM_INF)) << "inplace flip esz=" << esz;

        UMat dIpTr = rawBase.upload(d);
        UMat dIpTrRoi = dIpTr(sqByteRoi).reshape(esz, 0);
        cv::transpose(dIpTrRoi, dIpTrRoi);
        EXPECT_TRUE(writtenByDevice(dIpTrRoi)) << "unaligned inplace transpose esz=" << esz;
        Mat hIpTr = rawBase.clone();
        Mat hIpTrRef;
        cv::transpose(hIpTr(sqByteRoi).reshape(esz, 0).clone(), hIpTrRef);
        hIpTrRef.copyTo(hIpTr(sqByteRoi).reshape(esz, 0));
        EXPECT_EQ(0, cvtest::norm(hIpTr, toHost(dIpTr), NORM_INF)) << "inplace transpose esz=" << esz;
    }
}

TEST(Core_Accel_Metal, device_to_device_copies_contiguous_and_strided)
{
    const accel::Device d = gpuDevice("metal");
    // Contiguous copy
    const Mat src = randomMat(Size(257, 131), CV_8UC3);
    UMat u = src.upload(d), copy;
    copy.createOn(d, src.size(), src.type());
    u.copyTo(copy);
    EXPECT_EQ(d, accel::getDevice(copy));
    EXPECT_EQ(0, cvtest::norm(src, toHost(copy), NORM_INF));

    // Small strided ROI copy (<= blit row threshold) and large strided ROI copy (compute kernel path),
    // including unaligned byte offsets/sizes (CV_8UC1 / CV_8UC3).
    const Rect rois[] = { Rect(3, 5, 19, 17), Rect(5, 7, 129, 96) };
    const int types[] = { CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC4 };
    for (size_t r = 0; r < sizeof(rois) / sizeof(rois[0]); r++)
    {
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
        {
            const Mat bigSrc = randomMat(Size(200, 150), types[t]);
            UMat dSrc = bigSrc.upload(d);
            UMat dDst = Mat(Mat::zeros(Size(200, 150), types[t])).upload(d);
            dSrc(rois[r]).copyTo(dDst(rois[r]));
            EXPECT_TRUE(writtenByDevice(dDst));
            Mat expected = Mat::zeros(Size(200, 150), types[t]);
            bigSrc(rois[r]).copyTo(expected(rois[r]));
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dDst), NORM_INF))
                << "ROI " << r << " " << typeToString(types[t]);
        }
    }
}

TEST(Core_Accel_Metal, same_buffer_overlapping_copies)
{
    const accel::Device d = gpuDevice("metal");
    Mat hBig = randomMat(Size(128, 96), CV_8UC4);
    UMat dBig = hBig.upload(d);

    // Exact self-copy after a larger async op must be a no-op and must not let synchronize()
    // skip waiting for earlier in-flight work on the same stream.
    const Mat large = randomMat(Size(1024, 512), CV_32FC4);
    UMat dLarge = large.upload(d), dTr;
    cv::transpose(dLarge, dTr);
    dBig.copyTo(dBig);
    EXPECT_EQ(0, cvtest::norm(large.t(), toHost(dTr), NORM_INF));
    EXPECT_EQ(0, cvtest::norm(hBig, toHost(dBig), NORM_INF));

    // Overlapping horizontal right shift in same buffer (clone avoids Mat::copyTo row-overlap UB).
    const Rect rSrc(8, 10, 80, 48), rDst(20, 10, 80, 48);
    hBig(rSrc).clone().copyTo(hBig(rDst));
    dBig(rSrc).copyTo(dBig(rDst));
    EXPECT_EQ(0, cvtest::norm(hBig, toHost(dBig), NORM_INF));

    // Overlapping horizontal left shift in same buffer.
    const Rect rSrc2(24, 12, 72, 44), rDst2(10, 12, 72, 44);
    hBig(rSrc2).clone().copyTo(hBig(rDst2));
    dBig(rSrc2).copyTo(dBig(rDst2));
    EXPECT_EQ(0, cvtest::norm(hBig, toHost(dBig), NORM_INF));

    // Overlapping vertical shift in same buffer (both compute path > 32 rows and blit path <= 32 rows).
    const Rect rSrc3(4, 8, 96, 50), rDst3(4, 18, 96, 50);
    hBig(rSrc3).clone().copyTo(hBig(rDst3));
    dBig(rSrc3).copyTo(dBig(rDst3));
    EXPECT_EQ(0, cvtest::norm(hBig, toHost(dBig), NORM_INF));

    const Rect rSrc4(4, 8, 96, 16), rDst4(4, 9, 96, 16);
    hBig(rSrc4).clone().copyTo(hBig(rDst4));
    dBig(rSrc4).copyTo(dBig(rDst4));
    EXPECT_EQ(0, cvtest::norm(hBig, toHost(dBig), NORM_INF));
}

TEST(Core_Accel_Metal, live_view_fallback)
{
    const accel::Device d = gpuDevice("metal");
    // Live Mat view forces CPU fallback instead of launching on device.
    const Mat img = randomMat(Size(32, 24), CV_8UC4);
    UMat um = img.upload(d), out;
    {
        Mat view = um.getMat(ACCESS_READ);
        cv::flip(um, out, 0);
        EXPECT_FALSE(writtenByDevice(out));
    }
    Mat expected;
    cv::flip(img, expected, 0);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(out), NORM_INF));
}

TEST(Core_Accel_Metal, async_lifetime_and_chain)
{
    const accel::Device d = gpuDevice("metal");
    const Mat src = randomMat(Size(640, 480), CV_8UC3);
    UMat dst;
    {
        UMat u = src.upload(d), a, b;
        for (int i = 0; i < 20; i++)
        {
            cv::flip(u, a, 1);
            cv::flip(a, b, 1);
        }
        cv::transpose(b, dst);
        // u, a, b drop immediately while the command buffers may still be running on the GPU.
    }
    Mat expected;
    cv::transpose(src, expected);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST(Core_Accel_Metal, unified_memory_zero_copy_view)
{
    const accel::Device d = gpuDevice("metal");
    const Mat src = randomMat(Size(64, 48), CV_8UC4);
    UMat u = src.upload(d);
    if (!u.u->copyOnMap())
    {
        // Unified-memory GPU (Apple Silicon / Intel iGPU): CPU maps device memory directly in place.
        Mat view = u.getMat(ACCESS_READ);
        EXPECT_EQ(u.u->data + u.offset, view.data);
        EXPECT_EQ(0, cvtest::norm(src, view, NORM_INF));
    }
}

TEST(Core_Accel_Metal, buffer_pool_reuse)
{
    const accel::Device d = gpuDevice("metal");
    const Mat src = randomMat(Size(640, 480), CV_8UC3);
    UMat big = Mat(Mat::zeros(500, 700, CV_8UC3)).upload(d);
    for (int iter = 0; iter < 10; iter++)
    {
        UMat u = src.upload(d), a;
        cv::flip(u, a, 1);
        cv::flip(a, big(Rect(30, 10, 640, 480)), 1);
    }
    Mat expected = Mat::zeros(500, 700, CV_8UC3);
    src.copyTo(expected(Rect(30, 10, 640, 480)));
    EXPECT_EQ(0, cvtest::norm(expected, toHost(big), NORM_INF));
}

TEST(Core_Accel_Metal, opencl_declines_metal_memory)
{
    if (!cv::ocl::haveOpenCL())
        throw SkipTestException("OpenCL is not available");

    struct ScopedOpenCL
    {
        bool prev;
        ScopedOpenCL() : prev(cv::ocl::useOpenCL()) { cv::ocl::setUseOpenCL(true); }
        ~ScopedOpenCL() { cv::ocl::setUseOpenCL(prev); }
    } oclGuard;

    const accel::Device d = gpuDevice("metal");
    const Mat src = randomMat(Size(33, 21), CV_8UC(5)); // declined by Metal core ops -> reaches OCL guard -> CPU fallback
    UMat u = src.upload(d), dst;
#ifdef HAVE_OPENCL
    EXPECT_FALSE(cv::ocl::internal::isCLBuffer(u));
#endif
    EXPECT_FALSE(cv::ocl::Image2D::canCreateAlias(u));
    cv::flip(u, dst, 1);
    EXPECT_EQ(d, accel::getDevice(dst));
    Mat expected;
    cv::flip(src, expected, 1);
    EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF));
}

TEST(Core_Accel_Metal, discrete_storage_mode_private_staging_and_oom)
{
    Ptr<accel::Backend> discrete = accel::metal_impl::createDiscreteBackendForTest();
    if (!discrete || discrete->deviceCount() <= 0)
        throw SkipTestException("no Metal device");

    struct ScopedDeviceHandle
    {
        accel::Backend* backend;
        void* handle;
        ScopedDeviceHandle(accel::Backend* b, void* h) : backend(b), handle(h) {}
        ~ScopedDeviceHandle() { if (handle) backend->deallocate(0, handle); }
    };

    // Oversized allocation must return nullptr cleanly instead of throwing.
    EXPECT_EQ((void*)0, discrete->allocate(0, 0));
    EXPECT_EQ((void*)0, discrete->allocate(0, std::numeric_limits<size_t>::max()));

    // Declare device buffers before the stream so stack unwind destroys/drains the stream before deallocate().
    const size_t rows = 64, cols = 96, step = 128;
    ScopedDeviceHandle bufA(discrete.get(), discrete->allocate(0, rows * step));
    ScopedDeviceHandle bufB(discrete.get(), discrete->allocate(0, rows * step));
    ASSERT_NE((void*)0, bufA.handle);
    ASSERT_NE((void*)0, bufB.handle);
    EXPECT_EQ((void*)0, discrete->hostAddress(0, bufA.handle));

    Ptr<accel::Stream> s = discrete->createStream(0);
    ASSERT_TRUE(s);

    Mat hostSrc = randomMat(Size((int)cols, (int)rows), CV_8UC1);
    Mat hostUploadBuf = hostSrc.clone();
    Mat hostDst = Mat::zeros(hostSrc.size(), CV_8UC1);

    // Staged H2D -> mutate host source (H2D must have read it) -> D2D -> overlapping D2D -> self-copy -> D2H.
    discrete->copy(0, accel::COPY_HOST_TO_DEVICE,
                   accel::DeviceRef(bufA.handle, 0), step,
                   accel::DeviceRef(hostUploadBuf.data, 0), hostUploadBuf.step[0],
                   cols, rows, *s);
    hostUploadBuf.setTo(Scalar(0));
    discrete->copy(0, accel::COPY_DEVICE_TO_DEVICE,
                   accel::DeviceRef(bufB.handle, 0), step,
                   accel::DeviceRef(bufA.handle, 0), step,
                   cols, rows, *s);
    // Overlapping copy within bufB (shift right by 16 bytes on rows 0..31).
    discrete->copy(0, accel::COPY_DEVICE_TO_DEVICE,
                   accel::DeviceRef(bufB.handle, 16), step,
                   accel::DeviceRef(bufB.handle, 0), step,
                   48, 32, *s);
    // Exact self-copy must short-circuit without masking earlier async D2D work on *s.
    discrete->copy(0, accel::COPY_DEVICE_TO_DEVICE,
                   accel::DeviceRef(bufB.handle, 0), step,
                   accel::DeviceRef(bufB.handle, 0), step,
                   cols, rows, *s);
    // D2H must complete synchronously before copy() returns (no extra s->synchronize() needed).
    discrete->copy(0, accel::COPY_DEVICE_TO_HOST,
                   accel::DeviceRef(hostDst.data, 0), hostDst.step[0],
                   accel::DeviceRef(bufB.handle, 0), step,
                   cols, rows, *s);

    Mat expected = hostSrc.clone();
    hostSrc(Rect(0, 0, 48, 32)).copyTo(expected(Rect(16, 0, 48, 32)));
    EXPECT_EQ(0, cvtest::norm(expected, hostDst, NORM_INF));

    // Odd offset and odd width exercise discrete StorageModePrivate non-blit compute staging (copy2d_u8).
    const size_t oddRows = 17, oddCols = 47, oddStep = 51, oddOff = 3;
    Mat oddSrc = randomMat(Size((int)oddCols, (int)oddRows), CV_8UC1);
    Mat oddUploadBuf = oddSrc.clone();
    Mat oddDst = Mat::zeros(oddSrc.size(), CV_8UC1);
    discrete->copy(0, accel::COPY_HOST_TO_DEVICE,
                   accel::DeviceRef(bufA.handle, oddOff), oddStep,
                   accel::DeviceRef(oddUploadBuf.data, 0), oddUploadBuf.step[0],
                   oddCols, oddRows, *s);
    oddUploadBuf.setTo(Scalar(0));
    discrete->copy(0, accel::COPY_DEVICE_TO_HOST,
                   accel::DeviceRef(oddDst.data, 0), oddDst.step[0],
                   accel::DeviceRef(bufA.handle, oddOff), oddStep,
                   oddCols, oddRows, *s);
    EXPECT_EQ(0, cvtest::norm(oddSrc, oddDst, NORM_INF));
}

#endif // HAVE_METAL

#endif // HAVE_CUDA || HAVE_HIP || HAVE_METAL

}} // namespace

#endif // OPENCV_DISABLE_THREAD_SUPPORT
