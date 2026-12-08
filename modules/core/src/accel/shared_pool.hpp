// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#ifndef OPENCV_CORE_ACCEL_SHARED_POOL_HPP
#define OPENCV_CORE_ACCEL_SHARED_POOL_HPP

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <list>
#include <map>

namespace cv { namespace accel { namespace detail {

// The caller holds its device's pool mutex. Released pointers are freed outside that mutex.
class SharedPool
{
    struct Block;
    typedef std::list<Block> Order;
    typedef std::multimap<size_t, Order::iterator> Sizes;
    struct Block { void* pointer; Sizes::iterator bySize; };
public:
    enum : size_t { AUTO = ~(size_t)0 };    // no limit configured
    SharedPool() = default;
    SharedPool(const SharedPool&) = delete;
    SharedPool& operator=(const SharedPool&) = delete;
    void allocated(void* pointer, size_t capacity) { inUse_[pointer] = capacity; largest_ = std::max(largest_, capacity); }
    //! bytes to keep: @p configured if set, else 128 MiB or two of the largest blocks allocated, at most @p ceiling
    size_t limit(size_t configured, size_t ceiling) const
    {
        return configured != AUTO ? configured : std::max((size_t)1 << 27, std::min(2 * largest_, ceiling));
    }
    bool take(size_t size, void** pointer)
    {
        auto best = sizes_.lower_bound(size);
        if (best == sizes_.end() || best->first - size >= std::max((size_t)4096, size / 8)) return false;
        void* candidate = best->second->pointer;
        inUse_[candidate] = best->first; // leave the pool and output unchanged if this allocation fails
        *pointer = candidate;
        bytes_ -= best->first;
        order_.erase(best->second);
        sizes_.erase(best);
        return true;
    }
    // Return a block to free immediately if caching metadata cannot be allocated.
    // No allocation is needed to give a block back to the runtime.
    void* release(void* pointer, size_t limit) noexcept
    {
        auto used = inUse_.find(pointer);
        if (used != inUse_.end())
        {
            if (used->second <= limit)
            {
                try
                {
                    order_.push_back(Block());
                    auto block = std::prev(order_.end());
                    block->pointer = pointer;
                    try
                    {
                        block->bySize = sizes_.insert(std::make_pair(used->second, block));
                    }
                    catch (...)
                    {
                        order_.erase(block);
                        throw;
                    }
                    bytes_ += used->second;
                    pointer = 0;
                }
                catch (...) {} // the cache is optional; free the block instead
            }
            inUse_.erase(used);
        }
        return pointer;
    }
    // Remove one oldest block, without allocating a vector of pending frees.
    void* pop(size_t limit) noexcept
    {
        if (bytes_ <= limit) return 0;
        auto oldest = order_.begin();
        void* pointer = oldest->pointer;
        bytes_ -= oldest->bySize->first;
        sizes_.erase(oldest->bySize);
        order_.erase(oldest);
        return pointer;
    }
    size_t reservedBytes() const { return bytes_; }
private:
    std::map<void*, size_t> inUse_;
    Order order_;
    Sizes sizes_;
    size_t bytes_ = 0;
    size_t largest_ = 0;
};

}}}
#endif
