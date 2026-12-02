// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "rvv_hal.hpp"
#include "rvv_vcreate.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace cv { namespace rvv_hal { namespace core {

#if CV_HAL_RVV_1P0_ENABLED

namespace {

#define CV_HAL_RVV_ROTATE_8_ROWS(func, T, RVV, suffix, bits) \
static void func(const uchar* src_data, size_t src_step, int src_width, int src_height, \
                 uchar* dst_data, size_t dst_step, int angle) \
{ \
    const size_t src_step_elems = src_step / sizeof(T); \
    int y = 0; \
    for (; y <= src_height - 8; y += 8) \
    { \
        const T* src = reinterpret_cast<const T*>(src_data) + y * src_step_elems; \
        for (int x = 0; x < src_width; ) \
        { \
            const size_t vl = __riscv_vsetvl_e##bits##m1(src_width - x); \
            auto v0 = __riscv_vle##bits##_v_##suffix##m1(src + x, vl); \
            auto v1 = __riscv_vle##bits##_v_##suffix##m1(src + src_step_elems + x, vl); \
            auto v2 = __riscv_vle##bits##_v_##suffix##m1(src + 2 * src_step_elems + x, vl); \
            auto v3 = __riscv_vle##bits##_v_##suffix##m1(src + 3 * src_step_elems + x, vl); \
            auto v4 = __riscv_vle##bits##_v_##suffix##m1(src + 4 * src_step_elems + x, vl); \
            auto v5 = __riscv_vle##bits##_v_##suffix##m1(src + 5 * src_step_elems + x, vl); \
            auto v6 = __riscv_vle##bits##_v_##suffix##m1(src + 6 * src_step_elems + x, vl); \
            auto v7 = __riscv_vle##bits##_v_##suffix##m1(src + 7 * src_step_elems + x, vl); \
            vuint##bits##m1x8_t v; \
            T* dst; \
            ptrdiff_t stride; \
            if (angle == 90) \
            { \
                v = __riscv_vcreate_v_##suffix##m1x8(v7, v6, v5, v4, v3, v2, v1, v0); \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(x) * dst_step) \
                    + src_height - y - 8; \
                stride = static_cast<ptrdiff_t>(dst_step); \
            } \
            else \
            { \
                v = __riscv_vcreate_v_##suffix##m1x8(v0, v1, v2, v3, v4, v5, v6, v7); \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + y; \
                stride = -static_cast<ptrdiff_t>(dst_step); \
            } \
            __riscv_vssseg8e##bits(dst, stride, v, vl); \
            x += static_cast<int>(vl); \
        } \
    } \
    for (; y < src_height; ++y) \
    { \
        const T* src = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y) * src_step); \
        for (int x = 0; x < src_width; ) \
        { \
            const size_t vl = RVV::setvl(src_width - x); \
            auto v = RVV::vload(src + x, vl); \
            T* dst; \
            ptrdiff_t stride; \
            if (angle == 90) \
            { \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(x) * dst_step) \
                    + src_height - 1 - y; \
                stride = static_cast<ptrdiff_t>(dst_step); \
            } \
            else \
            { \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + y; \
                stride = -static_cast<ptrdiff_t>(dst_step); \
            } \
            RVV::vstore_stride(dst, stride, v, vl); \
            x += static_cast<int>(vl); \
        } \
    } \
}

CV_HAL_RVV_ROTATE_8_ROWS(rotate90_8u, uint8_t, RVV_U8M8, u8, 8)
CV_HAL_RVV_ROTATE_8_ROWS(rotate90_16u, uint16_t, RVV_U16M8, u16, 16)
CV_HAL_RVV_ROTATE_8_ROWS(rotate90_32u, uint32_t, RVV_U32M8, u32, 32)
CV_HAL_RVV_ROTATE_8_ROWS(rotate90_64u, uint64_t, RVV_U64M8, u64, 64)

#undef CV_HAL_RVV_ROTATE_8_ROWS

// Two RGB/BGR source rows become two adjacent destination pixels. Six
// segmented fields fit in an m1 tuple; larger row blocks would exceed NFIELDS.
#define CV_HAL_RVV_ROTATE_C3(func, T, suffix, bits) \
static void func(const uchar* src_data, size_t src_step, int src_width, int src_height, \
                 uchar* dst_data, size_t dst_step, int angle) \
{ \
    int y = 0; \
    for (; y <= src_height - 2; y += 2) \
    { \
        const T* row0 = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y) * src_step); \
        const T* row1 = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y + 1) * src_step); \
        for (int x = 0; x < src_width; ) \
        { \
            const size_t vl = __riscv_vsetvl_e##bits##m1(src_width - x); \
            auto a = __riscv_vlseg3e##bits##_v_##suffix##m1x3(row0 + 3 * static_cast<size_t>(x), vl); \
            auto b = __riscv_vlseg3e##bits##_v_##suffix##m1x3(row1 + 3 * static_cast<size_t>(x), vl); \
            auto a0 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(a, 0); \
            auto a1 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(a, 1); \
            auto a2 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(a, 2); \
            auto b0 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(b, 0); \
            auto b1 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(b, 1); \
            auto b2 = __riscv_vget_v_##suffix##m1x3_##suffix##m1(b, 2); \
            vuint##bits##m1x6_t v; \
            T* dst; \
            ptrdiff_t stride; \
            if (angle == 90) \
            { \
                v = __riscv_vcreate_v_##suffix##m1x6(b0, b1, b2, a0, a1, a2); \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(x) * dst_step) \
                    + 3 * static_cast<size_t>(src_height - y - 2); \
                stride = static_cast<ptrdiff_t>(dst_step); \
            } \
            else \
            { \
                v = __riscv_vcreate_v_##suffix##m1x6(a0, a1, a2, b0, b1, b2); \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + 3 * static_cast<size_t>(y); \
                stride = -static_cast<ptrdiff_t>(dst_step); \
            } \
            __riscv_vssseg6e##bits(dst, stride, v, vl); \
            x += static_cast<int>(vl); \
        } \
    } \
    if (y < src_height) \
    { \
        const T* src = reinterpret_cast<const T*>(src_data + static_cast<size_t>(y) * src_step); \
        for (int x = 0; x < src_width; ) \
        { \
            const size_t vl = __riscv_vsetvl_e##bits##m2(src_width - x); \
            auto v = __riscv_vlseg3e##bits##_v_##suffix##m2x3(src + 3 * static_cast<size_t>(x), vl); \
            T* dst; \
            ptrdiff_t stride; \
            if (angle == 90) \
            { \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(x) * dst_step) \
                    + 3 * static_cast<size_t>(src_height - 1 - y); \
                stride = static_cast<ptrdiff_t>(dst_step); \
            } \
            else \
            { \
                dst = reinterpret_cast<T*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + 3 * static_cast<size_t>(y); \
                stride = -static_cast<ptrdiff_t>(dst_step); \
            } \
            __riscv_vssseg3e##bits(dst, stride, v, vl); \
            x += static_cast<int>(vl); \
        } \
    } \
}

CV_HAL_RVV_ROTATE_C3(rotate90_8uC3, uint8_t, u8, 8)
CV_HAL_RVV_ROTATE_C3(rotate90_16uC3, uint16_t, u16, 16)
CV_HAL_RVV_ROTATE_C3(rotate90_32uC3, uint32_t, u32, 32)
CV_HAL_RVV_ROTATE_C3(rotate90_64uC3, uint64_t, u64, 64)

#undef CV_HAL_RVV_ROTATE_C3

// Use LMUL 2 to rotate four rows at a time into the temporary tile.
#define CV_HAL_RVV_ROTATE_4_ROWS(func, T, suffix, bits, rotateTail) \
static void func(const uchar* src, size_t src_step, int width, int height, \
                              uchar* dst, size_t dst_step, int angle) \
{ \
    const bool clockwise = angle == 90; \
    const size_t src_stride = src_step / sizeof(T); \
    const ptrdiff_t dst_stride = clockwise ? static_cast<ptrdiff_t>(dst_step) \
                                           : -static_cast<ptrdiff_t>(dst_step); \
    int y = 0; \
    for (; y <= height - 4; y += 4) \
    { \
        const auto* in = reinterpret_cast<const T*>(src + y * src_step); \
        const int column = clockwise ? height - y - 4 : y; \
        for (int x = 0; x < width; ) \
        { \
            const size_t vl = __riscv_vsetvl_e##bits##m2(width - x); \
            const auto v0 = __riscv_vle##bits##_v_##suffix##m2(in + x, vl); \
            const auto v1 = __riscv_vle##bits##_v_##suffix##m2(in + src_stride + x, vl); \
            const auto v2 = __riscv_vle##bits##_v_##suffix##m2(in + 2 * src_stride + x, vl); \
            const auto v3 = __riscv_vle##bits##_v_##suffix##m2(in + 3 * src_stride + x, vl); \
            vuint##bits##m2x4_t v; \
            if (clockwise) \
            { \
                v = __riscv_vcreate_v_##suffix##m2x4(v3, v2, v1, v0); \
            } \
            else \
            { \
                v = __riscv_vcreate_v_##suffix##m2x4(v0, v1, v2, v3); \
            } \
            const int row = clockwise ? x : width - 1 - x; \
            auto* out = reinterpret_cast<T*>(dst + row * dst_step) + column; \
            __riscv_vssseg4e##bits(out, dst_stride, v, vl); \
            x += static_cast<int>(vl); \
        } \
    } \
    if (y < height) \
    { \
        const size_t column = clockwise ? 0 : y; \
        rotateTail(src + y * src_step, src_step, width, height - y, \
                     dst + column * sizeof(T), dst_step, angle); \
    } \
}

CV_HAL_RVV_ROTATE_4_ROWS(rotate90_8u_tile, uint8_t, u8, 8, rotate90_8u)
CV_HAL_RVV_ROTATE_4_ROWS(rotate90_16u_tile, uint16_t, u16, 16, rotate90_16u)
CV_HAL_RVV_ROTATE_4_ROWS(rotate90_32u_tile, uint32_t, u32, 32, rotate90_32u)

#undef CV_HAL_RVV_ROTATE_4_ROWS

// Two 64-bit channels need segmented loads to keep each pixel together.
static void rotate90_64uC2(const uchar* src_data, size_t src_step, int src_width, int src_height,
                           uchar* dst_data, size_t dst_step, int angle)
{
    int y = 0;
    for (; y <= src_height - 2; y += 2)
    {
        const uint64_t* row0 = reinterpret_cast<const uint64_t*>(src_data + static_cast<size_t>(y) * src_step);
        const uint64_t* row1 = reinterpret_cast<const uint64_t*>(src_data + static_cast<size_t>(y + 1) * src_step);
        for (int x = 0; x < src_width; )
        {
            const size_t vl = __riscv_vsetvl_e64m1(src_width - x);
            auto a = __riscv_vlseg2e64_v_u64m1x2(row0 + 2 * static_cast<size_t>(x), vl);
            auto b = __riscv_vlseg2e64_v_u64m1x2(row1 + 2 * static_cast<size_t>(x), vl);
            auto a0 = __riscv_vget_v_u64m1x2_u64m1(a, 0);
            auto a1 = __riscv_vget_v_u64m1x2_u64m1(a, 1);
            auto b0 = __riscv_vget_v_u64m1x2_u64m1(b, 0);
            auto b1 = __riscv_vget_v_u64m1x2_u64m1(b, 1);
            vuint64m1x4_t v;
            uint64_t* dst;
            ptrdiff_t stride;
            if (angle == 90)
            {
                v = __riscv_vcreate_v_u64m1x4(b0, b1, a0, a1);
                dst = reinterpret_cast<uint64_t*>(dst_data + static_cast<size_t>(x) * dst_step)
                    + 2 * static_cast<size_t>(src_height - y - 2);
                stride = static_cast<ptrdiff_t>(dst_step);
            }
            else
            {
                v = __riscv_vcreate_v_u64m1x4(a0, a1, b0, b1);
                dst = reinterpret_cast<uint64_t*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + 2 * static_cast<size_t>(y);
                stride = -static_cast<ptrdiff_t>(dst_step);
            }
            __riscv_vssseg4e64(dst, stride, v, vl);
            x += static_cast<int>(vl);
        }
    }
    if (y < src_height)
    {
        const uint64_t* src = reinterpret_cast<const uint64_t*>(src_data + static_cast<size_t>(y) * src_step);
        for (int x = 0; x < src_width; )
        {
            const size_t vl = __riscv_vsetvl_e64m2(src_width - x);
            auto v = __riscv_vlseg2e64_v_u64m2x2(src + 2 * static_cast<size_t>(x), vl);
            uint64_t* dst;
            ptrdiff_t stride;
            if (angle == 90)
            {
                dst = reinterpret_cast<uint64_t*>(dst_data + static_cast<size_t>(x) * dst_step)
                    + 2 * static_cast<size_t>(src_height - 1 - y);
                stride = static_cast<ptrdiff_t>(dst_step);
            }
            else
            {
                dst = reinterpret_cast<uint64_t*>(dst_data + static_cast<size_t>(src_width - 1 - x) * dst_step) + 2 * static_cast<size_t>(y);
                stride = -static_cast<ptrdiff_t>(dst_step);
            }
            __riscv_vssseg2e64(dst, stride, v, vl);
            x += static_cast<int>(vl);
        }
    }
}

using RotateFunc = void (*)(const uchar*, size_t, int, int, uchar*, size_t, int);

template<size_t ElementSize, int TileWidth, int TileHeight, int Padding, RotateFunc Kernel, bool CompactTail = false>
static bool rotate90Tiled(const uchar* src, size_t src_step, int width, int height,
                          uchar* dst, size_t dst_step, int angle)
{
    const size_t alignment = 64;
    const size_t max_scratch_step = (TileHeight + Padding) * ElementSize;
    std::unique_ptr<uchar[]> storage(new (std::nothrow) uchar[TileWidth * max_scratch_step + alignment - 1]);
    if (!storage)
        return false;
    uchar* scratch = storage.get();
    scratch += (alignment - reinterpret_cast<uintptr_t>(scratch) % alignment) % alignment;

    // Keep strided stores inside a small buffer, then copy contiguous runs
    // of pixels into the corresponding rows of the final image.
    for (int y = 0; y < height; )
    {
        const int block_height = std::min(TileHeight, height - y);
        const size_t row_bytes = block_height * ElementSize;
        const size_t scratch_step = CompactTail ? row_bytes + Padding * ElementSize : max_scratch_step;
        for (int x = 0; x < width; )
        {
            const int block_width = std::min(TileWidth, width - x);
            Kernel(src + y * src_step + x * ElementSize, src_step,
                   block_width, block_height, scratch, scratch_step, angle);
            const int dst_row = angle == 90 ? x : width - x - block_width;
            const int dst_col = angle == 90 ? height - y - block_height : y;
            uchar* out = dst + dst_row * dst_step + dst_col * ElementSize;
            for (int row = 0; row < block_width; ++row)
                std::memcpy(out + row * dst_step, scratch + row * scratch_step, row_bytes);
            x += block_width;
        }
        y += block_height;
    }
    return true;
}

static bool rotate90TiledC1C2(size_t element_size, const uchar* src, size_t src_step,
                              int width, int height, uchar* dst, size_t dst_step, int angle)
{
    if (width < 256 || height < 256 || element_size == 8 ||
        dst_step > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
        return false;
    const size_t alignment = std::min(element_size, sizeof(uint64_t));
    if (src_step % alignment != 0 || dst_step % alignment != 0 ||
        reinterpret_cast<uintptr_t>(src) % alignment != 0 ||
        reinterpret_cast<uintptr_t>(dst) % alignment != 0)
        return false;

    // Scratch setup and writeback only pay off for sufficiently large inputs.
    const uint64_t area = static_cast<uint64_t>(width) * height;
    switch (element_size)
    {
    case 1:
        return width >= height && height >= 768 && area >= 1920 * 1080 &&
               rotate90Tiled<1, 256, 256, 1, rotate90_8u_tile>(src, src_step, width, height, dst, dst_step, angle);
    case 2:
        return area >= 1024 * 1024 &&
               rotate90Tiled<2, 128, 128, 1, rotate90_16u_tile>(src, src_step, width, height, dst, dst_step, angle);
    case 4:
        return area >= 640 * 480 &&
               rotate90Tiled<4, 128, 64, 0, rotate90_32u_tile>(src, src_step, width, height, dst, dst_step, angle);
    case 16:
        return area >= 640 * 480 &&
               rotate90Tiled<16, 64, 32, 1, rotate90_64uC2>(src, src_step, width, height, dst, dst_step, angle);
    default:
        return false;
    }
}

template<size_t ElementSize, int TileWidth, int TileHeight, uint64_t MinArea, RotateFunc Kernel>
static void rotate90C3(const uchar* src, size_t src_step, int width, int height,
                       uchar* dst, size_t dst_step, int angle)
{
    if (width >= 256 && height >= 256 && static_cast<uint64_t>(width) * height >= MinArea &&
        rotate90Tiled<ElementSize, TileWidth, TileHeight, 1, Kernel, true>(
            src, src_step, width, height, dst, dst_step, angle))
        return;
    Kernel(src, src_step, width, height, dst, dst_step, angle);
}

} // namespace

int rotate90(int src_type, const uchar* src_data, size_t src_step, int src_width, int src_height,
             uchar* dst_data, size_t dst_step, int angle)
{
    if (src_data == dst_data || (angle != 90 && angle != 270))
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    const size_t element_size = CV_ELEM_SIZE(src_type);
    if (CV_MAT_CN(src_type) == 3)
    {
        const size_t channel_size = CV_ELEM_SIZE1(src_type);
        if (src_width <= 0 || src_height <= 0 ||
            src_step % channel_size != 0 || dst_step % channel_size != 0 ||
            reinterpret_cast<uintptr_t>(src_data) % channel_size != 0 ||
            reinterpret_cast<uintptr_t>(dst_data) % channel_size != 0 ||
            dst_step > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
            return CV_HAL_ERROR_NOT_IMPLEMENTED;
        switch (channel_size)
        {
        case 1:
            rotate90C3<3, 96, 96, 640 * 480, rotate90_8uC3>(
                src_data, src_step, src_width, src_height, dst_data, dst_step, angle);
            break;
        case 2:
            rotate90C3<6, 96, 48, 640 * 512, rotate90_16uC3>(
                src_data, src_step, src_width, src_height, dst_data, dst_step, angle);
            break;
        case 4:
            rotate90C3<12, 48, 48, 640 * 480, rotate90_32uC3>(
                src_data, src_step, src_width, src_height, dst_data, dst_step, angle);
            break;
        case 8:
            rotate90C3<24, 48, 24, 640 * 480, rotate90_64uC3>(
                src_data, src_step, src_width, src_height, dst_data, dst_step, angle);
            break;
        default: return CV_HAL_ERROR_NOT_IMPLEMENTED;
        }
        return CV_HAL_ERROR_OK;
    }
    if (CV_MAT_CN(src_type) <= 2 &&
        rotate90TiledC1C2(element_size, src_data, src_step, src_width, src_height, dst_data, dst_step, angle))
        return CV_HAL_ERROR_OK;

    if (src_step % element_size != 0 || dst_step % element_size != 0)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    static RotateFunc rotate90Funcs[] = {
        nullptr, rotate90_8u, rotate90_16u, nullptr, rotate90_32u,
        nullptr, nullptr, nullptr, rotate90_64u
    };
    RotateFunc func = element_size < sizeof(rotate90Funcs) / sizeof(rotate90Funcs[0])
        ? rotate90Funcs[element_size] : nullptr;
    if (!func)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    func(src_data, src_step, src_width, src_height, dst_data, dst_step, angle);
    return CV_HAL_ERROR_OK;
}

#endif // CV_HAL_RVV_1P0_ENABLED

}}} // cv::rvv_hal::core
