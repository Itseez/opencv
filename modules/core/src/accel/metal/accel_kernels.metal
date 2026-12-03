// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Non-CPU HAL: core compute kernels for the Apple Metal backend.
// Elements are moved as opaque groups of bytes so one kernel serves every OpenCV depth/channel
// combination with the same element size (1, 2, 3, 4, 6, 8, 12, 16, 24, or 32 bytes).

#include <metal_stdlib>
using namespace metal;

struct FlipParams
{
    ulong srcOffset;
    ulong sstep;
    ulong dstOffset;
    ulong dstep;
    uint rows;
    uint cols;
    uint flipRows;
    uint flipCols;
};

struct TransposeParams
{
    ulong srcOffset;
    ulong sstep;
    ulong dstOffset;
    ulong dstep;
    uint rows;
    uint cols;
};

struct Copy2dParams
{
    ulong srcOffset;
    ulong sstep;
    ulong dstOffset;
    ulong dstep;
    ulong widthBytes;
    uint rows;
    uint pad;
};

template<int N>
struct Bytes
{
    uchar b[N];
};

struct Elem6  { ushort v[3]; };
struct Elem12 { uint   v[3]; };
struct Elem24 { ulong  v[3]; };
struct Elem32 { uint4  v[2]; };

static_assert(sizeof(uchar)    == 1  && alignof(uchar)    == 1,  "Elem1");
static_assert(sizeof(ushort)   == 2  && alignof(ushort)   == 2,  "Elem2");
static_assert(sizeof(Bytes<3>) == 3  && alignof(Bytes<3>) == 1,  "Elem3");
static_assert(sizeof(uint)     == 4  && alignof(uint)     == 4,  "Elem4");
static_assert(sizeof(Elem6)    == 6  && alignof(Elem6)    == 2,  "Elem6");
static_assert(sizeof(ulong)    == 8  && alignof(ulong)    == 8,  "Elem8");
static_assert(sizeof(Elem12)   == 12 && alignof(Elem12)   == 4,  "Elem12");
static_assert(sizeof(uint4)    == 16 && alignof(uint4)    == 16, "Elem16");
static_assert(sizeof(Elem24)   == 24 && alignof(Elem24)   == 8,  "Elem24");
static_assert(sizeof(Elem32)   == 32 && alignof(Elem32)   == 16, "Elem32");

template<typename T>
inline void runFlip(device const uchar* src,
                    device uchar* dst,
                    constant FlipParams& p,
                    uint2 gid,
                    uint2 tpg)
{
    for (uint y = gid.y; y < p.rows; y += tpg.y)
    {
        const uint sy = p.flipRows ? (p.rows - 1u - y) : y;
        device const T* srow = reinterpret_cast<device const T*>(src + p.srcOffset + ulong(sy) * p.sstep);
        device T* drow = reinterpret_cast<device T*>(dst + p.dstOffset + ulong(y) * p.dstep);
        for (uint x = gid.x; x < p.cols; x += tpg.x)
        {
            const uint sx = p.flipCols ? (p.cols - 1u - x) : x;
            drow[x] = srow[sx];
        }
    }
}

template<typename T>
inline void runFlipInplace(device uchar* data,
                           constant FlipParams& p,
                           uint2 gid,
                           uint2 tpg)
{
    const uint maxY = p.flipRows ? ((p.rows + 1u) / 2u) : p.rows;
    const uint maxX = (!p.flipRows && p.flipCols) ? (p.cols / 2u) : p.cols;
    for (uint y = gid.y; y < maxY; y += tpg.y)
    {
        const uint my = p.flipRows ? (p.rows - 1u - y) : y;
        for (uint x = gid.x; x < maxX; x += tpg.x)
        {
            const uint mx = p.flipCols ? (p.cols - 1u - x) : x;
            if (y > my || (y == my && x >= mx))
                continue;
            device T* a = reinterpret_cast<device T*>(data + p.dstOffset + ulong(y) * p.dstep) + x;
            device T* b = reinterpret_cast<device T*>(data + p.dstOffset + ulong(my) * p.dstep) + mx;
            const T tmp = *a;
            *a = *b;
            *b = tmp;
        }
    }
}

// Tiled shared-memory transpose (+1 padding avoids bank conflicts).
template<typename T, uint TILE, uint BLOCK_Y>
inline void runTranspose(device const uchar* src,
                         device uchar* dst,
                         constant TransposeParams& p,
                         uint2 tgPos,
                         uint2 tid,
                         uint2 numTg,
                         threadgroup T tile[TILE][TILE + 1])
{
    const uint stepX = numTg.x * TILE;
    const uint stepY = numTg.y * TILE;
    for (uint x0 = tgPos.x * TILE; x0 < p.cols; x0 += stepX)
    {
        const uint x = x0 + tid.x;
        for (uint y0 = tgPos.y * TILE; y0 < p.rows; y0 += stepY)
        {
            for (uint j = tid.y; j < TILE; j += BLOCK_Y)
            {
                if (x < p.cols && y0 + j < p.rows)
                {
                    device const T* srow = reinterpret_cast<device const T*>(src + p.srcOffset + ulong(y0 + j) * p.sstep);
                    tile[j][tid.x] = srow[x];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint ox = y0 + tid.x;
            for (uint j = tid.y; j < TILE; j += BLOCK_Y)
            {
                if (ox < p.rows && x0 + j < p.cols)
                {
                    device T* drow = reinterpret_cast<device T*>(dst + p.dstOffset + ulong(x0 + j) * p.dstep);
                    drow[ox] = tile[tid.x][j];
                }
            }
            if (y0 + stepY < p.rows || x0 + stepX < p.cols)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Tiled shared-memory in-place square transpose (upper-triangle threadgroups only).
template<typename T, uint TILE, uint BLOCK_Y>
inline void runTransposeInplaceTiled(device uchar* data,
                                     constant TransposeParams& p,
                                     uint2 tgPos,
                                     uint2 tid,
                                     threadgroup T tileA[TILE][TILE + 1],
                                     threadgroup T tileB[TILE][TILE + 1])
{
    if (tgPos.x < tgPos.y)
        return;

    const uint n = p.rows;
    const uint bx = tgPos.x * TILE;
    const uint by = tgPos.y * TILE;
    if (bx >= n || by >= n)
        return;

    if (tgPos.x == tgPos.y)
    {
        const uint x = bx + tid.x;
        for (uint j = tid.y; j < TILE; j += BLOCK_Y)
        {
            if (x < n && by + j < n)
            {
                device const T* row = reinterpret_cast<device const T*>(data + p.dstOffset + ulong(by + j) * p.dstep);
                tileA[j][tid.x] = row[x];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid.y; j < TILE; j += BLOCK_Y)
        {
            if (x < n && by + j < n)
            {
                device T* row = reinterpret_cast<device T*>(data + p.dstOffset + ulong(by + j) * p.dstep);
                row[x] = tileA[tid.x][j];
            }
        }
        return;
    }

    const uint ax = bx + tid.x;
    const uint tx = by + tid.x;
    for (uint j = tid.y; j < TILE; j += BLOCK_Y)
    {
        if (ax < n && by + j < n)
        {
            device const T* rowA = reinterpret_cast<device const T*>(data + p.dstOffset + ulong(by + j) * p.dstep);
            tileA[j][tid.x] = rowA[ax];
        }
        if (tx < n && bx + j < n)
        {
            device const T* rowB = reinterpret_cast<device const T*>(data + p.dstOffset + ulong(bx + j) * p.dstep);
            tileB[j][tid.x] = rowB[tx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid.y; j < TILE; j += BLOCK_Y)
    {
        if (tx < n && bx + j < n)
        {
            device T* rowOutA = reinterpret_cast<device T*>(data + p.dstOffset + ulong(bx + j) * p.dstep);
            rowOutA[tx] = tileA[tid.x][j];
        }
        if (ax < n && by + j < n)
        {
            device T* rowOutB = reinterpret_cast<device T*>(data + p.dstOffset + ulong(by + j) * p.dstep);
            rowOutB[ax] = tileB[tid.x][j];
        }
    }
}

#define INST_FLIP_PAIR(TAG, TYPE) \
kernel void flip_##TAG( \
    device const uchar* src [[buffer(0)]], \
    device uchar* dst [[buffer(1)]], \
    constant FlipParams& p [[buffer(2)]], \
    uint2 gid [[thread_position_in_grid]], \
    uint2 tpg [[threads_per_grid]]) \
{ \
    runFlip<TYPE>(src, dst, p, gid, tpg); \
} \
kernel void flip_inplace_##TAG( \
    device uchar* data [[buffer(0)]], \
    constant FlipParams& p [[buffer(1)]], \
    uint2 gid [[thread_position_in_grid]], \
    uint2 tpg [[threads_per_grid]]) \
{ \
    runFlipInplace<TYPE>(data, p, gid, tpg); \
}

#define INST_TRANSPOSE_INPLACE_TILE16(TAG, TYPE) \
kernel void transpose_inplace16_##TAG( \
    device uchar* data [[buffer(0)]], \
    constant TransposeParams& p [[buffer(1)]], \
    uint2 tgPos [[threadgroup_position_in_grid]], \
    uint2 tid [[thread_position_in_threadgroup]]) \
{ \
    threadgroup TYPE tileA[16][17]; \
    threadgroup TYPE tileB[16][17]; \
    runTransposeInplaceTiled<TYPE, 16u, 8u>(data, p, tgPos, tid, tileA, tileB); \
}

#define INST_TRANSPOSE_INPLACE_TILE8(TAG, TYPE) \
kernel void transpose_inplace8_##TAG( \
    device uchar* data [[buffer(0)]], \
    constant TransposeParams& p [[buffer(1)]], \
    uint2 tgPos [[threadgroup_position_in_grid]], \
    uint2 tid [[thread_position_in_threadgroup]]) \
{ \
    threadgroup TYPE tileA[8][9]; \
    threadgroup TYPE tileB[8][9]; \
    runTransposeInplaceTiled<TYPE, 8u, 8u>(data, p, tgPos, tid, tileA, tileB); \
}

#define INST_TRANSPOSE_TILE32(TAG, TYPE) \
kernel void transpose32_##TAG( \
    device const uchar* src [[buffer(0)]], \
    device uchar* dst [[buffer(1)]], \
    constant TransposeParams& p [[buffer(2)]], \
    uint2 tgPos [[threadgroup_position_in_grid]], \
    uint2 tid [[thread_position_in_threadgroup]], \
    uint2 numTg [[threadgroups_per_grid]]) \
{ \
    threadgroup TYPE tile[32][33]; \
    runTranspose<TYPE, 32u, 8u>(src, dst, p, tgPos, tid, numTg, tile); \
}

#define INST_TRANSPOSE_TILE16(TAG, TYPE) \
kernel void transpose16_##TAG( \
    device const uchar* src [[buffer(0)]], \
    device uchar* dst [[buffer(1)]], \
    constant TransposeParams& p [[buffer(2)]], \
    uint2 tgPos [[threadgroup_position_in_grid]], \
    uint2 tid [[thread_position_in_threadgroup]], \
    uint2 numTg [[threadgroups_per_grid]]) \
{ \
    threadgroup TYPE tile[16][17]; \
    runTranspose<TYPE, 16u, 8u>(src, dst, p, tgPos, tid, numTg, tile); \
}

// Sizes where wide alignment == 1
INST_FLIP_PAIR(a1, uchar)
INST_TRANSPOSE_TILE32(a1, uchar)
INST_TRANSPOSE_INPLACE_TILE16(a1, uchar)

INST_FLIP_PAIR(a3, Bytes<3>)
INST_TRANSPOSE_TILE32(a3, Bytes<3>)
INST_TRANSPOSE_INPLACE_TILE16(a3, Bytes<3>)

// Sizes with wider natural alignment (both aligned and unaligned variants)
INST_FLIP_PAIR(a2, ushort)
INST_FLIP_PAIR(b2, Bytes<2>)
INST_TRANSPOSE_TILE32(a2, ushort)
INST_TRANSPOSE_TILE32(b2, Bytes<2>)
INST_TRANSPOSE_INPLACE_TILE16(a2, ushort)
INST_TRANSPOSE_INPLACE_TILE16(b2, Bytes<2>)

INST_FLIP_PAIR(a4, uint)
INST_FLIP_PAIR(b4, Bytes<4>)
INST_TRANSPOSE_TILE32(a4, uint)
INST_TRANSPOSE_TILE32(b4, Bytes<4>)
INST_TRANSPOSE_INPLACE_TILE16(a4, uint)
INST_TRANSPOSE_INPLACE_TILE16(b4, Bytes<4>)

INST_FLIP_PAIR(a6, Elem6)
INST_FLIP_PAIR(b6, Bytes<6>)
INST_TRANSPOSE_TILE32(a6, Elem6)
INST_TRANSPOSE_TILE32(b6, Bytes<6>)
INST_TRANSPOSE_INPLACE_TILE16(a6, Elem6)
INST_TRANSPOSE_INPLACE_TILE16(b6, Bytes<6>)

INST_FLIP_PAIR(a8, ulong)
INST_FLIP_PAIR(b8, Bytes<8>)
INST_TRANSPOSE_TILE32(a8, ulong)
INST_TRANSPOSE_TILE32(b8, Bytes<8>)
INST_TRANSPOSE_INPLACE_TILE16(a8, ulong)
INST_TRANSPOSE_INPLACE_TILE16(b8, Bytes<8>)

INST_FLIP_PAIR(a12, Elem12)
INST_FLIP_PAIR(b12, Bytes<12>)
INST_TRANSPOSE_TILE32(a12, Elem12)
INST_TRANSPOSE_TILE32(b12, Bytes<12>)
INST_TRANSPOSE_TILE16(a12, Elem12)
INST_TRANSPOSE_TILE16(b12, Bytes<12>)
INST_TRANSPOSE_INPLACE_TILE8(a12, Elem12)
INST_TRANSPOSE_INPLACE_TILE8(b12, Bytes<12>)

INST_FLIP_PAIR(a16, uint4)
INST_FLIP_PAIR(b16, Bytes<16>)
INST_TRANSPOSE_TILE16(a16, uint4)
INST_TRANSPOSE_TILE16(b16, Bytes<16>)
INST_TRANSPOSE_INPLACE_TILE8(a16, uint4)
INST_TRANSPOSE_INPLACE_TILE8(b16, Bytes<16>)

INST_FLIP_PAIR(a24, Elem24)
INST_FLIP_PAIR(b24, Bytes<24>)
INST_TRANSPOSE_TILE16(a24, Elem24)
INST_TRANSPOSE_TILE16(b24, Bytes<24>)
INST_TRANSPOSE_INPLACE_TILE8(a24, Elem24)
INST_TRANSPOSE_INPLACE_TILE8(b24, Bytes<24>)

INST_FLIP_PAIR(a32, Elem32)
INST_FLIP_PAIR(b32, Bytes<32>)
INST_TRANSPOSE_TILE16(a32, Elem32)
INST_TRANSPOSE_TILE16(b32, Bytes<32>)
INST_TRANSPOSE_INPLACE_TILE8(a32, Elem32)
INST_TRANSPOSE_INPLACE_TILE8(b32, Bytes<32>)

// Strided 2D device-to-device copy kernels.
kernel void copy2d_u8(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Copy2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tpg [[threads_per_grid]])
{
    for (ulong y = gid.y; y < ulong(p.rows); y += ulong(tpg.y))
    {
        device const uchar* srow = src + p.srcOffset + y * p.sstep;
        device uchar* drow = dst + p.dstOffset + y * p.dstep;
        for (ulong x = gid.x; x < p.widthBytes; x += ulong(tpg.x))
            drow[x] = srow[x];
    }
}

kernel void copy2d_u32(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Copy2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tpg [[threads_per_grid]])
{
    const ulong widthWords = p.widthBytes >> 2;
    for (ulong y = gid.y; y < ulong(p.rows); y += ulong(tpg.y))
    {
        device const uint* srow = reinterpret_cast<device const uint*>(src + p.srcOffset + y * p.sstep);
        device uint* drow = reinterpret_cast<device uint*>(dst + p.dstOffset + y * p.dstep);
        for (ulong x = gid.x; x < widthWords; x += ulong(tpg.x))
            drow[x] = srow[x];
    }
}

kernel void copy2d_u128(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Copy2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tpg [[threads_per_grid]])
{
    const ulong widthVecs = p.widthBytes >> 4;
    for (ulong y = gid.y; y < ulong(p.rows); y += ulong(tpg.y))
    {
        device const uint4* srow = reinterpret_cast<device const uint4*>(src + p.srcOffset + y * p.sstep);
        device uint4* drow = reinterpret_cast<device uint4*>(dst + p.dstOffset + y * p.dstep);
        for (ulong x = gid.x; x < widthVecs; x += ulong(tpg.x))
            drow[x] = srow[x];
    }
}
