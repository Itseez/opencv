/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "precomp.hpp"
#include "opencv2/core/hal/intrin.hpp"

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

// Nearest-neighbour resize of dst rows [range) for 2-, 3- and 4-byte pixels. x_ofs holds a source byte
// offset per dst column, y_ofs a source row per dst row. Returns false when this target has no
// vector path, and the caller then runs the generic scalar loop.
bool resizeNNVec(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range);
// One dst row of 8U INTER_AREA with integer scales. Returns how many elements it wrote.
int resizeAreaFastRowU8(const uchar* S, uchar* D, int w, int step, int scale_x, int scale_y, int cn);
int resizeArea4x4RowU8(const uchar* S, uchar* D, int w, int step, int cn);
int vresizeLanczos4_32f16u(const float** src, ushort* dst, const float* beta, int width);
// Tables of resizeNN1_vbmi: the window start of every dst vector (-1 if its source bytes do not
// fit one window) and the byte index of every dst pixel in its window, in a Mat so that its rows
// are 64-byte aligned. Left empty if there is nothing to vectorize.
void resizeNN1Tab_vbmi(const int* x_ofs, int width, int swidth, std::vector<int>& base, Mat& idx);
// Nearest-neighbour resize for 1-byte pixels, with the tables of resizeNN1Tab_vbmi.
void resizeNN1_vbmi(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs,
                    const int* base, const uchar* idx, const Range& range);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

// Nearest neighbour is a pure gather, so only targets with a gather instruction get a vector path:
// the 256- and 512-bit ones and RVV. On 128-bit targets the vector would be assembled from the
// same scalar loads the plain loop does.
#if (CV_SIMD || CV_SIMD_SCALABLE) && CV_SIMD_WIDTH >= 32

// 3-byte pixels: gather 4 bytes per pixel and drop every 4th. The vector loop stops where the
// 4-byte load or the whole-vector store would cross the end of the row.
static void resizeNN3(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs, const Range& range)
{
    const int width = dst.cols, VECSZ = VTraits<v_uint32>::vlanes();
    const int last_ofs = (src.cols - 1)*3;
    int vend = width - (VECSZ + 2)/3;
    while (vend > 0 && x_ofs[vend - 1] >= last_ofs)
        vend--;

    for (int y = range.start; y < range.end; y++)
    {
        const uchar* S = src.data + src.step*y_ofs[y];
        uchar* D = dst.data + dst.step*y;
        int x = 0;
        for (; x <= vend - VECSZ; x += VECSZ)
            v_store(D + x*3, v_pack_triplets(vx_lut_quads(S, x_ofs + x)));
        for (; x < width; x++)
        {
            const uchar* p = S + x_ofs[x];
            D[x*3] = p[0]; D[x*3 + 1] = p[1]; D[x*3 + 2] = p[2];
        }
    }
    vx_cleanup();
}

static void resizeNN4(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs, const Range& range)
{
    const int width = dst.cols, VECSZ = VTraits<v_int32>::vlanes();
    for (int y = range.start; y < range.end; y++)
    {
        const int* S = (const int*)(src.data + src.step*y_ofs[y]);
        int* D = (int*)(dst.data + dst.step*y);
        int x = 0;
        // x_ofs is in bytes; v_lut indexes 32-bit elements
        for (; x <= width - VECSZ; x += VECSZ)
            v_store(D + x, v_lut(S, v_shr<2>(vx_load(x_ofs + x))));
        for (; x < width; x++)
            D[x] = S[x_ofs[x] >> 2];
    }
    vx_cleanup();
}

// There is no 16-bit gather, so this fetches the 32-bit word that ends with each pixel, keeps its
// upper half and packs two such vectors into one. The word starts 2 bytes before the pixel, which
// leaves the pixels taken from source column 0 to the scalar loop; x_ofs never decreases, so they
// are a prefix of every row.
static void resizeNN2(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs, const Range& range)
{
    const int width = dst.cols;
    const int VECSZ = VTraits<v_uint16>::vlanes(), HALF = VTraits<v_uint32>::vlanes();
    int x0 = 0;
    while (x0 < width && x_ofs[x0] < 2)
        x0++;

    for (int y = range.start; y < range.end; y++)
    {
        const uchar* S = src.data + src.step*y_ofs[y];
        ushort* D = (ushort*)(dst.data + dst.step*y);
        int x = 0;
        for (; x < x0; x++)
            D[x] = *(const ushort*)(S + x_ofs[x]);
        for (; x <= width - VECSZ; x += VECSZ)
        {
            v_uint32 a = v_shr<16>(v_reinterpret_as_u32(vx_lut_quads((const schar*)(S - 2), x_ofs + x)));
            v_uint32 b = v_shr<16>(v_reinterpret_as_u32(vx_lut_quads((const schar*)(S - 2), x_ofs + x + HALF)));
            v_store(D + x, v_pack_u(v_reinterpret_as_s32(a), v_reinterpret_as_s32(b)));
        }
        for (; x < width; x++)
            D[x] = *(const ushort*)(S + x_ofs[x]);
    }
    vx_cleanup();
}

#endif

bool resizeNNVec(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range)
{
#if (CV_SIMD || CV_SIMD_SCALABLE) && CV_SIMD_WIDTH >= 32
    const size_t pix_size = src.elemSize();
    if (pix_size == 3)
    {
        resizeNN3(src, dst, x_ofs, y_ofs, range);
        return true;
    }
    if (pix_size == 4)
    {
        resizeNN4(src, dst, x_ofs, y_ofs, range);
        return true;
    }
    if (pix_size == 2)
    {
        resizeNN2(src, dst, x_ofs, y_ofs, range);
        return true;
    }
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(x_ofs); CV_UNUSED(y_ofs); CV_UNUSED(range);
#endif
    return false;
}

#if CV_SIMD
// saturate_cast<uchar>(s*(1.f/16)): s/16 rounded half to even
static inline v_uint32 areaRoundDiv16(const v_uint32& s)
{
    return v_shr<4>(v_add(s, v_add(vx_setall_u32(7), v_and(v_shr<4>(s), vx_setall_u32(1)))));
}

static int resizeArea4x4RowU8C1(const uchar* S, uchar* D, int w, int step)
{
    const int VECSZ = VTraits<v_uint8>::vlanes(), HALF = VTraits<v_uint16>::vlanes();
    const v_uint16 mask8 = vx_setall_u16(0xff);
    const v_uint32 mask16 = vx_setall_u32(0xffff);
    int dx = 0;
    for (; dx <= w - HALF; dx += HALF)
    {
        v_uint16 p0 = vx_setzero_u16(), p1 = vx_setzero_u16();
        const uchar* p = S + dx*4;
        for (int k = 0; k < 4; k++, p += step)
        {
            v_uint16 r0 = v_reinterpret_as_u16(vx_load(p)), r1 = v_reinterpret_as_u16(vx_load(p + VECSZ));
            p0 = v_add(p0, v_add(v_shr<8>(r0), v_and(r0, mask8)));
            p1 = v_add(p1, v_add(v_shr<8>(r1), v_and(r1, mask8)));
        }
        v_uint32 q0 = v_reinterpret_as_u32(p0), q1 = v_reinterpret_as_u32(p1);
        q0 = v_add(v_shr<16>(q0), v_and(q0, mask16));
        q1 = v_add(v_shr<16>(q1), v_and(q1, mask16));
        v_pack_store(D + dx, v_pack(areaRoundDiv16(q0), areaRoundDiv16(q1)));
    }
    return dx;
}

// one quarter of a dst vector: QUART pixels of every channel from the 4 rows
template<int CN>
static inline void resizeArea4x4QuartU8(const uchar* p, int step, v_uint32 (&q)[CN])
{
    const v_uint8 ones = vx_setall_u8(1);
    for (int c = 0; c < CN; c++)
        q[c] = vx_setzero_u32();
    for (int k = 0; k < 4; k++, p += step)
    {
        v_uint8 s[CN];
        if constexpr (CN == 3)
            v_load_deinterleave(p, s[0], s[1], s[2]);
        else
            v_load_deinterleave(p, s[0], s[1], s[2], s[3]);
        for (int c = 0; c < CN; c++)
            q[c] = v_dotprod_expand(s[c], ones, q[c]);
    }
    for (int c = 0; c < CN; c++)
        q[c] = areaRoundDiv16(q[c]);
}

template<int CN>
static int resizeArea4x4RowU8Cn(const uchar* S, uchar* D, int w, int step)
{
    const int VECSZ = VTraits<v_uint8>::vlanes(), QUART = VTraits<v_uint32>::vlanes();
    int dx = 0;
    for (; dx <= w - VECSZ*CN; dx += VECSZ*CN)
    {
        const uchar* p = S + dx*4;
        v_uint32 q0[CN], q1[CN];
        v_uint16 h[CN];
        v_uint8 d[CN];
        resizeArea4x4QuartU8<CN>(p, step, q0);
        resizeArea4x4QuartU8<CN>(p + QUART*4*CN, step, q1);
        for (int c = 0; c < CN; c++)
            h[c] = v_pack(q0[c], q1[c]);
        resizeArea4x4QuartU8<CN>(p + QUART*8*CN, step, q0);
        resizeArea4x4QuartU8<CN>(p + QUART*12*CN, step, q1);
        for (int c = 0; c < CN; c++)
            d[c] = v_pack(h[c], v_pack(q0[c], q1[c]));
        if constexpr (CN == 3)
            v_store_interleave(D + dx, d[0], d[1], d[2]);
        else
            v_store_interleave(D + dx, d[0], d[1], d[2], d[3]);
    }
    return dx;
}
#endif

int resizeArea4x4RowU8(const uchar* S, uchar* D, int w, int step, int cn)
{
#if CV_SIMD
    const int dx = cn == 1 ? resizeArea4x4RowU8C1(S, D, w, step) :
                   cn == 3 ? resizeArea4x4RowU8Cn<3>(S, D, w, step) :
                   cn == 4 ? resizeArea4x4RowU8Cn<4>(S, D, w, step) : 0;
    vx_cleanup();
    return dx;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

// Column sums of the scale_y rows in 16 bits, then scale_x neighbours per channel; the sum is
// scaled as in the scalar loop of resizeAreaFast_Invoker.
int resizeAreaFastRowU8(const uchar* S, uchar* D, int w, int step, int scale_x, int scale_y, int cn)
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    enum { MAX_SPAN = 1024, MAX_ROWS = 257 };
    const int VECSZ = VTraits<v_uint8>::vlanes(), HALF = VTraits<v_uint16>::vlanes();
    const int QUART = VTraits<v_int32>::vlanes();
    const int span = scale_x*cn; // source elements under one dst pixel
    if (span > MAX_SPAN || scale_y > MAX_ROWS)
        return 0;
    const int swidth = (w/cn)*span, block = (MAX_SPAN/span)*span;
    const float scale = 1.f/(scale_x*scale_y);
    const v_float32 vscale = vx_setall_f32(scale);
    ushort colsum[MAX_SPAN + VTraits<v_uint8>::max_nlanes];
    int sums[MAX_SPAN];

    for (int sx = 0; sx < swidth; sx += block, S += block)
    {
        const int len = std::min(block, swidth - sx);
        int i = 0;
        // a vector may run into the next block, but not past the row end
        for (; i < len && sx + i <= swidth - VECSZ; i += VECSZ)
        {
            v_uint16 s0 = vx_setzero_u16(), s1 = vx_setzero_u16();
            const uchar* p = S + i;
            for (int k = 0; k < scale_y; k++, p += step)
            {
                v_uint16 a0, a1;
                v_expand(vx_load(p), a0, a1);
                s0 = v_add(s0, a0);
                s1 = v_add(s1, a1);
            }
            v_store(colsum + i, s0);
            v_store(colsum + i + HALF, s1);
        }
        for (; i < len; i++)
        {
            int sum = 0;
            const uchar* p = S + i;
            for (int k = 0; k < scale_y; k++, p += step)
                sum += *p;
            colsum[i] = (ushort)sum;
        }

        const int n = len/scale_x; // dst elements in the block
        const ushort* q = colsum;
        for (int j = 0; j < n; j += cn, q += span)
            for (int c = 0; c < cn; c++)
            {
                int sum = 0;
                for (int k = c; k < span; k += cn)
                    sum += q[k];
                sums[j + c] = sum;
            }

        auto scaled = [&](const int* s) { return v_round(v_mul(v_cvt_f32(vx_load(s)), vscale)); };
        int j = 0;
        for (; j <= n - VECSZ; j += VECSZ)
            v_store(D + j, v_pack_u(v_pack(scaled(sums + j), scaled(sums + j + QUART)),
                                    v_pack(scaled(sums + j + 2*QUART), scaled(sums + j + 3*QUART))));
        for (; j < n; j++)
            D[j] = saturate_cast<uchar>(sums[j]*scale);
        D += n;
    }
    vx_cleanup();
    return w;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step);
    CV_UNUSED(scale_x); CV_UNUSED(scale_y); CV_UNUSED(cn);
    return 0;
#endif
}

// Vertical Lanczos4 pass, float rows to ushort. Returns how many elements it wrote; the caller
// finishes the row.
int vresizeLanczos4_32f16u(const float** src, ushort* dst, const float* beta, int width)
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_float32>::vlanes();
    const float *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3],
                *S4 = src[4], *S5 = src[5], *S6 = src[6], *S7 = src[7];
    const v_float32 b0 = vx_setall_f32(beta[0]), b1 = vx_setall_f32(beta[1]),
                    b2 = vx_setall_f32(beta[2]), b3 = vx_setall_f32(beta[3]),
                    b4 = vx_setall_f32(beta[4]), b5 = vx_setall_f32(beta[5]),
                    b6 = vx_setall_f32(beta[6]), b7 = vx_setall_f32(beta[7]);
    int x = 0;
    for (; x <= width - 2*VECSZ; x += 2*VECSZ)
    {
        const int x1 = x + VECSZ;
        v_float32 d0 = v_mul(vx_load(S0 + x), b0), d1 = v_mul(vx_load(S0 + x1), b0);
        d0 = v_muladd(vx_load(S1 + x), b1, d0); d1 = v_muladd(vx_load(S1 + x1), b1, d1);
        d0 = v_muladd(vx_load(S2 + x), b2, d0); d1 = v_muladd(vx_load(S2 + x1), b2, d1);
        d0 = v_muladd(vx_load(S3 + x), b3, d0); d1 = v_muladd(vx_load(S3 + x1), b3, d1);
        d0 = v_muladd(vx_load(S4 + x), b4, d0); d1 = v_muladd(vx_load(S4 + x1), b4, d1);
        d0 = v_muladd(vx_load(S5 + x), b5, d0); d1 = v_muladd(vx_load(S5 + x1), b5, d1);
        d0 = v_muladd(vx_load(S6 + x), b6, d0); d1 = v_muladd(vx_load(S6 + x1), b6, d1);
        d0 = v_muladd(vx_load(S7 + x), b7, d0); d1 = v_muladd(vx_load(S7 + x1), b7, d1);
        v_store(dst + x, v_pack_u(v_round(d0), v_round(d1)));
    }
    vx_cleanup();
    return x;
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(beta); CV_UNUSED(width);
    return 0;
#endif
}

// x_ofs never decreases, so the source bytes of a dst vector mostly fit a 256-byte window,
// which is loaded once and permuted.
void resizeNN1Tab_vbmi(const int* x_ofs, int width, int swidth, std::vector<int>& base, Mat& idx)
{
    base.clear();
    idx.release();
#if CV_AVX_512VBMI
    const int VECSZ = VTraits<v_uint8>::vlanes(), WINSZ = 256;
    const int nvec = width/VECSZ;
    std::vector<int> b(nvec);
    bool found = false;
    for (int i = 0; i < nvec; i++)
    {
        const int* ofs = x_ofs + i*VECSZ;
        b[i] = ofs[VECSZ - 1] - ofs[0] < WINSZ ? std::max(std::min(ofs[0], swidth - WINSZ), 0) : -1;
        found = found || b[i] >= 0;
    }
    if (!found)
        return;

    idx.create(1, nvec*VECSZ, CV_8U);
    uchar* id = idx.ptr();
    for (int i = 0; i < nvec; i++)
        if (b[i] >= 0)
            for (int j = 0; j < VECSZ; j++)
            {
                const int d = x_ofs[i*VECSZ + j] - b[i];
                CV_DbgAssert(0 <= d && d < WINSZ);
                id[i*VECSZ + j] = (uchar)d;
            }
    base.swap(b);
#else
    CV_UNUSED(x_ofs); CV_UNUSED(width); CV_UNUSED(swidth);
#endif
}

void resizeNN1_vbmi(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs,
                    const int* base, const uchar* idx, const Range& range)
{
#if CV_AVX_512VBMI
    const int width = dst.cols, swidth = src.cols, VECSZ = VTraits<v_uint8>::vlanes(), WINSZ = 256;
    const int nvec = width/VECSZ;
    uchar CV_DECL_ALIGNED(64) rowbuf[WINSZ] = {0};
    for (int y = range.start; y < range.end; y++)
    {
        const uchar* S = src.data + src.step*y_ofs[y];
        uchar* D = dst.data + dst.step*y;
        if (swidth < WINSZ)
        {
            // short row: copy it so that a whole window can be loaded
            memcpy(rowbuf, S, swidth);
            S = rowbuf;
        }
        int x = 0;
        for (int i = 0; i < nvec; i++, x += VECSZ)
        {
            if (base[i] >= 0)
                v_store(D + x, v_lut(S + base[i], vx_load(idx + x)));
            else
                for (int j = 0; j < VECSZ; j++)
                    D[x + j] = S[x_ofs[x + j]];
        }
        for (; x < width; x++)
            D[x] = S[x_ofs[x]];
    }
    vx_cleanup();
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(x_ofs); CV_UNUSED(y_ofs);
    CV_UNUSED(base); CV_UNUSED(idx); CV_UNUSED(range);
#endif
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
