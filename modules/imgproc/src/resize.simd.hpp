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

// One dst row of an exact 2x INTER_LINEAR upscale of 8U: M is the nearer source row, F the other one.
void resizeLinear2xRow8u(const uchar* F, const uchar* M, uchar* D, int sw, int cn);
// Whether resizeLinear2xRow8u is faster here than the separable kernel for cn channels.
bool useLinear2xUp8u(int cn);
// One dst row of 2x2 INTER_AREA. Returns how many elements it wrote.
int resizeArea2x2Row(const uchar* S, uchar* D, int w, int step, int cn);
int resizeArea2x2Row(const ushort* S, ushort* D, int w, int step, int cn);
int resizeArea2x2Row(const short* S, short* D, int w, int step, int cn);
int resizeArea2x2Row(const float* S, float* D, int w, int step, int cn);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

bool useLinear2xUp8u(int cn)
{
#if CV_SIMD
#if CV_SSE2 && !CV_AVX2
    // without AVX2, 3-channel rows are no faster than with the separable kernel
    if (cn == 3)
        return false;
#endif
    return cn <= 4;
#else
    CV_UNUSED(cn);
    return false;
#endif
}

// Same result as the fixed-point separable INTER_LINEAR: the horizontal pass gives 512*E for an even
// column (E = p[k-1] + 3*p[k]) and 512*O for an odd one (O = 3*p[k] + p[k+1]), and the vertical
// pass truncates each weighted row before the sum: ((F >> 2) + ((3*M) >> 2) + 2) >> 2.
static inline void linear2xPixel(const uchar* F, const uchar* M, uchar* D, int k, int sw, int cn)
{
    const int l = std::max(k - 1, 0)*cn, c = k*cn, r = std::min(k + 1, sw - 1)*cn;
    for (int i = 0; i < cn; i++)
    {
        const int Ef = F[l + i] + 3*F[c + i], Of = 3*F[c + i] + F[r + i];
        const int Em = M[l + i] + 3*M[c + i], Om = 3*M[c + i] + M[r + i];
        D[2*c + i] = (uchar)(((Ef >> 2) + ((3*Em) >> 2) + 2) >> 2);
        D[2*c + cn + i] = (uchar)(((Of >> 2) + ((3*Om) >> 2) + 2) >> 2);
    }
}

#if CV_SIMD
// side + 3*mid
static inline v_uint16 linear2xTap(const v_uint16& side, const v_uint16& mid)
{
    return v_add(v_add(side, mid), v_shl<1>(mid));
}

static inline v_uint16 linear2xMix(const v_uint16& f, const v_uint16& m)
{
    return v_shr<2>(v_add(v_add(v_shr<2>(f), v_shr<2>(v_add(m, v_shl<1>(m)))), vx_setall_u16(2)));
}

static inline v_uint8 linear2xMix(const v_uint8& fs, const v_uint8& fc, const v_uint8& ms, const v_uint8& mc)
{
    return v_pack(linear2xMix(linear2xTap(v_expand_low(fs), v_expand_low(fc)), linear2xTap(v_expand_low(ms), v_expand_low(mc))),
                  linear2xMix(linear2xTap(v_expand_high(fs), v_expand_high(fc)), linear2xTap(v_expand_high(ms), v_expand_high(mc))));
}

// Pixels [1, sw - 1) of 1-, 2- or 4-byte pixels. The last block is moved back to end at pixel sw - 2.
static int linear2xRowPacked(const uchar* F, const uchar* M, uchar* D, int sw, int cn)
{
    const int n = VTraits<v_uint8>::vlanes(), last = sw*cn - cn - n;
    if (last < cn)
        return 1;
    for (int x = cn; ; x += n)
    {
        x = std::min(x, last);
        const v_uint8 fc = vx_load(F + x), mc = vx_load(M + x);
        const v_uint8 e = linear2xMix(vx_load(F + x - cn), fc, vx_load(M + x - cn), mc);
        const v_uint8 o = linear2xMix(vx_load(F + x + cn), fc, vx_load(M + x + cn), mc);
        if (cn == 1)
            v_store_interleave(D + 2*x, e, o);
        else if (cn == 2)
            v_store_interleave((ushort*)(D + 2*x), v_reinterpret_as_u16(e), v_reinterpret_as_u16(o));
        else
            v_store_interleave((unsigned*)(D + 2*x), v_reinterpret_as_u32(e), v_reinterpret_as_u32(o));
        if (x == last)
            break;
    }
    return sw - 1;
}

static int linear2xRowC3(const uchar* F, const uchar* M, uchar* D, int sw)
{
    const int n = VTraits<v_uint8>::vlanes(), last = sw - 1 - n;
    if (last < 1)
        return 1;
    for (int k = 1; ; k += n)
    {
        k = std::min(k, last);
        v_uint8 f[3][3], m[3][3], lo[3], hi[3];
        for (int s = 0; s < 3; s++)
        {
            v_load_deinterleave(F + (k - 1 + s)*3, f[s][0], f[s][1], f[s][2]);
            v_load_deinterleave(M + (k - 1 + s)*3, m[s][0], m[s][1], m[s][2]);
        }
        for (int c = 0; c < 3; c++)
            v_zip(linear2xMix(f[0][c], f[1][c], m[0][c], m[1][c]),
                  linear2xMix(f[2][c], f[1][c], m[2][c], m[1][c]), lo[c], hi[c]);
        v_store_interleave(D + 6*k, lo[0], lo[1], lo[2]);
        v_store_interleave(D + 6*k + 3*n, hi[0], hi[1], hi[2]);
        if (k == last)
            break;
    }
    return sw - 1;
}
#endif

void resizeLinear2xRow8u(const uchar* F, const uchar* M, uchar* D, int sw, int cn)
{
    int k = 1;
#if CV_SIMD
    k = cn == 3 ? linear2xRowC3(F, M, D, sw) : linear2xRowPacked(F, M, D, sw, cn);
    vx_cleanup();
#endif
    linear2xPixel(F, M, D, 0, sw, cn);
    for (; k < sw; k++)
        linear2xPixel(F, M, D, k, sw, cn);
}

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

#if CV_SIMD
// the 2x2 sums of n = nlanes(WT) dst pixels of 3 channels, transposed to planar b, g, r
template<typename WT, typename ET>
static CV_ALWAYS_INLINE void areaSum2x2C3(const ET* S0, const ET* S1, WT& b, WT& g, WT& r)
{
    const int n = VTraits<WT>::nlanes;
    WT s[6], t[6];
    for (int i = 0; i < 6; i++)
    {
        if constexpr (sizeof(WT) == 16)
            s[i] = v_add(v_load_expand(S0 + i*n), v_load_expand(S1 + i*n));
        else
            s[i] = v_add(vx_load_expand(S0 + i*n), vx_load_expand(S1 + i*n));
    }
    for (int k = 1; k < n; k *= 2)
    {
        v_zip(s[0], s[3], t[0], t[1]); v_zip(s[1], s[4], t[2], t[3]); v_zip(s[2], s[5], t[4], t[5]);
        for (int i = 0; i < 6; i++)
            s[i] = t[i];
    }
    b = v_add(s[0], s[3]); g = v_add(s[1], s[4]); r = v_add(s[2], s[5]);
}

template<typename WT, typename ET>
static CV_ALWAYS_INLINE int resizeArea2x2C3(const ET* S0, const ET* S1, ET* D, int w)
{
    const int n = VTraits<WT>::nlanes;
    int dx = 0;
    for ( ; dx <= w - 6*n; dx += 6*n, S0 += 12*n, S1 += 12*n, D += 6*n)
    {
        WT bl, gl, rl, bh, gh, rh;
        areaSum2x2C3(S0, S1, bl, gl, rl);
        areaSum2x2C3(S0 + 6*n, S1 + 6*n, bh, gh, rh);
        v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
    }
    return dx;
}
#endif

int resizeArea2x2Row(const uchar* S, uchar* D, int w, int step, int cn)
{
#if CV_SIMD
    const int n = VTraits<v_uint16>::nlanes;
    int dx = 0;
    const uchar* S0 = S;
    const uchar* S1 = S0 + step;

    if (cn == 1)
    {
        const v_uint16 masklow = vx_setall_u16(0x00ff);
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            v_uint16 r0 = v_reinterpret_as_u16(vx_load(S0));
            v_uint16 r1 = v_reinterpret_as_u16(vx_load(S1));
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<8>(r0), v_and(r0, masklow)), v_shr<8>(r1)), v_and(r1, masklow)));
        }
    }
    else if (cn == 3)
    {
        // the 256-bit transpose is slower than the 128-bit one on cores with 128-bit SIMD units
#if CV_SIMD_WIDTH == 64
        dx = resizeArea2x2C3<v_uint16>(S0, S1, D, w);
#else
        dx = resizeArea2x2C3<v_uint16x8>(S0, S1, D, w);
#endif
    }
    else
    {
        CV_Assert(cn == 4);
        for ( ; dx <= w - 2*n; dx += 2*n, S0 += 4*n, S1 += 4*n, D += 2*n)
        {
            v_uint32 r00, r01, r10, r11;
            v_load_deinterleave((const unsigned*)S0, r00, r01);
            v_load_deinterleave((const unsigned*)S1, r10, r11);

            v_uint16 r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
            v_expand(v_reinterpret_as_u8(r00), r00l, r00h);
            v_expand(v_reinterpret_as_u8(r01), r01l, r01h);
            v_expand(v_reinterpret_as_u8(r10), r10l, r10h);
            v_expand(v_reinterpret_as_u8(r11), r11l, r11h);
            v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
        }
    }
    vx_cleanup();
    return dx;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

#if CV_SIMD
static inline v_uint32 areaAs32(const v_uint16& v) { return v_reinterpret_as_u32(v); }
static inline v_int32 areaAs32(const v_int16& v) { return v_reinterpret_as_s32(v); }
#if CV_SIMD_WIDTH >= 64
static inline v_uint16 areaAs16(const v_uint64& v) { return v_reinterpret_as_u16(v); }
static inline v_int16 areaAs16(const v_int64& v) { return v_reinterpret_as_s16(v); }
#endif
// the low 16 bits of every 32-bit lane, zero- or sign-extended
static inline v_uint32 areaLow16(const v_uint32& v) { return v_and(v, vx_setall_u32(0xffff)); }
static inline v_int32 areaLow16(const v_int32& v) { return v_shr<16>(v_shl<16>(v)); }

// 16U and 16S: VT is v_uint16 or v_int16
template<typename VT, typename T>
static int resizeArea2x2Row16(const T* S, T* D, int w, int step, int cn)
{
    typedef typename V_RegTraits<VT>::w_reg WT;
    const int n = VTraits<WT>::nlanes;
    int dx = 0;
    const T* S0 = S;
    const T* S1 = (const T*)((const uchar*)S + step);

    if (cn == 1)
    {
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            WT r0 = areaAs32(vx_load(S0)), r1 = areaAs32(vx_load(S1));
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<16>(r0), areaLow16(r0)), v_shr<16>(r1)), areaLow16(r1)));
        }
    }
    else if (cn == 3)
    {
#if CV_SIMD_WIDTH < 64
        for ( ; dx <= w - 4; dx += 3, S0 += 6, S1 += 6, D += 3)
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_load_expand(S0), v_load_expand(S0 + 3)), v_load_expand(S1)), v_load_expand(S1 + 3)));
#else
        dx = resizeArea2x2C3<WT>(S0, S1, D, w);
#endif
    }
    else
    {
        CV_Assert(cn == 4);
        for ( ; dx <= w - 2*n; dx += 2*n, S0 += 4*n, S1 += 4*n, D += 2*n)
        {
#if CV_SIMD_WIDTH >= 64
            typedef typename V_RegTraits<WT>::w_reg QT;
            typedef typename VTraits<QT>::lane_type QLT;
            QT r00, r01, r10, r11;
            v_load_deinterleave((const QLT*)S0, r00, r01);
            v_load_deinterleave((const QLT*)S1, r10, r11);

            WT r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
            v_expand(areaAs16(r00), r00l, r00h);
            v_expand(areaAs16(r01), r01l, r01h);
            v_expand(areaAs16(r10), r10l, r10h);
            v_expand(areaAs16(r11), r11l, r11h);
            v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
#else
            WT r0 = v_add(vx_load_expand(S0), vx_load_expand(S1));
            WT r1 = v_add(vx_load_expand(S0 + n), vx_load_expand(S1 + n));
            WT r2 = v_add(vx_load_expand(S0 + 2*n), vx_load_expand(S1 + 2*n));
            WT r3 = v_add(vx_load_expand(S0 + 3*n), vx_load_expand(S1 + 3*n));
#if CV_SIMD_WIDTH == 32
            WT t0, t1, t2, t3;
            v_recombine(r0, r1, t0, t1); v_recombine(r2, r3, t2, t3);
            r0 = t0; r1 = t1; r2 = t2; r3 = t3;
#endif
            v_store(D, v_rshr_pack<2>(v_add(r0, r1), v_add(r2, r3)));
#endif
        }
    }
    vx_cleanup();
    return dx;
}
#endif

int resizeArea2x2Row(const ushort* S, ushort* D, int w, int step, int cn)
{
#if CV_SIMD
    return resizeArea2x2Row16<v_uint16>(S, D, w, step, cn);
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

int resizeArea2x2Row(const short* S, short* D, int w, int step, int cn)
{
#if CV_SIMD
    return resizeArea2x2Row16<v_int16>(S, D, w, step, cn);
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

// For 1 and 4 channels the four floats of a cell are added as (a + b) + (c + d), a and b from the
// first row, at every vector width, so the result does not depend on the dispatched width.
int resizeArea2x2Row(const float* S, float* D, int w, int step, int cn)
{
#if CV_SIMD
    const float* S0 = S, * S1 = (const float*)((const uchar*)(S0) + step);
    int dx = 0;
    const v_float32x4 q = v_setall_f32(0.25f);

    if (cn == 1)
    {
        // 256-bit deinterleaves are slower than 128-bit ones on cores with 128-bit SIMD units
#if CV_SIMD_WIDTH == 64
        const int n = VTraits<v_float32>::nlanes;
        const v_float32 v_025 = vx_setall_f32(0.25f);
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            v_float32 r00, r01, r10, r11;
            v_load_deinterleave(S0, r00, r01);
            v_load_deinterleave(S1, r10, r11);
            v_store(D, v_mul(v_add(v_add(r00, r01), v_add(r10, r11)), v_025));
        }
#endif
        for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
        {
            v_float32x4 r00, r01, r10, r11;
            v_load_deinterleave(S0, r00, r01);
            v_load_deinterleave(S1, r10, r11);
            v_store(D, v_mul(v_add(v_add(r00, r01), v_add(r10, r11)), q));
        }
    }
    else if (cn == 4)
    {
#if CV_SIMD256
        const v_float32x8 v_025 = v256_setall_f32(0.25f);
        for ( ; dx <= w - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
        {
            v_float32x8 a0, b0, a1, b1;
            v_recombine(v256_load(S0), v256_load(S0 + 8), a0, b0);
            v_recombine(v256_load(S1), v256_load(S1 + 8), a1, b1);
            v_store(D, v_mul(v_add(v_add(a0, b0), v_add(a1, b1)), v_025));
        }
#endif
        for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            v_store(D, v_mul(v_add(v_add(v_load(S0), v_load(S0 + 4)), v_add(v_load(S1), v_load(S1 + 4))), q));
    }
    else if (cn == 3)
    {
        // ((a + b) + c) + d added to zero, as the scalar loop of resizeAreaFast_Invoker does
        const v_float32x4 z = v_setzero_f32();
        for ( ; dx <= w - 4; dx += 3, S0 += 6, S1 += 6, D += 3)
            v_store(D, v_mul(v_add(z, v_add(v_add(v_add(v_load(S0), v_load(S0 + 3)), v_load(S1)), v_load(S1 + 3))), q));
    }
    vx_cleanup();
    return dx;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
