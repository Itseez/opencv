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

// Nearest-neighbour resize of dst rows [range) for 2- and 4-byte pixels. x_ofs holds a source byte
// offset per dst column, y_ofs a source row per dst row. Returns false when this target has no
// vector path, and the caller then runs the generic scalar loop.
bool resizeNN2or4(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range);
int vresizeLanczos4_32f16u(const float** src, ushort* dst, const float* beta, int width);

// One dst row of an exact 2x INTER_LINEAR upscale of 8U: M is the nearer source row, F the other one.
void resizeLinear2xRow8u(const uchar* F, const uchar* M, uchar* D, int sw, int cn);
// Whether resizeLinear2xRow8u is faster here than the separable kernel for cn channels.
bool useLinear2xUp8u(int cn);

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

bool resizeNN2or4(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range)
{
#if (CV_SIMD || CV_SIMD_SCALABLE) && CV_SIMD_WIDTH >= 32
    const size_t pix_size = src.elemSize();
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

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
