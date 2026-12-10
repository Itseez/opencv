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
// Copyright (C) 2000-2008, 2017, Intel Corporation, all rights reserved.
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

/* ////////////////////////////////////////////////////////////////////
//
//  Geometrical transforms on images and matrices: rotation, zoom etc.
//
// */

#include "precomp.hpp"
#include "opencl_kernels_imgproc.hpp"
#include "hal_replacement.hpp"
#include "opencv2/core/hal/intrin.hpp"
#include "opencv2/core/utils/buffer_area.private.hpp"

#include "resize.simd.hpp"
#include "resize.simd_declarations.hpp"

#include "opencv2/core/softfloat.hpp"
#include "fixedpoint.inl.hpp"

#include <iostream>
#include <array>

using namespace cv;

namespace
{

template <typename ET, bool needsign> struct fixedtype { typedef fixedpoint64 type; };
template <> struct fixedtype<uint32_t, false> { typedef ufixedpoint64 type; };
template <bool needsign> struct fixedtype<int16_t, needsign> { typedef fixedpoint32 type; };
template <> struct fixedtype<uint16_t, false> { typedef ufixedpoint32 type; };
template <bool needsign> struct fixedtype<int8_t, needsign> { typedef fixedpoint32 type; };
template <> struct fixedtype<uint8_t, false> { typedef ufixedpoint16 type; };

//FT is fixedtype<ET, needsign>::type
template <typename ET, typename FT, int n, bool mulall>
static void hlineResize(ET* src, int cn, int *ofst, FT* m, FT* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    for (; i < dst_min; i++, m += n) // Points that fall left from src image so became equal to leftmost src point
    {
        for (int j = 0; j < cn; j++, dst++)
        {
            *dst = src[j];
        }
    }
    for (; i < dst_max; i++, m += n)
    {
        ET* src_ofst = src + cn*ofst[i];
        for (int j = 0; j < cn; j++, dst++)
        {
            *dst = (mulall || !m[0].isZero()) ? m[0] * src_ofst[j] : FT::zero();
            for (int k = 1; k < n; k++)
            {
                *dst = *dst + ((mulall || !m[k].isZero()) ? m[k] * src_ofst[j+k*cn] : FT::zero());
            }
        }
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    ET* src_last = src + cn*ofst[dst_width - 1];
    for (; i < dst_width; i++) // Points that fall right from src image so became equal to rightmost src point
    {
        for (int j = 0; j < cn; j++, dst++)
        {
            *dst = src_last[j];
        }
    }
}
template <typename ET, typename FT, int n, bool mulall, int cncnt> struct hline
{
    static void ResizeCn(ET* src, int cn, int *ofst, FT* m, FT* dst, int dst_min, int dst_max, int dst_width)
    {
        hlineResize<ET, FT, n, mulall>(src, cn, ofst, m, dst, dst_min, dst_max, dst_width);
    }
};
// Merges the four hand-unrolled hline<…,2,true,cncnt> specializations; compile-time cncnt unrolls the channel loop to byte-identical code.
template <typename ET, typename FT, int cncnt> struct hline<ET, FT, 2, true, cncnt>
{
    static void ResizeCn(ET* src, int, int *ofst, FT* m, FT* dst, int dst_min, int dst_max, int dst_width)
    {
        int i = 0;
        FT src0[cncnt];
        for (int c = 0; c < cncnt; c++) src0[c] = FT(src[c]);
        for (; i < dst_min; i++, m += 2) // Points that fall left from src image so became equal to leftmost src point
            for (int c = 0; c < cncnt; c++)
                *(dst++) = src0[c];
        for (; i < dst_max; i++, m += 2)
        {
            ET* px = src + cncnt*ofst[i];
            for (int c = 0; c < cncnt; c++)
                *(dst++) = m[0] * px[c] + m[1] * px[c + cncnt];
        }
        // Avoid reading a potentially unset ofst, leading to a random memory read.
        if (i >= dst_width) {
            return;
        }
        ET* px_last = src + cncnt*ofst[dst_width - 1];
        for (int c = 0; c < cncnt; c++) src0[c] = px_last[c];
        for (; i < dst_width; i++) // Points that fall right from src image so became equal to rightmost src point
            for (int c = 0; c < cncnt; c++)
                *(dst++) = src0[c];
    }
};
// Merged hline<…,4,true,cncnt>; preserves the original n=4 quirk of reading src (not src+cncnt*ofst[i]) byte-for-byte.
template <typename ET, typename FT, int cncnt> struct hline<ET, FT, 4, true, cncnt>
{
    static void ResizeCn(ET* src, int, int *ofst, FT* m, FT* dst, int dst_min, int dst_max, int dst_width)
    {
        int i = 0;
        FT src0[cncnt];
        for (int c = 0; c < cncnt; c++) src0[c] = FT(src[c]);
        for (; i < dst_min; i++, m += 4) // Points that fall left from src image so became equal to leftmost src point
            for (int c = 0; c < cncnt; c++)
                *(dst++) = src0[c];
        for (; i < dst_max; i++, m += 4)
        {
            for (int c = 0; c < cncnt; c++)
                *(dst++) = m[0] * src[c] + m[1] * src[c + cncnt] + m[2] * src[c + 2*cncnt] + m[3] * src[c + 3*cncnt];
        }
        // Avoid reading a potentially unset ofst, leading to a random memory read.
        if (i >= dst_width) {
            return;
        }
        ET* px_last = src + cncnt*ofst[dst_width - 1];
        for (int c = 0; c < cncnt; c++) src0[c] = px_last[c];
        for (; i < dst_width; i++) // Points that fall right from src image so became equal to rightmost src point
            for (int c = 0; c < cncnt; c++)
                *(dst++) = src0[c];
    }
};
template <typename ET, typename FT, int n, bool mulall, int cncnt>
static void hlineResizeCn(ET* src, int cn, int *ofst, FT* m, FT* dst, int dst_min, int dst_max, int dst_width)
{
    hline<ET, FT, n, mulall, cncnt>::ResizeCn(src, cn, ofst, m, dst, dst_min, dst_max, dst_width);
}

template <>
void hlineResizeCn<uint8_t, ufixedpoint16, 2, true, 1>(uint8_t* src, int, int *ofst, ufixedpoint16* m, ufixedpoint16* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    ufixedpoint16 src_0(src[0]);
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint16>::vlanes();
    v_uint16 v_src_0 = vx_setall_u16(*((uint16_t*)&src_0));
    for (; i <= dst_min - VECSZ; i += VECSZ, m += 2*VECSZ, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_src_0);
    }
#endif
    for (; i < dst_min; i++, m += 2)
    {
        *(dst++) = src_0;
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    for (; i <= dst_max - 2*VECSZ; i += 2*VECSZ, m += 4*VECSZ, dst += 2*VECSZ)
    {
        v_uint16 v_src0, v_src1;
        v_expand(vx_lut_pairs(src, ofst + i), v_src0, v_src1);
        v_store((uint16_t*)dst      , v_pack(v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), vx_load((int16_t*)m))),
                                             v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), vx_load((int16_t*)m + VECSZ)))));
        v_expand(vx_lut_pairs(src, ofst + i + VECSZ), v_src0, v_src1);
        v_store((uint16_t*)dst+VECSZ, v_pack(v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), vx_load((int16_t*)m + 2*VECSZ))),
                                             v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), vx_load((int16_t*)m + 3*VECSZ)))));
    }
    if (i <= dst_max - VECSZ)
    {
        v_uint16 v_src0, v_src1;
        v_expand(vx_lut_pairs(src, ofst + i), v_src0, v_src1);
        v_store((uint16_t*)dst, v_pack(v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), vx_load((int16_t*)m))),
                                       v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), vx_load((int16_t*)m + VECSZ)))));
        i += VECSZ; m += 2*VECSZ; dst += VECSZ;
    }
#endif
    for (; i < dst_max; i += 1, m += 2)
    {
        uint8_t* px = src + ofst[i];
        *(dst++) = m[0] * px[0] + m[1] * px[1];
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    src_0 = (src + ofst[dst_width - 1])[0];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_src_0 = vx_setall_u16(*((uint16_t*)&src_0));
    for (; i <= dst_width - VECSZ; i += VECSZ, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_src_0);
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = src_0;
    }
}
template <>
void hlineResizeCn<uint8_t, ufixedpoint16, 2, true, 2>(uint8_t* src, int, int *ofst, ufixedpoint16* m, ufixedpoint16* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    union {
        uint32_t d;
        uint16_t w[2];
    } srccn;
    ((ufixedpoint16*)(srccn.w))[0] = src[0];
    ((ufixedpoint16*)(srccn.w))[1] = src[1];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint16>::vlanes();
    v_uint16 v_srccn = v_reinterpret_as_u16(vx_setall_u32(srccn.d));
    for (; i <= dst_min - VECSZ/2; i += VECSZ/2, m += VECSZ, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_min; i++, m += 2)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    for (; i <= dst_max - VECSZ/2; i += VECSZ/2, m += VECSZ, dst += VECSZ)
    {
        v_uint16 v_src0, v_src1;
        v_expand(v_interleave_pairs(v_reinterpret_as_u8(vx_lut_pairs((uint16_t*)src, ofst + i))), v_src0, v_src1);

        v_uint32 v_mul = vx_load((uint32_t*)m);//AaBbCcDd
        v_uint32 v_zip0, v_zip1;
        v_zip(v_mul, v_mul, v_zip0, v_zip1);//AaAaBbBb CcCcDdDd
        v_uint32 v_res0 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), v_reinterpret_as_s16(v_zip0)));
        v_uint32 v_res1 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), v_reinterpret_as_s16(v_zip1)));
        v_store((uint16_t*)dst, v_pack(v_res0, v_res1));//AB1AB2CD1CD2
    }
#endif
    for (; i < dst_max; i += 1, m += 2)
    {
        uint8_t* px = src + 2 * ofst[i];
        *(dst++) = m[0] * px[0] + m[1] * px[2];
        *(dst++) = m[0] * px[1] + m[1] * px[3];
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    ((ufixedpoint16*)(srccn.w))[0] = (src + 2 * ofst[dst_width - 1])[0]; ((ufixedpoint16*)(srccn.w))[1] = (src + 2 * ofst[dst_width - 1])[1];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_srccn = v_reinterpret_as_u16(vx_setall_u32(srccn.d));
    for (; i <= dst_width - VECSZ/2; i += VECSZ/2, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
    }
}
template <>
void hlineResizeCn<uint8_t, ufixedpoint16, 2, true, 3>(uint8_t* src, int, int *ofst, ufixedpoint16* m, ufixedpoint16* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    union {
        uint64_t q;
        uint16_t w[4];
    } srccn;
    ((ufixedpoint16*)(srccn.w))[0] = src[0];
    ((ufixedpoint16*)(srccn.w))[1] = src[1];
    ((ufixedpoint16*)(srccn.w))[2] = src[2];
    ((ufixedpoint16*)(srccn.w))[3] = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint16>::vlanes();
    v_uint16 v_srccn = v_pack_triplets(v_reinterpret_as_u16(vx_setall_u64(srccn.q)));
    for (; i <= dst_min - (VECSZ+2)/3; i += VECSZ/4, m += VECSZ/2, dst += 3*VECSZ/4) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_min; i++, m += 2)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[2];
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    CV_DECL_ALIGNED(CV_SIMD_WIDTH) int ofst3[VTraits<v_uint16>::max_nlanes/2];
    for (; i <= dst_max - (3*VECSZ/4 + (VECSZ+2)/3); i += VECSZ/2, m += VECSZ, dst += 3*VECSZ/2)
    {
        v_store(ofst3, v_mul(vx_load(ofst + i), vx_setall_s32(3)));
        v_uint8 v_src01, v_src23;
        v_uint16 v_src0, v_src1, v_src2, v_src3;
        v_zip(vx_lut_quads(src, ofst3), v_reinterpret_as_u8(v_shr<8>(v_reinterpret_as_u32(vx_lut_quads(src+2, ofst3)))), v_src01, v_src23);
        v_expand(v_src01, v_src0, v_src1);
        v_expand(v_src23, v_src2, v_src3);

        v_uint32 v_mul0, v_mul1, v_mul2, v_mul3, v_tmp;
        v_mul0 = vx_load((uint32_t*)m);//AaBbCcDd
        v_zip(v_mul0, v_mul0, v_mul3, v_tmp );//AaAaBbBb CcCcDdDd
        v_zip(v_mul3, v_mul3, v_mul0, v_mul1);//AaAaAaAa BbBbBbBb
        v_zip(v_tmp , v_tmp , v_mul2, v_mul3);//CcCcCcCc DdDdDdDd

        v_uint32 v_res0 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), v_reinterpret_as_s16(v_mul0)));
        v_uint32 v_res1 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), v_reinterpret_as_s16(v_mul1)));
        v_uint32 v_res2 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src2), v_reinterpret_as_s16(v_mul2)));
        v_uint32 v_res3 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src3), v_reinterpret_as_s16(v_mul3)));
        v_store((uint16_t*)dst            , v_pack_triplets(v_pack(v_res0, v_res1)));
        v_store((uint16_t*)dst + 3*VECSZ/4, v_pack_triplets(v_pack(v_res2, v_res3)));
    }
#endif
    for (; i < dst_max; i += 1, m += 2)
    {
        uint8_t* px = src + 3 * ofst[i];
        *(dst++) = m[0] * px[0] + m[1] * px[3];
        *(dst++) = m[0] * px[1] + m[1] * px[4];
        *(dst++) = m[0] * px[2] + m[1] * px[5];
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    ((ufixedpoint16*)(srccn.w))[0] = (src + 3*ofst[dst_width - 1])[0];
    ((ufixedpoint16*)(srccn.w))[1] = (src + 3*ofst[dst_width - 1])[1];
    ((ufixedpoint16*)(srccn.w))[2] = (src + 3*ofst[dst_width - 1])[2];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_srccn = v_pack_triplets(v_reinterpret_as_u16(vx_setall_u64(srccn.q)));
    for (; i <= dst_width - (VECSZ+2)/3; i += VECSZ/4, dst += 3*VECSZ/4) // Points that fall right from src image so became equal to rightmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[2];
    }
}
template <>
void hlineResizeCn<uint8_t, ufixedpoint16, 2, true, 4>(uint8_t* src, int, int *ofst, ufixedpoint16* m, ufixedpoint16* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    union {
        uint64_t q;
        uint16_t w[4];
    } srccn;
    ((ufixedpoint16*)(srccn.w))[0] = src[0];
    ((ufixedpoint16*)(srccn.w))[1] = src[1];
    ((ufixedpoint16*)(srccn.w))[2] = src[2];
    ((ufixedpoint16*)(srccn.w))[3] = src[3];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint16>::vlanes();
    v_uint16 v_srccn = v_reinterpret_as_u16(vx_setall_u64(srccn.q));
    for (; i <= dst_min - VECSZ/4; i += VECSZ/4, m += VECSZ/2, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_min; i++, m += 2)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[2];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[3];
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    for (; i <= dst_max - VECSZ/2; i += VECSZ/2, m += VECSZ, dst += 2*VECSZ)
    {
        v_uint16 v_src0, v_src1, v_src2, v_src3;
        v_expand(v_interleave_quads(v_reinterpret_as_u8(vx_lut_pairs((uint32_t*)src, ofst + i))), v_src0, v_src1);
        v_expand(v_interleave_quads(v_reinterpret_as_u8(vx_lut_pairs((uint32_t*)src, ofst + i + VECSZ/4))), v_src2, v_src3);

        v_uint32 v_mul0, v_mul1, v_mul2, v_mul3, v_tmp;
        v_mul0 = vx_load((uint32_t*)m);//AaBbCcDd
        v_zip(v_mul0, v_mul0, v_mul3, v_tmp );//AaAaBbBb CcCcDdDd
        v_zip(v_mul3, v_mul3, v_mul0, v_mul1);//AaAaAaAa BbBbBbBb
        v_zip(v_tmp , v_tmp , v_mul2, v_mul3);//CcCcCcCc DdDdDdDd

        v_uint32 v_res0 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src0), v_reinterpret_as_s16(v_mul0)));
        v_uint32 v_res1 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src1), v_reinterpret_as_s16(v_mul1)));
        v_uint32 v_res2 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src2), v_reinterpret_as_s16(v_mul2)));
        v_uint32 v_res3 = v_reinterpret_as_u32(v_dotprod(v_reinterpret_as_s16(v_src3), v_reinterpret_as_s16(v_mul3)));
        v_store((uint16_t*)dst        , v_pack(v_res0, v_res1));
        v_store((uint16_t*)dst + VECSZ, v_pack(v_res2, v_res3));
    }
#endif
    for (; i < dst_max; i += 1, m += 2)
    {
        uint8_t* px = src + 4 * ofst[i];
        *(dst++) = m[0] * px[0] + m[1] * px[4];
        *(dst++) = m[0] * px[1] + m[1] * px[5];
        *(dst++) = m[0] * px[2] + m[1] * px[6];
        *(dst++) = m[0] * px[3] + m[1] * px[7];
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    ((ufixedpoint16*)(srccn.w))[0] = (src + 4 * ofst[dst_width - 1])[0]; ((ufixedpoint16*)(srccn.w))[1] = (src + 4 * ofst[dst_width - 1])[1];
    ((ufixedpoint16*)(srccn.w))[2] = (src + 4 * ofst[dst_width - 1])[2]; ((ufixedpoint16*)(srccn.w))[3] = (src + 4 * ofst[dst_width - 1])[3];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_srccn = v_reinterpret_as_u16(vx_setall_u64(srccn.q));
    for (; i <= dst_width - VECSZ/4; i += VECSZ/4, dst += VECSZ) // Points that fall right from src image so became equal to rightmost src point
    {
        v_store((uint16_t*)dst, v_srccn);
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = ((ufixedpoint16*)(srccn.w))[0];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[1];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[2];
        *(dst++) = ((ufixedpoint16*)(srccn.w))[3];
    }
}
template <>
void hlineResizeCn<uint16_t, ufixedpoint32, 2, true, 1>(uint16_t* src, int, int *ofst, ufixedpoint32* m, ufixedpoint32* dst, int dst_min, int dst_max, int dst_width)
{
    int i = 0;
    ufixedpoint32 src_0(src[0]);
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint32>::vlanes();
    v_uint32 v_src_0 = vx_setall_u32(*((uint32_t*)&src_0));
    for (; i <= dst_min - VECSZ; i += VECSZ, m += 2*VECSZ, dst += VECSZ) // Points that fall left from src image so became equal to leftmost src point
    {
        v_store((uint32_t*)dst, v_src_0);
    }
#endif
    for (; i < dst_min; i++, m += 2)
    {
        *(dst++) = src_0;
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    for (; i <= dst_max - VECSZ; i += VECSZ, m += 2*VECSZ, dst += VECSZ)
    {
        v_uint32 v_src0, v_src1;
        v_expand(vx_lut_pairs(src, ofst + i), v_src0, v_src1);

        v_uint64 v_res0 = v_reinterpret_as_u64(v_mul(v_src0, vx_load((uint32_t *)m)));
        v_uint64 v_res1 = v_reinterpret_as_u64(v_mul(v_src1, vx_load((uint32_t *)m + VECSZ)));
        v_store((uint32_t*)dst, v_pack(v_add(v_and(v_res0, vx_setall_u64(0xFFFFFFFF)), v_shr<32>(v_res0)),
                                       v_add(v_and(v_res1, vx_setall_u64(0xFFFFFFFF)), v_shr<32>(v_res1))));
    }
#endif
    for (; i < dst_max; i += 1, m += 2)
    {
        uint16_t* px = src + ofst[i];
        *(dst++) = m[0] * px[0] + m[1] * px[1];
    }
    // Avoid reading a potentially unset ofst, leading to a random memory read.
    if (i >= dst_width) {
        return;
    }
    src_0 = (src + ofst[dst_width - 1])[0];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_src_0 = vx_setall_u32(*((uint32_t*)&src_0));
    for (; i <= dst_width - VECSZ; i += VECSZ, dst += VECSZ)
    {
        v_store((uint32_t*)dst, v_src_0);
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = src_0;
    }
}

template <typename ET, typename FT>
void vlineSet(FT* src, ET* dst, int dst_width)
{
    for (int i = 0; i < dst_width; i++)
        dst[i] = src[i];
}
template <>
void vlineSet<uint8_t, ufixedpoint16>(ufixedpoint16* src, uint8_t* dst, int dst_width)
{
    int i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint8>::vlanes();
    const v_uint16 v_fixedRound = vx_setall_u16((uint16_t)((1U << 8) >> 1));
    for (; i <= dst_width - VECSZ; i += VECSZ, src += VECSZ, dst += VECSZ)
    {
        v_uint16 v_src0 = vx_load((uint16_t*)src);
        v_uint16 v_src1 = vx_load((uint16_t*)src + VECSZ/2);

        v_uint16 v_res0 = v_shr<8>(v_add(v_src0, v_fixedRound));
        v_uint16 v_res1 = v_shr<8>(v_add(v_src1, v_fixedRound));

        v_store(dst, v_pack(v_res0, v_res1));
    }
#endif
    for (; i < dst_width; i++)
        *(dst++) = *(src++);
}

template <typename ET, typename FT, int n>
void vlineResize(FT* src, size_t src_step, FT* m, ET* dst, int dst_width)
{
    for (int i = 0; i < dst_width; i++)
    {
        typename FT::WT res = src[i] * m[0];
        for (int k = 1; k < n; k++)
            res = res + src[i + k*src_step] * m[k];
        dst[i] = res;
    }
}
template <>
void vlineResize<uint8_t, ufixedpoint16, 2>(ufixedpoint16* src, size_t src_step, ufixedpoint16* m, uint8_t* dst, int dst_width)
{
    int i = 0;
    ufixedpoint16* src1 = src + src_step;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_uint8>::vlanes();
    const v_int32 v_fixedRound = vx_setall_s32((int32_t)((1 << 16) >> 1));
    const v_int16 v_128    = v_reinterpret_as_s16(vx_setall_u16((uint16_t)1<<15));
    const v_int8  v_128_16 = v_reinterpret_as_s8 (vx_setall_u8 ((uint8_t) 1<<7));

    v_int16 v_mul = v_reinterpret_as_s16(vx_setall_u32(((uint32_t*)m)[0]));
    for (; i <= dst_width - VECSZ; i += VECSZ, src += VECSZ, src1 += VECSZ, dst += VECSZ)
    {
        v_int16 v_src00 = vx_load((int16_t*)src);
        v_int16 v_src10 = vx_load((int16_t*)src1);
        v_int16 v_tmp0, v_tmp1;
        v_zip(v_add_wrap(v_src00,v_128), v_add_wrap(v_src10,v_128), v_tmp0, v_tmp1);

        v_int32 v_res0 = v_dotprod(v_tmp0, v_mul);
        v_int32 v_res1 = v_dotprod(v_tmp1, v_mul);

        v_int16 v_src01 = vx_load((int16_t*)src + VECSZ/2);
        v_int16 v_src11 = vx_load((int16_t*)src1 + VECSZ/2);
        v_zip(v_add_wrap(v_src01,v_128), v_add_wrap(v_src11,v_128), v_tmp0, v_tmp1);
        v_int32 v_res2 = v_dotprod(v_tmp0, v_mul);
        v_int32 v_res3 = v_dotprod(v_tmp1, v_mul);

        v_int8 v_res = v_pack(v_pack(v_shr<16>(v_add(v_res0, v_fixedRound)),
                                     v_shr<16>(v_add(v_res1, v_fixedRound))),
                              v_pack(v_shr<16>(v_add(v_res2, v_fixedRound)),
                                     v_shr<16>(v_add(v_res3, v_fixedRound))));

        v_store(dst, v_reinterpret_as_u8(v_sub_wrap(v_res, v_128_16)));
    }
#endif
    for (; i < dst_width; i++)
    {
        *(dst++) = (uint8_t)(*(src++) * m[0] + *(src1++) * m[1]);
    }
}

template <typename ET> class interpolationLinear
{
public:
    static const int len = 2;
    static const bool needsign = false;
    interpolationLinear(double inv_scale, int srcsize, int dstsize) : scale(softdouble::one() / softdouble(inv_scale)), maxsize(srcsize), minofst(0), maxofst(dstsize) {}
    void getCoeffs(int val, int* offset, typename fixedtype<ET, needsign>::type* coeffs)
    {
        typedef typename fixedtype<ET, needsign>::type fixedpoint;
        softdouble fval = scale*(softdouble(val)+softdouble(0.5))-softdouble(0.5);
        int ival = cvFloor(fval);
        if (ival >= 0 && maxsize > 1)
        {
            if (ival < maxsize - 1)
            {
                *offset = ival;
                coeffs[1] = fval - softdouble(ival);
                coeffs[0] = fixedpoint::one() - coeffs[1];
            }
            else
            {
                *offset = maxsize - 1;
                maxofst = std::min(maxofst, val);
            }
        }
        else
        {
            minofst = std::max(minofst, val + 1);
        }
    }
    void getMinMax(int &min, int &max)
    {
        min = minofst;
        max = maxofst;
    }
protected:
    softdouble scale;
    int maxsize;
    int minofst, maxofst;
};

template <typename ET, typename FT, int interp_y_len>
class resize_bitExactInvoker :
    public ParallelLoopBody
{
public:
    typedef FT fixedpoint;
    typedef void(*hResizeFunc)(ET* src, int cn, int *ofst, fixedpoint* m, fixedpoint* dst, int dst_min, int dst_max, int dst_width);
    resize_bitExactInvoker(const uchar* _src, size_t _src_step, int _src_width, int _src_height,
                           uchar* _dst, size_t _dst_step, int _dst_width, int _dst_height,
                           int _cn, int *_xoffsets, int *_yoffsets, fixedpoint *_xcoeffs, fixedpoint *_ycoeffs,
                           int _min_x, int _max_x, int _min_y, int _max_y, hResizeFunc _hResize) : ParallelLoopBody(),
                           src(_src), src_step(_src_step), src_width(_src_width), src_height(_src_height),
                           dst(_dst), dst_step(_dst_step), dst_width(_dst_width), dst_height(_dst_height),
                           cn(_cn), xoffsets(_xoffsets), yoffsets(_yoffsets), xcoeffs(_xcoeffs), ycoeffs(_ycoeffs),
                           min_x(_min_x), max_x(_max_x), min_y(_min_y), max_y(_max_y), hResize(_hResize) {}

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        AutoBuffer<fixedpoint> linebuf((size_t)interp_y_len * dst_width * cn);
        int last_eval = - interp_y_len;
        int evalbuf_start = 0;
        int rmin_y = std::max(min_y, range.start);
        int rmax_y = std::min(max_y, range.end);
        if (range.start < min_y)
        {
            last_eval = 1 - interp_y_len;
            evalbuf_start = 1;
            hResize((ET*)src, cn, xoffsets, xcoeffs, linebuf.data(), min_x, max_x, dst_width);
        }
        int dy = range.start;
        for (; dy < rmin_y; dy++)
            vlineSet<ET, FT>(linebuf.data(), (ET*)(dst + dst_step * dy), dst_width*cn);
        for (; dy < rmax_y; dy++)
        {
            int &iy = yoffsets[dy];

            int i;
            for (i = std::max(iy, last_eval + interp_y_len); i < std::min(iy + interp_y_len, src_height); i++, evalbuf_start = (evalbuf_start + 1) % interp_y_len)
                hResize((ET*)(src + i * src_step), cn, xoffsets, xcoeffs, linebuf.data() + evalbuf_start*(dst_width * cn), min_x, max_x, dst_width);
            evalbuf_start = (evalbuf_start + std::max(iy, src_height - interp_y_len) - std::max(last_eval, src_height - interp_y_len)) % interp_y_len;
            last_eval = iy;

            fixedpoint curcoeffs[interp_y_len];
            for (i = 0; i < evalbuf_start; i++)
                curcoeffs[i] = ycoeffs[ dy*interp_y_len - evalbuf_start + interp_y_len + i];
            for (; i < interp_y_len; i++)
                curcoeffs[i] = ycoeffs[ dy*interp_y_len - evalbuf_start + i];

            vlineResize<ET, FT, interp_y_len>(linebuf.data(), dst_width*cn, curcoeffs, (ET*)(dst + dst_step * dy), dst_width*cn);
        }
        fixedpoint *endline = linebuf.data();
        if (last_eval + interp_y_len > src_height)
            endline += dst_width*cn*((evalbuf_start + src_height - 1 - last_eval) % interp_y_len);
        else
            hResize((ET*)(src + (src_height - 1) * src_step), cn, xoffsets, xcoeffs, endline, min_x, max_x, dst_width);
        for (; dy < range.end; dy++)
            vlineSet<ET, FT>(endline, (ET*)(dst + dst_step * dy), dst_width*cn);
#if (CV_SIMD || CV_SIMD_SCALABLE)
        vx_cleanup();
#endif
    }

private:
    const uchar* src;
    size_t src_step;
    int src_width, src_height;
    uchar* dst;
    size_t dst_step;
    int dst_width, dst_height, cn;
    int *xoffsets, *yoffsets;
    fixedpoint *xcoeffs, *ycoeffs;
    int min_x, max_x, min_y, max_y;
    hResizeFunc hResize;

    resize_bitExactInvoker(const resize_bitExactInvoker&);
    resize_bitExactInvoker& operator=(const resize_bitExactInvoker&);
};

// One resize geometry, ready to run. Whoever creates a kernel picks the interpolation code and
// builds every table up front; run() then fills any range of destination rows, from any thread.
// runResize() owns the only parallel loop.
class ResizeKernel
{
public:
    /** @brief Binds a geometry to a kernel.
    @param workPerSample estimated cost of one output sample, in source samples read or
    multiply-adds; only its ratio to other kernels' figures matters to the scheduler.
    */
    ResizeKernel(int _type, Size _ssize, Size _dsize, double workPerSample)
        : type(_type), ssize(_ssize), dsize(_dsize),
          rowWork(workPerSample * _dsize.width * CV_MAT_CN(_type)) {}
    virtual ~ResizeKernel() {}

    void run(const uchar* srcData, size_t srcStep, uchar* dstData, size_t dstStep,
             const Range& rows) const
    {
        if (rows.start >= rows.end)
            return;
        Mat src(ssize, type, const_cast<uchar*>(srcData), srcStep);
        Mat dst(dsize, type, dstData, dstStep);
        apply(src, dst, rows);
    }

    /** @brief Estimated cost of one destination row, which the scheduler balances on. */
    double work() const { return rowWork; }

protected:
    // Fills dst rows [rows.start, rows.end) serially.
    virtual void apply(const Mat& src, Mat& dst, const Range& rows) const = 0;

    int type;
    Size ssize, dsize;
    double rowWork;
};

// Where a kernel gets built: in storage the caller provides, when it fits, or else on the heap. A
// lone image keeps its kernel on the stack, so the classic single-image path allocates nothing for
// it; the batch cache passes no storage and keeps heap kernels for as long as the batch runs.
class KernelSlot
{
public:
    KernelSlot() : storage(0), capacity(0), placed(0) {}
    KernelSlot(void* _storage, size_t _capacity) : storage(_storage), capacity(_capacity), placed(0) {}
    ~KernelSlot()
    {
        if (placed)
            placed->~ResizeKernel();
    }

    template <typename K, typename... Args>
    ResizeKernel* emplace(Args&&... args)
    {
        if (sizeof(K) <= capacity)
            return placed = new (storage) K(std::forward<Args>(args)...);
        heap = makePtr<K>(std::forward<Args>(args)...);
        return heap.get();
    }

    Ptr<ResizeKernel> heap;

private:
    void* storage;
    size_t capacity;
    ResizeKernel* placed;

    KernelSlot(const KernelSlot&);
    KernelSlot& operator=(const KernelSlot&);
};

template <typename ET, typename interpolation>
class LinearExactKernel CV_FINAL : public ResizeKernel
{
public:
    typedef typename fixedtype<ET, interpolation::needsign>::type fixedpoint;
    typedef void (*HResizeFunc)(ET* src, int cn, int *ofst, fixedpoint* m, fixedpoint* dst,
                                int dst_min, int dst_max, int dst_width);

    LinearExactKernel(int _type, Size _ssize, Size _dsize, double inv_scale_x, double inv_scale_y)
        : ResizeKernel(_type, _ssize, _dsize, 2*interpolation::len)
    {
        const int src_width = ssize.width, src_height = ssize.height;
        const int dst_width = dsize.width, dst_height = dsize.height;
        CV_Assert((int64)std::max(src_width, dst_width)*CV_MAT_CN(type)*interpolation::len <= INT_MAX);
        switch (CV_MAT_CN(type))
        {
        case  1: hResize = src_width > interpolation::len ? hlineResizeCn<ET, fixedpoint, interpolation::len, true, 1> : hlineResizeCn<ET, fixedpoint, interpolation::len, false, 1>; break;
        case  2: hResize = src_width > interpolation::len ? hlineResizeCn<ET, fixedpoint, interpolation::len, true, 2> : hlineResizeCn<ET, fixedpoint, interpolation::len, false, 2>; break;
        case  3: hResize = src_width > interpolation::len ? hlineResizeCn<ET, fixedpoint, interpolation::len, true, 3> : hlineResizeCn<ET, fixedpoint, interpolation::len, false, 3>; break;
        case  4: hResize = src_width > interpolation::len ? hlineResizeCn<ET, fixedpoint, interpolation::len, true, 4> : hlineResizeCn<ET, fixedpoint, interpolation::len, false, 4>; break;
        default: hResize = src_width > interpolation::len ? hlineResize<ET, fixedpoint, interpolation::len, true>      : hlineResize<ET, fixedpoint, interpolation::len, false>     ; break;
        }

        interpolation interp_x(inv_scale_x, src_width, dst_width);
        interpolation interp_y(inv_scale_y, src_height, dst_height);

        buf.allocate( dst_width * sizeof(int) +
                      dst_height * sizeof(int) +
                      dst_width * interp_x.len*sizeof(fixedpoint) +
                      dst_height * interp_y.len * sizeof(fixedpoint) );
        xoffsets = (int*)buf.data();
        yoffsets = xoffsets + dst_width;
        xcoeffs = (fixedpoint*)(yoffsets + dst_height);
        ycoeffs = xcoeffs + dst_width * interp_x.len;

        for (int dx = 0; dx < dst_width; dx++)
            interp_x.getCoeffs(dx, xoffsets+dx, xcoeffs+dx*interp_x.len);
        interp_x.getMinMax(min_x, max_x);
        for (int dy = 0; dy < dst_height; dy++)
            interp_y.getCoeffs(dy, yoffsets+dy, ycoeffs+dy*interp_y.len);
        interp_y.getMinMax(min_y, max_y);
    }

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        resize_bitExactInvoker<ET, fixedpoint, interpolation::len> invoker(
            src.data, src.step, ssize.width, ssize.height, dst.data, dst.step, dsize.width, dsize.height,
            CV_MAT_CN(type), xoffsets, yoffsets, xcoeffs, ycoeffs, min_x, max_x, min_y, max_y, hResize);
        invoker(rows);
    }

private:
    AutoBuffer<uchar> buf;
    int *xoffsets, *yoffsets;
    fixedpoint *xcoeffs, *ycoeffs;
    int min_x, max_x, min_y, max_y;
    HResizeFunc hResize;
};

template <typename ET>
ResizeKernel* createLinearExactKernel(KernelSlot& slot, int type, Size ssize, Size dsize,
                                      double inv_scale_x, double inv_scale_y)
{
    return slot.emplace<LinearExactKernel<ET, interpolationLinear<ET> > >(type, ssize, dsize,
                                                                         inv_scale_x, inv_scale_y);
}

typedef ResizeKernel* (*LinearExactFactory)(KernelSlot& slot, int type, Size ssize, Size dsize,
                                            double inv_scale_x, double inv_scale_y);

}

namespace cv
{

/************** interpolation formulas and tables ***************/

const int INTER_RESIZE_COEF_BITS=11;
const int INTER_RESIZE_COEF_SCALE=1 << INTER_RESIZE_COEF_BITS;

static inline void interpolateCubic( float x, float* coeffs, float A = -0.75f )
{
    coeffs[0] = ((A*(x + 1) - 5*A)*(x + 1) + 8*A)*(x + 1) - 4*A;
    coeffs[1] = ((A + 2)*x - (A + 3))*x*x + 1;
    coeffs[2] = ((A + 2)*(1 - x) - (A + 3))*(1 - x)*(1 - x) + 1;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

static inline void interpolateLanczos4( float x, float* coeffs )
{
    static const double s45 = 0.70710678118654752440084436210485;
    static const double cs[][2]=
    {{1, 0}, {-s45, -s45}, {0, 1}, {s45, -s45}, {-1, 0}, {s45, s45}, {0, -1}, {-s45, s45}};

    float sum = 0;
    double y0=-(x+3)*CV_PI*0.25, s0 = std::sin(y0), c0= std::cos(y0);
    for(int i = 0; i < 8; i++ )
    {
        float y0_ = (x+3-i);
        if (fabs(y0_) >= 1e-6f)
        {
            double y = -y0_*CV_PI*0.25;
            coeffs[i] = (float)((cs[i][0]*s0 + cs[i][1]*c0)/(y*y));
        }
        else
        {
            // special handling for 'x' values:
            // - ~0.0: 0 0 0 1 0 0 0 0
            // - ~1.0: 0 0 0 0 1 0 0 0
            coeffs[i] = 1e30f;
        }
        sum += coeffs[i];
    }

    sum = 1.f/sum;
    for(int i = 0; i < 8; i++ )
        coeffs[i] *= sum;
}

template<typename ST, typename DT> struct Cast
{
    typedef ST type1;
    typedef DT rtype;

    DT operator()(ST val) const { return saturate_cast<DT>(val); }
};

template<typename ST, typename DT, int bits> struct FixedPtCast
{
    typedef ST type1;
    typedef DT rtype;
    enum { SHIFT = bits, DELTA = 1 << (bits-1) };

    DT operator()(ST val) const { return saturate_cast<DT>((val + DELTA)>>SHIFT); }
};

/****************************************************************************************\
*                                         Resize                                         *
\****************************************************************************************/

class resizeNNInvoker :
    public ParallelLoopBody
{
public:
    resizeNNInvoker(const Mat& _src, Mat &_dst, int *_x_ofs, const int* _y_ofs) :
        ParallelLoopBody(), src(_src), dst(_dst), x_ofs(_x_ofs),
        y_ofs(_y_ofs)
    {
    }

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        Size dsize = dst.size();
        int y, x, pix_size = (int)src.elemSize();

        for( y = range.start; y < range.end; y++ )
        {
            uchar* D = dst.data + dst.step*y;
            const uchar* S = src.ptr(y_ofs[y]);

            switch( pix_size )
            {
            case 1:
                for( x = 0; x <= dsize.width - 2; x += 2 )
                {
                    uchar t0 = S[x_ofs[x]];
                    uchar t1 = S[x_ofs[x+1]];
                    D[x] = t0;
                    D[x+1] = t1;
                }

                for( ; x < dsize.width; x++ )
                    D[x] = S[x_ofs[x]];
                break;
            case 2:
                for( x = 0; x < dsize.width; x++ )
                    *(ushort*)(D + x*2) = *(ushort*)(S + x_ofs[x]);
                break;
            case 3:
                for( x = 0; x < dsize.width; x++, D += 3 )
                {
                    const uchar* _tS = S + x_ofs[x];
                    D[0] = _tS[0]; D[1] = _tS[1]; D[2] = _tS[2];
                }
                break;
            case 4:
                for( x = 0; x < dsize.width; x++ )
                    *(int*)(D + x*4) = *(int*)(S + x_ofs[x]);
                break;
            case 6:
                for( x = 0; x < dsize.width; x++, D += 6 )
                {
                    const ushort* _tS = (const ushort*)(S + x_ofs[x]);
                    ushort* _tD = (ushort*)D;
                    _tD[0] = _tS[0]; _tD[1] = _tS[1]; _tD[2] = _tS[2];
                }
                break;
            case 8:
                for( x = 0; x < dsize.width; x++, D += 8 )
                {
                    const int* _tS = (const int*)(S + x_ofs[x]);
                    int* _tD = (int*)D;
                    _tD[0] = _tS[0]; _tD[1] = _tS[1];
                }
                break;
            case 12:
                for( x = 0; x < dsize.width; x++, D += 12 )
                {
                    const int* _tS = (const int*)(S + x_ofs[x]);
                    int* _tD = (int*)D;
                    _tD[0] = _tS[0]; _tD[1] = _tS[1]; _tD[2] = _tS[2];
                }
                break;
            default:
                for( x = 0; x < dsize.width; x++, D += pix_size )
                {
                    const uchar* _tS = S + x_ofs[x];
                    for (int k = 0; k < pix_size; k++)
                        D[k] = _tS[k];
                }
            }
        }
    }

private:
    const Mat& src;
    Mat& dst;
    int* x_ofs;
    const int* y_ofs;

    resizeNNInvoker(const resizeNNInvoker&);
    resizeNNInvoker& operator=(const resizeNNInvoker&);
};

static bool
resizeNNVec( const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range )
{
    CV_CPU_DISPATCH(resizeNNVec, (src, dst, x_ofs, y_ofs, range), CV_CPU_DISPATCH_MODES_ALL);
}

static void
resizeNN1Tab_vbmi( const int* x_ofs, int width, int swidth, std::vector<int>& base, Mat& idx )
{
    CV_CPU_DISPATCH(resizeNN1Tab_vbmi, (x_ofs, width, swidth, base, idx), CV_CPU_DISPATCH_MODES_ALL);
}

static void
resizeNN1_vbmi( const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs,
                const int* base, const uchar* idx, const Range& range )
{
    CV_CPU_DISPATCH(resizeNN1_vbmi, (src, dst, x_ofs, y_ofs, base, idx, range), CV_CPU_DISPATCH_MODES_ALL);
}

static void
resizeNN( const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range )
{
    if (!resizeNNVec(src, dst, x_ofs, y_ofs, range))
    {
        resizeNNInvoker invoker(src, dst, x_ofs, y_ofs);
        invoker(range);
    }
}

class resizeNN_bitexactInvoker : public ParallelLoopBody
{
public:
    resizeNN_bitexactInvoker(const Mat& _src, Mat& _dst, int* _x_ofse, int* _y_ofse)
        : src(_src), dst(_dst), x_ofse(_x_ofse), y_ofse(_y_ofse) {}

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        Size dsize = dst.size();
        int pix_size = (int)src.elemSize();
        for( int y = range.start; y < range.end; y++ )
        {
            uchar* D = dst.ptr(y);
            int sy = y_ofse[y];
            const uchar* S = src.ptr(sy);

            int x = 0;
            switch( pix_size )
            {
            case 1:
#if (CV_SIMD || CV_SIMD_SCALABLE)
                for( ; x <= dsize.width - VTraits<v_uint8>::vlanes(); x += VTraits<v_uint8>::vlanes() )
                    v_store(D + x, vx_lut(S, x_ofse + x));
#endif
                for( ; x < dsize.width; x++ )
                    D[x] = S[x_ofse[x]];
                break;
            case 2:
#if (CV_SIMD || CV_SIMD_SCALABLE)
                for( ; x <= dsize.width - VTraits<v_uint16>::vlanes(); x += VTraits<v_uint16>::vlanes() )
                    v_store((ushort*)D + x, vx_lut((ushort*)S, x_ofse + x));
#endif
                for( ; x < dsize.width; x++ )
                    *((ushort*)D + x) = *((ushort*)S + x_ofse[x]);
                break;
            case 3:
                for( ; x < dsize.width; x++, D += 3 )
                {
                    const uchar* _tS = S + x_ofse[x] * 3;
                    D[0] = _tS[0]; D[1] = _tS[1]; D[2] = _tS[2];
                }
                break;
            case 4:
#if (CV_SIMD || CV_SIMD_SCALABLE)
                for( ; x <= dsize.width - VTraits<v_uint32>::vlanes(); x += VTraits<v_uint32>::vlanes() )
                    v_store((uint32_t*)D + x, vx_lut((uint32_t*)S, x_ofse + x));
#endif
                for( ; x < dsize.width; x++ )
                    *((uint32_t*)D + x) = *((uint32_t*)S + x_ofse[x]);
                break;
            case 6:
                for( ; x < dsize.width; x++, D += 6 )
                {
                    const ushort* _tS = (const ushort*)(S + x_ofse[x]*6);
                    ushort* _tD = (ushort*)D;
                    _tD[0] = _tS[0]; _tD[1] = _tS[1]; _tD[2] = _tS[2];
                }
                break;
            case 8:
#if (CV_SIMD || CV_SIMD_SCALABLE)
                for( ; x <= dsize.width - VTraits<v_uint64>::vlanes(); x += VTraits<v_uint64>::vlanes() )
                    v_store((uint64_t*)D + x, vx_lut((uint64_t*)S, x_ofse + x));
#endif
                for( ; x < dsize.width; x++ )
                    *((uint64_t*)D + x) = *((uint64_t*)S + x_ofse[x]);
                break;
            case 12:
                for( ; x < dsize.width; x++, D += 12 )
                {
                    const int* _tS = (const int*)(S + x_ofse[x]*12);
                    int* _tD = (int*)D;
                    _tD[0] = _tS[0]; _tD[1] = _tS[1]; _tD[2] = _tS[2];
                }
                break;
            default:
                for( x = 0; x < dsize.width; x++, D += pix_size )
                {
                    const uchar* _tS = S + x_ofse[x] * pix_size;
                    for (int k = 0; k < pix_size; k++)
                        D[k] = _tS[k];
                }
            }
        }
    }
private:
    const Mat& src;
    Mat& dst;
    int* x_ofse;
    int* y_ofse;
};

static void resizeNN_bitexact_tab(int src_dim, int dst_dim, int* ofse)
{
    // Match Pillow's nearest-neighbor resize path: start at half a pixel,
    // truncate the current coordinate, then increment by scale. softdouble
    // keeps the IEEE-754 rounding deterministic across platforms.
    const softdouble scale = softdouble(src_dim) / softdouble(dst_dim);
    softdouble f = scale * softdouble(0.5);
    for( int i = 0; i < dst_dim; i++ )
    {
        ofse[i] = std::min(cvFloor(f), src_dim-1);
        f += scale;
    }
}

static void resizeNN_bitexact( const Mat& src, Mat& dst, int* x_ofse, int* y_ofse,
                               const Range& range )
{
    resizeNN_bitexactInvoker invoker(src, dst, x_ofse, y_ofse);
    invoker(range);
}

struct VResizeNoVec
{
    template<typename WT, typename T, typename BT>
    int operator()(const WT**, T*, const BT*, int ) const
    {
        return 0;
    }
};

struct HResizeNoVec
{
    template<typename T, typename WT, typename AT> inline
    int operator()(const T**, WT**, int, const int*,
        const AT*, int, int, int, int, int) const
    {
        return 0;
    }
};

#if (CV_SIMD || CV_SIMD_SCALABLE)

struct VResizeLinearVec_32s8u
{
    int operator()(const int** src, uchar* dst, const short* beta, int width) const
    {
        const int *S0 = src[0], *S1 = src[1];
        int x = 0;
        v_int16 b0 = vx_setall_s16(beta[0]), b1 = vx_setall_s16(beta[1]);

        if( (((size_t)S0|(size_t)S1)&(VTraits<v_uint8>::vlanes() - 1)) == 0 )
            for( ; x <= width - VTraits<v_uint8>::vlanes(); x += VTraits<v_uint8>::vlanes())
                v_store(dst + x, v_rshr_pack_u<2>(v_add(v_mul_hi(v_pack(v_shr<4>(vx_load_aligned(S0 + x)), v_shr<4>(vx_load_aligned(S0 + x + VTraits<v_int32>::vlanes()))), b0), v_mul_hi(v_pack(v_shr<4>(vx_load_aligned(S1 + x)), v_shr<4>(vx_load_aligned(S1 + x + VTraits<v_int32>::vlanes()))), b1)),
                                                  v_add(v_mul_hi(v_pack(v_shr<4>(vx_load_aligned(S0 + x + 2 * VTraits<v_int32>::vlanes())), v_shr<4>(vx_load_aligned(S0 + x + 3 * VTraits<v_int32>::vlanes()))), b0), v_mul_hi(v_pack(v_shr<4>(vx_load_aligned(S1 + x + 2 * VTraits<v_int32>::vlanes())), v_shr<4>(vx_load_aligned(S1 + x + 3 * VTraits<v_int32>::vlanes()))), b1))));
        else
            for( ; x <= width - VTraits<v_uint8>::vlanes(); x += VTraits<v_uint8>::vlanes())
                v_store(dst + x, v_rshr_pack_u<2>(v_add(v_mul_hi(v_pack(v_shr<4>(vx_load(S0 + x)), v_shr<4>(vx_load(S0 + x + VTraits<v_int32>::vlanes()))), b0), v_mul_hi(v_pack(v_shr<4>(vx_load(S1 + x)), v_shr<4>(vx_load(S1 + x + VTraits<v_int32>::vlanes()))), b1)),
                                                  v_add(v_mul_hi(v_pack(v_shr<4>(vx_load(S0 + x + 2 * VTraits<v_int32>::vlanes())), v_shr<4>(vx_load(S0 + x + 3 * VTraits<v_int32>::vlanes()))), b0), v_mul_hi(v_pack(v_shr<4>(vx_load(S1 + x + 2 * VTraits<v_int32>::vlanes())), v_shr<4>(vx_load(S1 + x + 3 * VTraits<v_int32>::vlanes()))), b1))));

        for( ; x <= width - VTraits<v_int16>::vlanes(); x += VTraits<v_int16>::vlanes())
            v_rshr_pack_u_store<2>(dst + x, v_add(v_mul_hi(v_pack(v_shr<4>(vx_load(S0 + x)), v_shr<4>(vx_load(S0 + x + VTraits<v_int32>::vlanes()))), b0), v_mul_hi(v_pack(v_shr<4>(vx_load(S1 + x)), v_shr<4>(vx_load(S1 + x + VTraits<v_int32>::vlanes()))), b1)));

        return x;
    }
};

// Unified float vertical-resize kernel collapsing the nine VResize*Vec_32f* structs:
// an N-tap muladd chain (exact original nesting -> bit-identical) + a pack policy.
template <int K, int N, bool Aligned>
static inline v_float32 vresizeVecChain(const float** S, const float* beta, int x)
{
    v_float32 s;
    if constexpr (Aligned)
        s = vx_load_aligned(S[K] + x);
    else
        s = vx_load(S[K] + x);
    v_float32 bK = vx_setall_f32(beta[K]);
    if constexpr (K + 1 == N)
        return v_mul(s, bK);
    else
        return v_muladd(s, bK, vresizeVecChain<K + 1, N, Aligned>(S, beta, x));
}

struct VPackF32
{
    typedef float DT;
    enum { groups = 1 };
    static int step() { return VTraits<v_float32>::vlanes(); }
    static void store(DT* dst, const v_float32& a0) { v_store(dst, a0); }
};

template <typename DT_, bool Unsigned>
struct VPack16  // 16u (v_pack_u) / 16s (v_pack) - selected at compile time
{
    typedef DT_ DT;
    enum { groups = 2 };
    static int step() { return VTraits<v_int16>::vlanes(); }
    static void store(DT* dst, const v_float32& a0, const v_float32& a1) { if constexpr (Unsigned) v_store(dst, v_pack_u(v_round(a0), v_round(a1))); else v_store(dst, v_pack(v_round(a0), v_round(a1))); }
    static void store_low(DT* dst, const v_int32& t0) { if constexpr (Unsigned) v_store_low(dst, v_pack_u(t0, t0)); else v_store_low(dst, v_pack(t0, t0)); }
};

template <int N, typename Pack, bool Aligned>
static inline void vresizeVecStore(typename Pack::DT* dst, const float** src, const float* beta, int x)
{
    if constexpr (Pack::groups == 1)
        Pack::store(dst, vresizeVecChain<0, N, Aligned>(src, beta, x));
    else
        Pack::store(dst, vresizeVecChain<0, N, Aligned>(src, beta, x),
                         vresizeVecChain<0, N, Aligned>(src, beta, x + VTraits<v_float32>::vlanes()));
}

template <int N, typename Pack>
struct VResizeVec_32f
{
    int operator()(const float** src, typename Pack::DT* dst, const float* beta, int width) const
    {
        int x = 0;
        const int step = Pack::step();
        if constexpr (N == 2)
        {
            // Linear-only aligned fast path (matches the original, which only the N=2 kernels had).
            const float *S0 = src[0], *S1 = src[1];
            if( (((size_t)S0|(size_t)S1)&(VTraits<v_uint8>::vlanes() - 1)) == 0 )
                for( ; x <= width - step; x += step )
                    vresizeVecStore<N, Pack, true>(dst + x, src, beta, x);
            else
                for( ; x <= width - step; x += step )
                    vresizeVecStore<N, Pack, false>(dst + x, src, beta, x);
        }
        else
        {
            for( ; x <= width - step; x += step )
                vresizeVecStore<N, Pack, false>(dst + x, src, beta, x);
        }
        if constexpr (N == 2 && Pack::groups == 2)
        {
            // Linear 16u/16s float-width tail (matches the original).
            for( ; x <= width - VTraits<v_float32>::vlanes(); x += VTraits<v_float32>::vlanes() )
                Pack::store_low(dst + x, v_round(vresizeVecChain<0, N, false>(src, beta, x)));
        }
        return x;
    }
};

typedef VResizeVec_32f<2, VPack16<ushort, true> > VResizeLinearVec_32f16u;
typedef VResizeVec_32f<2, VPack16<short, false> > VResizeLinearVec_32f16s;
typedef VResizeVec_32f<2, VPackF32> VResizeLinearVec_32f;


struct VResizeCubicVec_32s8u
{
    int operator()(const int** src, uchar* dst, const short* beta, int width) const
    {
        const int *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        int x = 0;
        float scale = 1.f/(INTER_RESIZE_COEF_SCALE*INTER_RESIZE_COEF_SCALE);

        v_float32 b0 = vx_setall_f32(beta[0] * scale), b1 = vx_setall_f32(beta[1] * scale),
                  b2 = vx_setall_f32(beta[2] * scale), b3 = vx_setall_f32(beta[3] * scale);

        if( (((size_t)S0|(size_t)S1|(size_t)S2|(size_t)S3)&(VTraits<v_uint8>::vlanes() - 1)) == 0 )
            for( ; x <= width - VTraits<v_int16>::vlanes(); x += VTraits<v_int16>::vlanes())
                v_pack_u_store(dst + x, v_pack(v_round(v_muladd(v_cvt_f32(vx_load_aligned(S0 + x                    )),  b0,
                                                       v_muladd(v_cvt_f32(vx_load_aligned(S1 + x                    )),  b1,
                                                       v_muladd(v_cvt_f32(vx_load_aligned(S2 + x                    )),  b2,
                                                                v_mul(v_cvt_f32(vx_load_aligned(S3 + x)), b3))))),
                                               v_round(v_muladd(v_cvt_f32(vx_load_aligned(S0 + x + VTraits<v_float32>::vlanes())),  b0,
                                                       v_muladd(v_cvt_f32(vx_load_aligned(S1 + x + VTraits<v_float32>::vlanes())),  b1,
                                                       v_muladd(v_cvt_f32(vx_load_aligned(S2 + x + VTraits<v_float32>::vlanes())),  b2,
                                                                v_mul(v_cvt_f32(vx_load_aligned(S3 + x + VTraits<v_float32>::vlanes())), b3)))))));
        else
            for( ; x <= width - VTraits<v_int16>::vlanes(); x += VTraits<v_int16>::vlanes())
                v_pack_u_store(dst + x, v_pack(v_round(v_muladd(v_cvt_f32(vx_load(S0 + x                    )),  b0,
                                                       v_muladd(v_cvt_f32(vx_load(S1 + x                    )),  b1,
                                                       v_muladd(v_cvt_f32(vx_load(S2 + x                    )),  b2,
                                                                v_mul(v_cvt_f32(vx_load(S3 + x)), b3))))),
                                               v_round(v_muladd(v_cvt_f32(vx_load(S0 + x + VTraits<v_float32>::vlanes())),  b0,
                                                       v_muladd(v_cvt_f32(vx_load(S1 + x + VTraits<v_float32>::vlanes())),  b1,
                                                       v_muladd(v_cvt_f32(vx_load(S2 + x + VTraits<v_float32>::vlanes())),  b2,
                                                                v_mul(v_cvt_f32(vx_load(S3 + x + VTraits<v_float32>::vlanes())), b3)))))));
        return x;
    }
};

typedef VResizeVec_32f<4, VPack16<ushort, true> > VResizeCubicVec_32f16u;
typedef VResizeVec_32f<4, VPack16<short, false> > VResizeCubicVec_32f16s;
typedef VResizeVec_32f<4, VPackF32> VResizeCubicVec_32f;


#if CV_TRY_SSE4_1

struct VResizeLanczos4Vec_32f16u
{
    int operator()(const float** src, ushort* dst, const float* beta, int width) const
    {
        CV_CPU_DISPATCH(vresizeLanczos4_32f16u, (src, dst, beta, width), CV_CPU_DISPATCH_MODES_ALL);
    }
};

#else

typedef VResizeVec_32f<8, VPack16<ushort, true> > VResizeLanczos4Vec_32f16u;

#endif

typedef VResizeVec_32f<8, VPack16<short, false> > VResizeLanczos4Vec_32f16s;
typedef VResizeVec_32f<8, VPackF32> VResizeLanczos4Vec_32f;

#else

typedef VResizeNoVec VResizeLinearVec_32s8u;
typedef VResizeNoVec VResizeLinearVec_32f16u;
typedef VResizeNoVec VResizeLinearVec_32f16s;
typedef VResizeNoVec VResizeLinearVec_32f;

typedef VResizeNoVec VResizeCubicVec_32s8u;
typedef VResizeNoVec VResizeCubicVec_32f16u;
typedef VResizeNoVec VResizeCubicVec_32f16s;
typedef VResizeNoVec VResizeCubicVec_32f;

typedef VResizeNoVec VResizeLanczos4Vec_32f16u;
typedef VResizeNoVec VResizeLanczos4Vec_32f16s;
typedef VResizeNoVec VResizeLanczos4Vec_32f;

#endif

#if CV_SIMD128

template<typename ST, typename DT, typename AT, typename DVT>
struct HResizeLinearVec_X4
{
    int operator()(const ST** src, DT** dst, int count, const int* xofs,
        const AT* alpha, int, int, int cn, int, int xmax) const
    {
        const int nlanes = 4;
        const int len0 = xmax & -nlanes;
        int dx = 0, k = 0;

        for( ; k <= (count - 2); k+=2 )
        {
            const ST *S0 = src[k];
            DT *D0 = dst[k];
            const ST *S1 = src[k+1];
            DT *D1 = dst[k+1];

            for( dx = 0; dx < len0; dx += nlanes )
            {
                int sx0 = xofs[dx+0];
                int sx1 = xofs[dx+1];
                int sx2 = xofs[dx+2];
                int sx3 = xofs[dx+3];
                DVT a_even;
                DVT a_odd;

                v_load_deinterleave(&alpha[dx*2], a_even, a_odd);
                DVT s0(S0[sx0], S0[sx1], S0[sx2], S0[sx3]);
                DVT s1(S0[sx0+cn], S0[sx1+cn], S0[sx2+cn], S0[sx3+cn]);
                DVT s0_u(S1[sx0], S1[sx1], S1[sx2], S1[sx3]);
                DVT s1_u(S1[sx0+cn], S1[sx1+cn], S1[sx2+cn], S1[sx3+cn]);
                v_store(&D1[dx], v_add(v_mul(s0_u, a_even), v_mul(s1_u, a_odd)));
                v_store(&D0[dx], v_add(v_mul(s0, a_even), v_mul(s1, a_odd)));
            }
        }
        for( ; k < count; k++ )
        {
            const ST *S = src[k];
            DT *D = dst[k];
            for( dx = 0; dx < len0; dx += nlanes )
            {
                int sx0 = xofs[dx+0];
                int sx1 = xofs[dx+1];
                int sx2 = xofs[dx+2];
                int sx3 = xofs[dx+3];
                DVT a_even;
                DVT a_odd;

                v_load_deinterleave(&alpha[dx*2], a_even, a_odd);
                DVT s0(S[sx0], S[sx1], S[sx2], S[sx3]);
                DVT s1(S[sx0+cn], S[sx1+cn], S[sx2+cn], S[sx3+cn]);
                v_store(&D[dx], v_add(v_mul(s0, a_even), v_mul(s1, a_odd)));
            }
        }
        return dx;
    }
};

struct HResizeLinearVecU8_X4
{
    int operator()(const uchar** src, int** dst, int count, const int* xofs,
        const short* alpha/*[xmax]*/, int /*smax*/, int dmax, int cn, int /*xmin*/, int xmax) const
    {
        int dx = 0, k = 0;

        if(cn == 1)
        {
            const int step = 8;
            const int len0 = xmax & -step;
            for( ; k <= (count - 2); k+=2 )
            {
                const uchar *S0 = src[k];
                int *D0 = dst[k];
                const uchar *S1 = src[k+1];
                int *D1 = dst[k+1];

                for( dx = 0; dx < len0; dx += step )
                {
                    v_int16x8 al = v_load(alpha+dx*2);
                    v_int16x8 ah = v_load(alpha+dx*2+8);
                    v_uint16x8 sl, sh;
                    v_expand(v_lut_pairs(S0, xofs+dx), sl, sh);
                    v_store(&D0[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D0[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                    v_expand(v_lut_pairs(S1, xofs+dx), sl, sh);
                    v_store(&D1[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D1[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                }
            }
            for( ; k < count; k++ )
            {
                const uchar *S = src[k];
                int *D = dst[k];
                for( dx = 0; dx < len0; dx += step )
                {
                    v_int16x8 al = v_load(alpha+dx*2);
                    v_int16x8 ah = v_load(alpha+dx*2+8);
                    v_uint16x8 sl, sh;
                    v_expand(v_lut_pairs(S, xofs+dx), sl, sh);
                    v_store(&D[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                }
            }
        }
        else if(cn == 2)
        {
            const int step = 8;
            const int len0 = xmax & -step;
            for( ; k <= (count - 2); k+=2 )
            {
                const uchar *S0 = src[k];
                int *D0 = dst[k];
                const uchar *S1 = src[k+1];
                int *D1 = dst[k+1];

                for( dx = 0; dx < len0; dx += step )
                {
                    int ofs[4] = { xofs[dx], xofs[dx + 2], xofs[dx + 4], xofs[dx + 6] };
                    v_int16x8 al = v_load(alpha+dx*2);
                    v_int16x8 ah = v_load(alpha+dx*2+8);
                    v_uint16x8 sl, sh;
                    v_expand(v_interleave_pairs(v_lut_quads(S0, ofs)), sl, sh);
                    v_store(&D0[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D0[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                    v_expand(v_interleave_pairs(v_lut_quads(S1, ofs)), sl, sh);
                    v_store(&D1[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D1[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                }
            }
            for( ; k < count; k++ )
            {
                const uchar *S = src[k];
                int *D = dst[k];
                for( dx = 0; dx < len0; dx += step )
                {
                    int ofs[4] = { xofs[dx], xofs[dx + 2], xofs[dx + 4], xofs[dx + 6] };
                    v_int16x8 al = v_load(alpha+dx*2);
                    v_int16x8 ah = v_load(alpha+dx*2+8);
                    v_uint16x8 sl, sh;
                    v_expand(v_interleave_pairs(v_lut_quads(S, ofs)), sl, sh);
                    v_store(&D[dx], v_dotprod(v_reinterpret_as_s16(sl), al));
                    v_store(&D[dx+4], v_dotprod(v_reinterpret_as_s16(sh), ah));
                }
            }
        }
        else if(cn == 3)
        {
            /* Peek at the last x offset to find the maximal s offset.  We know the loop
               will terminate prior to value which may be 1 or more elements prior to the
               final valid offset. xofs[] is constucted to be an array of increasingly
               large offsets (i.e xofs[x] <= xofs[x+1] for x < xmax). */
            int smax = xofs[dmax-cn];

            for( ; k <= (count - 2); k+=2 )
            {
                const uchar *S0 = src[k];
                int *D0 = dst[k];
                const uchar *S1 = src[k+1];
                int *D1 = dst[k+1];

                for( dx = 0; (xofs[dx] + cn) < smax; dx += cn )
                {
                    v_int16x8 a = v_load(alpha+dx*2);
                    v_store(&D0[dx], v_dotprod(v_reinterpret_as_s16(v_or(v_load_expand_q(S0 + xofs[dx]), v_shl<16>(v_load_expand_q(S0 + xofs[dx] + cn)))), a));
                    v_store(&D1[dx], v_dotprod(v_reinterpret_as_s16(v_or(v_load_expand_q(S1 + xofs[dx]), v_shl<16>(v_load_expand_q(S1 + xofs[dx] + cn)))), a));
                }
            }
            for( ; k < count; k++ )
            {
                const uchar *S = src[k];
                int *D = dst[k];
                for( dx = 0; (xofs[dx] + cn) < smax; dx += cn )
                {
                    v_int16x8 a = v_load(alpha+dx*2);
                    v_store(&D[dx], v_dotprod(v_reinterpret_as_s16(v_or(v_load_expand_q(S + xofs[dx]), v_shl<16>(v_load_expand_q(S + xofs[dx] + cn)))), a));
                }
            }
            /* Debug check to ensure truthiness that we never vector the final value. */
            CV_DbgAssert(dx < dmax);
        }
        else if(cn == 4)
        {
            const int step = 4;
            const int len0 = xmax & -step;
            for( ; k <= (count - 2); k+=2 )
            {
                const uchar *S0 = src[k];
                int *D0 = dst[k];
                const uchar *S1 = src[k+1];
                int *D1 = dst[k+1];

                for( dx = 0; dx < len0; dx += step )
                {
                    v_int16x8 a = v_load(alpha+dx*2);
                    v_store(&D0[dx], v_dotprod(v_reinterpret_as_s16(v_interleave_quads(v_load_expand(S0+xofs[dx]))), a));
                    v_store(&D1[dx], v_dotprod(v_reinterpret_as_s16(v_interleave_quads(v_load_expand(S1+xofs[dx]))), a));
                }
            }
            for( ; k < count; k++ )
            {
                const uchar *S = src[k];
                int *D = dst[k];
                for( dx = 0; dx < len0; dx += step )
                {
                    v_int16x8 a = v_load(alpha+dx*2);
                    v_store(&D[dx], v_dotprod(v_reinterpret_as_s16(v_interleave_quads(v_load_expand(S+xofs[dx]))), a));
                }
            }
        }
        else
        {
            return 0;  // images with channels >4 are out of optimization scope
        }
        return dx;
    }
};

typedef HResizeLinearVec_X4<float,float,float,v_float32x4> HResizeLinearVec_32f;
typedef HResizeLinearVec_X4<ushort,float,float,v_float32x4> HResizeLinearVec_16u32f;
typedef HResizeLinearVec_X4<short,float,float,v_float32x4> HResizeLinearVec_16s32f;
typedef HResizeLinearVecU8_X4 HResizeLinearVec_8u32s;

#else

typedef HResizeNoVec HResizeLinearVec_8u32s;
typedef HResizeNoVec HResizeLinearVec_16u32f;
typedef HResizeNoVec HResizeLinearVec_16s32f;
typedef HResizeNoVec HResizeLinearVec_32f;

#endif

typedef HResizeNoVec HResizeLinearVec_64f;


template<typename T, typename WT, typename AT, int ONE, class VecOp>
struct HResizeLinear
{
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;

    void operator()(const T** src, WT** dst, int count,
                    const int* xofs, const AT* alpha,
                    int swidth, int dwidth, int cn, int xmin, int xmax ) const
    {
        int dx, k;
        VecOp vecOp;

        int dx0 = vecOp(src, dst, count,
            xofs, alpha, swidth, dwidth, cn, xmin, xmax );

        for( k = 0; k <= count - 2; k+=2 )
        {
            const T *S0 = src[k], *S1 = src[k+1];
            WT *D0 = dst[k], *D1 = dst[k+1];
            for( dx = dx0; dx < xmax; dx++ )
            {
                int sx = xofs[dx];
                WT a0 = alpha[dx*2], a1 = alpha[dx*2+1];
                WT t0 = S0[sx]*a0 + S0[sx + cn]*a1;
                WT t1 = S1[sx]*a0 + S1[sx + cn]*a1;
                D0[dx] = t0; D1[dx] = t1;
            }

            for( ; dx < dwidth; dx++ )
            {
                int sx = xofs[dx];
                D0[dx] = WT(S0[sx]*ONE); D1[dx] = WT(S1[sx]*ONE);
            }
        }

        for( ; k < count; k++ )
        {
            const T *S = src[k];
            WT *D = dst[k];
            for( dx = dx0; dx < xmax; dx++ )
            {
                int sx = xofs[dx];
                D[dx] = S[sx]*alpha[dx*2] + S[sx+cn]*alpha[dx*2+1];
            }

            for( ; dx < dwidth; dx++ )
                D[dx] = WT(S[xofs[dx]]*ONE);
        }
    }
};


template<typename T, typename WT, typename AT, class CastOp, class VecOp>
struct VResizeLinear
{
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;

    void operator()(const WT** src, T* dst, const AT* beta, int width ) const
    {
        WT b0 = beta[0], b1 = beta[1];
        const WT *S0 = src[0], *S1 = src[1];
        CastOp castOp;
        VecOp vecOp;

        int x = vecOp(src, dst, beta, width);
        #if CV_ENABLE_UNROLLED
        for( ; x <= width - 4; x += 4 )
        {
            WT t0, t1;
            t0 = S0[x]*b0 + S1[x]*b1;
            t1 = S0[x+1]*b0 + S1[x+1]*b1;
            dst[x] = castOp(t0); dst[x+1] = castOp(t1);
            t0 = S0[x+2]*b0 + S1[x+2]*b1;
            t1 = S0[x+3]*b0 + S1[x+3]*b1;
            dst[x+2] = castOp(t0); dst[x+3] = castOp(t1);
        }
        #endif
        for( ; x < width; x++ )
            dst[x] = castOp(S0[x]*b0 + S1[x]*b1);
    }
};

template<>
struct VResizeLinear<uchar, int, short, FixedPtCast<int, uchar, INTER_RESIZE_COEF_BITS*2>, VResizeLinearVec_32s8u>
{
    typedef uchar value_type;
    typedef int buf_type;
    typedef short alpha_type;

    void operator()(const buf_type** src, value_type* dst, const alpha_type* beta, int width ) const
    {
        alpha_type b0 = beta[0], b1 = beta[1];
        const buf_type *S0 = src[0], *S1 = src[1];
        VResizeLinearVec_32s8u vecOp;

        int x = vecOp(src, dst, beta, width);
        #if CV_ENABLE_UNROLLED
        for( ; x <= width - 4; x += 4 )
        {
            dst[x+0] = uchar(( ((b0 * (S0[x+0] >> 4)) >> 16) + ((b1 * (S1[x+0] >> 4)) >> 16) + 2)>>2);
            dst[x+1] = uchar(( ((b0 * (S0[x+1] >> 4)) >> 16) + ((b1 * (S1[x+1] >> 4)) >> 16) + 2)>>2);
            dst[x+2] = uchar(( ((b0 * (S0[x+2] >> 4)) >> 16) + ((b1 * (S1[x+2] >> 4)) >> 16) + 2)>>2);
            dst[x+3] = uchar(( ((b0 * (S0[x+3] >> 4)) >> 16) + ((b1 * (S1[x+3] >> 4)) >> 16) + 2)>>2);
        }
        #endif
        for( ; x < width; x++ )
            dst[x] = uchar(( ((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2)>>2);
    }
};


template<typename T, typename WT, typename AT, int K>
struct HResizeFilterK
{
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;

    void operator()(const T** src, WT** dst, int count,
                    const int* xofs, const AT* alpha,
                    int swidth, int dwidth, int cn, int xmin, int xmax ) const
    {
        for( int k = 0; k < count; k++ )
        {
            const T *S = src[k];
            WT *D = dst[k];
            int dx = 0, limit = xmin;
            for(;;)
            {
                for( ; dx < limit; dx++, alpha += K )
                {
                    int j, sx = xofs[dx] - cn*(K/2 - 1);
                    WT v = 0;
                    for( j = 0; j < K; j++ )
                    {
                        int sxj = sx + j*cn;
                        if( (unsigned)sxj >= (unsigned)swidth )
                        {
                            while( sxj < 0 )
                                sxj += cn;
                            while( sxj >= swidth )
                                sxj -= cn;
                        }
                        v += S[sxj]*alpha[j];
                    }
                    D[dx] = v;
                }
                if( limit == dwidth )
                    break;
                for( ; dx < xmax; dx++, alpha += K )
                {
                    int sx = xofs[dx] - cn*(K/2 - 1);
                    WT v = S[sx]*alpha[0];
                    for( int j = 1; j < K; j++ )
                        v += S[sx + j*cn]*alpha[j];
                    D[dx] = v;
                }
                limit = dwidth;
            }
            alpha -= dwidth*K;
        }
    }
};

template<typename T, typename WT, typename AT> using HResizeCubic = HResizeFilterK<T, WT, AT, 4>;


template<typename T, typename WT, typename AT, class CastOp, class VecOp>
struct VResizeCubic
{
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;

    void operator()(const WT** src, T* dst, const AT* beta, int width ) const
    {
        WT b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
        const WT *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        CastOp castOp;
        VecOp vecOp;

        int x = vecOp(src, dst, beta, width);
        for( ; x < width; x++ )
            dst[x] = castOp(S0[x]*b0 + S1[x]*b1 + S2[x]*b2 + S3[x]*b3);
    }
};


template<typename T, typename WT, typename AT> using HResizeLanczos4 = HResizeFilterK<T, WT, AT, 8>;


template<typename T, typename WT, typename AT, class CastOp, class VecOp>
struct VResizeLanczos4
{
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;

    void operator()(const WT** src, T* dst, const AT* beta, int width ) const
    {
        CastOp castOp;
        VecOp vecOp;
        int x = vecOp(src, dst, beta, width);
        #if CV_ENABLE_UNROLLED
        for( ; x <= width - 4; x += 4 )
        {
            WT b = beta[0];
            const WT* S = src[0];
            WT s0 = S[x]*b, s1 = S[x+1]*b, s2 = S[x+2]*b, s3 = S[x+3]*b;

            for( int k = 1; k < 8; k++ )
            {
                b = beta[k]; S = src[k];
                s0 += S[x]*b; s1 += S[x+1]*b;
                s2 += S[x+2]*b; s3 += S[x+3]*b;
            }

            dst[x] = castOp(s0); dst[x+1] = castOp(s1);
            dst[x+2] = castOp(s2); dst[x+3] = castOp(s3);
        }
        #endif
        for( ; x < width; x++ )
        {
            dst[x] = castOp(src[0][x]*beta[0] + src[1][x]*beta[1] +
                src[2][x]*beta[2] + src[3][x]*beta[3] + src[4][x]*beta[4] +
                src[5][x]*beta[5] + src[6][x]*beta[6] + src[7][x]*beta[7]);
        }
    }
};


static inline int clip(int x, int a, int b)
{
    return x >= a ? (x < b ? x : b-1) : a;
}

static const int MAX_ESIZE=16;

template <typename HResize, typename VResize>
class resizeGeneric_Invoker :
    public ParallelLoopBody
{
public:
    typedef typename HResize::value_type T;
    typedef typename HResize::buf_type WT;
    typedef typename HResize::alpha_type AT;

    resizeGeneric_Invoker(const Mat& _src, Mat &_dst, const int *_xofs, const int *_yofs,
        const AT* _alpha, const AT* __beta, const Size& _ssize, const Size &_dsize,
        int _ksize, int _xmin, int _xmax) :
        ParallelLoopBody(), src(_src), dst(_dst), xofs(_xofs), yofs(_yofs),
        alpha(_alpha), _beta(__beta), ssize(_ssize), dsize(_dsize),
        ksize(_ksize), xmin(_xmin), xmax(_xmax)
    {
        CV_Assert(ksize <= MAX_ESIZE);
    }

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        int dy, cn = src.channels();
        HResize hresize;
        VResize vresize;

        int bufstep = (int)alignSize(dsize.width, 16);
        AutoBuffer<WT> _buffer(bufstep*ksize);
        const T* srows[MAX_ESIZE]={0};
        WT* rows[MAX_ESIZE]={0};
        int prev_sy[MAX_ESIZE];

        for(int k = 0; k < ksize; k++ )
        {
            prev_sy[k] = -1;
            rows[k] = _buffer.data() + bufstep*k;
        }

        const AT* beta = _beta + ksize * range.start;

        for( dy = range.start; dy < range.end; dy++, beta += ksize )
        {
            int sy0 = yofs[dy], k0=ksize, k1=0, ksize2 = ksize/2;

            for(int k = 0; k < ksize; k++ )
            {
                int sy = clip(sy0 - ksize2 + 1 + k, 0, ssize.height);
                for( k1 = std::max(k1, k); k1 < ksize; k1++ )
                {
                    if( k1 < MAX_ESIZE && sy == prev_sy[k1] ) // if the sy-th row has been computed already, reuse it.
                    {
                        if( k1 > k )
                            memcpy( rows[k], rows[k1], bufstep*sizeof(rows[0][0]) );
                        break;
                    }
                }
                if( k1 == ksize )
                    k0 = std::min(k0, k); // remember the first row that needs to be computed
                srows[k] = src.template ptr<T>(sy);
                prev_sy[k] = sy;
            }

            if( k0 < ksize )
                hresize( (const T**)(srows + k0), (WT**)(rows + k0), ksize - k0, xofs, (const AT*)(alpha),
                        ssize.width, dsize.width, cn, xmin, xmax );
            vresize( (const WT**)rows, (T*)(dst.data + dst.step*dy), beta, dsize.width );
        }
    }

private:
    Mat src;
    Mat dst;
    const int* xofs, *yofs;
    const AT* alpha, *_beta;
    Size ssize, dsize;
    const int ksize, xmin, xmax;

    resizeGeneric_Invoker& operator = (const resizeGeneric_Invoker&);
};

template<class HResize, class VResize>
static void resizeGeneric_( const Mat& src, Mat& dst,
                            const int* xofs, const void* _alpha,
                            const int* yofs, const void* _beta,
                            int xmin, int xmax, int ksize, const Range& range )
{
    typedef typename HResize::alpha_type AT;

    const AT* beta = (const AT*)_beta;
    Size ssize = src.size(), dsize = dst.size();
    int cn = src.channels();
    ssize.width *= cn;
    dsize.width *= cn;
    xmin *= cn;
    xmax *= cn;
    // image resize is a separable operation. In case of not too strong

    resizeGeneric_Invoker<HResize, VResize> invoker(src, dst, xofs, yofs, (const AT*)_alpha, beta,
        ssize, dsize, ksize, xmin, xmax);
    invoker(range);
}

template <typename T, typename WT>
struct ResizeAreaFastNoVec
{
    ResizeAreaFastNoVec(int, int) { }
    ResizeAreaFastNoVec(int, int, int, int) { }
    int operator() (const T*, T*, int) const
    { return 0; }
};

#if CV_NEON

class ResizeAreaFastVec_SIMD_8u
{
public:
    ResizeAreaFastVec_SIMD_8u(int _cn, int _step) :
        cn(_cn), step(_step)
    {
    }

    int operator() (const uchar* S, uchar* D, int w) const
    {
        int dx = 0;
        const uchar* S0 = S, * S1 = S0 + step;

        uint16x8_t v_2 = vdupq_n_u16(2);

        if (cn == 1)
        {
            for ( ; dx <= w - 16; dx += 16, S0 += 32, S1 += 32, D += 16)
            {
                uint8x16x2_t v_row0 = vld2q_u8(S0), v_row1 = vld2q_u8(S1);

                uint16x8_t v_dst0 = vaddl_u8(vget_low_u8(v_row0.val[0]), vget_low_u8(v_row0.val[1]));
                v_dst0 = vaddq_u16(v_dst0, vaddl_u8(vget_low_u8(v_row1.val[0]), vget_low_u8(v_row1.val[1])));
                v_dst0 = vshrq_n_u16(vaddq_u16(v_dst0, v_2), 2);

                uint16x8_t v_dst1 = vaddl_u8(vget_high_u8(v_row0.val[0]), vget_high_u8(v_row0.val[1]));
                v_dst1 = vaddq_u16(v_dst1, vaddl_u8(vget_high_u8(v_row1.val[0]), vget_high_u8(v_row1.val[1])));
                v_dst1 = vshrq_n_u16(vaddq_u16(v_dst1, v_2), 2);

                vst1q_u8(D, vcombine_u8(vmovn_u16(v_dst0), vmovn_u16(v_dst1)));
            }
        }
        else if (cn == 4)
        {
            for ( ; dx <= w - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
            {
                uint8x16_t v_row0 = vld1q_u8(S0), v_row1 = vld1q_u8(S1);

                uint16x8_t v_row00 = vmovl_u8(vget_low_u8(v_row0));
                uint16x8_t v_row01 = vmovl_u8(vget_high_u8(v_row0));
                uint16x8_t v_row10 = vmovl_u8(vget_low_u8(v_row1));
                uint16x8_t v_row11 = vmovl_u8(vget_high_u8(v_row1));

                uint16x4_t v_p0 = vadd_u16(vadd_u16(vget_low_u16(v_row00), vget_high_u16(v_row00)),
                                           vadd_u16(vget_low_u16(v_row10), vget_high_u16(v_row10)));
                uint16x4_t v_p1 = vadd_u16(vadd_u16(vget_low_u16(v_row01), vget_high_u16(v_row01)),
                                           vadd_u16(vget_low_u16(v_row11), vget_high_u16(v_row11)));
                uint16x8_t v_dst = vshrq_n_u16(vaddq_u16(vcombine_u16(v_p0, v_p1), v_2), 2);

                vst1_u8(D, vmovn_u16(v_dst));
            }
        }

        return dx;
    }

private:
    int cn, step;
};

class ResizeAreaFastVec_SIMD_16u
{
public:
    ResizeAreaFastVec_SIMD_16u(int _cn, int _step) :
        cn(_cn), step(_step)
    {
    }

    int operator() (const ushort * S, ushort * D, int w) const
    {
        int dx = 0;
        const ushort * S0 = S, * S1 = (const ushort *)((const uchar *)(S0) + step);

        uint32x4_t v_2 = vdupq_n_u32(2);

        if (cn == 1)
        {
            for ( ; dx <= w - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
            {
                uint16x8x2_t v_row0 = vld2q_u16(S0), v_row1 = vld2q_u16(S1);

                uint32x4_t v_dst0 = vaddl_u16(vget_low_u16(v_row0.val[0]), vget_low_u16(v_row0.val[1]));
                v_dst0 = vaddq_u32(v_dst0, vaddl_u16(vget_low_u16(v_row1.val[0]), vget_low_u16(v_row1.val[1])));
                v_dst0 = vshrq_n_u32(vaddq_u32(v_dst0, v_2), 2);

                uint32x4_t v_dst1 = vaddl_u16(vget_high_u16(v_row0.val[0]), vget_high_u16(v_row0.val[1]));
                v_dst1 = vaddq_u32(v_dst1, vaddl_u16(vget_high_u16(v_row1.val[0]), vget_high_u16(v_row1.val[1])));
                v_dst1 = vshrq_n_u32(vaddq_u32(v_dst1, v_2), 2);

                vst1q_u16(D, vcombine_u16(vmovn_u32(v_dst0), vmovn_u32(v_dst1)));
            }
        }
        else if (cn == 4)
        {
            for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            {
                uint16x8_t v_row0 = vld1q_u16(S0), v_row1 = vld1q_u16(S1);
                uint32x4_t v_dst = vaddq_u32(vaddl_u16(vget_low_u16(v_row0), vget_high_u16(v_row0)),
                                             vaddl_u16(vget_low_u16(v_row1), vget_high_u16(v_row1)));
                vst1_u16(D, vmovn_u32(vshrq_n_u32(vaddq_u32(v_dst, v_2), 2)));
            }
        }

        return dx;
    }

private:
    int cn, step;
};

class ResizeAreaFastVec_SIMD_16s
{
public:
    ResizeAreaFastVec_SIMD_16s(int _cn, int _step) :
        cn(_cn), step(_step)
    {
    }

    int operator() (const short * S, short * D, int w) const
    {
        int dx = 0;
        const short * S0 = S, * S1 = (const short *)((const uchar *)(S0) + step);

        int32x4_t v_2 = vdupq_n_s32(2);

        if (cn == 1)
        {
            for ( ; dx <= w - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
            {
                int16x8x2_t v_row0 = vld2q_s16(S0), v_row1 = vld2q_s16(S1);

                int32x4_t v_dst0 = vaddl_s16(vget_low_s16(v_row0.val[0]), vget_low_s16(v_row0.val[1]));
                v_dst0 = vaddq_s32(v_dst0, vaddl_s16(vget_low_s16(v_row1.val[0]), vget_low_s16(v_row1.val[1])));
                v_dst0 = vshrq_n_s32(vaddq_s32(v_dst0, v_2), 2);

                int32x4_t v_dst1 = vaddl_s16(vget_high_s16(v_row0.val[0]), vget_high_s16(v_row0.val[1]));
                v_dst1 = vaddq_s32(v_dst1, vaddl_s16(vget_high_s16(v_row1.val[0]), vget_high_s16(v_row1.val[1])));
                v_dst1 = vshrq_n_s32(vaddq_s32(v_dst1, v_2), 2);

                vst1q_s16(D, vcombine_s16(vmovn_s32(v_dst0), vmovn_s32(v_dst1)));
            }
        }
        else if (cn == 4)
        {
            for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            {
                int16x8_t v_row0 = vld1q_s16(S0), v_row1 = vld1q_s16(S1);
                int32x4_t v_dst = vaddq_s32(vaddl_s16(vget_low_s16(v_row0), vget_high_s16(v_row0)),
                                            vaddl_s16(vget_low_s16(v_row1), vget_high_s16(v_row1)));
                vst1_s16(D, vmovn_s32(vshrq_n_s32(vaddq_s32(v_dst, v_2), 2)));
            }
        }

        return dx;
    }

private:
    int cn, step;
};

struct ResizeAreaFastVec_SIMD_32f
{
    ResizeAreaFastVec_SIMD_32f(int _scale_x, int _scale_y, int _cn, int _step) :
        cn(_cn), step(_step)
    {
        fast_mode = _scale_x == 2 && _scale_y == 2 && (cn == 1 || cn == 4);
    }

    int operator() (const float * S, float * D, int w) const
    {
        if (!fast_mode)
            return 0;

        const float * S0 = S, * S1 = (const float *)((const uchar *)(S0) + step);
        int dx = 0;

        float32x4_t v_025 = vdupq_n_f32(0.25f);

        if (cn == 1)
        {
            for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            {
                float32x4x2_t v_row0 = vld2q_f32(S0), v_row1 = vld2q_f32(S1);

                float32x4_t v_dst0 = vaddq_f32(v_row0.val[0], v_row0.val[1]);
                float32x4_t v_dst1 = vaddq_f32(v_row1.val[0], v_row1.val[1]);

                vst1q_f32(D, vmulq_f32(vaddq_f32(v_dst0, v_dst1), v_025));
            }
        }
        else if (cn == 4)
        {
            for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            {
                float32x4_t v_dst0 = vaddq_f32(vld1q_f32(S0), vld1q_f32(S0 + 4));
                float32x4_t v_dst1 = vaddq_f32(vld1q_f32(S1), vld1q_f32(S1 + 4));

                vst1q_f32(D, vmulq_f32(vaddq_f32(v_dst0, v_dst1), v_025));
            }
        }

        return dx;
    }

private:
    int cn;
    bool fast_mode;
    int step;
};

#elif CV_SIMD

class ResizeAreaFastVec_SIMD_8u
{
public:
    ResizeAreaFastVec_SIMD_8u(int _cn, int _step) :
        cn(_cn), step(_step) {}

    int operator() (const uchar* S, uchar* D, int w) const
    {
        int dx = 0;
        const uchar* S0 = S;
        const uchar* S1 = S0 + step;

        if (cn == 1)
        {
            v_uint16 masklow = vx_setall_u16(0x00ff);
            for ( ; dx <= w - VTraits<v_uint16>::vlanes(); dx += VTraits<v_uint16>::vlanes(), S0 += VTraits<v_uint8>::vlanes(), S1 += VTraits<v_uint8>::vlanes(), D += VTraits<v_uint16>::vlanes())
            {
                v_uint16 r0 = v_reinterpret_as_u16(vx_load(S0));
                v_uint16 r1 = v_reinterpret_as_u16(vx_load(S1));
                v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<8>(r0), v_and(r0, masklow)), v_shr<8>(r1)), v_and(r1, masklow)));
            }
        }
        else if (cn == 3)
        {
            if (CV_SIMD_WIDTH > 64)
                return 0;
            for ( ; dx <= w - 3*VTraits<v_uint8>::vlanes(); dx += 3*VTraits<v_uint8>::vlanes(), S0 += 6*VTraits<v_uint8>::vlanes(), S1 += 6*VTraits<v_uint8>::vlanes(), D += 3*VTraits<v_uint8>::vlanes())
            {
                v_uint16 t0, t1, t2, t3, t4, t5;
                v_uint16 s0, s1, s2, s3, s4, s5;
                s0 = v_add(vx_load_expand(S0), vx_load_expand(S1));
                s1 = v_add(vx_load_expand(S0 + VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + VTraits<v_uint16>::vlanes()));
                s2 = v_add(vx_load_expand(S0 + 2 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 2 * VTraits<v_uint16>::vlanes()));
                s3 = v_add(vx_load_expand(S0 + 3 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 3 * VTraits<v_uint16>::vlanes()));
                s4 = v_add(vx_load_expand(S0 + 4 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 4 * VTraits<v_uint16>::vlanes()));
                s5 = v_add(vx_load_expand(S0 + 5 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 5 * VTraits<v_uint16>::vlanes()));
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                v_uint16 bl, gl, rl;
#if CV_SIMD_WIDTH == 16
                bl = v_add(t0, t3); gl = v_add(t1, t4); rl = v_add(t2, t5);
#elif CV_SIMD_WIDTH == 32
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                bl = v_add(s0, s3); gl = v_add(s1, s4); rl = v_add(s2, s5);
#elif CV_SIMD_WIDTH == 64
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                bl = v_add(t0, t3); gl = v_add(t1, t4); rl = v_add(t2, t5);
#endif
                s0 = v_add(vx_load_expand(S0 + 6 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 6 * VTraits<v_uint16>::vlanes()));
                s1 = v_add(vx_load_expand(S0 + 7 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 7 * VTraits<v_uint16>::vlanes()));
                s2 = v_add(vx_load_expand(S0 + 8 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 8 * VTraits<v_uint16>::vlanes()));
                s3 = v_add(vx_load_expand(S0 + 9 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 9 * VTraits<v_uint16>::vlanes()));
                s4 = v_add(vx_load_expand(S0 + 10 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 10 * VTraits<v_uint16>::vlanes()));
                s5 = v_add(vx_load_expand(S0 + 11 * VTraits<v_uint16>::vlanes()), vx_load_expand(S1 + 11 * VTraits<v_uint16>::vlanes()));
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                v_uint16 bh, gh, rh;
#if CV_SIMD_WIDTH == 16
                bh = v_add(t0, t3); gh = v_add(t1, t4); rh = v_add(t2, t5);
#elif CV_SIMD_WIDTH == 32
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                bh = v_add(s0, s3); gh = v_add(s1, s4); rh = v_add(s2, s5);
#elif CV_SIMD_WIDTH == 64
                v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
                v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
                bh = v_add(t0, t3); gh = v_add(t1, t4); rh = v_add(t2, t5);
#endif
                v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
            }
        }
        else
        {
            CV_Assert(cn == 4);
            for ( ; dx <= w - VTraits<v_uint8>::vlanes(); dx += VTraits<v_uint8>::vlanes(), S0 += 2*VTraits<v_uint8>::vlanes(), S1 += 2*VTraits<v_uint8>::vlanes(), D += VTraits<v_uint8>::vlanes())
            {
                v_uint32 r00, r01, r10, r11;
                v_load_deinterleave((uint32_t*)S0, r00, r01);
                v_load_deinterleave((uint32_t*)S1, r10, r11);

                v_uint16 r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
                v_expand(v_reinterpret_as_u8(r00), r00l, r00h);
                v_expand(v_reinterpret_as_u8(r01), r01l, r01h);
                v_expand(v_reinterpret_as_u8(r10), r10l, r10h);
                v_expand(v_reinterpret_as_u8(r11), r11l, r11h);
                v_store(D, v_rshr_pack<2>(v_add(v_add(v_add(r00l, r01l), r10l), r11l), v_add(v_add(v_add(r00h, r01h), r10h), r11h)));
            }
        }

        return dx;
    }

private:
    int cn;
    int step;
};

#if CV_SIMD_WIDTH == 32 || CV_SIMD_WIDTH == 64
// Shared cn==3 wide-vector area-fast kernel for the 16u/16s twins (CV_SIMD_WIDTH 32/64): pure type
// substitution over {element-vector VT, accumulator WT, element ET}, force-inlined so each caller's codegen is unchanged.
template <typename VT, typename WT, typename ET>
static CV_ALWAYS_INLINE void resizeAreaFast_cn3_wide(int& dx, const ET* S0, const ET* S1, ET* D, int w)
{
    for ( ; dx <= w - 3*VTraits<VT>::vlanes(); dx += 3*VTraits<VT>::vlanes(), S0 += 6*VTraits<VT>::vlanes(), S1 += 6*VTraits<VT>::vlanes(), D += 3*VTraits<VT>::vlanes())
    {
        WT t0, t1, t2, t3, t4, t5;
        WT s0, s1, s2, s3, s4, s5;
        s0 = v_add(vx_load_expand(S0), vx_load_expand(S1));
        s1 = v_add(vx_load_expand(S0 + VTraits<WT>::vlanes()), vx_load_expand(S1 + VTraits<WT>::vlanes()));
        s2 = v_add(vx_load_expand(S0 + 2 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 2 * VTraits<WT>::vlanes()));
        s3 = v_add(vx_load_expand(S0 + 3 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 3 * VTraits<WT>::vlanes()));
        s4 = v_add(vx_load_expand(S0 + 4 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 4 * VTraits<WT>::vlanes()));
        s5 = v_add(vx_load_expand(S0 + 5 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 5 * VTraits<WT>::vlanes()));
        v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
        v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
        WT bl, gl, rl;
        v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
#if CV_SIMD_WIDTH == 32
        bl = v_add(t0, t3); gl = v_add(t1, t4); rl = v_add(t2, t5);
#else //CV_SIMD_WIDTH == 64
        v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
        bl = v_add(s0, s3); gl = v_add(s1, s4); rl = v_add(s2, s5);
#endif
        s0 = v_add(vx_load_expand(S0 + 6 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 6 * VTraits<WT>::vlanes()));
        s1 = v_add(vx_load_expand(S0 + 7 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 7 * VTraits<WT>::vlanes()));
        s2 = v_add(vx_load_expand(S0 + 8 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 8 * VTraits<WT>::vlanes()));
        s3 = v_add(vx_load_expand(S0 + 9 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 9 * VTraits<WT>::vlanes()));
        s4 = v_add(vx_load_expand(S0 + 10 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 10 * VTraits<WT>::vlanes()));
        s5 = v_add(vx_load_expand(S0 + 11 * VTraits<WT>::vlanes()), vx_load_expand(S1 + 11 * VTraits<WT>::vlanes()));
        v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
        v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
        WT bh, gh, rh;
        v_zip(s0, s3, t0, t1); v_zip(s1, s4, t2, t3); v_zip(s2, s5, t4, t5);
#if CV_SIMD_WIDTH == 32
        bh = v_add(t0, t3); gh = v_add(t1, t4); rh = v_add(t2, t5);
#else //CV_SIMD_WIDTH == 64
        v_zip(t0, t3, s0, s1); v_zip(t1, t4, s2, s3); v_zip(t2, t5, s4, s5);
        bh = v_add(s0, s3); gh = v_add(s1, s4); rh = v_add(s2, s5);
#endif
        v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
    }
}
#endif

class ResizeAreaFastVec_SIMD_16u
{
public:
    ResizeAreaFastVec_SIMD_16u(int _cn, int _step) :
        cn(_cn), step(_step) {}

    int operator() (const ushort* S, ushort* D, int w) const
    {
        int dx = 0;
        const ushort* S0 = (const ushort*)S;
        const ushort* S1 = (const ushort*)((const uchar*)(S) + step);

        if (cn == 1)
        {
            v_uint32 masklow = vx_setall_u32(0x0000ffff);
            for (; dx <= w - VTraits<v_uint32>::vlanes(); dx += VTraits<v_uint32>::vlanes(), S0 += VTraits<v_uint16>::vlanes(), S1 += VTraits<v_uint16>::vlanes(), D += VTraits<v_uint32>::vlanes())
            {
                v_uint32 r0 = v_reinterpret_as_u32(vx_load(S0));
                v_uint32 r1 = v_reinterpret_as_u32(vx_load(S1));
                v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<16>(r0), v_and(r0, masklow)), v_shr<16>(r1)), v_and(r1, masklow)));
            }
        }
        else if (cn == 3)
        {
#if CV_SIMD_WIDTH == 16
            for ( ; dx <= w - 4; dx += 3, S0 += 6, S1 += 6, D += 3)
#if CV_SSE4_1
            {
                v_uint32 r0, r1, r2, r3;
                v_expand(vx_load(S0), r0, r1);
                v_expand(vx_load(S1), r2, r3);
                r0 = v_add(r0, r2); r1 = v_add(r1, r3);
                v_rshr_pack_store<2>(D, v_add(r0, v_rotate_left<1>(r1, r0)));
            }
#else
                v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_load_expand(S0), v_load_expand(S0 + 3)), v_load_expand(S1)), v_load_expand(S1 + 3)));
#endif
#elif CV_SIMD_WIDTH == 32 || CV_SIMD_WIDTH == 64
            resizeAreaFast_cn3_wide<v_uint16, v_uint32>(dx, S0, S1, D, w);
#elif CV_SIMD_WIDTH >= 64
            v_uint32 masklow = vx_setall_u32(0x0000ffff);
            for ( ; dx <= w - 3*VTraits<v_uint16>::vlanes(); dx += 3*VTraits<v_uint16>::vlanes(), S0 += 6*VTraits<v_uint16>::vlanes(), S1 += 6*VTraits<v_uint16>::vlanes(), D += 3*VTraits<v_uint16>::vlanes())
            {
                v_uint16 b0, g0, r0, b1, g1, r1;
                v_load_deinterleave(S0, b0, g0, r0);
                v_load_deinterleave(S1, b1, g1, r1);
                v_uint32 bl = (v_reinterpret_as_u32(b0) >> 16) + (v_reinterpret_as_u32(b0) & masklow) + (v_reinterpret_as_u32(b1) >> 16) + (v_reinterpret_as_u32(b1) & masklow);
                v_uint32 gl = (v_reinterpret_as_u32(g0) >> 16) + (v_reinterpret_as_u32(g0) & masklow) + (v_reinterpret_as_u32(g1) >> 16) + (v_reinterpret_as_u32(g1) & masklow);
                v_uint32 rl = (v_reinterpret_as_u32(r0) >> 16) + (v_reinterpret_as_u32(r0) & masklow) + (v_reinterpret_as_u32(r1) >> 16) + (v_reinterpret_as_u32(r1) & masklow);
                v_load_deinterleave(S0 + 3*VTraits<v_uint16>::vlanes(), b0, g0, r0);
                v_load_deinterleave(S1 + 3*VTraits<v_uint16>::vlanes(), b1, g1, r1);
                v_uint32 bh = (v_reinterpret_as_u32(b0) >> 16) + (v_reinterpret_as_u32(b0) & masklow) + (v_reinterpret_as_u32(b1) >> 16) + (v_reinterpret_as_u32(b1) & masklow);
                v_uint32 gh = (v_reinterpret_as_u32(g0) >> 16) + (v_reinterpret_as_u32(g0) & masklow) + (v_reinterpret_as_u32(g1) >> 16) + (v_reinterpret_as_u32(g1) & masklow);
                v_uint32 rh = (v_reinterpret_as_u32(r0) >> 16) + (v_reinterpret_as_u32(r0) & masklow) + (v_reinterpret_as_u32(r1) >> 16) + (v_reinterpret_as_u32(r1) & masklow);
                v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
            }
#endif
        }
        else
        {
            CV_Assert(cn == 4);
#if CV_SIMD_WIDTH >= 64
            for ( ; dx <= w - VTraits<v_uint16>::vlanes(); dx += VTraits<v_uint16>::vlanes(), S0 += 2*VTraits<v_uint16>::vlanes(), S1 += 2*VTraits<v_uint16>::vlanes(), D += VTraits<v_uint16>::vlanes())
            {
                v_uint64 r00, r01, r10, r11;
                v_load_deinterleave((uint64_t*)S0, r00, r01);
                v_load_deinterleave((uint64_t*)S1, r10, r11);

                v_uint32 r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
                v_expand(v_reinterpret_as_u16(r00), r00l, r00h);
                v_expand(v_reinterpret_as_u16(r01), r01l, r01h);
                v_expand(v_reinterpret_as_u16(r10), r10l, r10h);
                v_expand(v_reinterpret_as_u16(r11), r11l, r11h);
                v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
            }
#else
            for ( ; dx <= w - VTraits<v_uint32>::vlanes(); dx += VTraits<v_uint32>::vlanes(), S0 += VTraits<v_uint16>::vlanes(), S1 += VTraits<v_uint16>::vlanes(), D += VTraits<v_uint32>::vlanes())
            {
                v_uint32 r0, r1, r2, r3;
                v_expand(vx_load(S0), r0, r1);
                v_expand(vx_load(S1), r2, r3);
                r0 = v_add(r0, r2); r1 = v_add(r1, r3);
                v_uint32 v_d;
#if CV_SIMD_WIDTH == 16
                v_d = v_add(r0, r1);
#elif CV_SIMD_WIDTH == 32
                v_uint32 t0, t1;
                v_recombine(r0, r1, t0, t1);
                v_d = v_add(t0, t1);
#endif
                v_rshr_pack_store<2>(D, v_d);
            }
#endif
        }

        return dx;
    }

private:
    int cn;
    int step;
};

class ResizeAreaFastVec_SIMD_16s
{
public:
    ResizeAreaFastVec_SIMD_16s(int _cn, int _step) :
        cn(_cn), step(_step) {}

    int operator() (const short* S, short* D, int w) const
    {
        int dx = 0;
        const short* S0 = (const short*)S;
        const short* S1 = (const short*)((const uchar*)(S) + step);

        if (cn == 1)
        {
            v_int32 masklow = vx_setall_s32(0x0000ffff);
            for (; dx <= w - VTraits<v_int32>::vlanes(); dx += VTraits<v_int32>::vlanes(), S0 += VTraits<v_int16>::vlanes(), S1 += VTraits<v_int16>::vlanes(), D += VTraits<v_int32>::vlanes())
            {
                v_int32 r0 = v_reinterpret_as_s32(vx_load(S0));
                v_int32 r1 = v_reinterpret_as_s32(vx_load(S1));
                v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<16>(r0), v_shr<16>(v_shl<16>(v_and(r0, masklow)))), v_shr<16>(r1)), v_shr<16>(v_shl<16>(v_and(r1, masklow)))));
            }
        }
        else if (cn == 3)
        {
#if CV_SIMD_WIDTH == 16
            for ( ; dx <= w - 4; dx += 3, S0 += 6, S1 += 6, D += 3)
                v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_load_expand(S0), v_load_expand(S0 + 3)), v_load_expand(S1)), v_load_expand(S1 + 3)));
#elif CV_SIMD_WIDTH == 32 || CV_SIMD_WIDTH == 64
            resizeAreaFast_cn3_wide<v_int16, v_int32>(dx, S0, S1, D, w);
#elif CV_SIMD_WIDTH >= 64
            for ( ; dx <= w - 3*VTraits<v_int16>::vlanes(); dx += 3*VTraits<v_int16>::vlanes(), S0 += 6*VTraits<v_int16>::vlanes(), S1 += 6*VTraits<v_int16>::vlanes(), D += 3*VTraits<v_int16>::vlanes())
            {
                v_int16 b0, g0, r0, b1, g1, r1;
                v_load_deinterleave(S0, b0, g0, r0);
                v_load_deinterleave(S1, b1, g1, r1);
                v_int32 bl = (v_reinterpret_as_s32(b0) >> 16) + ((v_reinterpret_as_s32(b0) << 16) >> 16) + (v_reinterpret_as_s32(b1) >> 16) + ((v_reinterpret_as_s32(b1) << 16) >> 16);
                v_int32 gl = (v_reinterpret_as_s32(g0) >> 16) + ((v_reinterpret_as_s32(g0) << 16) >> 16) + (v_reinterpret_as_s32(g1) >> 16) + ((v_reinterpret_as_s32(g1) << 16) >> 16);
                v_int32 rl = (v_reinterpret_as_s32(r0) >> 16) + ((v_reinterpret_as_s32(r0) << 16) >> 16) + (v_reinterpret_as_s32(r1) >> 16) + ((v_reinterpret_as_s32(r1) << 16) >> 16);
                v_load_deinterleave(S0 + 3*VTraits<v_int16>::vlanes(), b0, g0, r0);
                v_load_deinterleave(S1 + 3*VTraits<v_int16>::vlanes(), b1, g1, r1);
                v_int32 bh = (v_reinterpret_as_s32(b0) >> 16) + ((v_reinterpret_as_s32(b0) << 16) >> 16) + (v_reinterpret_as_s32(b1) >> 16) + ((v_reinterpret_as_s32(b1) << 16) >> 16);
                v_int32 gh = (v_reinterpret_as_s32(g0) >> 16) + ((v_reinterpret_as_s32(g0) << 16) >> 16) + (v_reinterpret_as_s32(g1) >> 16) + ((v_reinterpret_as_s32(g1) << 16) >> 16);
                v_int32 rh = (v_reinterpret_as_s32(r0) >> 16) + ((v_reinterpret_as_s32(r0) << 16) >> 16) + (v_reinterpret_as_s32(r1) >> 16) + ((v_reinterpret_as_s32(r1) << 16) >> 16);
                v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
            }
#endif
        }
        else
        {
            CV_Assert(cn == 4);
            for (; dx <= w - VTraits<v_int16>::vlanes(); dx += VTraits<v_int16>::vlanes(), S0 += 2 * VTraits<v_int16>::vlanes(), S1 += 2 * VTraits<v_int16>::vlanes(), D += VTraits<v_int16>::vlanes())
            {
#if CV_SIMD_WIDTH >= 64
                v_int64 r00, r01, r10, r11;
                v_load_deinterleave((int64_t*)S0, r00, r01);
                v_load_deinterleave((int64_t*)S1, r10, r11);

                v_int32 r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
                v_expand(v_reinterpret_as_s16(r00), r00l, r00h);
                v_expand(v_reinterpret_as_s16(r01), r01l, r01h);
                v_expand(v_reinterpret_as_s16(r10), r10l, r10h);
                v_expand(v_reinterpret_as_s16(r11), r11l, r11h);
                v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
#else
                v_int32 r0, r1, r2, r3;
                r0 = v_add(vx_load_expand(S0), vx_load_expand(S1));
                r1 = v_add(vx_load_expand(S0 + VTraits<v_int32>::vlanes()), vx_load_expand(S1 + VTraits<v_int32>::vlanes()));
                r2 = v_add(vx_load_expand(S0 + 2 * VTraits<v_int32>::vlanes()), vx_load_expand(S1 + 2 * VTraits<v_int32>::vlanes()));
                r3 = v_add(vx_load_expand(S0 + 3 * VTraits<v_int32>::vlanes()), vx_load_expand(S1 + 3 * VTraits<v_int32>::vlanes()));
                v_int32 dl, dh;
#if CV_SIMD_WIDTH == 16
                dl = v_add(r0, r1); dh = v_add(r2, r3);
#elif CV_SIMD_WIDTH == 32
                v_int32 t0, t1, t2, t3;
                v_recombine(r0, r1, t0, t1); v_recombine(r2, r3, t2, t3);
                dl = v_add(t0, t1); dh = v_add(t2, t3);
#endif
                v_store(D, v_rshr_pack<2>(dl, dh));
#endif
            }
        }

        return dx;
    }

private:
    int cn;
    int step;
};

struct ResizeAreaFastVec_SIMD_32f
{
    ResizeAreaFastVec_SIMD_32f(int _scale_x, int _scale_y, int _cn, int _step) :
        cn(_cn), step(_step)
    {
        fast_mode = _scale_x == 2 && _scale_y == 2 && (cn == 1 || cn == 4);
    }

    int operator() (const float * S, float * D, int w) const
    {
        if (!fast_mode)
            return 0;

        const float * S0 = S, * S1 = (const float *)((const uchar *)(S0) + step);
        int dx = 0;

        if (cn == 1)
        {
            v_float32 v_025 = vx_setall_f32(0.25f);
            for ( ; dx <= w - VTraits<v_float32>::vlanes(); dx += VTraits<v_float32>::vlanes(), S0 += 2*VTraits<v_float32>::vlanes(), S1 += 2*VTraits<v_float32>::vlanes(), D += VTraits<v_float32>::vlanes())
            {
                v_float32 v_row00, v_row01, v_row10, v_row11;
                v_load_deinterleave(S0, v_row00, v_row01);
                v_load_deinterleave(S1, v_row10, v_row11);
                v_store(D, v_mul(v_add(v_add(v_row00, v_row01), v_add(v_row10, v_row11)), v_025));
            }
        }
        else if (cn == 4)
        {
#if CV_SIMD_WIDTH == 16
            v_float32 v_025 = vx_setall_f32(0.25f);
            for (; dx <= w - VTraits<v_float32>::vlanes(); dx += VTraits<v_float32>::vlanes(), S0 += 2*VTraits<v_float32>::vlanes(), S1 += 2*VTraits<v_float32>::vlanes(), D += VTraits<v_float32>::vlanes())
                v_store(D, v_mul(v_add(v_add(vx_load(S0), vx_load(S0 + VTraits<v_float32>::vlanes())), v_add(vx_load(S1), vx_load(S1 + VTraits<v_float32>::vlanes()))), v_025));
#elif CV_SIMD256
            v_float32x8 v_025 = v256_setall_f32(0.25f);
            for (; dx <= w - VTraits<v_float32x8>::vlanes(); dx += VTraits<v_float32x8>::vlanes(), S0 += 2*VTraits<v_float32x8>::vlanes(), S1 += 2*VTraits<v_float32x8>::vlanes(), D += VTraits<v_float32x8>::vlanes())
            {
                v_float32x8 dst0, dst1;
                v_recombine(v_add(v256_load(S0), v256_load(S1)), v_add(v256_load(S0 + VTraits<v_float32x8>::vlanes()), v256_load(S1 + VTraits<v_float32x8>::vlanes())), dst0, dst1);
                v_store(D, v_mul(v_add(dst0, dst1), v_025));
            }
#endif
        }

        return dx;
    }

private:
    int cn;
    bool fast_mode;
    int step;
};

#else

typedef ResizeAreaFastNoVec<uchar, uchar> ResizeAreaFastVec_SIMD_8u;
typedef ResizeAreaFastNoVec<ushort, ushort> ResizeAreaFastVec_SIMD_16u;
typedef ResizeAreaFastNoVec<short, short> ResizeAreaFastVec_SIMD_16s;
typedef ResizeAreaFastNoVec<float, float> ResizeAreaFastVec_SIMD_32f;

#endif

template<typename T, typename SIMDVecOp>
struct ResizeAreaFastVec
{
    ResizeAreaFastVec(int _scale_x, int _scale_y, int _cn, int _step) :
        scale_x(_scale_x), scale_y(_scale_y), cn(_cn), step(_step), vecOp(_cn, _step)
    {
        fast_mode = scale_x == 2 && scale_y == 2 && (cn == 1 || cn == 3 || cn == 4);
    }

    int operator() (const T* S, T* D, int w) const
    {
        if (!fast_mode)
            return 0;

        const T* nextS = (const T*)((const uchar*)S + step);
        int dx = vecOp(S, D, w);

        if (cn == 1)
            for( ; dx < w; ++dx )
            {
                int index = dx*2;
                D[dx] = (T)((S[index] + S[index+1] + nextS[index] + nextS[index+1] + 2) >> 2);
            }
        else if (cn == 3)
            for( ; dx < w; dx += 3 )
            {
                int index = dx*2;
                D[dx] = (T)((S[index] + S[index+3] + nextS[index] + nextS[index+3] + 2) >> 2);
                D[dx+1] = (T)((S[index+1] + S[index+4] + nextS[index+1] + nextS[index+4] + 2) >> 2);
                D[dx+2] = (T)((S[index+2] + S[index+5] + nextS[index+2] + nextS[index+5] + 2) >> 2);
            }
        else
            {
                CV_Assert(cn == 4);
                for( ; dx < w; dx += 4 )
                {
                    int index = dx*2;
                    D[dx] = (T)((S[index] + S[index+4] + nextS[index] + nextS[index+4] + 2) >> 2);
                    D[dx+1] = (T)((S[index+1] + S[index+5] + nextS[index+1] + nextS[index+5] + 2) >> 2);
                    D[dx+2] = (T)((S[index+2] + S[index+6] + nextS[index+2] + nextS[index+6] + 2) >> 2);
                    D[dx+3] = (T)((S[index+3] + S[index+7] + nextS[index+3] + nextS[index+7] + 2) >> 2);
                }
            }

        return dx;
    }

private:
    int scale_x, scale_y;
    int cn;
    bool fast_mode;
    int step;
    SIMDVecOp vecOp;
};

static int
resizeAreaFastRowU8( const uchar* S, uchar* D, int w, int step, int scale_x, int scale_y, int cn )
{
    CV_CPU_DISPATCH(resizeAreaFastRowU8, (S, D, w, step, scale_x, scale_y, cn), CV_CPU_DISPATCH_MODES_ALL);
}

static int
resizeArea4x4RowU8( const uchar* S, uchar* D, int w, int step, int cn )
{
    CV_CPU_DISPATCH(resizeArea4x4RowU8, (S, D, w, step, cn), CV_CPU_DISPATCH_MODES_ALL);
}

// 8U INTER_AREA with integer scales: 2x2 keeps its (sum + 2) >> 2 kernel
class ResizeAreaFastVec_8u
{
public:
    ResizeAreaFastVec_8u(int _scale_x, int _scale_y, int _cn, int _step) :
        scale_x(_scale_x), scale_y(_scale_y), cn(_cn), step(_step), vec2x2(_scale_x, _scale_y, _cn, _step)
    {
        use2x2 = scale_x == 2 && scale_y == 2 && (cn == 1 || cn == 3 || cn == 4);
        use4x4 = scale_x == 4 && scale_y == 4;
    }

    int operator() (const uchar* S, uchar* D, int w) const
    {
        if (use2x2)
            return vec2x2(S, D, w);
        int dx = use4x4 ? resizeArea4x4RowU8(S, D, w, step, cn) : 0;
        if (dx < w)
            dx += resizeAreaFastRowU8(S + dx*scale_x, D + dx, w - dx, step, scale_x, scale_y, cn);
        return dx;
    }

private:
    int scale_x, scale_y;
    int cn;
    int step;
    bool use2x2, use4x4;
    ResizeAreaFastVec<uchar, ResizeAreaFastVec_SIMD_8u> vec2x2;
};

template <typename T, typename WT, typename VecOp>
class resizeAreaFast_Invoker :
    public ParallelLoopBody
{
public:
    resizeAreaFast_Invoker(const Mat &_src, Mat &_dst,
        int _scale_x, int _scale_y, const int* _ofs, const int* _xofs) :
        ParallelLoopBody(), src(_src), dst(_dst), scale_x(_scale_x),
        scale_y(_scale_y), ofs(_ofs), xofs(_xofs)
    {
    }

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        Size ssize = src.size(), dsize = dst.size();
        int cn = src.channels();
        int area = scale_x*scale_y;
        float scale = 1.f/(area);
        int dwidth1 = (ssize.width/scale_x)*cn;
        dsize.width *= cn;
        ssize.width *= cn;
        int dy, dx, k = 0;

        VecOp vop(scale_x, scale_y, src.channels(), (int)src.step/*, area_ofs*/);

        for( dy = range.start; dy < range.end; dy++ )
        {
            T* D = (T*)(dst.data + dst.step*dy);
            int sy0 = dy*scale_y;
            int w = sy0 + scale_y <= ssize.height ? dwidth1 : 0;

            if( sy0 >= ssize.height )
            {
                for( dx = 0; dx < dsize.width; dx++ )
                    D[dx] = 0;
                continue;
            }

            dx = vop(src.template ptr<T>(sy0), D, w);
            for( ; dx < w; dx++ )
            {
                const T* S = src.template ptr<T>(sy0) + xofs[dx];
                WT sum = 0;
                k = 0;
                #if CV_ENABLE_UNROLLED
                for( ; k <= area - 4; k += 4 )
                    sum += S[ofs[k]] + S[ofs[k+1]] + S[ofs[k+2]] + S[ofs[k+3]];
                #endif
                for( ; k < area; k++ )
                    sum += S[ofs[k]];

                D[dx] = saturate_cast<T>(sum * scale);
            }

            for( ; dx < dsize.width; dx++ )
            {
                WT sum = 0;
                int count = 0, sx0 = xofs[dx];
                if( sx0 >= ssize.width )
                    D[dx] = 0;

                for( int sy = 0; sy < scale_y; sy++ )
                {
                    if( sy0 + sy >= ssize.height )
                        break;
                    const T* S = src.template ptr<T>(sy0 + sy) + sx0;
                    for( int sx = 0; sx < scale_x*cn; sx += cn )
                    {
                        if( sx0 + sx >= ssize.width )
                            break;
                        sum += S[sx];
                        count++;
                    }
                }

                D[dx] = saturate_cast<T>((float)sum/count);
            }
        }
    }

private:
    Mat src;
    Mat dst;
    int scale_x, scale_y;
    const int *ofs, *xofs;
};

template<typename T, typename WT, typename VecOp>
static void resizeAreaFast_( const Mat& src, Mat& dst, const int* ofs, const int* xofs,
                             int scale_x, int scale_y, const Range& range )
{
    resizeAreaFast_Invoker<T, WT, VecOp> invoker(src, dst, scale_x,
        scale_y, ofs, xofs);
    invoker(range);
}

struct DecimateAlpha
{
    int si, di;
    float alpha;
};


namespace inter_area {
#if (CV_SIMD || CV_SIMD_SCALABLE)
inline void saturate_store(const float* src, uchar* dst) {
    const v_int32 tmp0 = v_round(vx_load(src + 0 * VTraits<v_float32>::vlanes()));
    const v_int32 tmp1 = v_round(vx_load(src + 1 * VTraits<v_float32>::vlanes()));
    const v_int32 tmp2 = v_round(vx_load(src + 2 * VTraits<v_float32>::vlanes()));
    const v_int32 tmp3 = v_round(vx_load(src + 3 * VTraits<v_float32>::vlanes()));
    v_store(dst, v_pack(v_pack_u(tmp0, tmp1), v_pack_u(tmp2, tmp3)));
}

inline void saturate_store(const float* src, ushort* dst) {
    const v_int32 tmp0 = v_round(vx_load(src + 0 * VTraits<v_float32>::vlanes()));
    const v_int32 tmp1 = v_round(vx_load(src + 1 * VTraits<v_float32>::vlanes()));
    v_store(dst, v_pack_u(tmp0, tmp1));
}

inline void saturate_store(const float* src, short* dst) {
    const v_int32 tmp0 = v_round(vx_load(src + 0 * VTraits<v_float32>::vlanes()));
    const v_int32 tmp1 = v_round(vx_load(src + 1 * VTraits<v_float32>::vlanes()));
    v_store(dst, v_pack(tmp0, tmp1));
}

static inline v_float32 vx_setall(float coeff) { return vx_setall_f32(coeff); }

template <typename T>
struct VArea {};

template <>
struct VArea<float> {
    typedef v_float32 vWT;
};
#endif

#if (CV_SIMD128_64F || CV_SIMD_SCALABLE_64F)
static inline v_float64 vx_setall(double coeff) { return vx_setall_f64(coeff); }

template <>
struct VArea<double> {
    typedef v_float64 vWT;
};

#else
inline void mul(const double* buf, int width, double beta, double* sum) {
    for (int dx = 0; dx < width; ++dx) {
        sum[dx] = beta * buf[dx];
    }
}

inline void muladd(const double* buf, int width, double beta, double* sum) {
    for (int dx = 0; dx < width; ++dx) {
        sum[dx] += beta * buf[dx];
    }
}
#endif

template <typename T, typename WT>
inline void saturate_store(const WT* sum, int width, T* D) {
    int dx = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int step = VTraits<typename VArea<WT>::vWT>::vlanes() * sizeof(WT) / sizeof(T);
    for (; dx + step < width; dx += step) {
        saturate_store(sum + dx, D + dx);
    }
#endif
    for (; dx < width; ++dx) {
        D[dx] = saturate_cast<T>(sum[dx]);
    }
}

// Optimization when T == WT.
template <typename WT>
inline void saturate_store(const WT* sum, int width, WT* D) {
    std::copy(sum, sum + width, D);
}

template <typename WT>
inline void mul(const WT* buf, int width, WT beta, WT* sum) {
    int dx = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int step = VTraits<typename VArea<WT>::vWT>::vlanes();
    for (; dx + step < width; dx += step) {
        vx_store(sum + dx, v_mul(vx_setall(beta), vx_load(buf + dx)));
    }
#endif
    for (; dx < width; ++dx) {
        sum[dx] = beta * buf[dx];
    }
}

template <typename WT>
inline void muladd(const WT* buf, int width, WT beta, WT* sum) {
    int dx = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int step = VTraits<typename VArea<WT>::vWT>::vlanes();
    for (; dx + step < width; dx += step) {
        vx_store(sum + dx, v_add(vx_load(sum + dx), v_mul(vx_setall(beta), vx_load(buf + dx))));
    }
#endif
    for (; dx < width; ++dx) {
        sum[dx] += beta * buf[dx];
    }
}

}  // namespace inter_area

template<typename T, typename WT> class ResizeArea_Invoker :
    public ParallelLoopBody
{
public:
    ResizeArea_Invoker( const Mat& _src, Mat& _dst,
                        const DecimateAlpha* _xtab, int _xtab_size,
                        const DecimateAlpha* _ytab, int _ytab_size,
                        const int* _tabofs )
    {
        src = &_src;
        dst = &_dst;
        xtab0 = _xtab;
        xtab_size0 = _xtab_size;
        ytab = _ytab;
        ytab_size = _ytab_size;
        tabofs = _tabofs;
    }

    virtual void operator() (const Range& range) const CV_OVERRIDE
    {
        Size dsize = dst->size();
        int cn = dst->channels();
        dsize.width *= cn;
        AutoBuffer<WT> _buffer(dsize.width*2);
        const DecimateAlpha* xtab = xtab0;
        int xtab_size = xtab_size0;
        WT *buf = _buffer.data(), *sum = buf + dsize.width;
        int j_start = tabofs[range.start], j_end = tabofs[range.end], j, k, dx, prev_dy = ytab[j_start].di;

        int prev_sy = -1;

        for( dx = 0; dx < dsize.width; dx++ )
            sum[dx] = (WT)0;

        for( j = j_start; j < j_end; j++ )
        {
            WT beta = ytab[j].alpha;
            int dy = ytab[j].di;
            int sy = ytab[j].si;

            // Adjacent destination rows can share a horizontally filtered source row.
            if( sy != prev_sy )
            {
                prev_sy = sy;
                const T* S = src->template ptr<T>(sy);
                for( dx = 0; dx < dsize.width; dx++ )
                    buf[dx] = (WT)0;

                if( cn == 1 )
                    for( k = 0; k < xtab_size; k++ )
                    {
                        int dxn = xtab[k].di;
                        WT alpha = xtab[k].alpha;
                        buf[dxn] += S[xtab[k].si]*alpha;
                    }
                else if( cn == 2 )
                    for( k = 0; k < xtab_size; k++ )
                    {
                        int sxn = xtab[k].si;
                        int dxn = xtab[k].di;
                        WT alpha = xtab[k].alpha;
                        WT t0 = buf[dxn] + S[sxn]*alpha;
                        WT t1 = buf[dxn+1] + S[sxn+1]*alpha;
                        buf[dxn] = t0; buf[dxn+1] = t1;
                    }
                else if( cn == 3 )
                    for( k = 0; k < xtab_size; k++ )
                    {
                        int sxn = xtab[k].si;
                        int dxn = xtab[k].di;
                        WT alpha = xtab[k].alpha;
                        WT t0 = buf[dxn] + S[sxn]*alpha;
                        WT t1 = buf[dxn+1] + S[sxn+1]*alpha;
                        WT t2 = buf[dxn+2] + S[sxn+2]*alpha;
                        buf[dxn] = t0; buf[dxn+1] = t1; buf[dxn+2] = t2;
                    }
                else if( cn == 4 )
                {
                    for( k = 0; k < xtab_size; k++ )
                    {
                        int sxn = xtab[k].si;
                        int dxn = xtab[k].di;
                        WT alpha = xtab[k].alpha;
                        WT t0 = buf[dxn] + S[sxn]*alpha;
                        WT t1 = buf[dxn+1] + S[sxn+1]*alpha;
                        buf[dxn] = t0; buf[dxn+1] = t1;
                        t0 = buf[dxn+2] + S[sxn+2]*alpha;
                        t1 = buf[dxn+3] + S[sxn+3]*alpha;
                        buf[dxn+2] = t0; buf[dxn+3] = t1;
                    }
                }
                else
                {
                    for( k = 0; k < xtab_size; k++ )
                    {
                        int sxn = xtab[k].si;
                        int dxn = xtab[k].di;
                        WT alpha = xtab[k].alpha;
                        for( int c = 0; c < cn; c++ )
                            buf[dxn + c] += S[sxn + c]*alpha;
                    }
                }
            }

            if( dy != prev_dy )
            {
                inter_area::saturate_store(sum, dsize.width, dst->template ptr<T>(prev_dy));
                inter_area::mul(buf, dsize.width, beta, sum);
                prev_dy = dy;
            }
            else
            {
                inter_area::muladd(buf, dsize.width, beta, sum);
            }
        }

        inter_area::saturate_store(sum, dsize.width, dst->template ptr<T>(prev_dy));
    }

private:
    const Mat* src;
    Mat* dst;
    const DecimateAlpha* xtab0;
    const DecimateAlpha* ytab;
    int xtab_size0, ytab_size;
    const int* tabofs;
};


template <typename T, typename WT>
static void resizeArea_( const Mat& src, Mat& dst,
                         const DecimateAlpha* xtab, int xtab_size,
                         const DecimateAlpha* ytab, int ytab_size,
                         const int* tabofs, const Range& range )
{
    ResizeArea_Invoker<T, WT> invoker(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs);
    invoker(range);
}


typedef void (*ResizeFunc)( const Mat& src, Mat& dst,
                            const int* xofs, const void* alpha,
                            const int* yofs, const void* beta,
                            int xmin, int xmax, int ksize, const Range& range );

typedef void (*ResizeAreaFastFunc)( const Mat& src, Mat& dst,
                                    const int* ofs, const int *xofs,
                                    int scale_x, int scale_y, const Range& range );

typedef void (*ResizeAreaFunc)( const Mat& src, Mat& dst,
                                const DecimateAlpha* xtab, int xtab_size,
                                const DecimateAlpha* ytab, int ytab_size,
                                const int* yofs, const Range& range);


// Shared resize-area coefficient-table math for the CPU and OpenCL callers; the
// per-entry emit (struct vs parallel arrays + ofs_tab) is picked via if constexpr.
template <bool OCL>
static int computeResizeAreaTabImpl( int ssize, int dsize, int cn, double scale,
                                     DecimateAlpha* tab, int* map_tab, float* alpha_tab, int* ofs_tab )
{
    int k = 0, dx = 0;
    for( ; dx < dsize; dx++ )
    {
        if constexpr (OCL) ofs_tab[dx] = k;

        double fsx1 = dx * scale;
        double fsx2 = fsx1 + scale;
        double cellWidth = std::min(scale, ssize - fsx1);

        int sx1 = cvCeil(fsx1), sx2 = cvFloor(fsx2);

        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);

        auto emit = [&](int si, float alpha)
        {
            if constexpr (OCL)
            {
                map_tab[k] = si;
                alpha_tab[k] = alpha;
            }
            else
            {
                CV_Assert( k < ssize*2 );
                tab[k].di = dx * cn;
                tab[k].si = si * cn;
                tab[k].alpha = alpha;
            }
            k++;
        };

        if( sx1 - fsx1 > 1e-3 )
            emit(sx1 - 1, (float)((sx1 - fsx1) / cellWidth));

        for( int sx = sx1; sx < sx2; sx++ )
            emit(sx, float(1.0 / cellWidth));

        if( fsx2 - sx2 > 1e-3 )
            emit(sx2, (float)(std::min({fsx2 - sx2, 1., cellWidth}) / cellWidth));
    }
    if constexpr (OCL) ofs_tab[dsize] = k;
    return k;
}

static int computeResizeAreaTab( int ssize, int dsize, int cn, double scale, DecimateAlpha* tab )
{
    return computeResizeAreaTabImpl<false>(ssize, dsize, cn, scale, tab, nullptr, nullptr, nullptr);
}

#ifdef HAVE_OPENCL
static void ocl_computeResizeAreaTabs(int ssize, int dsize, double scale, int * const map_tab,
                                      float * const alpha_tab, int * const ofs_tab)
{
    computeResizeAreaTabImpl<true>(ssize, dsize, 1, scale, nullptr, map_tab, alpha_tab, ofs_tab);
}

static bool ocl_resize( InputArray _src, OutputArray _dst, Size dsize,
                        double fx, double fy, int interpolation)
{
    int type = _src.type(), depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);

    double inv_fx = 1.0 / fx, inv_fy = 1.0 / fy;
    float inv_fxf = (float)inv_fx, inv_fyf = (float)inv_fy;
    int iscale_x = saturate_cast<int>(inv_fx), iscale_y = saturate_cast<int>(inv_fx);
    bool is_area_fast = std::abs(inv_fx - iscale_x) < DBL_EPSILON &&
        std::abs(inv_fy - iscale_y) < DBL_EPSILON;

    // in case of scale_x && scale_y is equal to 2
    // INTER_AREA (fast) also is equal to INTER_LINEAR
    if( interpolation == INTER_LINEAR && is_area_fast && iscale_x == 2 && iscale_y == 2 )
        /*interpolation = INTER_AREA*/CV_UNUSED(0); // INTER_AREA is slower

    if( !(cn <= 4 &&
           (interpolation == INTER_NEAREST || interpolation == INTER_LINEAR ||
            (interpolation == INTER_AREA && inv_fx >= 1 && inv_fy >= 1) )) )
        return false;

    UMat src = _src.getUMat();
    _dst.create(dsize, type);
    UMat dst = _dst.getUMat();

    Size ssize = src.size();
    ocl::Kernel k;
    size_t globalsize[] = { (size_t)dst.cols, (size_t)dst.rows };

    ocl::Image2D srcImage;

    // See if this could be done with a sampler.  We stick with integer
    // datatypes because the observed error is low.
    bool useSampler = (interpolation == INTER_LINEAR && ocl::Device::getDefault().imageSupport() &&
                       ocl::Image2D::canCreateAlias(src) && depth <= 4 &&
                       ocl::Image2D::isFormatSupported(depth, cn, true) &&
                       src.offset==0);
    if (useSampler)
    {
        int wdepth = std::max(depth, CV_32S);
        char buf[2][50];
        cv::String compileOpts = format("-D USE_SAMPLER -D SRC_DEPTH=%d -D T=%s -D T1=%s "
                        "-D CONVERT_TO_DT=%s -D CN=%d",
                        depth, ocl::typeToStr(type), ocl::typeToStr(depth),
                        ocl::convertTypeStr(wdepth, depth, cn, buf[1], sizeof(buf[1])),
                        cn);
        k.create("resizeSampler", ocl::imgproc::resize_oclsrc, compileOpts);

        if (k.empty())
            useSampler = false;
        else
        {
            // Convert the input into an OpenCL image type, using normalized channel data types
            // and aliasing the UMat.
            srcImage = ocl::Image2D(src, true, true);
            k.args(srcImage, ocl::KernelArg::WriteOnly(dst),
                   (float)inv_fx, (float)inv_fy);
        }
    }

    if (interpolation == INTER_LINEAR && !useSampler)
    {
        char buf[2][50];

        // integer path is slower because of CPU part, so it's disabled
        if (depth == CV_8U && ((void)0, 0))
        {
            AutoBuffer<uchar> _buffer((dsize.width + dsize.height)*(sizeof(int) + sizeof(short)*2));
            int* xofs = (int*)_buffer.data(), * yofs = xofs + dsize.width;
            short* ialpha = (short*)(yofs + dsize.height), * ibeta = ialpha + dsize.width*2;
            float fxx, fyy;
            int sx, sy;

            for (int dx = 0; dx < dsize.width; dx++)
            {
                fxx = (float)((dx+0.5)*inv_fx - 0.5);
                sx = cvFloor(fxx);
                fxx -= sx;

                if (sx < 0)
                    fxx = 0, sx = 0;

                if (sx >= ssize.width-1)
                    fxx = 0, sx = ssize.width-1;

                xofs[dx] = sx;
                ialpha[dx*2 + 0] = saturate_cast<short>((1.f - fxx) * INTER_RESIZE_COEF_SCALE);
                ialpha[dx*2 + 1] = saturate_cast<short>(fxx         * INTER_RESIZE_COEF_SCALE);
            }

            for (int dy = 0; dy < dsize.height; dy++)
            {
                fyy = (float)((dy+0.5)*inv_fy - 0.5);
                sy = cvFloor(fyy);
                fyy -= sy;

                yofs[dy] = sy;
                ibeta[dy*2 + 0] = saturate_cast<short>((1.f - fyy) * INTER_RESIZE_COEF_SCALE);
                ibeta[dy*2 + 1] = saturate_cast<short>(fyy         * INTER_RESIZE_COEF_SCALE);
            }

            int wdepth = std::max(depth, CV_32S), wtype = CV_MAKETYPE(wdepth, cn);
            UMat coeffs;
            Mat(1, static_cast<int>(_buffer.size()), CV_8UC1, _buffer.data()).copyTo(coeffs);

            k.create("resizeLN", ocl::imgproc::resize_oclsrc,
                     format("-D INTER_LINEAR_INTEGER -D SRC_DEPTH=%d -D T=%s -D T1=%s "
                            "-D WT=%s -D CONVERT_TO_WT=%s -D CONVERT_TO_DT=%s -D CN=%d "
                            "-D INTER_RESIZE_COEF_BITS=%d",
                            depth, ocl::typeToStr(type), ocl::typeToStr(depth), ocl::typeToStr(wtype),
                            ocl::convertTypeStr(depth, wdepth, cn, buf[0], sizeof(buf[0])),
                            ocl::convertTypeStr(wdepth, depth, cn, buf[1], sizeof(buf[1])),
                            cn, INTER_RESIZE_COEF_BITS));
            if (k.empty())
                return false;

            k.args(ocl::KernelArg::ReadOnly(src), ocl::KernelArg::WriteOnly(dst),
                   ocl::KernelArg::PtrReadOnly(coeffs));
        }
        else
        {
            int wdepth = depth <= CV_8S ? CV_32S : std::max(depth, CV_32F);
            int wtype = CV_MAKETYPE(wdepth, cn);
            k.create("resizeLN", ocl::imgproc::resize_oclsrc,
                     format("-D INTER_LINEAR -D SRC_DEPTH=%d -D T=%s -D T1=%s "
                            "-D WT=%s -D CONVERT_TO_WT=%s -D CONVERT_TO_DT=%s -D CN=%d "
                            "-D INTER_RESIZE_COEF_BITS=%d",
                            depth, ocl::typeToStr(type), ocl::typeToStr(depth), ocl::typeToStr(wtype),
                            ocl::convertTypeStr(depth, wdepth, cn, buf[0], sizeof(buf[0])),
                            ocl::convertTypeStr(wdepth, depth, cn, buf[1], sizeof(buf[1])),
                            cn, INTER_RESIZE_COEF_BITS));
            if (k.empty())
                return false;

            k.args(ocl::KernelArg::ReadOnly(src), ocl::KernelArg::WriteOnly(dst),
                   (float)inv_fx, (float)inv_fy);
        }
    }
    else if (interpolation == INTER_NEAREST)
    {
        k.create("resizeNN", ocl::imgproc::resize_oclsrc,
                 format("-D INTER_NEAREST -D T=%s -D T1=%s -D CN=%d",
                        ocl::vecopTypeToStr(type), ocl::vecopTypeToStr(depth), cn));
        if (k.empty())
            return false;

        k.args(ocl::KernelArg::ReadOnly(src), ocl::KernelArg::WriteOnly(dst),
               (float)inv_fx, (float)inv_fy);
    }
    else if (interpolation == INTER_AREA)
    {
        int wdepth = std::max(depth, is_area_fast ? CV_32S : CV_32F);
        int wtype = CV_MAKE_TYPE(wdepth, cn);

        char cvt[2][50];
        String buildOption = format("-D INTER_AREA -D T=%s -D T1=%s -D WTV=%s -D CONVERT_TO_WTV=%s -D CN=%d",
                                    ocl::typeToStr(type), ocl::typeToStr(depth), ocl::typeToStr(wtype),
                                    ocl::convertTypeStr(depth, wdepth, cn, cvt[0], sizeof(cvt[0])), cn);

        UMat alphaOcl, tabofsOcl, mapOcl;
        UMat dmap, smap;

        if (is_area_fast)
        {
            int wdepth2 = std::max(CV_32F, depth), wtype2 = CV_MAKE_TYPE(wdepth2, cn);
            buildOption = buildOption + format(" -D CONVERT_TO_T=%s -D WT2V=%s -D CONVERT_TO_WT2V=%s -D INTER_AREA_FAST"
                                                " -D XSCALE=%d -D YSCALE=%d -D SCALE=%ff",
                                                ocl::convertTypeStr(wdepth2, depth, cn, cvt[0], sizeof(cvt[0])),
                                                ocl::typeToStr(wtype2), ocl::convertTypeStr(wdepth, wdepth2, cn, cvt[1], sizeof(cvt[1])),
                                    iscale_x, iscale_y, 1.0f / (iscale_x * iscale_y));

            k.create("resizeAREA_FAST", ocl::imgproc::resize_oclsrc, buildOption);
            if (k.empty())
                return false;
        }
        else
        {
            buildOption = buildOption + format(" -D CONVERT_TO_T=%s", ocl::convertTypeStr(wdepth, depth, cn, cvt[0], sizeof(cvt[0])));
            k.create("resizeAREA", ocl::imgproc::resize_oclsrc, buildOption);
            if (k.empty())
                return false;

            int xytab_size = (ssize.width + ssize.height) << 1;
            int tabofs_size = dsize.height + dsize.width + 2;

            AutoBuffer<int> _xymap_tab(xytab_size), _xyofs_tab(tabofs_size);
            AutoBuffer<float> _xyalpha_tab(xytab_size);
            int * xmap_tab = _xymap_tab.data(), * ymap_tab = _xymap_tab.data() + (ssize.width << 1);
            float * xalpha_tab = _xyalpha_tab.data(), * yalpha_tab = _xyalpha_tab.data() + (ssize.width << 1);
            int * xofs_tab = _xyofs_tab.data(), * yofs_tab = _xyofs_tab.data() + dsize.width + 1;

            ocl_computeResizeAreaTabs(ssize.width, dsize.width, inv_fx, xmap_tab, xalpha_tab, xofs_tab);
            ocl_computeResizeAreaTabs(ssize.height, dsize.height, inv_fy, ymap_tab, yalpha_tab, yofs_tab);

            // loading precomputed arrays to GPU
            Mat(1, xytab_size, CV_32FC1, _xyalpha_tab.data()).copyTo(alphaOcl);
            Mat(1, xytab_size, CV_32SC1, _xymap_tab.data()).copyTo(mapOcl);
            Mat(1, tabofs_size, CV_32SC1, _xyofs_tab.data()).copyTo(tabofsOcl);
        }

        ocl::KernelArg srcarg = ocl::KernelArg::ReadOnly(src), dstarg = ocl::KernelArg::WriteOnly(dst);

        if (is_area_fast)
            k.args(srcarg, dstarg);
        else
            k.args(srcarg, dstarg, inv_fxf, inv_fyf, ocl::KernelArg::PtrReadOnly(tabofsOcl),
                   ocl::KernelArg::PtrReadOnly(mapOcl), ocl::KernelArg::PtrReadOnly(alphaOcl));

        return k.run(2, globalsize, NULL, false);
    }

    return k.run(2, globalsize, 0, false);
}

#endif

//==================================================================================================

namespace {

// ---- ResizeParams: validation, output geometry, and the dst->src coordinate map ----

// The flag the kernel tables are indexed by. As in classic cv::resize, INTER_LINEAR_EXACT on a
// float degrades to INTER_LINEAR, which has no fixed-point kernel to be exact about.
int resolveInterpolation(const ResizeParams& params, int depth)
{
    if (params.interpolation == INTER_LINEAR_EXACT && (depth == CV_32F || depth == CV_64F))
        return INTER_LINEAR;
    return params.interpolation;
}

bool isVolumetric(const ResizeParams& params)
{
    return params.dsizeZ > 0 || params.fz > 0;
}

// Rejects what no kernel covers. Called once per resize(), before any kernel is built.
void checkResizeParams(const ResizeParams& params)
{
    if (params.antialias)
        CV_Error(Error::StsNotImplemented, "ResizeParams::antialias is not implemented yet");
    // The bit-exact kernels have no coordinate-mode parameter, so they only serve PIXEL_CENTER.
    if (params.coordMode != ResizeCoord::PIXEL_CENTER &&
        params.interpolation != INTER_NEAREST && params.interpolation != INTER_LINEAR &&
        params.interpolation != INTER_CUBIC && params.interpolation != INTER_LANCZOS4)
        CV_Error(Error::StsNotImplemented,
                 "a ResizeParams::coordMode other than ResizeCoord::PIXEL_CENTER needs "
                 "INTER_NEAREST, INTER_LINEAR, INTER_CUBIC or INTER_LANCZOS4 "
                 "(the _EXACT flags included)");
    if (isVolumetric(params) && params.interpolation != INTER_NEAREST &&
        params.interpolation != INTER_NEAREST_EXACT && params.interpolation != INTER_LINEAR)
        CV_Error(Error::StsNotImplemented,
                 "volumetric resize needs INTER_NEAREST, INTER_NEAREST_EXACT or INTER_LINEAR");
}

/** @brief Whether the OpenCL kernels and a custom HAL can serve these parameters. They take no
coordinate mode, Keys coefficient or exclude_outside, so only when those make no difference.
*/
bool isClassicResize(const ResizeParams& params)
{
    if (params.coordMode != ResizeCoord::PIXEL_CENTER)
        return false;
    const int interp = params.interpolation;
    if (params.excludeOutside && (interp == INTER_CUBIC || interp == INTER_LANCZOS4))
        return false;
    return interp != INTER_CUBIC || params.cubicCoeffA == -0.75f;
}

// Follows classic cv::resize's rule for deriving the output size from fx/fy.
Size resolveDstSize(Size ssize, const ResizeParams& params)
{
    CV_Assert(!ssize.empty());
    if (!params.dsize.empty())
        return params.dsize;
    CV_Assert(params.fx > 0 && params.fy > 0);
    Size dsize(saturate_cast<int>(ssize.width*params.fx), saturate_cast<int>(ssize.height*params.fy));
    CV_Assert(!dsize.empty());
    return dsize;
}

// dst/src per axis. A given dsize overrides fx/fy, as in classic cv::resize, except for the ONNX
// modes: their dsize is usually floor(size*scale), which does not divide back to the true scale.
void resolveScales(Size ssize, Size dsize, const ResizeParams& params,
                   double& inv_scale_x, double& inv_scale_y)
{
    const bool fromScale = params.dsize.empty() ||
        (params.coordMode != ResizeCoord::PIXEL_CENTER && params.fx > 0 && params.fy > 0);
    inv_scale_x = fromScale ? params.fx : (double)dsize.width /ssize.width;
    inv_scale_y = fromScale ? params.fy : (double)dsize.height/ssize.height;
    CV_Assert(inv_scale_x > 0 && inv_scale_y > 0);
}

// dst -> src along one axis for the separable kernels, which never see the mode itself.
struct AxisMap
{
    ResizeCoord mode;
    double scale;       // source units per destination unit
    double symOffset;   // HALF_PIXEL_SYMMETRIC's recentering shift
    bool degenerate;    // PYTORCH_HALF_PIXEL on a one-sample output axis

    double operator ()(int dst) const
    {
        switch (mode)
        {
        case ResizeCoord::ASYMMETRIC:
        case ResizeCoord::ALIGN_CORNERS:        // scale already rewritten by makeAxisMap()
            return dst*scale;
        case ResizeCoord::TF_HALF_PIXEL_FOR_NN:
            return (dst + 0.5)*scale;
        case ResizeCoord::HALF_PIXEL_SYMMETRIC:
            return symOffset + (dst + 0.5)*scale - 0.5;
        case ResizeCoord::PYTORCH_HALF_PIXEL:
            return degenerate ? 0.0 : (dst + 0.5)*scale - 0.5;
        default:                                // PIXEL_CENTER and HALF_PIXEL agree
            return (dst + 0.5)*scale - 0.5;
        }
    }
};

// ALIGN_CORNERS divides by the integer output length, as the ONNX operator defines it, so it
// ignores the scale.
AxisMap makeAxisMap(ResizeCoord mode, double scale, int inLen, int outLen)
{
    AxisMap m;
    m.mode = mode;
    m.scale = scale;
    m.symOffset = 0;
    m.degenerate = false;
    if (mode == ResizeCoord::ALIGN_CORNERS)
        m.scale = outLen > 1 ? (double)(inLen - 1)/(outLen - 1) : 0.0;
    else if (mode == ResizeCoord::HALF_PIXEL_SYMMETRIC)
        m.symOffset = inLen*0.5 - outLen*scale*0.5;
    else if (mode == ResizeCoord::PYTORCH_HALF_PIXEL)
        m.degenerate = outLen <= 1;
    return m;
}

/** @brief One axis of the classic INTER_NEAREST table: src = floor(dst*scale), multiplying by the
reciprocal as classic resize always has. mul turns an index into the byte offset the x axis needs,
or is 1 for y.
*/
void buildLegacyNearestTab(int* tab, int outLen, int inLen, double scale, int mul)
{
    const double last = inLen - 1;
    for (int i = 0; i < outLen; i++)
        tab[i] = (int)std::min(i*scale, last)*mul;
}

/** @brief ONNX Resize's source coordinate, dividing by the scale as the operator does: a coordinate
that is exactly a half-integer is then computed exactly, whatever the scale's reciprocal rounds to.
*/
double onnxNearestCoord(ResizeCoord mode, int i, double invScale, int inLen, int outLen)
{
    switch (mode)
    {
    case ResizeCoord::ASYMMETRIC:
        return i/invScale;
    case ResizeCoord::TF_HALF_PIXEL_FOR_NN:
        return (i + 0.5)/invScale;
    case ResizeCoord::ALIGN_CORNERS:
        return outLen > 1 ? (double)((int64)i*(inLen - 1))/(outLen - 1) : 0.0;
    case ResizeCoord::PYTORCH_HALF_PIXEL:
        return outLen > 1 ? (i + 0.5)/invScale - 0.5 : 0.0;
    case ResizeCoord::HALF_PIXEL_SYMMETRIC:
        return (inLen*0.5 - outLen*0.5/invScale) + (i + 0.5)/invScale - 0.5;
    default:                                    // HALF_PIXEL
        return (i + 0.5)/invScale - 0.5;
    }
}

// ONNX nearest_mode on the coordinate as computed: only an exact .5 fraction is a tie.
int onnxNearestIndex(double x, ResizeNearest mode, int last)
{
    const double f = std::floor(x);
    double idx = f;
    if (mode == ResizeNearest::CEIL)
        idx = std::ceil(x);
    else if (mode == ResizeNearest::ROUND_PREFER_FLOOR)
        idx += x - f > 0.5 ? 1 : 0;
    else if (mode == ResizeNearest::ROUND_PREFER_CEIL)
        idx += x - f >= 0.5 ? 1 : 0;
    return (int)std::min(std::max(idx, 0.0), (double)last);
}

// One axis of the INTER_NEAREST table under an ONNX coordinate mode.
void buildNearestTab(int* tab, int outLen, int inLen, double invScale,
                     ResizeCoord coord, ResizeNearest mode, int mul)
{
    for (int i = 0; i < outLen; i++)
        tab[i] = onnxNearestIndex(onnxNearestCoord(coord, i, invScale, inLen, outLen), mode, inLen - 1)*mul;
}

// ONNX exclude_outside: zero the taps that fall off the edge and renormalise the rest. The taps
// span [first, first+ksize) and the kernels clamp them to the edge, so a zeroed weight is inert.
void excludeOutsideTaps(float* coeffs, int ksize, int first, int len)
{
    float sum = 0.f;
    for (int k = 0; k < ksize; k++)
    {
        if ((unsigned)(first + k) >= (unsigned)len)
            coeffs[k] = 0.f;
        sum += coeffs[k];
    }
    if (sum != 0.f)
        for (int k = 0; k < ksize; k++)
            coeffs[k] /= sum;
}

// ---- kernels: one per interpolation method, each bound to its tables ----

// Equal sizes under PIXEL_CENTER: a row copy, the shortcut classic cv::resize takes too.
class CopyKernel CV_FINAL : public ResizeKernel
{
public:
    CopyKernel(int _type, Size size) : ResizeKernel(_type, size, size, 1) {}

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        src.rowRange(rows).copyTo(dst.rowRange(rows));
    }
};

static void resizeLinear2xRow8u(const uchar* F, const uchar* M, uchar* D, int sw, int cn)
{
    CV_CPU_DISPATCH(resizeLinear2xRow8u, (F, M, D, sw, cn), CV_CPU_DISPATCH_MODES_ALL);
}

static bool useLinear2xUp8u(int cn)
{
    CV_CPU_DISPATCH(useLinear2xUp8u, (cn), CV_CPU_DISPATCH_MODES_ALL);
}

// INTER_LINEAR 8U at exactly 2x on both axes under PIXEL_CENTER, with the separable kernel's result.
class Linear2xUp8uKernel CV_FINAL : public ResizeKernel
{
public:
    Linear2xUp8uKernel(int _type, Size _ssize, Size _dsize) : ResizeKernel(_type, _ssize, _dsize, 2) {}

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        for( int y = rows.start; y < rows.end; y++ )
        {
            const int sy = y >> 1, fy = (y & 1) ? std::min(sy + 1, src.rows - 1) : std::max(sy - 1, 0);
            resizeLinear2xRow8u(src.ptr(fy), src.ptr(sy), dst.ptr(y), src.cols, src.channels());
        }
    }
};

// INTER_NEAREST in every coordinate mode: a source byte offset per output column and a source
// row per output row.
class NearestKernel CV_FINAL : public ResizeKernel
{
public:
    NearestKernel(int _type, Size _ssize, Size _dsize, double inv_scale_x, double inv_scale_y,
                  ResizeCoord coord, ResizeNearest rounding)
        : ResizeKernel(_type, _ssize, _dsize, 1)
    {
        const int esz = (int)CV_ELEM_SIZE(type);
        CV_Assert((int64)ssize.width*esz <= INT_MAX);
        buf.allocate((size_t)dsize.width + dsize.height);
        xofs = buf.data();
        yofs = xofs + dsize.width;
        if (coord == ResizeCoord::PIXEL_CENTER)
        {
            buildLegacyNearestTab(xofs, dsize.width,  ssize.width,  1./inv_scale_x, esz);
            buildLegacyNearestTab(yofs, dsize.height, ssize.height, 1./inv_scale_y, 1);
        }
        else
        {
            buildNearestTab(xofs, dsize.width,  ssize.width,  inv_scale_x, coord, rounding, esz);
            buildNearestTab(yofs, dsize.height, ssize.height, inv_scale_y, coord, rounding, 1);
        }
        if (esz == 1)
            resizeNN1Tab_vbmi(xofs, dsize.width, ssize.width, nn1Base, nn1Idx);
    }

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        if (!nn1Base.empty())
            resizeNN1_vbmi(src, dst, xofs, yofs, nn1Base.data(), nn1Idx.ptr(), rows);
        else
            resizeNN(src, dst, xofs, yofs, rows);
    }

private:
    AutoBuffer<int> buf;
    int *xofs, *yofs;
    std::vector<int> nn1Base;
    Mat nn1Idx;
};

class NearestExactKernel CV_FINAL : public ResizeKernel
{
public:
    NearestExactKernel(int _type, Size _ssize, Size _dsize)
        : ResizeKernel(_type, _ssize, _dsize, 1), xofs(0), yofs(0)
    {
        area.allocate(xofs, dsize.width, CV_SIMD_WIDTH);
        area.allocate(yofs, dsize.height, CV_SIMD_WIDTH);
        area.commit();
        resizeNN_bitexact_tab(ssize.width, dsize.width, xofs);
        resizeNN_bitexact_tab(ssize.height, dsize.height, yofs);
    }

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        resizeNN_bitexact(src, dst, xofs, yofs, rows);
    }

private:
    cv::utils::BufferArea area;
    int *xofs, *yofs;
};

// INTER_AREA at an integer decimation factor on both axes.
class AreaFastKernel CV_FINAL : public ResizeKernel
{
public:
    AreaFastKernel(int _type, Size _ssize, size_t _srcStep, Size _dsize, int _iscale_x, int _iscale_y)
        : ResizeKernel(_type, _ssize, _dsize, (double)_iscale_x*_iscale_y),
          srcStep(_srcStep), iscale_x(_iscale_x), iscale_y(_iscale_y)
    {
        static ResizeAreaFastFunc areafast_tab[CV_DEPTH_MAX] =
        {
            resizeAreaFast_<uchar, int, ResizeAreaFastVec_8u>,
            0,
            resizeAreaFast_<ushort, float, ResizeAreaFastVec<ushort, ResizeAreaFastVec_SIMD_16u> >,
            resizeAreaFast_<short, float, ResizeAreaFastVec<short, ResizeAreaFastVec_SIMD_16s> >,
            0,
            resizeAreaFast_<float, float, ResizeAreaFastVec_SIMD_32f>,
            resizeAreaFast_<double, double, ResizeAreaFastNoVec<double, double> >,
            0
        };
        func = areafast_tab[CV_MAT_DEPTH(type)];
        CV_Assert( func != 0 );

        const int cn = CV_MAT_CN(type), area = iscale_x*iscale_y;
        buf.allocate((size_t)area + (size_t)dsize.width*cn);
        ofs = buf.data();
        xofs = ofs + area;

        // The source step is baked into ofs, which is why the batch cache keys on it.
        const size_t srcstep = srcStep / CV_ELEM_SIZE1(type);
        CV_Assert((int64)(iscale_y - 1)*srcstep + (int64)iscale_x*cn <= INT_MAX);
        int k = 0;
        for( int sy = 0; sy < iscale_y; sy++ )
            for( int sx = 0; sx < iscale_x; sx++ )
                ofs[k++] = (int)(sy*srcstep + sx*cn);

        for( int dx = 0; dx < dsize.width; dx++ )
        {
            const int j = dx*cn, sx = iscale_x*j;
            for( k = 0; k < cn; k++ )
                xofs[j + k] = sx + k;
        }
    }

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        CV_DbgAssert(src.step == srcStep);
        func(src, dst, ofs, xofs, iscale_x, iscale_y, rows);
    }

private:
    ResizeAreaFastFunc func;
    AutoBuffer<int> buf;
    int *ofs, *xofs;
    size_t srcStep;
    int iscale_x, iscale_y;
};

// INTER_AREA at a non-integer decimation factor.
class AreaKernel CV_FINAL : public ResizeKernel
{
public:
    AreaKernel(int _type, Size _ssize, Size _dsize, double scale_x, double scale_y)
        : ResizeKernel(_type, _ssize, _dsize, std::max(scale_x, 1.)*std::max(scale_y, 1.))
    {
        static ResizeAreaFunc area_tab[CV_DEPTH_MAX] =
        {
            resizeArea_<uchar, float>, 0, resizeArea_<ushort, float>,
            resizeArea_<short, float>, 0, resizeArea_<float, float>,
            resizeArea_<double, double>, 0
        };
        const int cn = CV_MAT_CN(type);
        func = area_tab[CV_MAT_DEPTH(type)];
        CV_Assert( func != 0 );

        buf.allocate(((size_t)ssize.width + ssize.height)*2);
        xtab = buf.data();
        ytab = xtab + (size_t)ssize.width*2;

        xtab_size = computeResizeAreaTab(ssize.width, dsize.width, cn, scale_x, xtab);
        ytab_size = computeResizeAreaTab(ssize.height, dsize.height, 1, scale_y, ytab);

        tabofsBuf.allocate(dsize.height + 1);
        tabofs = tabofsBuf.data();
        int dy = 0;
        for( int k = 0; k < ytab_size; k++ )
        {
            if( k == 0 || ytab[k].di != ytab[k-1].di )
            {
                CV_Assert( ytab[k].di == dy );
                tabofs[dy++] = k;
            }
        }
        tabofs[dy] = ytab_size;
    }

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        func(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs, rows);
    }

private:
    ResizeAreaFunc func;
    AutoBuffer<DecimateAlpha> buf;
    AutoBuffer<int> tabofsBuf;
    DecimateAlpha *xtab, *ytab;
    int xtab_size, ytab_size;
    int* tabofs;
};

// Taps per axis of a separable kernel; INTER_AREA upscales with linear taps.
int separableTaps(int interpolation)
{
    return interpolation == INTER_CUBIC ? 4 : interpolation == INTER_LANCZOS4 ? 8 : 2;
}

// Separable INTER_LINEAR, INTER_CUBIC and INTER_LANCZOS4, and INTER_AREA when it upscales.
// The coordinate mode, the Keys coefficient and exclude_outside only change the tables.
class SeparableKernel CV_FINAL : public ResizeKernel
{
public:
    SeparableKernel(int _type, Size _ssize, Size _dsize, int interpolation,
                    double inv_scale_x, double inv_scale_y,
                    const AxisMap& mapX, const AxisMap& mapY, float cubicA, bool excludeOutside);

protected:
    void apply(const Mat& src, Mat& dst, const Range& rows) const CV_OVERRIDE
    {
        func(src, dst, xofs, alpha, yofs, beta, xmin, xmax, ksize, rows);
    }

private:
    ResizeFunc func;
    AutoBuffer<uchar> buf;
    int *xofs, *yofs;
    const void *alpha, *beta;
    int xmin, xmax, ksize;
};

SeparableKernel::SeparableKernel(int _type, Size _ssize, Size _dsize, int interpolation,
                                 double inv_scale_x, double inv_scale_y,
                                 const AxisMap& mapX, const AxisMap& mapY,
                                 float cubicA, bool excludeOutside)
    : ResizeKernel(_type, _ssize, _dsize, 2*separableTaps(interpolation)),
      func(0), xofs(0), yofs(0), alpha(0), beta(0), xmin(0), xmax(_dsize.width), ksize(0)
{
    static ResizeFunc linear_tab[CV_DEPTH_MAX] =
    {
        resizeGeneric_<
            HResizeLinear<uchar, int, short,
                INTER_RESIZE_COEF_SCALE,
                HResizeLinearVec_8u32s>,
            VResizeLinear<uchar, int, short,
                FixedPtCast<int, uchar, INTER_RESIZE_COEF_BITS*2>,
                VResizeLinearVec_32s8u> >,
        0,
        resizeGeneric_<
            HResizeLinear<ushort, float, float, 1,
                HResizeLinearVec_16u32f>,
            VResizeLinear<ushort, float, float, Cast<float, ushort>,
                VResizeLinearVec_32f16u> >,
        resizeGeneric_<
            HResizeLinear<short, float, float, 1,
                HResizeLinearVec_16s32f>,
            VResizeLinear<short, float, float, Cast<float, short>,
                VResizeLinearVec_32f16s> >,
        0,
        resizeGeneric_<
            HResizeLinear<float, float, float, 1,
                HResizeLinearVec_32f>,
            VResizeLinear<float, float, float, Cast<float, float>,
                VResizeLinearVec_32f> >,
        resizeGeneric_<
            HResizeLinear<double, double, float, 1,
                HResizeNoVec>,
            VResizeLinear<double, double, float, Cast<double, double>,
                VResizeNoVec> >,
        0
    };

    static ResizeFunc cubic_tab[CV_DEPTH_MAX] =
    {
        resizeGeneric_<
            HResizeCubic<uchar, int, short>,
            VResizeCubic<uchar, int, short,
                FixedPtCast<int, uchar, INTER_RESIZE_COEF_BITS*2>,
                VResizeCubicVec_32s8u> >,
        0,
        resizeGeneric_<
            HResizeCubic<ushort, float, float>,
            VResizeCubic<ushort, float, float, Cast<float, ushort>,
            VResizeCubicVec_32f16u> >,
        resizeGeneric_<
            HResizeCubic<short, float, float>,
            VResizeCubic<short, float, float, Cast<float, short>,
            VResizeCubicVec_32f16s> >,
        0,
        resizeGeneric_<
            HResizeCubic<float, float, float>,
            VResizeCubic<float, float, float, Cast<float, float>,
            VResizeCubicVec_32f> >,
        resizeGeneric_<
            HResizeCubic<double, double, float>,
            VResizeCubic<double, double, float, Cast<double, double>,
            VResizeNoVec> >,
        0
    };

    static ResizeFunc lanczos4_tab[CV_DEPTH_MAX] =
    {
        resizeGeneric_<HResizeLanczos4<uchar, int, short>,
            VResizeLanczos4<uchar, int, short,
            FixedPtCast<int, uchar, INTER_RESIZE_COEF_BITS*2>,
            VResizeNoVec> >,
        0,
        resizeGeneric_<HResizeLanczos4<ushort, float, float>,
            VResizeLanczos4<ushort, float, float, Cast<float, ushort>,
            VResizeLanczos4Vec_32f16u> >,
        resizeGeneric_<HResizeLanczos4<short, float, float>,
            VResizeLanczos4<short, float, float, Cast<float, short>,
            VResizeLanczos4Vec_32f16s> >,
        0,
        resizeGeneric_<HResizeLanczos4<float, float, float>,
            VResizeLanczos4<float, float, float, Cast<float, float>,
            VResizeLanczos4Vec_32f> >,
        resizeGeneric_<HResizeLanczos4<double, double, float>,
            VResizeLanczos4<double, double, float, Cast<double, double>,
            VResizeNoVec> >,
        0
    };

    const int depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    const double scale_x = 1./inv_scale_x, scale_y = 1./inv_scale_y;
    int k, sx, sy, dx, dy;
    // The tables and row kernels index samples times taps with int.
    CV_Assert((int64)dsize.width*cn*separableTaps(interpolation) <= INT_MAX &&
              (int64)ssize.width*cn <= INT_MAX);
    int width = dsize.width*cn;
    bool area_mode = interpolation == INTER_AREA;
    bool fixpt = depth == CV_8U;
    float fx, fy;
    if( interpolation == INTER_CUBIC )
        ksize = 4, func = cubic_tab[depth];
    else if( interpolation == INTER_LANCZOS4 )
        ksize = 8, func = lanczos4_tab[depth];
    else if( interpolation == INTER_LINEAR || interpolation == INTER_AREA )
        ksize = 2, func = linear_tab[depth];
    else
        CV_Error( cv::Error::StsBadArg, "Unknown interpolation method" );
    int ksize2 = ksize/2;
    // With two taps, dropping the outside one and renormalising is edge replication, which the
    // kernels already do; only the wider kernels see a difference.
    const bool exclude = excludeOutside && ksize > 2;

    CV_Assert( func != 0 );

    buf.allocate(((size_t)width + dsize.height)*(sizeof(int) + sizeof(float)*ksize));
    xofs = (int*)buf.data();
    yofs = xofs + width;
    float* alphaf = (float*)(yofs + dsize.height);
    short* ialpha = (short*)alphaf;
    float* betaf = alphaf + (size_t)width*ksize;
    short* ibeta = ialpha + (size_t)width*ksize;
    float cbuf[MAX_ESIZE] = {0};

    for( dx = 0; dx < dsize.width; dx++ )
    {
        if( !area_mode )
        {
            fx = (float)mapX(dx);
            sx = cvFloor(fx);
            fx -= sx;
        }
        else
        {
            sx = cvFloor(dx*scale_x);
            fx = (float)((dx+1) - (sx+1)*inv_scale_x);
            fx = fx <= 0 ? 0.f : fx - cvFloor(fx);
        }

        if( sx < ksize2-1 )
        {
            xmin = dx+1;
            if( sx < 0 && (interpolation != INTER_CUBIC && interpolation != INTER_LANCZOS4))
                fx = 0, sx = 0;
        }

        if( sx + ksize2 >= ssize.width )
        {
            xmax = std::min( xmax, dx );
            if( sx >= ssize.width-1 && (interpolation != INTER_CUBIC && interpolation != INTER_LANCZOS4))
                fx = 0, sx = ssize.width-1;
        }

        const int sx0 = sx;
        for( k = 0, sx *= cn; k < cn; k++ )
            xofs[dx*cn + k] = sx + k;

        if( interpolation == INTER_CUBIC )
            interpolateCubic( fx, cbuf, cubicA );
        else if( interpolation == INTER_LANCZOS4 )
            interpolateLanczos4( fx, cbuf );
        else
        {
            cbuf[0] = 1.f - fx;
            cbuf[1] = fx;
        }
        if( exclude )
            excludeOutsideTaps( cbuf, ksize, sx0 - ksize2 + 1, ssize.width );
        if( fixpt )
        {
            for( k = 0; k < ksize; k++ )
                ialpha[dx*cn*ksize + k] = saturate_cast<short>(cbuf[k]*INTER_RESIZE_COEF_SCALE);
            for( ; k < cn*ksize; k++ )
                ialpha[dx*cn*ksize + k] = ialpha[dx*cn*ksize + k - ksize];
        }
        else
        {
            for( k = 0; k < ksize; k++ )
                alphaf[dx*cn*ksize + k] = cbuf[k];
            for( ; k < cn*ksize; k++ )
                alphaf[dx*cn*ksize + k] = alphaf[dx*cn*ksize + k - ksize];
        }
    }

    for( dy = 0; dy < dsize.height; dy++ )
    {
        if( !area_mode )
        {
            fy = (float)mapY(dy);
            sy = cvFloor(fy);
            fy -= sy;
        }
        else
        {
            sy = cvFloor(dy*scale_y);
            fy = (float)((dy+1) - (sy+1)*inv_scale_y);
            fy = fy <= 0 ? 0.f : fy - cvFloor(fy);
        }

        yofs[dy] = sy;
        if( interpolation == INTER_CUBIC )
            interpolateCubic( fy, cbuf, cubicA );
        else if( interpolation == INTER_LANCZOS4 )
            interpolateLanczos4( fy, cbuf );
        else
        {
            cbuf[0] = 1.f - fy;
            cbuf[1] = fy;
        }
        if( exclude )
            excludeOutsideTaps( cbuf, ksize, sy - ksize2 + 1, ssize.height );

        if( fixpt )
        {
            for( k = 0; k < ksize; k++ )
                ibeta[dy*ksize + k] = saturate_cast<short>(cbuf[k]*INTER_RESIZE_COEF_SCALE);
        }
        else
        {
            for( k = 0; k < ksize; k++ )
                betaf[dy*ksize + k] = cbuf[k];
        }
    }

    alpha = fixpt ? (const void*)ialpha : (const void*)alphaf;
    beta  = fixpt ? (const void*)ibeta  : (const void*)betaf;
}

// Picks the kernel for one geometry and builds its tables. This is the only code that reads
// ResizeParams: coordMode, nearestMode, cubicCoeffA and excludeOutside all end up in the tables,
// so every combination of them runs the same kernels at the same speed.
ResizeKernel* createResizeKernel(KernelSlot& slot, int type, Size ssize, size_t srcStep, Size dsize,
                                 const ResizeParams& params)
{
    const int depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    const bool classicCoord = params.coordMode == ResizeCoord::PIXEL_CENTER;

    // Classic cv::resize short-circuits an equal-size resize to a copy. Most coordinate modes
    // are not the identity at scale 1, so only PIXEL_CENTER gets the shortcut.
    if (classicCoord && ssize == dsize)
        return slot.emplace<CopyKernel>(type, ssize);

    double inv_scale_x, inv_scale_y;
    resolveScales(ssize, dsize, params, inv_scale_x, inv_scale_y);
    int interpolation = resolveInterpolation(params, depth);

    const double scale_x = 1./inv_scale_x, scale_y = 1./inv_scale_y;
    const int iscale_x = saturate_cast<int>(scale_x);
    const int iscale_y = saturate_cast<int>(scale_y);
    const bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON &&
                              std::abs(scale_y - iscale_y) < DBL_EPSILON;
    const bool halving = is_area_fast && iscale_x == 2 && iscale_y == 2;
    const bool fullBlocks = (int64)dsize.width*2 <= ssize.width && (int64)dsize.height*2 <= ssize.height;

    if (interpolation == INTER_LINEAR_EXACT)
    {
        // For these types INTER_AREA rounds a whole 2x2 block as the bit-exact formula does.
        if (halving && fullBlocks && (depth == CV_8U || depth == CV_16U || depth == CV_16S) &&
            (cn == 1 || cn == 3 || cn == 4))
            interpolation = INTER_AREA;
        else
        {
            static LinearExactFactory linear_exact_tab[CV_DEPTH_MAX] =
            {
                createLinearExactKernel<uchar>,
                createLinearExactKernel<schar>,
                createLinearExactKernel<ushort>,
                createLinearExactKernel<short>,
                createLinearExactKernel<int>,
                0,
                0,
                0
            };
            LinearExactFactory create = linear_exact_tab[depth];
            CV_Assert(create != 0);
            return create(slot, type, ssize, dsize, inv_scale_x, inv_scale_y);
        }
    }

    if (interpolation == INTER_LINEAR && depth == CV_8U && classicCoord && inv_scale_x == 2 && inv_scale_y == 2 &&
        (int64)dsize.width == (int64)ssize.width*2 && (int64)dsize.height == (int64)ssize.height*2 &&
        (int64)dsize.width*cn*2 <= INT_MAX && useLinear2xUp8u(cn))
        return slot.emplace<Linear2xUp8uKernel>(type, ssize, dsize);

    if (interpolation == INTER_NEAREST)
        return slot.emplace<NearestKernel>(type, ssize, dsize, inv_scale_x, inv_scale_y,
                                           params.coordMode, params.nearestMode);

    if (interpolation == INTER_NEAREST_EXACT)
        return slot.emplace<NearestExactKernel>(type, ssize, dsize);

    // At an exact 2x decimation, linear interpolation between pixel centres averages 2x2 blocks,
    // which is what the INTER_AREA fast kernel does, as long as every block keeps a pixel inside the
    // image (an fx/fy given next to a larger dsize can push blocks out). The modes that sample
    // anywhere else do not average, so they keep the linear kernel.
    const bool blocksInside = (int64)dsize.width*2 <= (int64)ssize.width + 1 &&
                              (int64)dsize.height*2 <= (int64)ssize.height + 1;
    if (interpolation == INTER_LINEAR && halving && blocksInside &&
        (classicCoord || params.coordMode == ResizeCoord::HALF_PIXEL))
        interpolation = INTER_AREA;

    // true "area" interpolation is only implemented for the case (scale_x >= 1 && scale_y >= 1).
    // In other cases it is emulated using some variant of bilinear interpolation
    if (interpolation == INTER_AREA && scale_x >= 1 && scale_y >= 1)
    {
        if (is_area_fast)
            return slot.emplace<AreaFastKernel>(type, ssize, srcStep, dsize, iscale_x, iscale_y);
        return slot.emplace<AreaKernel>(type, ssize, dsize, scale_x, scale_y);
    }

    // INTER_AREA keeps its own decimation geometry; every other kernel reads its coordinates here.
    return slot.emplace<SeparableKernel>(type, ssize, dsize, interpolation, inv_scale_x, inv_scale_y,
        makeAxisMap(params.coordMode, scale_x, ssize.width,  dsize.width),
        makeAxisMap(params.coordMode, scale_y, ssize.height, dsize.height),
        params.cubicCoeffA, params.excludeOutside);
}


// ---- batch scheduling ----

// One image of a batch, bound to the kernel its geometry resolved to.
struct BatchItem
{
    const uchar* srcData;
    size_t srcStep;
    uchar* dstData;
    size_t dstStep;
    const ResizeKernel* kernel;
    int firstRow;   // this image's first destination row in the batch-wide row list
    int rows;
    double firstWork; // estimated work of all the images before this one
};

/** @brief Cuts a batch into groups of about equal estimated work and runs them. Every destination
row of every image forms one flat list and a group is a contiguous slice of it, so it may hold
several small images whole, or a stripe of a large one. A single image is a batch of one.
*/
class ResizeGroups CV_FINAL : public ParallelLoopBody
{
public:
    ResizeGroups(const BatchItem* _items, size_t _count, int _totalRows, double _totalWork, int _groups)
        : items(_items), count(_count), totalRows(_totalRows), totalWork(_totalWork), groups(_groups) {}

    void operator()(const Range& range) const CV_OVERRIDE
    {
        runRows(groupStart(range.start), groupStart(range.end));
    }

    /** @brief First flat row of group g, from its share of the total work. An image of at most 1/8
    of a share goes whole to the group holding most of it, which moves the cut by 1/16 of a share at
    most; a larger one is cut at the nearest row. Every row thus belongs to exactly one group.
    */
    int groupStart(int g) const
    {
        if (g <= 0)
            return 0;
        if (g >= groups)
            return totalRows;
        const double w = totalWork*g/groups;
        const BatchItem& it = items[itemOfWork(w)];
        const double rowWork = it.kernel->work(), imageWork = rowWork*it.rows, offset = w - it.firstWork;
        int row;
        if (8*imageWork <= totalWork/groups)
            row = 2*offset < imageWork ? 0 : it.rows;
        else
            row = std::min(cvRound(offset/rowWork), it.rows);
        return it.firstRow + row;
    }

    /** @brief Runs flat rows [start, end) serially, image by image. */
    void runRows(int start, int end) const
    {
        for (size_t i = itemOfRow(start); i < count && items[i].firstRow < end; i++)
        {
            const BatchItem& it = items[i];
            const Range rows(std::max(start - it.firstRow, 0), std::min(end - it.firstRow, it.rows));
            it.kernel->run(it.srcData, it.srcStep, it.dstData, it.dstStep, rows);
        }
    }

private:
    // Last image whose first row is <= row.
    size_t itemOfRow(int row) const
    {
        size_t lo = 0, hi = count;
        while (hi - lo > 1)
        {
            const size_t mid = (lo + hi)/2;
            if (items[mid].firstRow <= row)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }

    // Last image whose preceding work is <= w.
    size_t itemOfWork(double w) const
    {
        size_t lo = 0, hi = count;
        while (hi - lo > 1)
        {
            const size_t mid = (lo + hi)/2;
            if (items[mid].firstWork <= w)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }

    const BatchItem* items;
    size_t count;
    int totalRows;
    double totalWork;
    int groups;
};

/** @brief The only parallel loop in resize, with one rule for a single image and any batch: a group
per kMinGroupWork units of estimated work, at most kGroupsPerThread per thread and one per row,
rounded up to whole rounds once there are more groups than threads.
*/
void runResize(const BatchItem* items, size_t count, int totalRows, double totalWork)
{
    if (count == 0 || totalRows <= 0)
        return;

    const double kMinGroupWork = 1 << 15, kGroupsPerThread = 2;
    const double threads = std::max(getNumThreads(), 1);
    double groups = std::min(kGroupsPerThread*threads, std::ceil(totalWork/kMinGroupWork));
    if (groups > threads)
        groups = std::ceil(groups/threads)*threads;
    groups = std::max(1., std::min(groups, (double)totalRows));
    ResizeGroups body(items, count, totalRows, totalWork, (int)groups);
    if (groups == 1)
        body.runRows(0, totalRows);
    else
        parallel_for_(Range(0, (int)groups), body, groups);
}

// One kernel per distinct geometry. A uniform batch -- the common case, and the whole of the
// tensor path -- leaves the linear scan a single entry, so the tables are built exactly once.
struct KernelCache
{
    struct Key
    {
        Size ssize, dsize;
        size_t srcStep;
        int type;
        bool operator == (const Key& o) const
        { return ssize == o.ssize && dsize == o.dsize && srcStep == o.srcStep && type == o.type; }
    };

    std::vector<Key> keys;
    std::vector<Ptr<ResizeKernel> > kernels;

    // The returned kernel lives as long as the cache.
    const ResizeKernel* get(const ResizeParams& params, int type, Size ssize, size_t srcStep, Size dsize)
    {
        Key key; key.ssize = ssize; key.dsize = dsize; key.srcStep = srcStep; key.type = type;
        for (size_t i = 0; i < keys.size(); i++)
            if (keys[i] == key)
                return kernels[i].get();

        KernelSlot slot;
        createResizeKernel(slot, type, ssize, srcStep, dsize, params);
        keys.push_back(key);
        kernels.push_back(slot.heap);
        return slot.heap.get();
    }
};

// Collects a batch: hands out kernels, lays the images onto the flat row list, totals the work.
// The two batch kinds then differ only in where their pixels come from.
struct BatchBuilder
{
    KernelCache cache;
    AutoBuffer<BatchItem> items;
    size_t count;
    int totalRows;
    double totalWork;

    explicit BatchBuilder(size_t n) : items(n), count(0), totalRows(0), totalWork(0) {}

    void add(const ResizeKernel* kernel, const uchar* srcData, size_t srcStep,
             uchar* dstData, size_t dstStep, Size dsize)
    {
        CV_Assert((int64)totalRows + dsize.height <= INT_MAX);

        BatchItem& it = items[count++];
        it.kernel = kernel;
        it.srcData = srcData;
        it.srcStep = srcStep;
        it.dstData = dstData;
        it.dstStep = dstStep;
        it.firstRow = totalRows;
        it.rows = dsize.height;
        it.firstWork = totalWork;

        totalRows += dsize.height;
        totalWork += kernel->work()*dsize.height;
    }

    // Same, resolving the geometry to a cached kernel first.
    void add(const ResizeParams& params, int type, const uchar* srcData, size_t srcStep, Size ssize,
             uchar* dstData, size_t dstStep, Size dsize)
    {
        add(cache.get(params, type, ssize, srcStep, dsize), srcData, srcStep, dstData, dstStep, dsize);
    }

    void run() const { runResize(items.data(), count, totalRows, totalWork); }
};

// One image: a batch of one, with its kernel on the stack rather than in the cache.
void resizeOne(int type, const uchar* srcData, size_t srcStep, Size ssize,
               uchar* dstData, size_t dstStep, Size dsize, const ResizeParams& params)
{
    CV_DECL_ALIGNED(64) uchar storage[4096];
    KernelSlot slot(storage, sizeof(storage));
    const ResizeKernel* kernel = createResizeKernel(slot, type, ssize, srcStep, dsize, params);

    BatchBuilder batch(1);
    batch.add(kernel, srcData, srcStep, dstData, dstStep, dsize);
    batch.run();
}

/** @brief Whether two Mats may share memory. A kernel reads source rows after it has written
destination rows, so a source that dst overlaps (an in-place call that kept the size) is copied first.
*/
bool sharesMemory(const Mat& a, const Mat& b)
{
    return a.datastart < b.dataend && b.datastart < a.dataend;
}

// Byte offset of the p-th 2D plane, whose index runs over axes [0, planeAxes). Walks the axes rather
// than assuming a dense buffer, so views work too.
size_t planeOffset(const Mat& m, int p, int planeAxes)
{
    size_t ofs = 0;
    for (int i = planeAxes - 1; i >= 0; i--)
    {
        ofs += (size_t)(p % m.size[i]) * m.step[i];
        p /= m.size[i];
    }
    return ofs;
}

// N-D tensor batch: the leading dimensions are batch axes, the last two are height and width.
void resizeTensorBatch(Mat src, const ResizeParams& params, OutputArray _dst)
{
    const int D = src.dims;
    const Size ssize(src.size[D - 1], src.size[D - 2]);
    const Size dsize = resolveDstSize(ssize, params);

    int64 planes = 1;
    for (int i = 0; i < D - 2; i++)
        planes *= src.size[i];
    CV_Assert(planes > 0 && planes * dsize.height <= INT_MAX);
    const int numPlanes = (int)planes;

    int dstShape[CV_MAX_DIM];
    for (int i = 0; i < D; i++)
        dstShape[i] = src.size[i];
    dstShape[D - 2] = dsize.height;
    dstShape[D - 1] = dsize.width;
    _dst.create(D, dstShape, src.type());
    Mat dst = _dst.getMat();
    if (sharesMemory(src, dst))
        src = src.clone();

    const size_t srcStep = src.step[D - 2], dstStep = dst.step[D - 2];

    // Every plane shares one geometry, so the cache builds one kernel for the whole tensor.
    BatchBuilder batch(numPlanes);
    for (int p = 0; p < numPlanes; p++)
        batch.add(params, src.type(), src.data + planeOffset(src, p, D - 2), srcStep, ssize,
                  dst.data + planeOffset(dst, p, D - 2), dstStep, dsize);
    batch.run();
}

// vector<Mat> batch: the elements may differ in size, so only the matching ones share a kernel.
// srcs holds its own headers, so an element that dst reallocates keeps its pixels.
void resizeMatVectorBatch(std::vector<Mat>& srcs, const ResizeParams& params, OutputArray _dst)
{
    const size_t n = srcs.size();
    CV_Assert(n > 0);
    CV_Assert((int64)n <= INT_MAX);

    const int type = srcs[0].type();
    _dst.create((int)n, 1, 0);

    // getMatRef() is an out-of-line call into core; over thousands of elements that dispatch costs
    // more than the resizing, so take it once here. Any other output kind keeps the accessor.
    std::vector<Mat>* dstv = _dst.kind() == _InputArray::STD_VECTOR_MAT
                           ? (std::vector<Mat>*)_dst.getObj() : 0;

    // Kernels are built here, before any thread runs; a same-shape batch shares a single one.
    BatchBuilder batch(n);
    for (size_t i = 0; i < n; i++)
    {
        Mat& src = srcs[i];
        CV_Assert(src.dims == 2 && !src.empty() && src.type() == type);
        const Size dsize = resolveDstSize(src.size(), params);
        Mat& dst = dstv ? (*dstv)[i] : _dst.getMatRef((int)i);
        dst.create(dsize, type);
        if (sharesMemory(src, dst))
            src = src.clone();

        batch.add(params, type, src.data, src.step, src.size(), dst.data, dst.step, dsize);
    }
    batch.run();
}

// ---- volumetric resize: a 2D resize of the slices, then interpolation along the depth ----

// Output slice i is (1 - w)*slice[z] + w*slice[z + 1].
struct DepthTap
{
    int z;
    float w;
};

std::vector<DepthTap> buildDepthTaps(int inLen, int outLen, const ResizeParams& params)
{
    // As resolveScales() does for x and y.
    const bool fromScale = params.dsizeZ <= 0 ||
        (params.coordMode != ResizeCoord::PIXEL_CENTER && params.fz > 0);
    const double invScale = fromScale ? params.fz : (double)outLen/inLen;

    std::vector<DepthTap> taps(outLen, DepthTap{0, 0.f});
    if (params.interpolation == INTER_NEAREST || params.interpolation == INTER_NEAREST_EXACT)
    {
        std::vector<int> index(outLen);
        if (params.interpolation == INTER_NEAREST_EXACT)
            resizeNN_bitexact_tab(inLen, outLen, index.data());
        else if (params.coordMode == ResizeCoord::PIXEL_CENTER)
            buildLegacyNearestTab(index.data(), outLen, inLen, 1./invScale, 1);
        else
            buildNearestTab(index.data(), outLen, inLen, invScale, params.coordMode, params.nearestMode, 1);
        for (int i = 0; i < outLen; i++)
            taps[i].z = index[i];
        return taps;
    }

    const AxisMap map = makeAxisMap(params.coordMode, 1./invScale, inLen, outLen);
    for (int i = 0; i < outLen; i++)
    {
        const double x = std::min(std::max(map(i), 0.), (double)(inLen - 1));
        taps[i].z = cvFloor(x);
        taps[i].w = (float)(x - taps[i].z);
    }
    return taps;
}

// One slice to resize: where its first row is read from and written to.
typedef std::pair<const uchar*, uchar*> SlicePair;

/** @brief 2D resize of same-sized slices. With classic parameters each one takes the route of a
single image, custom HAL included, so a volume is no slower than resizing its slices one by one.
*/
void resizeSlices(const std::vector<SlicePair>& slices, int type, size_t srcStep, Size ssize,
                  size_t dstStep, Size dsize, const ResizeParams& params)
{
    const int count = (int)slices.size();
    if (!isClassicResize(params) || ssize == dsize)
    {
        BatchBuilder batch(count);
        for (const SlicePair& s : slices)
            batch.add(params, type, s.first, srcStep, ssize, s.second, dstStep, dsize);
        batch.run();
        return;
    }

    double inv_scale_x, inv_scale_y;
    resolveScales(ssize, dsize, params, inv_scale_x, inv_scale_y);
    const int interpolation = resolveInterpolation(params, CV_MAT_DEPTH(type));
    auto resizeRange = [&](const Range& range)
    {
        for (int i = range.start; i < range.end; i++)
            hal::resize(type, slices[i].first, srcStep, ssize.width, ssize.height, slices[i].second, dstStep,
                        dsize.width, dsize.height, inv_scale_x, inv_scale_y, interpolation);
    };
    // With fewer slices than threads, let each resize split its own rows.
    if (count < getNumThreads())
        resizeRange(Range(0, count));
    else
        parallel_for_(Range(0, count), resizeRange);
}

// N-D tensor whose spatial axes are depth, height and width; leading axes are batch axes. The
// channels are in the Mat type, or in a trailing axis when params.channelsLast is set.
void resizeVolume(Mat src, const ResizeParams& params, OutputArray _dst)
{
    const int dims = src.dims;
    const int axisZ = dims - (params.channelsLast ? 4 : 3), axisY = axisZ + 1, axisX = axisZ + 2;
    CV_Assert(axisZ >= 0 && !src.empty());
    CV_Assert(!params.channelsLast || src.channels() == 1);

    const int inZ = src.size[axisZ];
    const Size ssize(src.size[axisX], src.size[axisY]);
    const Size dsize = resolveDstSize(ssize, params);
    const int outZ = params.dsizeZ > 0 ? params.dsizeZ : saturate_cast<int>(inZ*params.fz);
    CV_Assert(outZ > 0);

    int dstShape[CV_MAX_DIM];
    for (int i = 0; i < dims; i++)
        dstShape[i] = src.size[i];
    dstShape[axisZ] = outZ;
    dstShape[axisY] = dsize.height;
    dstShape[axisX] = dsize.width;
    _dst.create(dims, dstShape, src.type());
    Mat dst = _dst.getMat();
    if (sharesMemory(src, dst))
        src = src.clone();

    const int cn = params.channelsLast ? src.size[dims - 1] : src.channels();
    if (cn > CV_CN_MAX)
    {
        // No kernel takes that many interleaved channels, so resize them CV_CN_MAX at a time.
        CV_Assert(params.channelsLast && src.total()/cn <= INT_MAX && dst.total()/cn <= INT_MAX);
        const Mat srcRows = (src.isContinuous() ? src : src.clone()).reshape(1, (int)(src.total()/cn));
        Mat out = dst.isContinuous() ? dst : Mat(dims, dstShape, dst.type());
        Mat dstRows = out.reshape(1, (int)(out.total()/cn));
        for (int c = 0; c < cn; c += CV_CN_MAX)
        {
            const Range channels(c, std::min(c + CV_CN_MAX, cn));
            int shape[CV_MAX_DIM];
            std::copy(src.size.p, src.size.p + dims, shape);
            shape[dims - 1] = channels.size();
            Mat part = srcRows.colRange(channels).clone().reshape(1, dims, shape), resized;
            resizeVolume(part, params, resized);
            resized.reshape(1, dstRows.rows).copyTo(dstRows.colRange(channels));
        }
        if (out.data != dst.data)
            out.copyTo(dst);
        return;
    }

    // The 2D kernels need the channels of a pixel and of its neighbour to be adjacent.
    const size_t pixelSize = src.elemSize1()*cn;
    if (params.channelsLast && src.step[axisX] != pixelSize)
        src = src.clone();
    Mat out = dst;
    if (params.channelsLast && dst.step[axisX] != pixelSize)
        out = Mat(dims, dstShape, dst.type());

    int64 volumes64 = 1;
    for (int i = 0; i < axisZ; i++)
        volumes64 *= src.size[i];
    CV_Assert(volumes64*std::max(inZ, outZ)*dsize.height <= INT_MAX);
    const int volumes = (int)volumes64;

    const int type = CV_MAKETYPE(src.depth(), cn);
    const std::vector<DepthTap> taps = buildDepthTaps(inZ, outZ, params);
    const bool blend = std::any_of(taps.begin(), taps.end(), [](const DepthTap& t) { return t.w != 0.f; });
    const bool samePlane = params.coordMode == ResizeCoord::PIXEL_CENTER && ssize == dsize;

    auto srcSlice = [&](int v, int z) { return src.data + planeOffset(src, v*inZ + z, axisY); };
    auto dstSlice = [&](int v, int z) { return out.data + planeOffset(out, v*outZ + z, axisY); };

    if (!blend)
    {
        // Every output slice is one resized input slice.
        std::vector<SlicePair> slices;
        slices.reserve((size_t)volumes*outZ);
        for (int v = 0; v < volumes; v++)
            for (int z = 0; z < outZ; z++)
                slices.emplace_back(srcSlice(v, taps[z].z), dstSlice(v, z));
        resizeSlices(slices, type, src.step[axisY], ssize, out.step[axisY], dsize, params);
    }
    else
    {
        // The input slices the taps read, in the order the output slices read them.
        std::vector<int> row(inZ, -1), used;
        for (const DepthTap& t : taps)
            for (int z = t.z; z <= t.z + (t.w != 0.f); z++)
                if (row[z] < 0)
                {
                    row[z] = (int)used.size();
                    used.push_back(z);
                }
        const int perVolume = (int)used.size();
        CV_Assert((int64)volumes*perVolume <= INT_MAX);
        const int total = volumes*outZ;

        // Unless they already have dsize, those slices are resized into a ring that moves along the
        // depth, so memory does not grow with it. It always holds one slice per thread plus the one
        // carried over. One thread is fastest with just that, which stays in cache. More threads
        // need more slices per parallel region, but large buffers cost page faults on every call.
        const int threads = std::max(getNumThreads(), 1);
        int capacity = 0;
        Mat ring;
        if (!samePlane)
        {
            const size_t budget = std::min<size_t>((size_t)(threads - 1) << 21, 1 << 24);
            const size_t sliceSize = (size_t)dsize.width*dsize.height*CV_ELEM_SIZE(type);
            capacity = (int)std::min<size_t>(std::max<size_t>(threads + 1, budget/sliceSize), volumes*perVolume);
            const int sizes[] = { capacity, dsize.height, dsize.width };
            ring.create(3, sizes, type);
        }

        auto plane = [&](int v, int z)
        {
            if (samePlane)
                return Mat(dsize, type, (void*)srcSlice(v, z), src.step[axisY]);
            return Mat(dsize, type, ring.ptr((v*perVolume + row[z]) % capacity), ring.step[1]);
        };

        int resized = 0;
        for (int first = 0, last = total; first < total; first = last, last = total)
        {
            if (!samePlane)
            {
                const int lo = first/outZ*perVolume + row[taps[first % outZ].z];
                const int hi = std::min(lo + capacity, volumes*perVolume);
                std::vector<SlicePair> slices;
                for (int i = std::max(resized, lo); i < hi; i++)
                    slices.emplace_back(srcSlice(i/perVolume, used[i % perVolume]), ring.ptr(i % capacity));
                resizeSlices(slices, type, src.step[axisY], ssize, ring.step[1], dsize, params);
                resized = hi;
                // The output slices whose inputs are all in the ring.
                for (last = first; last < total; last++)
                {
                    const DepthTap& t = taps[last % outZ];
                    if (last/outZ*perVolume + row[t.z] + (t.w != 0.f) >= hi)
                        break;
                }
            }

            const int rowCount = (last - first)*dsize.height;
            parallel_for_(Range(0, rowCount), [&](const Range& range)
            {
                for (int y = range.start; y < range.end; )
                {
                    const int slice = first + y/dsize.height, top = y % dsize.height;
                    const Range rows(top, std::min(dsize.height, top + range.end - y));
                    const int v = slice/outZ;
                    const DepthTap& t = taps[slice % outZ];
                    Mat result = Mat(dsize, type, dstSlice(v, slice % outZ), out.step[axisY]).rowRange(rows);
                    if (t.w == 0.f)
                        plane(v, t.z).rowRange(rows).copyTo(result);
                    else
                        addWeighted(plane(v, t.z).rowRange(rows), 1. - t.w, plane(v, t.z + 1).rowRange(rows), t.w,
                                    0., result);
                    y += rows.size();
                }
            }, (double)rowCount*dsize.width*cn/(1 << 16));
        }
    }

    if (out.data != dst.data)
        out.copyTo(dst);
}

/** @brief Resizes a single 2D image. Classic parameters keep classic resize's OpenCL and HAL paths,
its copy for an unchanged size and its handling of src == dst; anything else runs OpenCV's own kernels.
*/
void resizeImage(InputArray _src, OutputArray _dst, const ResizeParams& params)
{
    const Size ssize = _src.size();
    const Size dsize = resolveDstSize(ssize, params);
    double inv_scale_x, inv_scale_y;
    resolveScales(ssize, dsize, params, inv_scale_x, inv_scale_y);
    const int interpolation = resolveInterpolation(params, _src.depth());
    const bool classic = isClassicResize(params);

    CV_OCL_RUN(classic && _src.dims() <= 2 && _dst.isUMat() && _src.cols() > 10 && _src.rows() > 10,
               ocl_resize(_src, _dst, dsize, inv_scale_x, inv_scale_y, interpolation))

    // Fake reference to source. Resolves issue 13577 in case of src == dst.
    UMat srcUMat;
    if (_src.isUMat())
        srcUMat = _src.getUMat();

    Mat src = _src.getMat();
    _dst.create(dsize, src.type());
    Mat dst = _dst.getMat();

    if (classic)
    {
        if (dsize == ssize)
            src.copyTo(dst);
        else
            hal::resize(src.type(), src.data, src.step, src.cols, src.rows, dst.data, dst.step,
                        dst.cols, dst.rows, inv_scale_x, inv_scale_y, interpolation);
        return;
    }

    if (sharesMemory(src, dst))
        src = src.clone();
    resizeOne(src.type(), src.data, src.step, ssize, dst.data, dst.step, dsize, params);
}

} // namespace

namespace hal {

void resize(int src_type,
            const uchar * src_data, size_t src_step, int src_width, int src_height,
            uchar * dst_data, size_t dst_step, int dst_width, int dst_height,
            double inv_scale_x, double inv_scale_y, int interpolation)
{
    CV_INSTRUMENT_REGION();

    CV_Assert((dst_width > 0 && dst_height > 0) || (inv_scale_x > 0 && inv_scale_y > 0));
    if (inv_scale_x < DBL_EPSILON || inv_scale_y < DBL_EPSILON)
    {
        inv_scale_x = static_cast<double>(dst_width) / src_width;
        inv_scale_y = static_cast<double>(dst_height) / src_height;
    }

    CALL_HAL(resize, cv_hal_resize, src_type, src_data, src_step, src_width, src_height, dst_data, dst_step, dst_width, dst_height, inv_scale_x, inv_scale_y, interpolation);

    // This entry point is given the scale, so leave dsize empty and let the kernel derive it.
    ResizeParams params;
    params.fx = inv_scale_x;
    params.fy = inv_scale_y;
    params.interpolation = interpolation;

    const Size ssize(src_width, src_height);
    const Size dsize = resolveDstSize(ssize, params);
    CV_Assert( !dsize.empty() );

    resizeOne(src_type, src_data, src_step, ssize, dst_data, dst_step, dsize, params);
}


} // cv::hal::

} // cv::

//==================================================================================================

void cv::resize( InputArray _src, OutputArray _dst, Size dsize,
                 double inv_scale_x, double inv_scale_y, int interpolation )
{
    CV_INSTRUMENT_REGION();

    cv::resize(_src, _dst, ResizeParams(dsize, inv_scale_x, inv_scale_y, interpolation));
}

//==================================================================================================

void cv::resize( InputArray _src, OutputArray _dst, Point3i dsize, int interpolation )
{
    CV_INSTRUMENT_REGION();

    const bool channelsLast = _src.dims() == 4;
    CV_Assert(_src.dims() == 3 || (channelsLast && _src.channels() == 1));
    CV_Assert(dsize.x > 0 && dsize.y > 0 && dsize.z > 0);

    ResizeParams params(Size(dsize.x, dsize.y), 0, 0, interpolation);
    params.dsizeZ = dsize.z;
    params.channelsLast = channelsLast;
    resize(_src, _dst, params);
}

//==================================================================================================

cv::ResizeParams::ResizeParams()
    : dsize(), fx(0), fy(0), interpolation(INTER_LINEAR),
      coordMode(ResizeCoord::PIXEL_CENTER), nearestMode(ResizeNearest::ROUND_PREFER_FLOOR),
      cubicCoeffA(-0.75f), excludeOutside(false), antialias(false), hint(cv::ALGO_HINT_DEFAULT),
      dsizeZ(0), fz(0), channelsLast(false)
{
}

cv::ResizeParams::ResizeParams(Size _dsize, double _fx, double _fy, int _interpolation)
    : dsize(_dsize), fx(_fx), fy(_fy), interpolation(_interpolation),
      coordMode(ResizeCoord::PIXEL_CENTER), nearestMode(ResizeNearest::ROUND_PREFER_FLOOR),
      cubicCoeffA(-0.75f), excludeOutside(false), antialias(false), hint(cv::ALGO_HINT_DEFAULT),
      dsizeZ(0), fz(0), channelsLast(false)
{
}

void cv::resize( InputArray _src, OutputArray _dst, const ResizeParams& params )
{
    CV_INSTRUMENT_REGION();

    checkResizeParams(params);

    if (isVolumetric(params))
    {
        CV_Assert(!_src.isMatVector() && !_src.isUMatVector());
        resizeVolume(_src.getMat(), params, _dst);
        return;
    }
    CV_Assert(!params.channelsLast && "ResizeParams::channelsLast needs a volumetric resize");

    if (_src.isUMatVector())
    {
        // OpenCL elements go one at a time: the kernels below address host memory.
        std::vector<UMat> srcs;
        _src.getUMatVector(srcs);
        CV_Assert(!srcs.empty() && (int64)srcs.size() <= INT_MAX);
        _dst.create((int)srcs.size(), 1, 0);
        for (size_t i = 0; i < srcs.size(); i++)
            resizeImage(srcs[i], _dst.getUMatRef((int)i), params);
        return;
    }

    if (_src.isMatVector())
    {
        std::vector<Mat> srcs;
        _src.getMatVector(srcs);
        resizeMatVectorBatch(srcs, params, _dst);
        return;
    }

    if (_src.dims() > 2)
    {
        resizeTensorBatch(_src.getMat(), params, _dst);
        return;
    }

    resizeImage(_src, _dst, params);
}
