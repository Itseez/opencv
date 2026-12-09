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
// Copyright (C) 2000, Intel Corporation, all rights reserved.
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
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

namespace cv
{

static const uchar*
adjustRect( const uchar* src, size_t src_step, int pix_size,
           Size src_size, Size win_size,
           Point ip, Rect* pRect )
{
    Rect rect;

    if( ip.x >= 0 )
    {
        src += ip.x*pix_size;
        rect.x = 0;
    }
    else
    {
        rect.x = -ip.x;
        if( rect.x > win_size.width )
            rect.x = win_size.width;
    }

    if( ip.x < src_size.width - win_size.width )
        rect.width = win_size.width;
    else
    {
        rect.width = src_size.width - ip.x - 1;
        if( rect.width < 0 )
        {
            src += rect.width*pix_size;
            rect.width = 0;
        }
        CV_Assert( rect.width <= win_size.width );
    }

    if( ip.y >= 0 )
    {
        src += ip.y * src_step;
        rect.y = 0;
    }
    else
        rect.y = -ip.y;

    if( ip.y < src_size.height - win_size.height )
        rect.height = win_size.height;
    else
    {
        rect.height = src_size.height - ip.y - 1;
        if( rect.height < 0 )
        {
            src += rect.height*src_step;
            rect.height = 0;
        }
    }

    *pRect = rect;
    return src - rect.x*pix_size;
}


enum { SUBPIX_SHIFT=16 };

struct scale_fixpt
{
    int operator()(float a) const { return cvRound(a*(1 << SUBPIX_SHIFT)); }
};

struct cast_8u
{
    uchar operator()(int a) const { return (uchar)((a + (1 << (SUBPIX_SHIFT-1))) >> SUBPIX_SHIFT); }
};

struct cast_flt_8u
{
    uchar operator()(float a) const { return (uchar)cvRound(a); }
};

template<typename _Tp>
struct nop
{
    _Tp operator()(_Tp a) const { return a; }
};

template<typename _Tp, typename _DTp, typename _WTp>
static inline int bilinearRow(const _Tp*, const _Tp*, int, _DTp*, int, _WTp, _WTp, _WTp, _WTp)
{
    return 0;
}

#if (CV_SIMD || CV_SIMD_SCALABLE)
static CV_ALWAYS_INLINE v_float32 bilinearLoadF32(const uchar* p)
{
    return v_cvt_f32(v_reinterpret_as_s32(vx_load_expand_q(p)));
}
static CV_ALWAYS_INLINE v_float32 bilinearLoadF32(const float* p)
{
    return vx_load(p);
}

template<typename _Tp>
static inline int bilinearRowF32(const _Tp* s0, const _Tp* s1, int cn, float* dst, int n,
                                 float a11, float a12, float a21, float a22)
{
    const int VECSZ = VTraits<v_float32>::vlanes();
    const v_float32 w11 = vx_setall_f32(a11), w12 = vx_setall_f32(a12);
    const v_float32 w21 = vx_setall_f32(a21), w22 = vx_setall_f32(a22);
    int j = 0;
    for( ; j <= n - 2*VECSZ; j += 2*VECSZ )
    {
        v_float32 r0 = v_mul(bilinearLoadF32(s0 + j), w11);
        v_float32 r1 = v_mul(bilinearLoadF32(s0 + j + VECSZ), w11);
        r0 = v_add(r0, v_mul(bilinearLoadF32(s0 + j + cn), w12));
        r1 = v_add(r1, v_mul(bilinearLoadF32(s0 + j + VECSZ + cn), w12));
        r0 = v_add(r0, v_mul(bilinearLoadF32(s1 + j), w21));
        r1 = v_add(r1, v_mul(bilinearLoadF32(s1 + j + VECSZ), w21));
        r0 = v_add(r0, v_mul(bilinearLoadF32(s1 + j + cn), w22));
        r1 = v_add(r1, v_mul(bilinearLoadF32(s1 + j + VECSZ + cn), w22));
        v_store(dst + j, r0);
        v_store(dst + j + VECSZ, r1);
    }
    for( ; j <= n - VECSZ; j += VECSZ )
    {
        v_float32 r = v_mul(bilinearLoadF32(s0 + j), w11);
        r = v_add(r, v_mul(bilinearLoadF32(s0 + j + cn), w12));
        r = v_add(r, v_mul(bilinearLoadF32(s1 + j), w21));
        r = v_add(r, v_mul(bilinearLoadF32(s1 + j + cn), w22));
        v_store(dst + j, r);
    }
    return j;
}

static inline int bilinearRow(const uchar* s0, const uchar* s1, int cn, float* dst, int n,
                              float a11, float a12, float a21, float a22)
{
    return bilinearRowF32(s0, s1, cn, dst, n, a11, a12, a21, a22);
}

static inline int bilinearRow(const float* s0, const float* s1, int cn, float* dst, int n,
                              float a11, float a12, float a21, float a22)
{
    return bilinearRowF32(s0, s1, cn, dst, n, a11, a12, a21, a22);
}

static CV_ALWAYS_INLINE v_int32 bilinearFix(const v_uint32& p00, const v_uint32& p01,
                                            const v_uint32& p10, const v_uint32& p11,
                                            const v_int32& w11, const v_int32& w12,
                                            const v_int32& w21, const v_int32& w22,
                                            const v_int32& rnd)
{
    v_int32 r = v_add(v_mul(v_reinterpret_as_s32(p00), w11), v_mul(v_reinterpret_as_s32(p01), w12));
    r = v_add(r, v_mul(v_reinterpret_as_s32(p10), w21));
    r = v_add(r, v_mul(v_reinterpret_as_s32(p11), w22));
    return v_shr<SUBPIX_SHIFT>(v_add(r, rnd));
}

static inline int bilinearRow(const uchar* s0, const uchar* s1, int cn, uchar* dst, int n,
                              int a11, int a12, int a21, int a22)
{
    const int VECSZ = VTraits<v_uint8>::vlanes();
    const v_int32 w11 = vx_setall_s32(a11), w12 = vx_setall_s32(a12);
    const v_int32 w21 = vx_setall_s32(a21), w22 = vx_setall_s32(a22);
    const v_int32 rnd = vx_setall_s32(1 << (SUBPIX_SHIFT-1));
    int j = 0;
    for( ; j <= n - VECSZ; j += VECSZ )
    {
        v_uint16 a0, a1, b0, b1, c0, c1, d0, d1;
        v_expand(vx_load(s0 + j),      a0, a1);
        v_expand(vx_load(s0 + j + cn), b0, b1);
        v_expand(vx_load(s1 + j),      c0, c1);
        v_expand(vx_load(s1 + j + cn), d0, d1);

        v_uint32 x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3, t0, t1, t2, t3;
        v_expand(a0, x0, x1); v_expand(a1, x2, x3);
        v_expand(b0, y0, y1); v_expand(b1, y2, y3);
        v_expand(c0, z0, z1); v_expand(c1, z2, z3);
        v_expand(d0, t0, t1); v_expand(d1, t2, t3);

        v_int32 r0 = bilinearFix(x0, y0, z0, t0, w11, w12, w21, w22, rnd);
        v_int32 r1 = bilinearFix(x1, y1, z1, t1, w11, w12, w21, w22, rnd);
        v_int32 r2 = bilinearFix(x2, y2, z2, t2, w11, w12, w21, w22, rnd);
        v_int32 r3 = bilinearFix(x3, y3, z3, t3, w11, w12, w21, w22, rnd);
        v_store(dst + j, v_pack_u(v_pack(r0, r1), v_pack(r2, r3)));
    }
    return j;
}
#endif // (CV_SIMD || CV_SIMD_SCALABLE)


template<typename _Tp, typename _DTp, typename _WTp, class ScaleOp, class CastOp>
void getRectSubPix_Cn_(const _Tp* src, size_t src_step, Size src_size,
                       _DTp* dst, size_t dst_step, Size win_size, Point2f center, int cn )
{
    ScaleOp scale_op;
    CastOp cast_op;
    Point ip;
    _WTp a11, a12, a21, a22, b1, b2;
    float a, b;
    int i, j, c;

    center.x -= (win_size.width-1)*0.5f;
    center.y -= (win_size.height-1)*0.5f;

    ip.x = cvFloor( center.x );
    ip.y = cvFloor( center.y );

    a = center.x - ip.x;
    b = center.y - ip.y;
    a11 = scale_op((1.f-a)*(1.f-b));
    a12 = scale_op(a*(1.f-b));
    a21 = scale_op((1.f-a)*b);
    a22 = scale_op(a*b);
    b1 = scale_op(1.f - b);
    b2 = scale_op(b);

    src_step /= sizeof(src[0]);
    dst_step /= sizeof(dst[0]);

    if( 0 <= ip.x && ip.x < src_size.width - win_size.width &&
       0 <= ip.y && ip.y < src_size.height - win_size.height)
    {
        // extracted rectangle is totally inside the image
        src += ip.y * src_step + ip.x*cn;
        win_size.width *= cn;

        for( i = 0; i < win_size.height; i++, src += src_step, dst += dst_step )
        {
            j = bilinearRow(src, src + src_step, cn, dst, win_size.width, a11, a12, a21, a22);
            for( ; j <= win_size.width - 2; j += 2 )
            {
                _WTp s0 = src[j]*a11 + src[j+cn]*a12 + src[j+src_step]*a21 + src[j+src_step+cn]*a22;
                _WTp s1 = src[j+1]*a11 + src[j+cn+1]*a12 + src[j+src_step+1]*a21 + src[j+src_step+cn+1]*a22;
                dst[j] = cast_op(s0);
                dst[j+1] = cast_op(s1);
            }

            for( ; j < win_size.width; j++ )
            {
                _WTp s0 = src[j]*a11 + src[j+cn]*a12 + src[j+src_step]*a21 + src[j+src_step+cn]*a22;
                dst[j] = cast_op(s0);
            }
        }
    }
    else
    {
        Rect r;
        src = (const _Tp*)adjustRect( (const uchar*)src, src_step*sizeof(*src),
                                     sizeof(*src)*cn, src_size, win_size, ip, &r);

        for( i = 0; i < win_size.height; i++, dst += dst_step )
        {
            const _Tp *src2 = src + src_step;
            _WTp s0;

            if( i < r.y || i >= r.height )
                src2 -= src_step;

            for( c = 0; c < cn; c++ )
            {
                s0 = src[r.x*cn + c]*b1 + src2[r.x*cn + c]*b2;
                for( j = 0; j < r.x; j++ )
                    dst[j*cn + c] = cast_op(s0);
                s0 = src[r.width*cn + c]*b1 + src2[r.width*cn + c]*b2;
                for( j = r.width; j < win_size.width; j++ )
                    dst[j*cn + c] = cast_op(s0);
            }

            j = r.x*cn;
            j += bilinearRow(src + j, src2 + j, cn, dst + j, r.width*cn - j, a11, a12, a21, a22);
            for( ; j < r.width*cn; j++ )
            {
                s0 = src[j]*a11 + src[j+cn]*a12 + src2[j]*a21 + src2[j+cn]*a22;
                dst[j] = cast_op(s0);
            }

            if( i < r.height )
                src = src2;
        }
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    vx_cleanup();
#endif
}


static void getRectSubPix_8u32f
( const uchar* src, size_t src_step, Size src_size,
 float* dst, size_t dst_step, Size win_size, Point2f center0, int cn )
{
    Point2f center = center0;
    Point ip;

    center.x -= (win_size.width-1)*0.5f;
    center.y -= (win_size.height-1)*0.5f;

    ip.x = cvFloor( center.x );
    ip.y = cvFloor( center.y );

    if( cn == 1 &&
       0 <= ip.x && ip.x + win_size.width < src_size.width &&
       0 <= ip.y && ip.y + win_size.height < src_size.height &&
       win_size.width > 0 && win_size.height > 0 )
    {
        float a = center.x - ip.x;
        float b = center.y - ip.y;
        a = MAX(a,0.0001f);

        float a11 = (1.f - a)*(1.f - b);
        float a12 = a*(1.f - b);
        float a21 = (1.f - a)*b;
        float a22 = a*b;

        src_step /= sizeof(src[0]);
        dst_step /= sizeof(dst[0]);

        // extracted rectangle is totally inside the image
        src += ip.y * src_step + ip.x;

        for( ; win_size.height--; src += src_step, dst += dst_step )
        {
            int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
            {
                const int V = VTraits<v_float32>::vlanes();
                const v_float32 va11 = vx_setall_f32(a11), va12 = vx_setall_f32(a12);
                const v_float32 va21 = vx_setall_f32(a21), va22 = vx_setall_f32(a22);
                for( ; j <= win_size.width - V; j += V )
                {
                    v_float32 s0 = v_cvt_f32(v_reinterpret_as_s32(vx_load_expand_q(src + j)));
                    v_float32 s1 = v_cvt_f32(v_reinterpret_as_s32(vx_load_expand_q(src + j + 1)));
                    v_float32 s2 = v_cvt_f32(v_reinterpret_as_s32(vx_load_expand_q(src + j + src_step)));
                    v_float32 s3 = v_cvt_f32(v_reinterpret_as_s32(vx_load_expand_q(src + j + src_step + 1)));

                    v_float32 s = v_mul(s0, va11);
                    s = v_add(s, v_mul(s1, va12));
                    s = v_add(s, v_mul(s2, va21));
                    s = v_add(s, v_mul(s3, va22));
                    v_store(dst + j, s);
                }
            }
#endif
            for( ; j < win_size.width; j++ )
                dst[j] = a11*src[j] + a12*src[j+1] + a21*src[j+src_step] + a22*src[j+1+src_step];
        }
    }
    else
    {
        getRectSubPix_Cn_<uchar, float, float, nop<float>, nop<float> >
        (src, src_step, src_size, dst, dst_step, win_size, center0, cn );
    }
}

}


void cv::getRectSubPix( InputArray _image, Size patchSize, Point2f center,
                       OutputArray _patch, int patchType )
{
    CV_INSTRUMENT_REGION();

    CV_CheckGT(patchSize.width, 0, "");
    CV_CheckGT(patchSize.height, 0, "");

    Mat image = _image.getMat();
    if( image.empty() )
    {
        _patch.release();
        return;
    }

    int depth = image.depth(), cn = image.channels();
    int ddepth = patchType < 0 ? depth : CV_MAT_DEPTH(patchType);

    CV_Assert( cn == 1 || cn == 3 );

    _patch.create(patchSize, CV_MAKETYPE(ddepth, cn));
    Mat patch = _patch.getMat();

    CALL_HAL(getRectSubPix, cv_hal_getRectSubPix,
             image.type(), image.data, image.step, image.cols, image.rows,
             patch.type(), patch.data, patch.step, patch.cols, patch.rows,
             center.x, center.y);

    if( depth == CV_8U && ddepth == CV_8U )
        getRectSubPix_Cn_<uchar, uchar, int, scale_fixpt, cast_8u>
        (image.ptr(), image.step, image.size(), patch.ptr(), patch.step, patch.size(), center, cn);
    else if( depth == CV_8U && ddepth == CV_32F )
        getRectSubPix_8u32f
        (image.ptr(), image.step, image.size(), patch.ptr<float>(), patch.step, patch.size(), center, cn);
    else if( depth == CV_32F && ddepth == CV_32F )
        getRectSubPix_Cn_<float, float, float, nop<float>, nop<float> >
        (image.ptr<float>(), image.step, image.size(), patch.ptr<float>(), patch.step, patch.size(), center, cn);
    else
        CV_Error( cv::Error::StsUnsupportedFormat, "Unsupported combination of input and output formats");
}
