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
// Copyright (C) 2000-2008, 2018, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
// Copyright (C) 2025, Advanced Micro Devices, all rights reserved.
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

#include <vector>

#include "opencv2/core/hal/intrin.hpp"

#ifdef _MSC_VER
#pragma warning(disable: 4244)  // warning C4244: 'argument': conversion from 'int' to 'ushort', possible loss of data
                                // triggered on intrinsic code from medianBlur_8u_O1()
#endif

/*
 * This file includes the code, contributed by Simon Perreault
 * (the function icvMedianBlur_8u_O1)
 *
 * Constant-time median filtering -- http://nomis80.org/ctmf.html
 * Copyright (C) 2006 Simon Perreault
 *
 * Contact:
 *  Laboratoire de vision et systemes numeriques
 *  Pavillon Adrien-Pouliot
 *  Universite Laval
 *  Sainte-Foy, Quebec, Canada
 *  G1K 7P4
 *
 *  perreaul@gel.ulaval.ca
 */

/****************************************************************************************\
                                      Median Filter
\****************************************************************************************/

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN
// forward declarations
void medianBlur(const Mat& src0, /*const*/ Mat& dst, int ksize);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

static void
medianBlur_8u_O1( const Mat& _src, Mat& _dst, int ksize )
{
    CV_INSTRUMENT_REGION();

    typedef ushort HT;

    /**
     * This structure represents a two-tier histogram. The first tier (known as the
     * "coarse" level) is 4 bit wide and the second tier (known as the "fine" level)
     * is 8 bit wide. Pixels inserted in the fine level also get inserted into the
     * coarse bucket designated by the 4 MSBs of the fine bucket value.
     *
     * The structure is aligned on 16 bits, which is a prerequisite for SIMD
     * instructions. Each bucket is 16 bit wide, which means that extra care must be
     * taken to prevent overflow.
     */
    typedef struct
    {
        HT coarse[16];
        HT fine[16][16];
    } Histogram;

    static_assert(sizeof(HT) == 2, "HT must be 16-bit for SIMD packing");
    CV_DbgAssert( ksize <= 255 );

/**
 * HOP is short for Histogram OPeration. This macro makes an operation \a op on
 * histogram \a h for pixel value \a x. It takes care of handling both levels.
 */
#define HOP(h,x,op) \
    h.coarse[x>>4] op, \
    *((HT*)h.fine + x) op

#define COP(c,j,x,op) \
    h_coarse[ 16*(n*c+j) + (x>>4) ] op, \
    h_fine[ 16 * (n*(16*c+(x>>4)) + j) + (x & 0xF) ] op

    int cn = _dst.channels(), m = _dst.rows, r = (ksize-1)/2;
    CV_Assert(cn > 0 && cn <= 4);
    size_t sstep = _src.step, dstep = _dst.step;

    int STRIPE_SIZE = std::min( _dst.cols, 512/cn );

#if defined(CV_SIMD_WIDTH) && CV_SIMD_WIDTH >= 16
# define CV_ALIGNMENT CV_SIMD_WIDTH
#else
# define CV_ALIGNMENT 16
#endif

    AutoBuffer<HT> _h_coarse(1 * 16 * (STRIPE_SIZE + 2*r) * cn + CV_ALIGNMENT);
    AutoBuffer<HT> _h_fine(16 * 16 * (STRIPE_SIZE + 2*r) * cn + CV_ALIGNMENT);
    HT* h_coarse = alignPtr(&_h_coarse[0], CV_ALIGNMENT);
    HT* h_fine = alignPtr(&_h_fine[0], CV_ALIGNMENT);

    for( int x = 0; x < _dst.cols; x += STRIPE_SIZE )
    {
        int i, j, k, c, n = std::min(_dst.cols - x, STRIPE_SIZE) + r*2;
        const uchar* src = _src.ptr() + x*cn;
        uchar* dst = _dst.ptr() + (x - r)*cn;

        memset( h_coarse, 0, 16*n*cn*sizeof(h_coarse[0]) );
        memset( h_fine, 0, 16*16*n*cn*sizeof(h_fine[0]) );

        // First row initialization
        for( c = 0; c < cn; c++ )
        {
            for( j = 0; j < n; j++ )
                COP( c, j, src[cn*j+c], += (HT)(r+2) );

            for( i = 1; i < r; i++ )
            {
                const uchar* p = src + sstep*std::min(i, m-1);
                for ( j = 0; j < n; j++ )
                    COP( c, j, p[cn*j+c], ++ );
            }
        }

        for( i = 0; i < m; i++ )
        {
            const uchar* p0 = src + sstep * std::max( 0, i-r-1 );
            const uchar* p1 = src + sstep * std::min( m-1, i+r );

            for( c = 0; c < cn; c++ )
            {
                Histogram CV_DECL_ALIGNED(CV_ALIGNMENT) H;
                HT CV_DECL_ALIGNED(CV_ALIGNMENT) luc[16];

                memset(&H, 0, sizeof(H));
                memset(luc, 0, sizeof(luc));

                // Update column histograms for the entire row.
                for( j = 0; j < n; j++ )
                {
                    COP( c, j, p0[j*cn + c], -- );
                    COP( c, j, p1[j*cn + c], ++ );
                }

                // First column initialization
                for (k = 0; k < 16; ++k)
                {
#if CV_SIMD256
                    v_store(H.fine[k], v_mul_wrap(v256_load(h_fine + 16 * n*(16 * c + k)), v_add(v256_setall_u16(2 * r + 1), v256_load(H.fine[k]))));
#elif CV_SIMD128
                    v_store(H.fine[k], v_add(v_mul_wrap(v_load(h_fine + 16 * n * (16 * c + k)), v_setall_u16((ushort)(2 * r + 1))), v_load(H.fine[k])));
                    v_store(H.fine[k] + 8, v_add(v_mul_wrap(v_load(h_fine + 16 * n * (16 * c + k) + 8), v_setall_u16((ushort)(2 * r + 1))), v_load(H.fine[k] + 8)));
#else
                    for (int ind = 0; ind < 16; ++ind)
                        H.fine[k][ind] = (HT)(H.fine[k][ind] + (2 * r + 1) * h_fine[16 * n*(16 * c + k) + ind]);
#endif
                }

#if CV_SIMD256
                v_uint16x16 v_coarse = v256_load(H.coarse);
#elif CV_SIMD128
                v_uint16x8 v_coarsel = v_load(H.coarse);
                v_uint16x8 v_coarseh = v_load(H.coarse + 8);
#endif
                HT* px = h_coarse + 16 * n*c;
                for( j = 0; j < 2*r; ++j, px += 16 )
                {
#if CV_SIMD256
                    v_coarse = v_add(v_coarse, v256_load(px));
#elif CV_SIMD128
                    v_coarsel = v_add(v_coarsel, v_load(px));
                    v_coarseh = v_add(v_coarseh, v_load(px + 8));
#else
                    for (int ind = 0; ind < 16; ++ind)
                        H.coarse[ind] += px[ind];
#endif
                }

                for( j = r; j < n-r; j++ )
                {
                    int t = 2*r*r + 2*r, b, sum = 0;
                    HT* segment;

                    px = h_coarse + 16 * (n*c + std::min(j + r, n - 1));
#if CV_SIMD256
                    v_coarse = v_add(v_coarse, v256_load(px));
                    v_store(H.coarse, v_coarse);
#elif CV_SIMD128
                    v_coarsel = v_add(v_coarsel, v_load(px));
                    v_coarseh = v_add(v_coarseh, v_load(px + 8));
                    v_store(H.coarse, v_coarsel);
                    v_store(H.coarse + 8, v_coarseh);
#else
                    for (int ind = 0; ind < 16; ++ind)
                        H.coarse[ind] += px[ind];
#endif

                    // Find median at coarse level
                    for ( k = 0; k < 16 ; ++k )
                    {
                        sum += H.coarse[k];
                        if ( sum > t )
                        {
                            sum -= H.coarse[k];
                            break;
                        }
                    }
                    CV_Assert( k < 16 );

                    /* Update corresponding histogram segment */
#if CV_SIMD256
                    v_uint16x16 v_fine;
#elif CV_SIMD128
                    v_uint16x8 v_finel;
                    v_uint16x8 v_fineh;
#endif
                    if ( luc[k] <= j-r )
                    {
#if CV_SIMD256
                        v_fine = v256_setzero_u16();
#elif CV_SIMD128
                        v_finel = v_setzero_u16();
                        v_fineh = v_setzero_u16();
#else
                        memset(&H.fine[k], 0, 16 * sizeof(HT));
#endif
                        px = h_fine + 16 * (n*(16 * c + k) + j - r);
                        for (luc[k] = HT(j - r); luc[k] < MIN(j + r + 1, n); ++luc[k], px += 16)
                        {
#if CV_SIMD256
                            v_fine = v_add(v_fine, v256_load(px));
#elif CV_SIMD128
                            v_finel = v_add(v_finel, v_load(px));
                            v_fineh = v_add(v_fineh, v_load(px + 8));
#else
                            for (int ind = 0; ind < 16; ++ind)
                                H.fine[k][ind] += px[ind];
#endif
                        }

                        if ( luc[k] < j+r+1 )
                        {
                            px = h_fine + 16 * (n*(16 * c + k) + (n - 1));
#if CV_SIMD256
                            v_fine = v_add(v_fine, v_mul_wrap(v256_load(px), v256_setall_u16(j + r + 1 - n)));
#elif CV_SIMD128
                            v_finel = v_add(v_finel, v_mul_wrap(v_load(px), v_setall_u16((ushort)(j + r + 1 - n))));
                            v_fineh = v_add(v_fineh, v_mul_wrap(v_load(px + 8), v_setall_u16((ushort)(j + r + 1 - n))));
#else
                            for (int ind = 0; ind < 16; ++ind)
                                H.fine[k][ind] = (HT)(H.fine[k][ind] + (j + r + 1 - n) * px[ind]);
#endif
                            luc[k] = (HT)(j+r+1);
                        }
                    }
                    else
                    {
#if CV_SIMD256
                        v_fine = v256_load(H.fine[k]);
#elif CV_SIMD128
                        v_finel = v_load(H.fine[k]);
                        v_fineh = v_load(H.fine[k] + 8);
#endif
                        px = h_fine + 16*n*(16 * c + k);
                        for ( ; luc[k] < j+r+1; ++luc[k] )
                        {
#if CV_SIMD256
                            v_fine = v_sub(v_add(v_fine, v256_load(px + 16 * MIN(luc[k], n - 1))), v256_load(px + 16 * MAX(luc[k] - 2 * r - 1, 0)));
#elif CV_SIMD128
                            v_finel = v_sub(v_add(v_finel, v_load(px + 16 * MIN(luc[k], n - 1)    )), v_load(px + 16 * MAX(luc[k] - 2 * r - 1, 0)));
                            v_fineh = v_sub(v_add(v_fineh, v_load(px + 16 * MIN(luc[k], n - 1) + 8)), v_load(px + 16 * MAX(luc[k] - 2 * r - 1, 0) + 8));
#else
                            for (int ind = 0; ind < 16; ++ind)
                                H.fine[k][ind] += px[16 * MIN(luc[k], n - 1) + ind] - px[16 * MAX(luc[k] - 2 * r - 1, 0) + ind];
#endif
                        }
                    }

                    px = h_coarse + 16 * (n*c + MAX(j - r, 0));
#if CV_SIMD256
                    v_store(H.fine[k], v_fine);
                    v_coarse = v_sub(v_coarse, v256_load(px));
#elif CV_SIMD128
                    v_store(H.fine[k], v_finel);
                    v_store(H.fine[k] + 8, v_fineh);
                    v_coarsel = v_sub(v_coarsel, v_load(px));
                    v_coarseh = v_sub(v_coarseh, v_load(px + 8));
#else
                    for (int ind = 0; ind < 16; ++ind)
                        H.coarse[ind] -= px[ind];
#endif

                    /* Find median in segment */
                    segment = H.fine[k];
                    for ( b = 0; b < 16 ; b++ )
                    {
                        sum += segment[b];
                        if ( sum > t )
                        {
                            dst[dstep*i+cn*j+c] = (uchar)(16*k + b);
                            break;
                        }
                    }
                    CV_Assert( b < 16 );
                }
            }
        }
    }

#undef HOP
#undef COP
}

static void
medianBlur_8u_Om( const Mat& _src, Mat& _dst, int m )
{
    CV_INSTRUMENT_REGION();

    #define N  16
    int     zone0[4][N];
    int     zone1[4][N*N];
    int     x, y;
    int     n2 = m*m/2;
    Size    size = _dst.size();
    const uchar* src = _src.ptr();
    uchar*  dst = _dst.ptr();
    int     src_step = (int)_src.step, dst_step = (int)_dst.step;
    int     cn = _src.channels();
    const uchar*  src_max = src + (size_t)size.height*src_step;
    CV_Assert(cn > 0 && cn <= 4);

    #define UPDATE_ACC01( pix, cn, op ) \
    {                                   \
        int p = (pix);                  \
        zone1[cn][p] op;                \
        zone0[cn][p >> 4] op;           \
    }

    //CV_Assert( size.height >= nx && size.width >= nx );
    for( x = 0; x < size.width; x++, src += cn, dst += cn )
    {
        uchar* dst_cur = dst;
        const uchar* src_top = src;
        const uchar* src_bottom = src;
        int k, c;
        int src_step1 = src_step, dst_step1 = dst_step;

        if( x % 2 != 0 )
        {
            src_bottom = src_top += (size_t)src_step*(size.height-1);
            dst_cur += (size_t)dst_step*(size.height-1);
            src_step1 = -src_step1;
            dst_step1 = -dst_step1;
        }

        // init accumulator
        memset( zone0, 0, sizeof(zone0[0])*cn );
        memset( zone1, 0, sizeof(zone1[0])*cn );

        for( y = 0; y <= m/2; y++ )
        {
            for( c = 0; c < cn; c++ )
            {
                if( y > 0 )
                {
                    for( k = 0; k < m*cn; k += cn )
                        UPDATE_ACC01( src_bottom[k+c], c, ++ );
                }
                else
                {
                    for( k = 0; k < m*cn; k += cn )
                        UPDATE_ACC01( src_bottom[k+c], c, += m/2+1 );
                }
            }

            if( (src_step1 > 0 && y < size.height-1) ||
                (src_step1 < 0 && size.height-y-1 > 0) )
                src_bottom += src_step1;
        }

        for( y = 0; y < size.height; y++, dst_cur += dst_step1 )
        {
            // find median
            for( c = 0; c < cn; c++ )
            {
                int s = 0;
                for( k = 0; ; k++ )
                {
                    int t = s + zone0[c][k];
                    if( t > n2 ) break;
                    s = t;
                }

                for( k *= N; ;k++ )
                {
                    s += zone1[c][k];
                    if( s > n2 ) break;
                }

                dst_cur[c] = (uchar)k;
            }

            if( y+1 == size.height )
                break;

            if( cn == 1 )
            {
                for( k = 0; k < m; k++ )
                {
                    int p = src_top[k];
                    int q = src_bottom[k];
                    zone1[0][p]--;
                    zone0[0][p>>4]--;
                    zone1[0][q]++;
                    zone0[0][q>>4]++;
                }
            }
            else if( cn == 3 )
            {
                for( k = 0; k < m*3; k += 3 )
                {
                    UPDATE_ACC01( src_top[k], 0, -- );
                    UPDATE_ACC01( src_top[k+1], 1, -- );
                    UPDATE_ACC01( src_top[k+2], 2, -- );

                    UPDATE_ACC01( src_bottom[k], 0, ++ );
                    UPDATE_ACC01( src_bottom[k+1], 1, ++ );
                    UPDATE_ACC01( src_bottom[k+2], 2, ++ );
                }
            }
            else
            {
                CV_Assert( cn == 4 );
                for( k = 0; k < m*4; k += 4 )
                {
                    UPDATE_ACC01( src_top[k], 0, -- );
                    UPDATE_ACC01( src_top[k+1], 1, -- );
                    UPDATE_ACC01( src_top[k+2], 2, -- );
                    UPDATE_ACC01( src_top[k+3], 3, -- );

                    UPDATE_ACC01( src_bottom[k], 0, ++ );
                    UPDATE_ACC01( src_bottom[k+1], 1, ++ );
                    UPDATE_ACC01( src_bottom[k+2], 2, ++ );
                    UPDATE_ACC01( src_bottom[k+3], 3, ++ );
                }
            }

            if( (src_step1 > 0 && src_bottom + src_step1 < src_max) ||
                (src_step1 < 0 && src_bottom + src_step1 >= src) )
                src_bottom += src_step1;

            if( y >= m/2 )
                src_top += src_step1;
        }
    }
#undef N
#undef UPDATE_ACC
}


namespace {

struct MinMax8u
{
    typedef uchar value_type;
    typedef int arg_type;
    arg_type load(const uchar* ptr) { return *ptr; }
    void store(uchar* ptr, arg_type val) { *ptr = (uchar)val; }
    void operator()(arg_type& a, arg_type& b) const
    {
        int t = CV_FAST_CAST_8U(a - b);
        b += t; a -= t;
    }
    void minOnly(arg_type& a, arg_type b) const { a = std::min(a, b); }
    void maxOnly(arg_type a, arg_type& b) const { b = std::max(a, b); }
};

struct MinMax16u
{
    typedef ushort value_type;
    typedef int arg_type;
    arg_type load(const ushort* ptr) { return *ptr; }
    void store(ushort* ptr, arg_type val) { *ptr = (ushort)val; }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = std::min(a, b);
        b = std::max(b, t);
    }
    void minOnly(arg_type& a, arg_type b) const { a = std::min(a, b); }
    void maxOnly(arg_type a, arg_type& b) const { b = std::max(a, b); }
};

struct MinMax16s
{
    typedef short value_type;
    typedef int arg_type;
    arg_type load(const short* ptr) { return *ptr; }
    void store(short* ptr, arg_type val) { *ptr = (short)val; }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = std::min(a, b);
        b = std::max(b, t);
    }
    void minOnly(arg_type& a, arg_type b) const { a = std::min(a, b); }
    void maxOnly(arg_type a, arg_type& b) const { b = std::max(a, b); }
};

struct MinMax32f
{
    typedef float value_type;
    typedef float arg_type;
    arg_type load(const float* ptr) { return *ptr; }
    void store(float* ptr, arg_type val) { *ptr = val; }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = std::min(a, b);
        b = std::max(b, t);
    }
    void minOnly(arg_type& a, arg_type b) const { a = std::min(a, b); }
    void maxOnly(arg_type a, arg_type& b) const { b = std::max(a, b); }
};

#if (CV_SIMD || CV_SIMD_SCALABLE)

struct MinMaxVec8u
{
    typedef uchar value_type;
    typedef v_uint8 arg_type;
    arg_type load(const uchar* ptr) { return vx_load(ptr); }
    void store(uchar* ptr, const arg_type &val) { v_store(ptr, val); }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = v_min(a, b);
        b = v_max(b, t);
    }
    void minOnly(arg_type& a, const arg_type& b) const { a = v_min(a, b); }
    void maxOnly(const arg_type& a, arg_type& b) const { b = v_max(a, b); }
};


struct MinMaxVec16u
{
    typedef ushort value_type;
    typedef v_uint16 arg_type;
    arg_type load(const ushort* ptr) { return vx_load(ptr); }
    void store(ushort* ptr, const arg_type &val) { v_store(ptr, val); }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = v_min(a, b);
        b = v_max(b, t);
    }
    void minOnly(arg_type& a, const arg_type& b) const { a = v_min(a, b); }
    void maxOnly(const arg_type& a, arg_type& b) const { b = v_max(a, b); }
};


struct MinMaxVec16s
{
    typedef short value_type;
    typedef v_int16 arg_type;
    arg_type load(const short* ptr) { return vx_load(ptr); }
    void store(short* ptr, const arg_type &val) { v_store(ptr, val); }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = v_min(a, b);
        b = v_max(b, t);
    }
    void minOnly(arg_type& a, const arg_type& b) const { a = v_min(a, b); }
    void maxOnly(const arg_type& a, arg_type& b) const { b = v_max(a, b); }
};


struct MinMaxVec32f
{
    typedef float value_type;
    typedef v_float32 arg_type;
    arg_type load(const float* ptr) { return vx_load(ptr); }
    void store(float* ptr, const arg_type &val) { v_store(ptr, val); }
    void operator()(arg_type& a, arg_type& b) const
    {
        arg_type t = a;
        a = v_min(a, b);
        b = v_max(b, t);
    }
    void minOnly(arg_type& a, const arg_type& b) const { a = v_min(a, b); }
    void maxOnly(const arg_type& a, arg_type& b) const { b = v_max(a, b); }
};

#else

typedef MinMax8u MinMaxVec8u;
typedef MinMax16u MinMaxVec16u;
typedef MinMax16s MinMaxVec16s;
typedef MinMax32f MinMaxVec32f;

#endif

#if (CV_SIMD || CV_SIMD_SCALABLE)

template<class VecOp>
static inline void sortRun5(VecOp& vop, const typename VecOp::value_type* row, int j, int cn, typename VecOp::value_type* dst, int nlanes)
{
    typedef typename VecOp::arg_type VT;
    VT v0 = vop.load(row + j - cn * 2);
    VT v1 = vop.load(row + j - cn);
    VT v2 = vop.load(row + j );
    VT v3 = vop.load(row + j + cn);
    VT v4 = vop.load(row + j + cn * 2);
    vop(v0, v3);
    vop(v1, v4);
    vop(v0, v2);
    vop(v1, v3);
    vop(v0, v1);
    vop(v2, v4);
    vop(v1, v2);
    vop(v3, v4);
    vop(v2, v3);
    vop.store(dst + 0 * nlanes, v0);
    vop.store(dst + 1 * nlanes, v1);
    vop.store(dst + 2 * nlanes, v2);
    vop.store(dst + 3 * nlanes, v3);
    vop.store(dst + 4 * nlanes, v4);
}

template<class VecOp>
static inline typename VecOp::arg_type med2dRun5(VecOp& vop, const typename VecOp::value_type* const* runs, int nlanes)
{
    typedef typename VecOp::arg_type VT;
    VT v0 = vop.load(runs[0] + 0 * nlanes);
    VT v1 = vop.load(runs[0] + 1 * nlanes);
    VT v2 = vop.load(runs[0] + 2 * nlanes);
    VT v3 = vop.load(runs[0] + 3 * nlanes);
    VT v4 = vop.load(runs[0] + 4 * nlanes);
    VT v5 = vop.load(runs[1] + 0 * nlanes);
    VT v6 = vop.load(runs[1] + 1 * nlanes);
    VT v7 = vop.load(runs[1] + 2 * nlanes);
    VT v8 = vop.load(runs[1] + 3 * nlanes);
    VT v9 = vop.load(runs[1] + 4 * nlanes);
    VT v10 = vop.load(runs[2] + 0 * nlanes);
    VT v11 = vop.load(runs[2] + 1 * nlanes);
    VT v12 = vop.load(runs[2] + 2 * nlanes);
    VT v13 = vop.load(runs[2] + 3 * nlanes);
    VT v14 = vop.load(runs[2] + 4 * nlanes);
    VT v15 = vop.load(runs[3] + 0 * nlanes);
    VT v16 = vop.load(runs[3] + 1 * nlanes);
    VT v17 = vop.load(runs[3] + 2 * nlanes);
    VT v18 = vop.load(runs[3] + 3 * nlanes);
    VT v19 = vop.load(runs[3] + 4 * nlanes);
    VT v20 = vop.load(runs[4] + 0 * nlanes);
    VT v21 = vop.load(runs[4] + 1 * nlanes);
    VT v22 = vop.load(runs[4] + 2 * nlanes);
    VT v23 = vop.load(runs[4] + 3 * nlanes);
    VT v24 = vop.load(runs[4] + 4 * nlanes);
    vop(v0, v20);
    vop(v1, v16);
    vop(v2, v7);
    vop(v3, v18);
    vop(v4, v19);
    vop(v5, v15);
    vop(v6, v21);
    vop(v8, v23);
    vop(v17, v22);
    vop.maxOnly(v1, v6);
    vop(v2, v17);
    vop(v3, v8);
    vop(v7, v22);
    vop(v15, v20);
    vop(v16, v21);
    vop.minOnly(v18, v23);
    vop.maxOnly(v2, v13);
    vop.maxOnly(v3, v15);
    vop(v6, v16);
    vop(v7, v17);
    vop(v8, v18);
    vop.minOnly(v9, v22);
    vop.minOnly(v19, v21);
    vop.maxOnly(v0, v15);
    vop.maxOnly(v6, v13);
    vop(v7, v12);
    vop(v8, v16);
    vop(v9, v24);
    vop.minOnly(v14, v17);
    vop(v4, v9);
    vop.maxOnly(v5, v15);
    vop.maxOnly(v7, v10);
    vop.maxOnly(v8, v11);
    vop.minOnly(v13, v16);
    vop.minOnly(v18, v24);
    vop.minOnly(v9, v18);
    vop(v11, v14);
    vop(v12, v15);
    vop(v13, v20);
    vop.maxOnly(v10, v13);
    vop.maxOnly(v11, v12);
    vop.minOnly(v15, v19);
    vop(v4, v13);
    vop.minOnly(v9, v15);
    vop(v12, v20);
    vop.maxOnly(v4, v12);
    vop.minOnly(v13, v14);
    vop(v9, v12);
    vop.minOnly(v13, v20);
    vop.maxOnly(v9, v13);
    vop.minOnly(v12, v13);
    return v12;
}

template<class VecOp>
static inline void medJoint2Run5(VecOp& vop, const typename VecOp::value_type* const* runs, int nlanes, typename VecOp::value_type* dst0, typename VecOp::value_type* dst1)
{
    typedef typename VecOp::arg_type VT;
    VT c0 = vop.load(runs[1] + 0 * nlanes);
    VT c1 = vop.load(runs[1] + 1 * nlanes);
    VT c2 = vop.load(runs[1] + 2 * nlanes);
    VT c3 = vop.load(runs[1] + 3 * nlanes);
    VT c4 = vop.load(runs[1] + 4 * nlanes);
    VT c5 = vop.load(runs[2] + 0 * nlanes);
    VT c6 = vop.load(runs[2] + 1 * nlanes);
    VT c7 = vop.load(runs[2] + 2 * nlanes);
    VT c8 = vop.load(runs[2] + 3 * nlanes);
    VT c9 = vop.load(runs[2] + 4 * nlanes);
    VT c10 = vop.load(runs[3] + 0 * nlanes);
    VT c11 = vop.load(runs[3] + 1 * nlanes);
    VT c12 = vop.load(runs[3] + 2 * nlanes);
    VT c13 = vop.load(runs[3] + 3 * nlanes);
    VT c14 = vop.load(runs[3] + 4 * nlanes);
    VT c15 = vop.load(runs[4] + 0 * nlanes);
    VT c16 = vop.load(runs[4] + 1 * nlanes);
    VT c17 = vop.load(runs[4] + 2 * nlanes);
    VT c18 = vop.load(runs[4] + 3 * nlanes);
    VT c19 = vop.load(runs[4] + 4 * nlanes);
    vop(c0, c5);
    vop(c1, c6);
    vop(c2, c10);
    vop(c3, c8);
    vop(c4, c19);
    vop(c11, c16);
    vop(c13, c18);
    vop(c2, c17);
    vop(c3, c6);
    vop(c4, c9);
    vop(c5, c15);
    vop(c7, c10);
    vop(c13, c16);
    vop.minOnly(c14, c19);
    vop.maxOnly(c0, c5);
    vop.maxOnly(c1, c13);
    vop.maxOnly(c3, c11);
    vop.minOnly(c6, c18);
    vop.minOnly(c8, c16);
    vop.minOnly(c9, c14);
    vop(c12, c15);
    vop(c4, c12);
    vop(c6, c13);
    vop(c8, c11);
    vop(c9, c17);
    vop.maxOnly(c2, c4);
    vop(c7, c9);
    vop.minOnly(c10, c17);
    vop.maxOnly(c4, c7);
    vop(c9, c12);
    vop(c10, c15);
    vop.maxOnly(c5, c7);
    vop(c9, c10);
    vop.minOnly(c12, c15);
    vop(c6, c7);
    vop(c8, c9);
    vop(c10, c13);
    vop(c11, c12);
    vop.maxOnly(c6, c8);
    vop(c7, c9);
    vop(c10, c11);
    vop.minOnly(c12, c13);
    vop(c7, c8);
    vop(c9, c10);
    vop(c11, c12);
    {
        VT b0 = c7;
        VT b1 = c8;
        VT b2 = c9;
        VT b3 = c10;
        VT b4 = c11;
        VT b5 = c12;
        VT b6 = vop.load(runs[0] + 0 * nlanes);
        VT b7 = vop.load(runs[0] + 1 * nlanes);
        VT b8 = vop.load(runs[0] + 2 * nlanes);
        VT b9 = vop.load(runs[0] + 3 * nlanes);
        VT b10 = vop.load(runs[0] + 4 * nlanes);
        vop.maxOnly(b0, b10);
        vop.maxOnly(b1, b9);
        vop.maxOnly(b2, b8);
        vop.maxOnly(b3, b7);
        vop.maxOnly(b4, b6);
        vop.minOnly(b7, b8);
        vop.minOnly(b9, b10);
        vop.minOnly(b5, b9);
        vop.minOnly(b6, b7);
        vop.minOnly(b5, b6);
        vop.store(dst0, b5);
    }
    {
        VT b0 = c7;
        VT b1 = c8;
        VT b2 = c9;
        VT b3 = c10;
        VT b4 = c11;
        VT b5 = c12;
        VT b6 = vop.load(runs[5] + 0 * nlanes);
        VT b7 = vop.load(runs[5] + 1 * nlanes);
        VT b8 = vop.load(runs[5] + 2 * nlanes);
        VT b9 = vop.load(runs[5] + 3 * nlanes);
        VT b10 = vop.load(runs[5] + 4 * nlanes);
        vop.maxOnly(b0, b10);
        vop.maxOnly(b1, b9);
        vop.maxOnly(b2, b8);
        vop.maxOnly(b3, b7);
        vop.maxOnly(b4, b6);
        vop.minOnly(b7, b8);
        vop.minOnly(b9, b10);
        vop.minOnly(b5, b9);
        vop.minOnly(b6, b7);
        vop.minOnly(b5, b6);
        vop.store(dst1, b5);
    }
}

template<class VecOp>
static void medianBlur_Joint2_SIMD_5(const typename VecOp::value_type* src, int sstep, typename VecOp::value_type* dst, int dstep, int width_cn, int height, int cn)
{
    typedef typename VecOp::value_type T;
    VecOp vop;
    const int nlanes = VTraits<typename VecOp::arg_type>::vlanes();
    const int j_start = cn * 2;
    const int j_end = width_cn - cn * 2;
    if (j_end - j_start < nlanes) return;
    AutoBuffer<T, 1920> ring_buf((size_t)30 * nlanes);
    T* ring[6];
    for (int s = 0; s < 6; s++) ring[s] = ring_buf.data() + (size_t)s * 5 * nlanes;
    const int Y_TILE = 64;
    for (int y0 = 0; y0 < height; y0 += Y_TILE)
    {
        const int y_end = std::min(y0 + Y_TILE, height);
        for (int j = j_start; j < j_end; j += nlanes)
        {
            if (j > j_end - nlanes)
            {
                if (j == j_start) break;
                j = j_end - nlanes;
            }
            for (int r = 0; r < 4; r++)
            {
                int ry = std::max(0, std::min(y0 + r - 2, height - 1));
                sortRun5(vop, src + (size_t)ry * sstep, j, cn, ring[r], nlanes);
            }
            int head = 0;
            int y = y0;
            for (; y + 1 < y_end; y += 2)
            {
                int s_n0 = (head + 4) % 6;
                int s_n1 = (head + 5) % 6;
                sortRun5(vop, src + (size_t)std::min(y + 2, height - 1) * sstep, j, cn, ring[s_n0], nlanes);
                sortRun5(vop, src + (size_t)std::min(y + 3, height - 1) * sstep, j, cn, ring[s_n1], nlanes);
                const T* runs[6];
                for (int r = 0; r < 6; r++) runs[r] = ring[(head + r) % 6];
                medJoint2Run5(vop, runs, nlanes, dst + (size_t)y * dstep + j, dst + (size_t)(y + 1) * dstep + j);
                head = (head + 2) % 6;
            }
            if (y < y_end)
            {
                int s_n0 = (head + 4) % 6;
                sortRun5(vop, src + (size_t)std::min(y + 2, height - 1) * sstep, j, cn, ring[s_n0], nlanes);
                const T* runs[5];
                for (int r = 0; r < 5; r++) runs[r] = ring[(head + r) % 6];
                vop.store(dst + (size_t)y * dstep + j, med2dRun5(vop, runs, nlanes));
            }
            if (j == j_end - nlanes) break;
        }
    }
}

template<class VecOp>
static inline void sortRun7(VecOp& vop, const typename VecOp::value_type* row, int j, int cn, typename VecOp::value_type* dst, int nlanes)
{
    typedef typename VecOp::arg_type VT;
    VT v0 = vop.load(row + j - cn * 3);
    VT v1 = vop.load(row + j - cn * 2);
    VT v2 = vop.load(row + j - cn);
    VT v3 = vop.load(row + j );
    VT v4 = vop.load(row + j + cn);
    VT v5 = vop.load(row + j + cn * 2);
    VT v6 = vop.load(row + j + cn * 3);
    vop(v0, v6);
    vop(v2, v3);
    vop(v4, v5);
    vop(v0, v2);
    vop(v1, v4);
    vop(v3, v6);
    vop(v0, v1);
    vop(v2, v5);
    vop(v3, v4);
    vop(v1, v2);
    vop(v4, v6);
    vop(v2, v3);
    vop(v4, v5);
    vop(v1, v2);
    vop(v3, v4);
    vop(v5, v6);
    vop.store(dst + 0 * nlanes, v0);
    vop.store(dst + 1 * nlanes, v1);
    vop.store(dst + 2 * nlanes, v2);
    vop.store(dst + 3 * nlanes, v3);
    vop.store(dst + 4 * nlanes, v4);
    vop.store(dst + 5 * nlanes, v5);
    vop.store(dst + 6 * nlanes, v6);
}

template<class VecOp>
static inline typename VecOp::arg_type med2dRun7(VecOp& vop, const typename VecOp::value_type* const* runs, int nlanes)
{
    typedef typename VecOp::arg_type VT;
    VT v0 = vop.load(runs[0] + 0 * nlanes);
    VT v1 = vop.load(runs[0] + 1 * nlanes);
    VT v2 = vop.load(runs[0] + 2 * nlanes);
    VT v3 = vop.load(runs[0] + 3 * nlanes);
    VT v4 = vop.load(runs[0] + 4 * nlanes);
    VT v5 = vop.load(runs[0] + 5 * nlanes);
    VT v6 = vop.load(runs[0] + 6 * nlanes);
    VT v7 = vop.load(runs[1] + 0 * nlanes);
    VT v8 = vop.load(runs[1] + 1 * nlanes);
    VT v9 = vop.load(runs[1] + 2 * nlanes);
    VT v10 = vop.load(runs[1] + 3 * nlanes);
    VT v11 = vop.load(runs[1] + 4 * nlanes);
    VT v12 = vop.load(runs[1] + 5 * nlanes);
    VT v13 = vop.load(runs[1] + 6 * nlanes);
    VT v14 = vop.load(runs[2] + 0 * nlanes);
    VT v15 = vop.load(runs[2] + 1 * nlanes);
    VT v16 = vop.load(runs[2] + 2 * nlanes);
    VT v17 = vop.load(runs[2] + 3 * nlanes);
    VT v18 = vop.load(runs[2] + 4 * nlanes);
    VT v19 = vop.load(runs[2] + 5 * nlanes);
    VT v20 = vop.load(runs[2] + 6 * nlanes);
    VT v21 = vop.load(runs[3] + 0 * nlanes);
    VT v22 = vop.load(runs[3] + 1 * nlanes);
    VT v23 = vop.load(runs[3] + 2 * nlanes);
    VT v24 = vop.load(runs[3] + 3 * nlanes);
    VT v25 = vop.load(runs[3] + 4 * nlanes);
    VT v26 = vop.load(runs[3] + 5 * nlanes);
    VT v27 = vop.load(runs[3] + 6 * nlanes);
    VT v28 = vop.load(runs[4] + 0 * nlanes);
    VT v29 = vop.load(runs[4] + 1 * nlanes);
    VT v30 = vop.load(runs[4] + 2 * nlanes);
    VT v31 = vop.load(runs[4] + 3 * nlanes);
    VT v32 = vop.load(runs[4] + 4 * nlanes);
    VT v33 = vop.load(runs[4] + 5 * nlanes);
    VT v34 = vop.load(runs[4] + 6 * nlanes);
    VT v35 = vop.load(runs[5] + 0 * nlanes);
    VT v36 = vop.load(runs[5] + 1 * nlanes);
    VT v37 = vop.load(runs[5] + 2 * nlanes);
    VT v38 = vop.load(runs[5] + 3 * nlanes);
    VT v39 = vop.load(runs[5] + 4 * nlanes);
    VT v40 = vop.load(runs[5] + 5 * nlanes);
    VT v41 = vop.load(runs[5] + 6 * nlanes);
    VT v42 = vop.load(runs[6] + 0 * nlanes);
    VT v43 = vop.load(runs[6] + 1 * nlanes);
    VT v44 = vop.load(runs[6] + 2 * nlanes);
    VT v45 = vop.load(runs[6] + 3 * nlanes);
    VT v46 = vop.load(runs[6] + 4 * nlanes);
    VT v47 = vop.load(runs[6] + 5 * nlanes);
    VT v48 = vop.load(runs[6] + 6 * nlanes);
    vop(v0, v42);
    vop(v1, v43);
    vop(v2, v44);
    vop(v3, v45);
    vop(v4, v46);
    vop(v5, v47);
    vop(v6, v48);
    vop(v7, v35);
    vop(v9, v37);
    vop(v14, v21);
    vop(v15, v22);
    vop(v16, v30);
    vop(v17, v24);
    vop(v18, v25);
    vop(v19, v26);
    vop(v20, v27);
    vop(v29, v36);
    vop(v31, v38);
    vop(v32, v39);
    vop(v33, v40);
    vop(v34, v41);
    vop.maxOnly(v0, v7);
    vop(v1, v15);
    vop(v3, v17);
    vop(v4, v18);
    vop(v5, v19);
    vop(v6, v20);
    vop(v8, v29);
    vop(v9, v16);
    vop(v10, v31);
    vop(v11, v32);
    vop(v12, v33);
    vop(v13, v34);
    vop(v21, v28);
    vop(v22, v43);
    vop(v23, v37);
    vop(v24, v45);
    vop(v25, v46);
    vop(v26, v47);
    vop.minOnly(v27, v48);
    vop(v30, v44);
    vop(v35, v42);
    vop.maxOnly(v1, v8);
    vop.maxOnly(v2, v9);
    vop.maxOnly(v3, v10);
    vop(v4, v11);
    vop(v5, v12);
    vop(v6, v13);
    vop.maxOnly(v7, v21);
    vop.maxOnly(v14, v35);
    vop(v15, v36);
    vop(v17, v38);
    vop(v18, v39);
    vop(v19, v40);
    vop.minOnly(v20, v41);
    vop(v22, v29);
    vop(v23, v30);
    vop(v24, v31);
    vop(v25, v32);
    vop(v26, v33);
    vop.minOnly(v27, v34);
    vop(v28, v42);
    vop(v37, v44);
    vop.maxOnly(v8, v15);
    vop(v9, v16);
    vop(v10, v17);
    vop(v11, v18);
    vop(v12, v19);
    vop(v13, v20);
    vop(v21, v35);
    vop(v29, v43);
    vop(v30, v37);
    vop(v31, v45);
    vop.minOnly(v32, v46);
    vop.minOnly(v33, v47);
    vop.maxOnly(v9, v23);
    vop.maxOnly(v15, v22);
    vop(v16, v30);
    vop(v17, v24);
    vop(v18, v25);
    vop(v19, v26);
    vop.minOnly(v20, v27);
    vop.maxOnly(v21, v28);
    vop(v29, v36);
    vop(v31, v38);
    vop.minOnly(v32, v39);
    vop.minOnly(v33, v40);
    vop(v10, v17);
    vop(v11, v18);
    vop(v12, v19);
    vop(v13, v20);
    vop(v16, v23);
    vop(v22, v29);
    vop(v24, v31);
    vop(v25, v32);
    vop.minOnly(v26, v33);
    vop(v28, v35);
    vop(v30, v37);
    vop(v36, v43);
    vop.minOnly(v38, v45);
    vop(v5, v30);
    vop.maxOnly(v11, v23);
    vop(v12, v24);
    vop(v13, v19);
    vop.maxOnly(v16, v29);
    vop.minOnly(v18, v44);
    vop.minOnly(v20, v26);
    vop.maxOnly(v22, v28);
    vop.minOnly(v25, v37);
    vop.minOnly(v32, v38);
    vop.maxOnly(v4, v5);
    vop(v6, v25);
    vop.maxOnly(v12, v29);
    vop.minOnly(v13, v31);
    vop.maxOnly(v17, v28);
    vop(v18, v30);
    vop.minOnly(v19, v36);
    vop.minOnly(v32, v43);
    vop.maxOnly(v5, v28);
    vop(v6, v42);
    vop.maxOnly(v10, v32);
    vop(v13, v35);
    vop.maxOnly(v6, v28);
    vop.maxOnly(v13, v18);
    vop.minOnly(v24, v32);
    vop.minOnly(v25, v35);
    vop(v29, v42);
    vop(v18, v24);
    vop(v19, v28);
    vop.minOnly(v20, v42);
    vop.maxOnly(v18, v29);
    vop.maxOnly(v19, v23);
    vop.minOnly(v20, v30);
    vop(v25, v28);
    vop(v20, v29);
    vop(v23, v25);
    vop.minOnly(v24, v28);
    vop.maxOnly(v20, v23);
    vop.minOnly(v25, v29);
    vop(v24, v25);
    vop.maxOnly(v23, v24);
    vop.minOnly(v24, v25);
    return v24;
}

template<class VecOp>
static inline void medJoint2Run7(VecOp& vop, const typename VecOp::value_type* const* runs, int nlanes, typename VecOp::value_type* dst0, typename VecOp::value_type* dst1)
{
    typedef typename VecOp::arg_type VT;
    VT c0 = vop.load(runs[1] + 0 * nlanes);
    VT c1 = vop.load(runs[1] + 1 * nlanes);
    VT c2 = vop.load(runs[1] + 2 * nlanes);
    VT c3 = vop.load(runs[1] + 3 * nlanes);
    VT c4 = vop.load(runs[1] + 4 * nlanes);
    VT c5 = vop.load(runs[1] + 5 * nlanes);
    VT c6 = vop.load(runs[1] + 6 * nlanes);
    VT c7 = vop.load(runs[2] + 0 * nlanes);
    VT c8 = vop.load(runs[2] + 1 * nlanes);
    VT c9 = vop.load(runs[2] + 2 * nlanes);
    VT c10 = vop.load(runs[2] + 3 * nlanes);
    VT c11 = vop.load(runs[2] + 4 * nlanes);
    VT c12 = vop.load(runs[2] + 5 * nlanes);
    VT c13 = vop.load(runs[2] + 6 * nlanes);
    VT c14 = vop.load(runs[3] + 0 * nlanes);
    VT c15 = vop.load(runs[3] + 1 * nlanes);
    VT c16 = vop.load(runs[3] + 2 * nlanes);
    VT c17 = vop.load(runs[3] + 3 * nlanes);
    VT c18 = vop.load(runs[3] + 4 * nlanes);
    VT c19 = vop.load(runs[3] + 5 * nlanes);
    VT c20 = vop.load(runs[3] + 6 * nlanes);
    VT c21 = vop.load(runs[4] + 0 * nlanes);
    VT c22 = vop.load(runs[4] + 1 * nlanes);
    VT c23 = vop.load(runs[4] + 2 * nlanes);
    VT c24 = vop.load(runs[4] + 3 * nlanes);
    VT c25 = vop.load(runs[4] + 4 * nlanes);
    VT c26 = vop.load(runs[4] + 5 * nlanes);
    VT c27 = vop.load(runs[4] + 6 * nlanes);
    VT c28 = vop.load(runs[5] + 0 * nlanes);
    VT c29 = vop.load(runs[5] + 1 * nlanes);
    VT c30 = vop.load(runs[5] + 2 * nlanes);
    VT c31 = vop.load(runs[5] + 3 * nlanes);
    VT c32 = vop.load(runs[5] + 4 * nlanes);
    VT c33 = vop.load(runs[5] + 5 * nlanes);
    VT c34 = vop.load(runs[5] + 6 * nlanes);
    VT c35 = vop.load(runs[6] + 0 * nlanes);
    VT c36 = vop.load(runs[6] + 1 * nlanes);
    VT c37 = vop.load(runs[6] + 2 * nlanes);
    VT c38 = vop.load(runs[6] + 3 * nlanes);
    VT c39 = vop.load(runs[6] + 4 * nlanes);
    VT c40 = vop.load(runs[6] + 5 * nlanes);
    VT c41 = vop.load(runs[6] + 6 * nlanes);
    vop(c0, c35);
    vop(c1, c36);
    vop(c2, c37);
    vop(c3, c38);
    vop(c4, c39);
    vop(c5, c40);
    vop(c6, c41);
    vop(c7, c21);
    vop(c8, c22);
    vop(c9, c23);
    vop(c10, c24);
    vop(c11, c25);
    vop(c12, c26);
    vop(c13, c27);
    vop(c14, c28);
    vop(c15, c29);
    vop(c16, c30);
    vop(c17, c31);
    vop(c18, c32);
    vop(c19, c33);
    vop(c20, c34);
    vop.maxOnly(c7, c14);
    vop(c8, c15);
    vop(c9, c16);
    vop(c10, c17);
    vop(c11, c18);
    vop(c12, c19);
    vop(c13, c20);
    vop(c21, c28);
    vop(c22, c29);
    vop(c23, c30);
    vop(c24, c31);
    vop(c25, c32);
    vop(c26, c33);
    vop.minOnly(c27, c34);
    vop.maxOnly(c0, c21);
    vop(c1, c22);
    vop(c2, c23);
    vop(c3, c24);
    vop(c4, c25);
    vop(c5, c26);
    vop(c6, c27);
    vop(c14, c35);
    vop(c15, c36);
    vop(c16, c37);
    vop(c17, c38);
    vop(c18, c39);
    vop(c19, c40);
    vop.minOnly(c20, c41);
    vop.maxOnly(c1, c8);
    vop.maxOnly(c2, c9);
    vop(c3, c10);
    vop(c4, c11);
    vop(c5, c12);
    vop(c6, c13);
    vop.maxOnly(c14, c21);
    vop(c15, c22);
    vop(c16, c23);
    vop(c17, c24);
    vop(c18, c25);
    vop(c19, c26);
    vop.minOnly(c20, c27);
    vop(c28, c35);
    vop(c29, c36);
    vop(c30, c37);
    vop(c31, c38);
    vop.minOnly(c32, c39);
    vop.minOnly(c33, c40);
    vop.minOnly(c5, c38);
    vop.maxOnly(c8, c15);
    vop(c9, c16);
    vop(c10, c17);
    vop(c11, c18);
    vop(c12, c19);
    vop(c13, c20);
    vop(c21, c28);
    vop(c22, c29);
    vop(c23, c30);
    vop(c24, c31);
    vop(c25, c32);
    vop.minOnly(c26, c33);
    vop(c12, c25);
    vop.minOnly(c13, c37);
    vop.maxOnly(c15, c21);
    vop(c16, c29);
    vop(c17, c36);
    vop.minOnly(c19, c31);
    vop(c23, c35);
    vop.maxOnly(c3, c29);
    vop.maxOnly(c5, c16);
    vop(c6, c12);
    vop.maxOnly(c9, c17);
    vop(c13, c24);
    vop(c18, c36);
    vop.minOnly(c25, c32);
    vop.minOnly(c26, c35);
    vop.maxOnly(c6, c21);
    vop(c11, c16);
    vop(c12, c30);
    vop(c18, c23);
    vop.minOnly(c20, c26);
    vop.maxOnly(c11, c22);
    vop(c12, c23);
    vop(c16, c29);
    vop(c18, c28);
    vop(c20, c21);
    vop.minOnly(c30, c36);
    vop.maxOnly(c4, c28);
    vop.maxOnly(c10, c18);
    vop(c12, c22);
    vop(c19, c29);
    vop.minOnly(c25, c30);
    vop(c13, c28);
    vop(c16, c18);
    vop(c19, c23);
    vop.minOnly(c24, c29);
    vop(c12, c18);
    vop(c13, c17);
    vop(c19, c22);
    vop(c21, c24);
    vop(c23, c25);
    vop.maxOnly(c12, c16);
    vop(c17, c20);
    vop(c18, c19);
    vop(c21, c28);
    vop.maxOnly(c16, c17);
    vop(c20, c21);
    vop(c23, c28);
    vop(c13, c17);
    vop(c18, c20);
    vop(c19, c21);
    vop(c22, c23);
    vop.minOnly(c24, c28);
    vop.maxOnly(c13, c18);
    vop(c17, c19);
    vop(c20, c22);
    vop(c21, c23);
    vop.minOnly(c24, c25);
    vop(c17, c18);
    vop(c19, c20);
    vop(c21, c22);
    vop(c23, c24);
    {
        VT b0 = c17;
        VT b1 = c18;
        VT b2 = c19;
        VT b3 = c20;
        VT b4 = c21;
        VT b5 = c22;
        VT b6 = c23;
        VT b7 = c24;
        VT b8 = vop.load(runs[0] + 0 * nlanes);
        VT b9 = vop.load(runs[0] + 1 * nlanes);
        VT b10 = vop.load(runs[0] + 2 * nlanes);
        VT b11 = vop.load(runs[0] + 3 * nlanes);
        VT b12 = vop.load(runs[0] + 4 * nlanes);
        VT b13 = vop.load(runs[0] + 5 * nlanes);
        VT b14 = vop.load(runs[0] + 6 * nlanes);
        vop.maxOnly(b0, b14);
        vop.maxOnly(b1, b8);
        vop.minOnly(b2, b13);
        vop.minOnly(b4, b12);
        vop.maxOnly(b5, b9);
        vop.minOnly(b6, b10);
        vop.minOnly(b7, b11);
        vop.maxOnly(b2, b4);
        vop.minOnly(b3, b14);
        vop.maxOnly(b6, b8);
        vop.minOnly(b7, b9);
        vop.maxOnly(b3, b7);
        vop.maxOnly(b4, b8);
        vop.minOnly(b7, b8);
        vop.store(dst0, b7);
    }
    {
        VT b0 = c17;
        VT b1 = c18;
        VT b2 = c19;
        VT b3 = c20;
        VT b4 = c21;
        VT b5 = c22;
        VT b6 = c23;
        VT b7 = c24;
        VT b8 = vop.load(runs[7] + 0 * nlanes);
        VT b9 = vop.load(runs[7] + 1 * nlanes);
        VT b10 = vop.load(runs[7] + 2 * nlanes);
        VT b11 = vop.load(runs[7] + 3 * nlanes);
        VT b12 = vop.load(runs[7] + 4 * nlanes);
        VT b13 = vop.load(runs[7] + 5 * nlanes);
        VT b14 = vop.load(runs[7] + 6 * nlanes);
        vop.maxOnly(b0, b14);
        vop.maxOnly(b1, b8);
        vop.minOnly(b2, b13);
        vop.minOnly(b4, b12);
        vop.maxOnly(b5, b9);
        vop.minOnly(b6, b10);
        vop.minOnly(b7, b11);
        vop.maxOnly(b2, b4);
        vop.minOnly(b3, b14);
        vop.maxOnly(b6, b8);
        vop.minOnly(b7, b9);
        vop.maxOnly(b3, b7);
        vop.maxOnly(b4, b8);
        vop.minOnly(b7, b8);
        vop.store(dst1, b7);
    }
}

template<class VecOp>
static void medianBlur_Joint2_SIMD_7(const typename VecOp::value_type* src, int sstep, typename VecOp::value_type* dst, int dstep, int width_cn, int height, int cn)
{
    typedef typename VecOp::value_type T;
    VecOp vop;
    const int nlanes = VTraits<typename VecOp::arg_type>::vlanes();
    const int j_start = cn * 3;
    const int j_end = width_cn - cn * 3;
    if (j_end - j_start < nlanes) return;
    AutoBuffer<T, 3584> ring_buf((size_t)56 * nlanes);
    T* ring[8];
    for (int s = 0; s < 8; s++) ring[s] = ring_buf.data() + (size_t)s * 7 * nlanes;
    const int Y_TILE = 64;
    for (int y0 = 0; y0 < height; y0 += Y_TILE)
    {
        const int y_end = std::min(y0 + Y_TILE, height);
        for (int j = j_start; j < j_end; j += nlanes)
        {
            if (j > j_end - nlanes)
            {
                if (j == j_start) break;
                j = j_end - nlanes;
            }
            for (int r = 0; r < 6; r++)
            {
                int ry = std::max(0, std::min(y0 + r - 3, height - 1));
                sortRun7(vop, src + (size_t)ry * sstep, j, cn, ring[r], nlanes);
            }
            int head = 0;
            int y = y0;
            for (; y + 1 < y_end; y += 2)
            {
                int s_n0 = (head + 6) % 8;
                int s_n1 = (head + 7) % 8;
                sortRun7(vop, src + (size_t)std::min(y + 3, height - 1) * sstep, j, cn, ring[s_n0], nlanes);
                sortRun7(vop, src + (size_t)std::min(y + 4, height - 1) * sstep, j, cn, ring[s_n1], nlanes);
                const T* runs[8];
                for (int r = 0; r < 8; r++) runs[r] = ring[(head + r) % 8];
                medJoint2Run7(vop, runs, nlanes, dst + (size_t)y * dstep + j, dst + (size_t)(y + 1) * dstep + j);
                head = (head + 2) % 8;
            }
            if (y < y_end)
            {
                int s_n0 = (head + 6) % 8;
                sortRun7(vop, src + (size_t)std::min(y + 3, height - 1) * sstep, j, cn, ring[s_n0], nlanes);
                const T* runs[7];
                for (int r = 0; r < 7; r++) runs[r] = ring[(head + r) % 8];
                vop.store(dst + (size_t)y * dstep + j, med2dRun7(vop, runs, nlanes));
            }
            if (j == j_end - nlanes) break;
        }
    }
}

#endif

template<class Op, class VecOp>
static void
medianBlur_SortNet( const Mat& _src, Mat& _dst, int m )
{
    CV_INSTRUMENT_REGION();

    typedef typename Op::value_type T;
    typedef typename Op::arg_type WT;
    typedef typename VecOp::arg_type VT;

    const T* src = _src.ptr<T>();
    T* dst = _dst.ptr<T>();
    int sstep = (int)(_src.step/sizeof(T));
    int dstep = (int)(_dst.step/sizeof(T));
    Size size = _dst.size();
    int i, j, k, cn = _src.channels();
    Op op;
    VecOp vop;

    if( m == 3 )
    {
        if( size.width == 1 || size.height == 1 )
        {
            int len = size.width + size.height - 1;
            int sdelta = size.height == 1 ? cn : sstep;
            int sdelta0 = size.height == 1 ? 0 : sstep - cn;
            int ddelta = size.height == 1 ? cn : dstep;

            for( i = 0; i < len; i++, src += sdelta0, dst += ddelta )
                for( j = 0; j < cn; j++, src++ )
                {
                    WT p0 = src[i > 0 ? -sdelta : 0];
                    WT p1 = src[0];
                    WT p2 = src[i < len - 1 ? sdelta : 0];

                    op(p0, p1); op(p1, p2); op(p0, p1);
                    dst[j] = (T)p1;
                }
            return;
        }

        size.width *= cn;
        for( i = 0; i < size.height; i++, dst += dstep )
        {
            const T* row0 = src + (size_t)std::max(i - 1, 0)*sstep;
            const T* row1 = src + (size_t)i*sstep;
            const T* row2 = src + (size_t)std::min(i + 1, size.height-1)*sstep;
            int limit = cn;

            for(j = 0;; )
            {
                for( ; j < limit; j++ )
                {
                    int j0 = j >= cn ? j - cn : j;
                    int j2 = j < size.width - cn ? j + cn : j;
                    WT p0 = row0[j0], p1 = row0[j], p2 = row0[j2];
                    WT p3 = row1[j0], p4 = row1[j], p5 = row1[j2];
                    WT p6 = row2[j0], p7 = row2[j], p8 = row2[j2];

                    op(p0, p7); op(p1, p2); op(p3, p5); op(p4, p8);
                    op(p0, p2); op(p1, p5); op(p3, p8); op(p4, p7);
                    op.maxOnly(p0, p3); op.maxOnly(p1, p4); op.minOnly(p2, p8); op.minOnly(p5, p7);
                    op(p3, p4); op(p5, p6); op(p2, p5); op.minOnly(p4, p6);
                    op.maxOnly(p2, p3); op.minOnly(p4, p5); op.maxOnly(p3, p4);
                    dst[j] = (T)p4;
                }

                if( limit == size.width )
                    break;

#if (CV_SIMD || CV_SIMD_SCALABLE)
                int nlanes = VTraits<typename VecOp::arg_type>::vlanes();
#else
                int nlanes = 1;
#endif
                for (; j < size.width - cn; j += nlanes)
                {
                    //handling tail in vectorized path itself
                    if ( j > size.width - cn - nlanes ) {
                        if (j == cn || src == dst) {
                            break;
                        }
                        j = size.width - cn - nlanes;
                    }

                    VT p0 = vop.load(row0+j-cn), p1 = vop.load(row0+j), p2 = vop.load(row0+j+cn);
                    VT p3 = vop.load(row1+j-cn), p4 = vop.load(row1+j), p5 = vop.load(row1+j+cn);
                    VT p6 = vop.load(row2+j-cn), p7 = vop.load(row2+j), p8 = vop.load(row2+j+cn);

                    vop(p0, p7); vop(p1, p2); vop(p3, p5); vop(p4, p8);
                    vop(p0, p2); vop(p1, p5); vop(p3, p8); vop(p4, p7);
                    vop.maxOnly(p0, p3); vop.maxOnly(p1, p4); vop.minOnly(p2, p8); vop.minOnly(p5, p7);
                    vop(p3, p4); vop(p5, p6); vop(p2, p5); vop.minOnly(p4, p6);
                    vop.maxOnly(p2, p3); vop.minOnly(p4, p5); vop.maxOnly(p3, p4);
                    vop.store(dst+j, p4);

                }

                limit = size.width;
            }
        }
    }
    else if( m == 5 )
    {
        if( size.width == 1 || size.height == 1 )
        {
            int len = size.width + size.height - 1;
            int sdelta = size.height == 1 ? cn : sstep;
            int sdelta0 = size.height == 1 ? 0 : sstep - cn;
            int ddelta = size.height == 1 ? cn : dstep;

            for( i = 0; i < len; i++, src += sdelta0, dst += ddelta )
                for( j = 0; j < cn; j++, src++ )
                {
                    int i1 = i > 0 ? -sdelta : 0;
                    int i0 = i > 1 ? -sdelta*2 : i1;
                    int i3 = i < len-1 ? sdelta : 0;
                    int i4 = i < len-2 ? sdelta*2 : i3;
                    WT p0 = src[i0], p1 = src[i1], p2 = src[0], p3 = src[i3], p4 = src[i4];

                    op(p0, p1); op(p2, p3); op.maxOnly(p0, p2); op.minOnly(p1, p3);
                    op(p2, p4); op.maxOnly(p1, p2); op.minOnly(p2, p4);
                    dst[j] = (T)p2;
                }
            return;
        }

        size.width *= cn;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const int nlanes5 = VTraits<typename VecOp::arg_type>::vlanes();
        const bool use_joint5 = (src != dst) && (size.width - cn * 4 >= nlanes5);
        if (use_joint5)
            medianBlur_Joint2_SIMD_5<VecOp>(src, sstep, dst, dstep, size.width, size.height, cn);
#else
        const bool use_joint5 = false;
#endif
        for( i = 0; i < size.height; i++, dst += dstep )
        {
            const T* row[5];
            row[0] = src + (size_t)std::max(i - 2, 0)*sstep;
            row[1] = src + (size_t)std::max(i - 1, 0)*sstep;
            row[2] = src + (size_t)i*sstep;
            row[3] = src + (size_t)std::min(i + 1, size.height-1)*sstep;
            row[4] = src + (size_t)std::min(i + 2, size.height-1)*sstep;
            int limit = use_joint5 ? std::min(cn*2, size.width) : size.width;

            for(j = 0;; )
            {
                for( ; j < limit; j++ )
                {
                    WT p[25];
                    int j1 = j >= cn ? j - cn : j;
                    int j0 = j >= cn*2 ? j - cn*2 : j1;
                    int j3 = j < size.width - cn ? j + cn : j;
                    int j4 = j < size.width - cn*2 ? j + cn*2 : j3;
                    for( k = 0; k < 5; k++ )
                    {
                        const T* rowk = row[k];
                        p[k*5] = rowk[j0]; p[k*5+1] = rowk[j1];
                        p[k*5+2] = rowk[j]; p[k*5+3] = rowk[j3];
                        p[k*5+4] = rowk[j4];
                    }

                    // Optimal 85-comparator (146 min/max op) median-25 network, register-scheduled
                    op(p[2], p[3]); op(p[4], p[5]); op(p[10], p[11]); op(p[0], p[1]);
                    op(p[0], p[2]); op(p[1], p[3]); op(p[22], p[23]); op(p[8], p[9]);
                    op(p[9], p[11]); op(p[8], p[10]); op(p[6], p[7]); op(p[4], p[6]);
                    op(p[0], p[4]); op(p[5], p[7]); op(p[3], p[7]); op(p[2], p[6]);
                    op(p[1], p[5]); op(p[14], p[15]); op(p[12], p[13]); op(p[13], p[15]);
                    op(p[11], p[15]); op.minOnly(p[7], p[15]); op(p[12], p[14]); op(p[10], p[14]);
                    op(p[3], p[11]); op(p[6], p[14]); op(p[9], p[13]); op(p[1], p[9]);
                    op(p[8], p[12]); op.maxOnly(p[0], p[8]); op(p[2], p[10]); op(p[4], p[12]);
                    op(p[5], p[13]); op(p[20], p[21]); op(p[21], p[23]); op(p[20], p[22]);
                    op(p[16], p[17]); op(p[18], p[19]); op(p[16], p[18]); op(p[16], p[20]);
                    op.maxOnly(p[8], p[16]); op(p[12], p[20]); op.maxOnly(p[1], p[12]); op(p[17], p[19]);
                    op(p[19], p[23]); op.minOnly(p[7], p[23]); op(p[17], p[21]); op(p[9], p[17]);
                    op.maxOnly(p[2], p[9]); op(p[18], p[22]); op(p[3], p[19]); op.minOnly(p[14], p[19]);
                    op(p[10], p[18]); op.maxOnly(p[4], p[10]); op(p[5], p[21]); op.minOnly(p[11], p[21]);
                    op(p[3], p[5]); op(p[6], p[22]); op.minOnly(p[13], p[22]); op(p[11], p[13]);
                    op.minOnly(p[7], p[13]); op(p[18], p[20]); op(p[9], p[10]); op(p[10], p[12]);
                    op.maxOnly(p[10], p[16]); op.maxOnly(p[9], p[16]); op(p[11], p[14]); op(p[5], p[11]);
                    op.maxOnly(p[5], p[16]); op.minOnly(p[11], p[20]); op(p[12], p[18]); op.minOnly(p[14], p[18]);
                    op.minOnly(p[7], p[14]); op.maxOnly(p[3], p[12]); op(p[7], p[16]); op(p[6], p[12]);
                    op(p[11], p[17]); op.minOnly(p[12], p[17]); op(p[11], p[24]); op.maxOnly(p[7], p[11]);
                    op.maxOnly(p[6], p[11]); op.minOnly(p[16], p[24]); op(p[12], p[16]); op.maxOnly(p[11], p[12]);
                    op.minOnly(p[12], p[16]);
                    dst[j] = (T)p[12];
                }

                if( limit == size.width )
                    break;

                j = size.width - cn*2;
                limit = size.width;
            }
        }
    }
    else if( m == 7 )
    {
        if( size.width == 1 || size.height == 1 )
        {
            int len = size.width + size.height - 1;
            int sdelta = size.height == 1 ? cn : sstep;
            int sdelta0 = size.height == 1 ? 0 : sstep - cn;
            int ddelta = size.height == 1 ? cn : dstep;

            for( i = 0; i < len; i++, src += sdelta0, dst += ddelta )
                for( j = 0; j < cn; j++, src++ )
                {
                    int i2 = i > 0 ? -sdelta : 0;
                    int i1 = i > 1 ? -sdelta*2 : i2;
                    int i0 = i > 2 ? -sdelta*3 : i1;
                    int i4 = i < len-1 ? sdelta : 0;
                    int i5 = i < len-2 ? sdelta*2 : i4;
                    int i6 = i < len-3 ? sdelta*3 : i5;
                    WT p[7] = { src[i0], src[i1], src[i2], src[0], src[i4], src[i5], src[i6] };
                    op(p[0], p[6]); op(p[1], p[2]); op(p[0], p[2]); op(p[3], p[4]);
                    op(p[1], p[4]); op.maxOnly(p[0], p[1]); op.minOnly(p[4], p[6]); op(p[3], p[5]);
                    op.minOnly(p[2], p[5]); op.maxOnly(p[1], p[3]); op(p[2], p[4]); op.minOnly(p[3], p[4]);
                    op.maxOnly(p[2], p[3]);
                    dst[j] = (T)p[3];
                }
            return;
        }

        size.width *= cn;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const int nlanes7 = VTraits<typename VecOp::arg_type>::vlanes();
        const bool use_joint7 = (src != dst) && (size.width - cn * 6 >= nlanes7);
        if (use_joint7)
            medianBlur_Joint2_SIMD_7<VecOp>(src, sstep, dst, dstep, size.width, size.height, cn);
#else
        const bool use_joint7 = false;
#endif
        for( i = 0; i < size.height; i++, dst += dstep )
        {
            const T* row[7];
            row[0] = src + (size_t)std::max(i - 3, 0)*sstep;
            row[1] = src + (size_t)std::max(i - 2, 0)*sstep;
            row[2] = src + (size_t)std::max(i - 1, 0)*sstep;
            row[3] = src + (size_t)i*sstep;
            row[4] = src + (size_t)std::min(i + 1, size.height-1)*sstep;
            row[5] = src + (size_t)std::min(i + 2, size.height-1)*sstep;
            row[6] = src + (size_t)std::min(i + 3, size.height-1)*sstep;
            int limit = use_joint7 ? std::min(cn*3, size.width) : size.width;

            for(j = 0;; )
            {
                for( ; j < limit; j++ )
                {
                    WT p[49];
                    int j2 = j >= cn ? j - cn : j;
                    int j1 = j >= cn*2 ? j - cn*2 : j2;
                    int j0 = j >= cn*3 ? j - cn*3 : j1;
                    int j4 = j < size.width - cn ? j + cn : j;
                    int j5 = j < size.width - cn*2 ? j + cn*2 : j4;
                    int j6 = j < size.width - cn*3 ? j + cn*3 : j5;
                    for( k = 0; k < 7; k++ )
                    {
                        const T* rowk = row[k];
                        p[k*7] = rowk[j0]; p[k*7+1] = rowk[j1]; p[k*7+2] = rowk[j2];
                        p[k*7+3] = rowk[j];
                        p[k*7+4] = rowk[j4]; p[k*7+5] = rowk[j5]; p[k*7+6] = rowk[j6];
                    }

                    // Verified 229-comparator (410 min/max op) median-49 network, register-scheduled
                    op(p[0], p[1]); op(p[46], p[47]); op(p[2], p[3]); op(p[0], p[2]);
                    op(p[1], p[3]); op(p[4], p[5]); op(p[8], p[9]); op(p[38], p[39]);
                    op(p[42], p[43]); op(p[44], p[45]); op(p[45], p[47]); op(p[44], p[46]);
                    op(p[6], p[7]); op(p[4], p[6]); op(p[0], p[4]); op(p[2], p[6]);
                    op(p[5], p[7]); op(p[1], p[5]); op(p[3], p[7]); op(p[10], p[11]);
                    op(p[8], p[10]); op(p[9], p[11]); op(p[12], p[13]); op(p[34], p[35]);
                    op(p[36], p[37]); op(p[37], p[39]); op(p[36], p[38]); op(p[40], p[41]);
                    op(p[41], p[43]); op(p[43], p[47]); op(p[41], p[45]); op(p[40], p[42]);
                    op(p[42], p[46]); op(p[40], p[44]); op(p[16], p[17]); op(p[30], p[31]);
                    op(p[14], p[15]); op(p[12], p[14]); op(p[8], p[12]); op(p[0], p[8]);
                    op(p[4], p[12]); op(p[10], p[14]); op(p[2], p[10]); op(p[6], p[14]);
                    op(p[13], p[15]); op(p[9], p[13]); op(p[1], p[9]); op(p[11], p[15]);
                    op(p[3], p[11]); op(p[5], p[13]); op(p[7], p[15]); op(p[18], p[19]);
                    op(p[16], p[18]); op(p[17], p[19]); op(p[28], p[29]); op(p[29], p[31]);
                    op(p[28], p[30]); op(p[32], p[33]); op(p[33], p[35]); op(p[35], p[39]);
                    op(p[39], p[47]); op(p[7], p[39]); op(p[35], p[43]); op(p[11], p[43]);
                    op(p[3], p[35]); op(p[33], p[37]); op(p[37], p[45]); op(p[13], p[45]);
                    op(p[33], p[41]); op(p[1], p[33]); op(p[9], p[41]); op(p[5], p[37]);
                    op(p[32], p[34]); op(p[34], p[38]); op(p[38], p[46]); op(p[14], p[46]);
                    op(p[6], p[38]); op(p[32], p[36]); op(p[36], p[44]); op(p[4], p[36]);
                    op(p[12], p[44]); op(p[34], p[42]); op(p[2], p[34]); op(p[10], p[42]);
                    op(p[32], p[40]); op(p[8], p[40]); op(p[22], p[23]); op(p[24], p[25]);
                    op(p[20], p[21]); op(p[20], p[22]); op(p[16], p[20]); op(p[18], p[22]);
                    op(p[21], p[23]); op(p[17], p[21]); op(p[19], p[23]); op(p[26], p[27]);
                    op(p[25], p[27]); op(p[27], p[31]); op(p[23], p[31]); op(p[23], p[35]);
                    op(p[25], p[29]); op(p[21], p[29]); op(p[29], p[44]); op.minOnly(p[35], p[44]);
                    op(p[23], p[29]); op(p[17], p[25]); op(p[9], p[17]); op.maxOnly(p[9], p[32]);
                    op(p[19], p[27]); op(p[27], p[41]); op.minOnly(p[41], p[47]); op(p[19], p[21]);
                    op(p[21], p[36]); op(p[13], p[36]); op(p[19], p[40]); op.maxOnly(p[4], p[19]);
                    op(p[24], p[26]); op(p[26], p[30]); op(p[18], p[26]); op(p[3], p[18]);
                    op(p[22], p[30]); op(p[30], p[38]); op.minOnly(p[15], p[38]); op.minOnly(p[15], p[41]);
                    op(p[22], p[40]); op(p[37], p[40]); op.minOnly(p[31], p[40]); op.minOnly(p[31], p[46]);
                    op(p[5], p[22]); op.maxOnly(p[2], p[5]); op(p[27], p[30]); op(p[14], p[30]);
                    op.minOnly(p[30], p[35]); op(p[14], p[22]); op(p[24], p[28]); op(p[16], p[24]);
                    op(p[12], p[24]); op.maxOnly(p[3], p[12]); op(p[18], p[24]); op(p[18], p[21]);
                    op.maxOnly(p[8], p[18]); op(p[24], p[27]); op(p[20], p[28]); op(p[6], p[20]);
                    op.maxOnly(p[0], p[6]); op.maxOnly(p[6], p[32]); op(p[17], p[20]); op(p[17], p[33]);
                    op.maxOnly(p[12], p[17]); op(p[26], p[28]); op(p[11], p[26]); op(p[11], p[34]);
                    op.maxOnly(p[11], p[18]); op(p[14], p[34]); op(p[7], p[28]); op.minOnly(p[28], p[43]);
                    op(p[7], p[25]); op(p[7], p[10]); op.maxOnly(p[7], p[16]); op.maxOnly(p[1], p[16]);
                    op(p[10], p[21]); op(p[10], p[24]); op(p[26], p[29]); op.minOnly(p[29], p[39]);
                    op.minOnly(p[29], p[36]); op(p[26], p[37]); op(p[26], p[34]); op(p[25], p[42]);
                    op.minOnly(p[42], p[45]); op(p[27], p[42]); op.minOnly(p[30], p[42]); op(p[25], p[33]);
                    op(p[13], p[33]); op(p[27], p[33]); op.minOnly(p[31], p[33]); op(p[27], p[34]);
                    op(p[13], p[21]); op(p[21], p[31]); op(p[21], p[27]); op(p[22], p[28]);
                    op.minOnly(p[28], p[29]); op(p[22], p[30]); op.minOnly(p[15], p[30]); op(p[19], p[25]);
                    op.maxOnly(p[18], p[19]); op(p[19], p[24]); op(p[20], p[23]); op(p[5], p[20]);
                    op.maxOnly(p[5], p[17]); op(p[23], p[37]); op.minOnly(p[27], p[37]); op(p[14], p[20]);
                    op.maxOnly(p[14], p[16]); op(p[17], p[25]); op.maxOnly(p[17], p[32]); op(p[13], p[20]);
                    op.maxOnly(p[13], p[19]); op(p[16], p[26]); op.maxOnly(p[16], p[19]); op(p[22], p[27]);
                    op(p[24], p[32]); op.maxOnly(p[19], p[24]); op(p[23], p[28]); op.minOnly(p[28], p[34]);
                    op.minOnly(p[28], p[31]); op(p[15], p[23]); op.minOnly(p[23], p[28]); op(p[15], p[21]);
                    op(p[21], p[23]); op(p[20], p[26]); op.maxOnly(p[10], p[20]); op(p[26], p[32]);
                    op.minOnly(p[27], p[32]); op.minOnly(p[23], p[27]); op(p[20], p[25]); op.maxOnly(p[15], p[20]);
                    op(p[21], p[25]); op(p[24], p[26]); op.maxOnly(p[20], p[24]); op(p[22], p[26]);
                    op.maxOnly(p[21], p[22]); op.minOnly(p[25], p[26]); op(p[22], p[23]); op(p[24], p[25]);
                    op.maxOnly(p[22], p[24]); op.minOnly(p[23], p[25]); op(p[23], p[24]); op.minOnly(p[24], p[48]);
                    op.maxOnly(p[23], p[24]);
                    dst[j] = (T)p[24];
                }

                if( limit == size.width )
                    break;

                j = size.width - cn*3;
                limit = size.width;
            }
        }
    }
}

} // namespace anon

void medianBlur(const Mat& src0, /*const*/ Mat& dst, int ksize)
{
    CV_INSTRUMENT_REGION();

    bool useSortNet = ksize == 3 || ((ksize == 5 || ksize == 7)
#if !((CV_SIMD || CV_SIMD_SCALABLE))
            && ( src0.depth() > CV_8U || src0.channels() == 2 || src0.channels() > 4 )
#endif
        );

    Mat src;
    if( useSortNet )
    {
        if( dst.data != src0.data )
            src = src0;
        else
            src0.copyTo(src);

        if( src.depth() == CV_8U )
            medianBlur_SortNet<MinMax8u, MinMaxVec8u>( src, dst, ksize );
        else if( src.depth() == CV_16U )
            medianBlur_SortNet<MinMax16u, MinMaxVec16u>( src, dst, ksize );
        else if( src.depth() == CV_16S )
            medianBlur_SortNet<MinMax16s, MinMaxVec16s>( src, dst, ksize );
        else if( src.depth() == CV_32F )
            medianBlur_SortNet<MinMax32f, MinMaxVec32f>( src, dst, ksize );
        else
            CV_Error(cv::Error::StsUnsupportedFormat, "");

        return;
    }
    else
    {
        // TODO AVX guard (external call)
        cv::copyMakeBorder( src0, src, 0, 0, ksize/2, ksize/2, BORDER_REPLICATE|BORDER_ISOLATED);

        int cn = src0.channels();
        CV_Assert( src.depth() == CV_8U && (cn == 1 || cn == 3 || cn == 4) );

        double img_size_mp = (double)(src0.total())/(1 << 20);

        // Overflow safety check for 16-bit buckets: ksize > 255 causes k*255 > 65535
        const bool o1_unsafe = (ksize > 255);

        if( o1_unsafe || ksize <= 3 + (img_size_mp < 1 ? 12 : img_size_mp < 4 ? 6 : 2)*
            ((CV_SIMD || CV_SIMD_SCALABLE) ? 1 : 3))
            medianBlur_8u_Om( src, dst, ksize );
        else
            medianBlur_8u_O1( src, dst, ksize );
    }
}

#endif
CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace
