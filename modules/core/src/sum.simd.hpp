// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html


#include "precomp.hpp"
#include "stat.hpp"

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

SumFunc getSumFunc(int depth);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

template <typename T, typename ST>
struct Sum_SIMD
{
    int operator () (const T *, const uchar *, ST *, int, int) const
    {
        return 0;
    }
};

#if (CV_SIMD || CV_SIMD_SCALABLE)

template <>
struct Sum_SIMD<uchar, int>
{
    int operator () (const uchar * src0, const uchar * mask, int * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 3 && cn != 4))
            return 0;
        if (cn == 3)
        {
            int p = 0;
            v_uint32 v_sum0 = vx_setzero_u32();
            v_uint32 v_sum1 = vx_setzero_u32();
            v_uint32 v_sum2 = vx_setzero_u32();
            int len0 = len & -VTraits<v_uint8>::vlanes();
            while (p < len0)
            {
                const int ptmp = min(p + 256 * VTraits<v_uint16>::vlanes(), len0);
                v_uint16 v_s0 = vx_setzero_u16();
                v_uint16 v_s1 = vx_setzero_u16();
                v_uint16 v_s2 = vx_setzero_u16();
                for (; p < ptmp; p += VTraits<v_uint8>::vlanes())
                {
                    v_uint8 a, b, c;
                    v_load_deinterleave(src0 + p * 3, a, b, c);
                    v_uint16 al, ah, bl, bh, cl, ch;
                    v_expand(a, al, ah);
                    v_expand(b, bl, bh);
                    v_expand(c, cl, ch);
                    v_s0 = v_add(v_s0, v_add(al, ah));
                    v_s1 = v_add(v_s1, v_add(bl, bh));
                    v_s2 = v_add(v_s2, v_add(cl, ch));
                }
                v_uint32 h0, h1;
                v_expand(v_s0, h0, h1); v_sum0 = v_add(v_sum0, v_add(h0, h1));
                v_expand(v_s1, h0, h1); v_sum1 = v_add(v_sum1, v_add(h0, h1));
                v_expand(v_s2, h0, h1); v_sum2 = v_add(v_sum2, v_add(h0, h1));
            }
            dst[0] += (int)v_reduce_sum(v_sum0);
            dst[1] += (int)v_reduce_sum(v_sum1);
            dst[2] += (int)v_reduce_sum(v_sum2);
            v_cleanup();
            return p;
        }
        len *= cn;

        int x = 0;
        v_uint32 v_sum = vx_setzero_u32();

        int len0 = len & -VTraits<v_uint8>::vlanes();
        while (x < len0)
        {
            const int len_tmp = min(x + 256*VTraits<v_uint16>::vlanes(), len0);
            v_uint16 v_sum16 = vx_setzero_u16();
            for (; x < len_tmp; x += VTraits<v_uint8>::vlanes())
            {
                v_uint16 v_src0, v_src1;
                v_expand(vx_load(src0 + x), v_src0, v_src1);
                v_sum16 = v_add(v_sum16, v_add(v_src0, v_src1));
            }
            v_uint32 v_half0, v_half1;
            v_expand(v_sum16, v_half0, v_half1);
            v_sum = v_add(v_sum, v_add(v_half0, v_half1));
        }
        if (x <= len - VTraits<v_uint16>::vlanes())
        {
            v_uint32 v_half0, v_half1;
            v_expand(vx_load_expand(src0 + x), v_half0, v_half1);
            v_sum = v_add(v_sum, v_add(v_half0, v_half1));
            x += VTraits<v_uint16>::vlanes();
        }
        if (x <= len - VTraits<v_uint32>::vlanes())
        {
            v_sum = v_add(v_sum, vx_load_expand_q(src0 + x));
            x += VTraits<v_uint32>::vlanes();
        }

        if (cn == 1)
            *dst += v_reduce_sum(v_sum);
        else
        {
            uint32_t CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_uint32>::max_nlanes];
            v_store_aligned(ar, v_sum);
            for (int i = 0; i < VTraits<v_uint32>::vlanes(); ++i)
                dst[i % cn] += ar[i];
        }
        v_cleanup();

        return x / cn;
    }
};

template <>
struct Sum_SIMD<schar, int>
{
    int operator () (const schar * src0, const uchar * mask, int * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 3 && cn != 4))
            return 0;
        if (cn == 3)
        {
            int p = 0;
            v_int32 v_sum0 = vx_setzero_s32();
            v_int32 v_sum1 = vx_setzero_s32();
            v_int32 v_sum2 = vx_setzero_s32();
            int len0 = len & -VTraits<v_int8>::vlanes();
            while (p < len0)
            {
                const int ptmp = min(p + 256 * VTraits<v_int16>::vlanes(), len0);
                v_int16 v_s0 = vx_setzero_s16();
                v_int16 v_s1 = vx_setzero_s16();
                v_int16 v_s2 = vx_setzero_s16();
                for (; p < ptmp; p += VTraits<v_int8>::vlanes())
                {
                    v_int8 a, b, c;
                    v_load_deinterleave(src0 + p * 3, a, b, c);
                    v_int16 al, ah, bl, bh, cl, ch;
                    v_expand(a, al, ah);
                    v_expand(b, bl, bh);
                    v_expand(c, cl, ch);
                    v_s0 = v_add(v_s0, v_add(al, ah));
                    v_s1 = v_add(v_s1, v_add(bl, bh));
                    v_s2 = v_add(v_s2, v_add(cl, ch));
                }
                v_int32 h0, h1;
                v_expand(v_s0, h0, h1); v_sum0 = v_add(v_sum0, v_add(h0, h1));
                v_expand(v_s1, h0, h1); v_sum1 = v_add(v_sum1, v_add(h0, h1));
                v_expand(v_s2, h0, h1); v_sum2 = v_add(v_sum2, v_add(h0, h1));
            }
            dst[0] += v_reduce_sum(v_sum0);
            dst[1] += v_reduce_sum(v_sum1);
            dst[2] += v_reduce_sum(v_sum2);
            v_cleanup();
            return p;
        }
        len *= cn;

        int x = 0;
        v_int32 v_sum = vx_setzero_s32();

        int len0 = len & -VTraits<v_int8>::vlanes();
        while (x < len0)
        {
            const int len_tmp = min(x + 256*VTraits<v_int16>::vlanes(), len0);
            v_int16 v_sum16 = vx_setzero_s16();
            for (; x < len_tmp; x += VTraits<v_int8>::vlanes())
            {
                v_int16 v_src0, v_src1;
                v_expand(vx_load(src0 + x), v_src0, v_src1);
                v_sum16 = v_add(v_sum16, v_add(v_src0, v_src1));
            }
            v_int32 v_half0, v_half1;
            v_expand(v_sum16, v_half0, v_half1);
            v_sum = v_add(v_sum, v_add(v_half0, v_half1));
        }
        if (x <= len - VTraits<v_int16>::vlanes())
        {
            v_int32 v_half0, v_half1;
            v_expand(vx_load_expand(src0 + x), v_half0, v_half1);
            v_sum = v_add(v_sum, v_add(v_half0, v_half1));
            x += VTraits<v_int16>::vlanes();
        }
        if (x <= len - VTraits<v_int32>::vlanes())
        {
            v_sum = v_add(v_sum, vx_load_expand_q(src0 + x));
            x += VTraits<v_int32>::vlanes();
        }

        if (cn == 1)
            *dst += v_reduce_sum(v_sum);
        else
        {
            int32_t CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_int32>::max_nlanes];
            v_store_aligned(ar, v_sum);
            for (int i = 0; i < VTraits<v_int32>::vlanes(); ++i)
                dst[i % cn] += ar[i];
        }
        v_cleanup();

        return x / cn;
    }
};

template <>
struct Sum_SIMD<ushort, int>
{
    int operator () (const ushort * src0, const uchar * mask, int * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 3 && cn != 4))
            return 0;
        if (cn == 3)
        {
            int p = 0;
            v_uint32 v_sum0 = vx_setzero_u32();
            v_uint32 v_sum1 = vx_setzero_u32();
            v_uint32 v_sum2 = vx_setzero_u32();
            for (; p <= len - VTraits<v_uint16>::vlanes(); p += VTraits<v_uint16>::vlanes())
            {
                v_uint16 a, b, c;
                v_load_deinterleave(src0 + p * 3, a, b, c);
                v_uint32 al, ah, bl, bh, cl, ch;
                v_expand(a, al, ah);
                v_expand(b, bl, bh);
                v_expand(c, cl, ch);
                v_sum0 = v_add(v_sum0, v_add(al, ah));
                v_sum1 = v_add(v_sum1, v_add(bl, bh));
                v_sum2 = v_add(v_sum2, v_add(cl, ch));
            }
            dst[0] += (int)v_reduce_sum(v_sum0);
            dst[1] += (int)v_reduce_sum(v_sum1);
            dst[2] += (int)v_reduce_sum(v_sum2);
            v_cleanup();
            return p;
        }
        len *= cn;

        int x = 0;
        v_uint32 v_sum = vx_setzero_u32();

        for (; x <= len - VTraits<v_uint16>::vlanes(); x += VTraits<v_uint16>::vlanes())
        {
            v_uint32 v_src0, v_src1;
            v_expand(vx_load(src0 + x), v_src0, v_src1);
            v_sum = v_add(v_sum, v_add(v_src0, v_src1));
        }
        if (x <= len - VTraits<v_uint32>::vlanes())
        {
            v_sum = v_add(v_sum, vx_load_expand(src0 + x));
            x += VTraits<v_uint32>::vlanes();
        }

        if (cn == 1)
            *dst += v_reduce_sum(v_sum);
        else
        {
            uint32_t CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_uint32>::max_nlanes];
            v_store_aligned(ar, v_sum);
            for (int i = 0; i < VTraits<v_uint32>::vlanes(); ++i)
                dst[i % cn] += ar[i];
        }
        v_cleanup();

        return x / cn;
    }
};

template <>
struct Sum_SIMD<short, int>
{
    int operator () (const short * src0, const uchar * mask, int * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 3 && cn != 4))
            return 0;
        if (cn == 3)
        {
            int p = 0;
            v_int32 v_sum0 = vx_setzero_s32();
            v_int32 v_sum1 = vx_setzero_s32();
            v_int32 v_sum2 = vx_setzero_s32();
            for (; p <= len - VTraits<v_int16>::vlanes(); p += VTraits<v_int16>::vlanes())
            {
                v_int16 a, b, c;
                v_load_deinterleave(src0 + p * 3, a, b, c);
                v_int32 al, ah, bl, bh, cl, ch;
                v_expand(a, al, ah);
                v_expand(b, bl, bh);
                v_expand(c, cl, ch);
                v_sum0 = v_add(v_sum0, v_add(al, ah));
                v_sum1 = v_add(v_sum1, v_add(bl, bh));
                v_sum2 = v_add(v_sum2, v_add(cl, ch));
            }
            dst[0] += v_reduce_sum(v_sum0);
            dst[1] += v_reduce_sum(v_sum1);
            dst[2] += v_reduce_sum(v_sum2);
            v_cleanup();
            return p;
        }
        len *= cn;

        int x = 0;
        v_int32 v_sum = vx_setzero_s32();

        for (; x <= len - VTraits<v_int16>::vlanes(); x += VTraits<v_int16>::vlanes())
        {
            v_int32 v_src0, v_src1;
            v_expand(vx_load(src0 + x), v_src0, v_src1);
            v_sum = v_add(v_sum, v_add(v_src0, v_src1));
        }
        if (x <= len - VTraits<v_int32>::vlanes())
        {
            v_sum = v_add(v_sum, vx_load_expand(src0 + x));
            x += VTraits<v_int32>::vlanes();
        }

        if (cn == 1)
            *dst += v_reduce_sum(v_sum);
        else
        {
            int32_t CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_int32>::max_nlanes];
            v_store_aligned(ar, v_sum);
            for (int i = 0; i < VTraits<v_int32>::vlanes(); ++i)
                dst[i % cn] += ar[i];
        }
        v_cleanup();

        return x / cn;
    }
};

#if (CV_SIMD_64F || CV_SIMD_SCALABLE_64F)
template <>
struct Sum_SIMD<int, double>
{
    int operator () (const int * src0, const uchar * mask, double * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 4))
            return 0;
        len *= cn;

        int x = 0;
        v_float64 v_sum0 = vx_setzero_f64();
        v_float64 v_sum1 = vx_setzero_f64();

        for (; x <= len - 2 * VTraits<v_int32>::vlanes(); x += 2 * VTraits<v_int32>::vlanes())
        {
            v_int32 v_src0 = vx_load(src0 + x);
            v_int32 v_src1 = vx_load(src0 + x + VTraits<v_int32>::vlanes());
            v_sum0 = v_add(v_sum0, v_add(v_cvt_f64(v_src0), v_cvt_f64(v_src1)));
            v_sum1 = v_add(v_sum1, v_add(v_cvt_f64_high(v_src0), v_cvt_f64_high(v_src1)));
        }

#if CV_SIMD256 || CV_SIMD512
        double CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_float64>::max_nlanes];
        v_store_aligned(ar, v_add(v_sum0, v_sum1));
        for (int i = 0; i < VTraits<v_float64>::vlanes(); ++i)
            dst[i % cn] += ar[i];
#else
        double CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[2 * VTraits<v_float64>::max_nlanes];
        v_store_aligned(ar, v_sum0);
        v_store_aligned(ar + VTraits<v_float64>::vlanes(), v_sum1);
        for (int i = 0; i < 2 * VTraits<v_float64>::vlanes(); ++i)
            dst[i % cn] += ar[i];
#endif
        v_cleanup();

        return x / cn;
    }
};

template <>
struct Sum_SIMD<float, double>
{
    int operator () (const float * src0, const uchar * mask, double * dst, int len, int cn) const
    {
        if (mask || (cn != 1 && cn != 2 && cn != 4))
            return 0;
        len *= cn;

        int x = 0;
        v_float64 v_sum0 = vx_setzero_f64();
        v_float64 v_sum1 = vx_setzero_f64();

        for (; x <= len - 2 * VTraits<v_float32>::vlanes(); x += 2 * VTraits<v_float32>::vlanes())
        {
            v_float32 v_src0 = vx_load(src0 + x);
            v_float32 v_src1 = vx_load(src0 + x + VTraits<v_float32>::vlanes());
            v_sum0 = v_add(v_sum0, v_add(v_cvt_f64(v_src0), v_cvt_f64(v_src1)));
            v_sum1 = v_add(v_sum1, v_add(v_cvt_f64_high(v_src0), v_cvt_f64_high(v_src1)));
        }

#if CV_SIMD256 || CV_SIMD512
        double CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[VTraits<v_float64>::max_nlanes];
        v_store_aligned(ar, v_add(v_sum0, v_sum1));
        for (int i = 0; i < VTraits<v_float64>::vlanes(); ++i)
            dst[i % cn] += ar[i];
#else
        double CV_DECL_ALIGNED(CV_SIMD_WIDTH) ar[2 * VTraits<v_float64>::max_nlanes];
        v_store_aligned(ar, v_sum0);
        v_store_aligned(ar + VTraits<v_float64>::vlanes(), v_sum1);
        for (int i = 0; i < 2 * VTraits<v_float64>::vlanes(); ++i)
            dst[i % cn] += ar[i];
#endif
        v_cleanup();

        return x / cn;
    }
};
#endif
#endif

template<typename T, typename ST, typename WT=T>
static int sum_(const T* src0, const uchar* mask, ST* dst, int len, int cn )
{
    const T* src = src0;
    if( !mask )
    {
        Sum_SIMD<T, ST> vop;
        int i = vop(src0, mask, dst, len, cn), k = cn % 4;
        src += i * cn;

        if( k == 1 )
        {
            ST s0 = dst[0];

            #if CV_ENABLE_UNROLLED
            for(; i <= len - 4; i += 4, src += cn*4 )
                s0 += (WT)src[0] + (WT)src[cn] + (WT)src[cn*2] + (WT)src[cn*3];
            #endif
            for( ; i < len; i++, src += cn )
                s0 += src[0];
            dst[0] = s0;
        }
        else if( k == 2 )
        {
            ST s0 = dst[0], s1 = dst[1];
            for( ; i < len; i++, src += cn )
            {
                s0 += src[0];
                s1 += src[1];
            }
            dst[0] = s0;
            dst[1] = s1;
        }
        else if( k == 3 )
        {
            ST s0 = dst[0], s1 = dst[1], s2 = dst[2];
            for( ; i < len; i++, src += cn )
            {
                s0 += src[0];
                s1 += src[1];
                s2 += src[2];
            }
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }

        for( ; k < cn; k += 4 )
        {
            src = src0 + i*cn + k;
            ST s0 = dst[k], s1 = dst[k+1], s2 = dst[k+2], s3 = dst[k+3];
            for( ; i < len; i++, src += cn )
            {
                s0 += src[0]; s1 += src[1];
                s2 += src[2]; s3 += src[3];
            }
            dst[k] = s0;
            dst[k+1] = s1;
            dst[k+2] = s2;
            dst[k+3] = s3;
        }
        return len;
    }

    int i, nzm = 0;
    if( cn == 1 )
    {
        ST s = dst[0];
        for( i = 0; i < len; i++ )
            if( mask[i] )
            {
                s += src[i];
                nzm++;
            }
        dst[0] = s;
    }
    else if( cn == 3 )
    {
        ST s0 = dst[0], s1 = dst[1], s2 = dst[2];
        for( i = 0; i < len; i++, src += 3 )
            if( mask[i] )
            {
                s0 += src[0];
                s1 += src[1];
                s2 += src[2];
                nzm++;
            }
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
    else
    {
        for( i = 0; i < len; i++, src += cn )
            if( mask[i] )
            {
                int k = 0;
                #if CV_ENABLE_UNROLLED
                for( ; k <= cn - 4; k += 4 )
                {
                    ST s0, s1;
                    s0 = dst[k] + src[k];
                    s1 = dst[k+1] + src[k+1];
                    dst[k] = s0; dst[k+1] = s1;
                    s0 = dst[k+2] + src[k+2];
                    s1 = dst[k+3] + src[k+3];
                    dst[k+2] = s0; dst[k+3] = s1;
                }
                #endif
                for( ; k < cn; k++ )
                    dst[k] += src[k];
                nzm++;
            }
    }
    return nzm;
}


static int sum8u( const uchar* src, const uchar* mask, int* dst, int len, int cn )
{
    CV_INSTRUMENT_REGION();
#if (CV_SIMD || CV_SIMD_SCALABLE)
    if (mask && cn >= 1 && cn <= 4)
    {
        int i = 0;
        const v_uint8 zero = vx_setzero_u8(), one = vx_setall_u8(1);
        v_uint32 s0 = vx_setzero_u32(), s1 = s0, s2 = s0, s3 = s0, count = s0;
        for (; i <= len - VTraits<v_uint8>::vlanes(); i += VTraits<v_uint8>::vlanes())
        {
            v_uint8 m = v_ne(vx_load(mask + i), zero);
            if (!v_check_any(m))
                continue;
            count = v_dotprod_expand(v_and(m, one), one, count);
            v_uint8 a, b, c, d = zero;
            if (cn == 1)
                a = vx_load(src + i);
            else if (cn == 2)
                v_load_deinterleave(src + i * cn, a, b);
            else if (cn == 3)
                v_load_deinterleave(src + i * cn, a, b, c);
            else
                v_load_deinterleave(src + i * cn, a, b, c, d);
            s0 = v_dotprod_expand(v_and(a, m), one, s0);
            if (cn >= 2)
                s1 = v_dotprod_expand(v_and(b, m), one, s1);
            if (cn >= 3)
                s2 = v_dotprod_expand(v_and(c, m), one, s2);
            if (cn == 4)
                s3 = v_dotprod_expand(v_and(d, m), one, s3);
        }
        // The caller limits each byte block to 2^23 pixels, so the sums fit in int.
        dst[0] += v_reduce_sum(s0);
        if (cn >= 2)
            dst[1] += v_reduce_sum(s1);
        if (cn >= 3)
            dst[2] += v_reduce_sum(s2);
        if (cn == 4)
            dst[3] += v_reduce_sum(s3);
        int nz = (int)v_reduce_sum(count);
        v_cleanup();
        return nz + sum_(src + i * cn, mask + i, dst, len - i, cn);
    }
#endif
    return sum_(src, mask, dst, len, cn);
}

static int sum8s( const schar* src, const uchar* mask, int* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_(src, mask, dst, len, cn); }

static int sum16u( const ushort* src, const uchar* mask, int* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_(src, mask, dst, len, cn); }

static int sum16s( const short* src, const uchar* mask, int* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_(src, mask, dst, len, cn); }

static int sum32s( const int* src, const uchar* mask, double* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_<int, double, int64>(src, mask, dst, len, cn); }

static int sum32f( const float* src, const uchar* mask, double* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_(src, mask, dst, len, cn); }

static int sum64f( const double* src, const uchar* mask, double* dst, int len, int cn )
{ CV_INSTRUMENT_REGION(); return sum_(src, mask, dst, len, cn); }

SumFunc getSumFunc(int depth)
{
    static SumFunc sumTab[CV_DEPTH_MAX] =
    {
        (SumFunc)GET_OPTIMIZED(sum8u), (SumFunc)sum8s,
        (SumFunc)sum16u, (SumFunc)sum16s,
        (SumFunc)sum32s,
        (SumFunc)GET_OPTIMIZED(sum32f), (SumFunc)sum64f,
        0
    };

    return sumTab[depth];
}

#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace
