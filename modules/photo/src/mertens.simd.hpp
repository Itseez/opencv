// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

#include "precomp.hpp"
#include "opencv2/core/hal/intrin.hpp"

// MergeMertens kernels, compiled once per dispatch mode.
//   mertensWeightRow_:   per-pixel weight, see below.
//   mertensConvertGray_: CV_8UC3 * (1/255) and COLOR_RGB2GRAY in one pass.
//   mertensBlendAcc_:    interleaved img * weight, stored or added into the accumulator.
// The Laplacian pyrUp step uses cv::pyrUp directly (see merge.cpp).
//
// mertensWeightRow_ fuses cv::Laplacian ksize=1 (BORDER_REFLECT_101), abs, and the weight:
//   weight = pow(|lap|, wcon) * pow(saturation, wsat) * pow(well-exposedness, wexp) + 1e-12.
// grayUp/grayMid/grayDn are the three gray rows; the caller reflects the vertical border.
// Horizontal borders are applied here. Saturation is applied only for 3-channel images.
// The default (wcon, wsat, wexp) == (1, 1, 0) needs no special case: mertensPow
// returns x for exponent 1 and 1 for exponent 0, and the exposure exp is skipped.

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void mertensWeightRow_(const float* grayUp, const float* grayMid, const float* grayDn,
                       const float* src, float* dst, int cols, int channels,
                       float wcon, float wsat, float wexp, float* sum);
void mertensConvertGray_(const uchar* src, size_t srcStep, float* img, size_t imgStep,
                         float* gray, size_t grayStep, int rows, int cols);
void mertensBlendAcc_(const float* img, size_t imgStep, const float* weight, size_t weightStep,
                      float* acc, size_t accStep, int rows, int cols, int channels, bool accumulate);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

// |g[y-1][x] + g[y+1][x] + g[y][x-1] + g[y][x+1] - 4*g[y][x]|, with reflect-101 in x.
static inline float mertensContrastAt(const float* up, const float* mid, const float* dn, int x, int cols)
{
    const int xm = (x == 0) ? (cols > 1 ? 1 : 0) : x - 1;
    const int xp = (x + 1 == cols) ? (cols > 1 ? cols - 2 : 0) : x + 1;
    const float lap = up[x] + dn[x] + mid[xm] + mid[xp] - 4.f * mid[x];
    return std::fabs(lap);
}

#if CV_SIMD || CV_SIMD_SCALABLE
// Interior only: x >= 1 and x + vlanes <= cols - 1, so both neighbors are in range.
static inline v_float32 mertensContrast(const float* up, const float* mid, const float* dn, int x)
{
    const v_float32 center = vx_load(mid + x);
    v_float32 lap = v_add(vx_load(mid + x - 1), vx_load(mid + x + 1));
    lap = v_add(lap, vx_load(up + x));
    lap = v_add(lap, vx_load(dn + x));
    lap = v_sub(lap, v_mul(center, vx_setall_f32(4.f)));
    return v_abs(lap);
}
#endif

static inline float mertensPowf(float x, float p)
{
    if (p == 0.0f)
        return 1.0f;
    if (p == 1.0f)
        return x;
    if (p == 2.0f)
        return x * x;
    return std::pow(x, p);
}

#if CV_SIMD || CV_SIMD_SCALABLE
static inline v_float32 mertensPow(const v_float32& x, float p)
{
    if (p == 0.0f)
        return vx_setall_f32(1.0f);
    if (p == 1.0f)
        return x;
    if (p == 2.0f)
        return v_mul(x, x);
    return v_exp(v_mul(vx_setall_f32(p), v_log(x)));
}
#endif

// sum may be null. When set, the stored weight is added into that row (weight_sum).
static inline void mertensStore1(float* dst, float* sum, int i, float w)
{
    dst[i] = w;
    if (sum)
        sum[i] += w;
}

#if CV_SIMD || CV_SIMD_SCALABLE
static inline void mertensStoreN(float* dst, float* sum, int i, const v_float32& w)
{
    v_store(dst + i, w);
    if (sum)
        v_store(sum + i, v_add(vx_load(sum + i), w));
}
#endif

void mertensWeightRow_(const float* grayUp, const float* grayMid, const float* grayDn,
                       const float* src, float* dst, int cols, int channels,
                       float wcon, float wsat, float wexp, float* sum)
{
    const float eps = 1e-12f;
    int x = 0;

    const bool applySat = channels == 3 && wsat != 0.0f;
    const bool applyExp = wexp != 0.0f;
    const float expScale = -1.0f / 0.08f;

    auto storeGeneric = [&](int i)
    {
        float weight = mertensPowf(mertensContrastAt(grayUp, grayMid, grayDn, i, cols), wcon);
        if (channels == 3)
        {
            const float c0 = src[i * 3], c1 = src[i * 3 + 1], c2 = src[i * 3 + 2];
            if (applySat)
            {
                // Divide (not * 1/3) like the unfused code: a gray pixel must give exactly
                // zero saturation, and pow(sat, wsat < 1) magnifies a 1-ulp mean error.
                const float mean = (c0 + c1 + c2) / 3.0f;
                const float d0 = c0 - mean, d1 = c1 - mean, d2 = c2 - mean;
                weight *= mertensPowf(std::sqrt(d0 * d0 + d1 * d1 + d2 * d2), wsat);
            }
            if (applyExp)
            {
                const float e0 = c0 - 0.5f, e1 = c1 - 0.5f, e2 = c2 - 0.5f;
                const float wellexp = std::exp(e0 * e0 * expScale) * std::exp(e1 * e1 * expScale) * std::exp(e2 * e2 * expScale);
                weight *= mertensPowf(wellexp, wexp);
            }
        }
        else if (applyExp)
        {
            const float e0 = src[i] - 0.5f;
            weight *= mertensPowf(std::exp(e0 * e0 * expScale), wexp);
        }
        mertensStore1(dst, sum, i, weight + eps);
    };

    // Column 0 is the reflect-101 border, so the vector loop starts at column 1.
    if (cols > 0)
    {
        storeGeneric(0);
        x = 1;
    }

#if CV_SIMD || CV_SIMD_SCALABLE
    const int n = VTraits<v_float32>::vlanes();
    const v_float32 veps = vx_setall_f32(eps);
    const v_float32 vhalf = vx_setall_f32(0.5f);
    const v_float32 vexpScale = vx_setall_f32(expScale);
    if (channels == 3)
    {
        const v_float32 vthree = vx_setall_f32(3.0f);
        for (; x <= cols - n - 1; x += n)
        {
            v_float32 c0, c1, c2;
            v_load_deinterleave(src + x * 3, c0, c1, c2);
            v_float32 weight = mertensPow(mertensContrast(grayUp, grayMid, grayDn, x), wcon);
            if (applySat)
            {
                const v_float32 mean = v_div(v_add(v_add(c0, c1), c2), vthree);
                const v_float32 d0 = v_sub(c0, mean);
                const v_float32 d1 = v_sub(c1, mean);
                const v_float32 d2 = v_sub(c2, mean);
                const v_float32 sat = v_sqrt(v_add(v_add(v_mul(d0, d0), v_mul(d1, d1)), v_mul(d2, d2)));
                weight = v_mul(weight, mertensPow(sat, wsat));
            }
            if (applyExp)
            {
                v_float32 e0 = v_sub(c0, vhalf);
                v_float32 e1 = v_sub(c1, vhalf);
                v_float32 e2 = v_sub(c2, vhalf);
                e0 = v_exp(v_mul(v_mul(e0, e0), vexpScale));
                e1 = v_exp(v_mul(v_mul(e1, e1), vexpScale));
                e2 = v_exp(v_mul(v_mul(e2, e2), vexpScale));
                weight = v_mul(weight, mertensPow(v_mul(v_mul(e0, e1), e2), wexp));
            }
            mertensStoreN(dst, sum, x, v_add(weight, veps));
        }
    }
    else
    {
        for (; x <= cols - n - 1; x += n)
        {
            const v_float32 c0 = vx_load(src + x);
            v_float32 weight = mertensPow(mertensContrast(grayUp, grayMid, grayDn, x), wcon);
            if (applyExp)
            {
                const v_float32 e0 = v_sub(c0, vhalf);
                const v_float32 wellexp = v_exp(v_mul(v_mul(e0, e0), vexpScale));
                weight = v_mul(weight, mertensPow(wellexp, wexp));
            }
            mertensStoreN(dst, sum, x, v_add(weight, veps));
        }
    }
#endif

    for (; x < cols; x++)
        storeGeneric(x);
}

static inline const float* mertensRow(const float* base, size_t step, int y)
{
    return reinterpret_cast<const float*>(reinterpret_cast<const uchar*>(base) + (size_t)y * step);
}
static inline float* mertensRow(float* base, size_t step, int y)
{
    return reinterpret_cast<float*>(reinterpret_cast<uchar*>(base) + (size_t)y * step);
}

#if CV_SIMD || CV_SIMD_SCALABLE
// Convert one vlanes-wide quarter of the deinterleaved u8 channels to f32 * scale,
// store it interleaved into d and its gray value into g.
static inline void mertensConvertQuarter(float* d, float* g, int x,
                                         const v_uint32& u0, const v_uint32& u1, const v_uint32& u2,
                                         const v_float32& vscale, const v_float32& vkr,
                                         const v_float32& vkg, const v_float32& vkb)
{
    const v_float32 f0 = v_mul(v_cvt_f32(v_reinterpret_as_s32(u0)), vscale);
    const v_float32 f1 = v_mul(v_cvt_f32(v_reinterpret_as_s32(u1)), vscale);
    const v_float32 f2 = v_mul(v_cvt_f32(v_reinterpret_as_s32(u2)), vscale);
    v_store_interleave(d + x * 3, f0, f1, f2);
    v_store(g + x, v_fma(f2, vkb, v_fma(f1, vkg, v_mul(f0, vkr))));
}
#endif

void mertensConvertGray_(const uchar* src, size_t srcStep, float* img, size_t imgStep,
                         float* gray, size_t grayStep, int rows, int cols)
{
    const float scale = static_cast<float>(1.0 / 255.0);
    const float kr = 0.299f, kg = 0.587f, kb = 0.114f;

    for (int y = 0; y < rows; y++)
    {
        const uchar* s = src + (size_t)y * srcStep;
        float* d = mertensRow(img, imgStep, y);
        float* g = mertensRow(gray, grayStep, y);
        int x = 0;
#if CV_SIMD || CV_SIMD_SCALABLE
        const int n = VTraits<v_float32>::vlanes();
        const int n8 = VTraits<v_uint8>::vlanes();
        if (n8 == 4 * n)
        {
            const v_float32 vscale = vx_setall_f32(scale);
            const v_float32 vkr = vx_setall_f32(kr);
            const v_float32 vkg = vx_setall_f32(kg);
            const v_float32 vkb = vx_setall_f32(kb);
            for (; x <= cols - n8; x += n8)
            {
                v_uint8 c0, c1, c2;
                v_load_deinterleave(s + x * 3, c0, c1, c2);
                v_uint16 c0a, c0b, c1a, c1b, c2a, c2b;
                v_expand(c0, c0a, c0b);
                v_expand(c1, c1a, c1b);
                v_expand(c2, c2a, c2b);
                v_uint32 c0_0, c0_1, c0_2, c0_3;
                v_uint32 c1_0, c1_1, c1_2, c1_3;
                v_uint32 c2_0, c2_1, c2_2, c2_3;
                v_expand(c0a, c0_0, c0_1);
                v_expand(c0b, c0_2, c0_3);
                v_expand(c1a, c1_0, c1_1);
                v_expand(c1b, c1_2, c1_3);
                v_expand(c2a, c2_0, c2_1);
                v_expand(c2b, c2_2, c2_3);
                mertensConvertQuarter(d, g, x, c0_0, c1_0, c2_0, vscale, vkr, vkg, vkb);
                mertensConvertQuarter(d, g, x + n, c0_1, c1_1, c2_1, vscale, vkr, vkg, vkb);
                mertensConvertQuarter(d, g, x + 2 * n, c0_2, c1_2, c2_2, vscale, vkr, vkg, vkb);
                mertensConvertQuarter(d, g, x + 3 * n, c0_3, c1_3, c2_3, vscale, vkr, vkg, vkb);
            }
        }
#endif
        for (; x < cols; x++)
        {
            const float c0 = s[x * 3] * scale;
            const float c1 = s[x * 3 + 1] * scale;
            const float c2 = s[x * 3 + 2] * scale;
            d[x * 3] = c0;
            d[x * 3 + 1] = c1;
            d[x * 3 + 2] = c2;
            g[x] = c0 * kr + c1 * kg + c2 * kb;
        }
    }
}

void mertensBlendAcc_(const float* img, size_t imgStep, const float* weight, size_t weightStep,
                      float* acc, size_t accStep, int rows, int cols, int channels, bool accumulate)
{
    for (int y = 0; y < rows; y++)
    {
        const float* s = mertensRow(img, imgStep, y);
        const float* w = mertensRow(weight, weightStep, y);
        float* d = mertensRow(acc, accStep, y);
        int x = 0;
#if CV_SIMD || CV_SIMD_SCALABLE
        const int n = VTraits<v_float32>::vlanes();
        if (channels == 3)
        {
            for (; x <= cols - n; x += n)
            {
                v_float32 c0, c1, c2;
                v_load_deinterleave(s + x * 3, c0, c1, c2);
                const v_float32 vw = vx_load(w + x);
                c0 = v_mul(c0, vw);
                c1 = v_mul(c1, vw);
                c2 = v_mul(c2, vw);
                if (accumulate)
                {
                    v_float32 a0, a1, a2;
                    v_load_deinterleave(d + x * 3, a0, a1, a2);
                    c0 = v_add(c0, a0);
                    c1 = v_add(c1, a1);
                    c2 = v_add(c2, a2);
                }
                v_store_interleave(d + x * 3, c0, c1, c2);
            }
        }
        else
        {
            for (; x <= cols - n; x += n)
            {
                v_float32 v = v_mul(vx_load(s + x), vx_load(w + x));
                if (accumulate)
                    v = v_add(v, vx_load(d + x));
                v_store(d + x, v);
            }
        }
#endif
        if (channels == 3)
        {
            for (; x < cols; x++)
            {
                const float wv = w[x];
                float c0 = s[x * 3] * wv;
                float c1 = s[x * 3 + 1] * wv;
                float c2 = s[x * 3 + 2] * wv;
                if (accumulate)
                {
                    c0 += d[x * 3];
                    c1 += d[x * 3 + 1];
                    c2 += d[x * 3 + 2];
                }
                d[x * 3] = c0;
                d[x * 3 + 1] = c1;
                d[x * 3 + 2] = c2;
            }
        }
        else
        {
            for (; x < cols; x++)
            {
                float v = s[x] * w[x];
                if (accumulate)
                    v += d[x];
                d[x] = v;
            }
        }
    }
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
