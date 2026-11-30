// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

#include "precomp.hpp"
#include "opencv2/core/hal/intrin.hpp"

// Fused MergeMertens stages, compiled once per dispatch mode.
//   mertensConvertGray_: CV_8UC3 * (1/255) and COLOR_RGB2GRAY in one pass.
//   mertensBlendAcc_:    interleaved img * weight, stored or added into the accumulator.
// The Laplacian pyrUp step uses cv::pyrUp directly (see merge.cpp).

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void mertensConvertGray_(const uchar* src, size_t srcStep, float* img, size_t imgStep,
                         float* gray, size_t grayStep, int rows, int cols);
void mertensBlendAcc_(const float* img, size_t imgStep, const float* weight, size_t weightStep,
                      float* acc, size_t accStep, int rows, int cols, int channels, bool accumulate);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

static inline const float* mertensRow(const float* base, size_t step, int y)
{
    return reinterpret_cast<const float*>(reinterpret_cast<const uchar*>(base) + (size_t)y * step);
}
static inline float* mertensRow(float* base, size_t step, int y)
{
    return reinterpret_cast<float*>(reinterpret_cast<uchar*>(base) + (size_t)y * step);
}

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
                v_float32 f0[4] = {
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c0_0)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c0_1)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c0_2)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c0_3)), vscale)
                };
                v_float32 f1[4] = {
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c1_0)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c1_1)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c1_2)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c1_3)), vscale)
                };
                v_float32 f2[4] = {
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c2_0)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c2_1)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c2_2)), vscale),
                    v_mul(v_cvt_f32(v_reinterpret_as_s32(c2_3)), vscale)
                };
                for (int k = 0; k < 4; k++)
                {
                    const int xk = x + k * n;
                    v_store_interleave(d + xk * 3, f0[k], f1[k], f2[k]);
                    v_store(g + xk, v_fma(f2[k], vkb, v_fma(f1[k], vkg, v_mul(f0[k], vkr))));
                }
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
