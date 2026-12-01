// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include <opencv2/dnn/all_layers.hpp>
#include <opencv2/dnn/shape_utils.hpp>
#include "opencv2/core/hal/intrin.hpp"
#include "opencv2/core/fast_math.hpp"
#include <math.h>
#include <cfloat>
#include <algorithm>

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

cv::dnn::ActivationFunc getActivationFunc_(int type);

// Per-row softmax over a contiguous Mat axis.
void softmax_(Mat &dst, const Mat &src, int axis, int axisBias, int axisStep, float scale, bool logSoftmax);

// Fused clamp on a single contiguous chunk, 4x unrolled. Used by clip_layer.
void clampFloatChunk_(const float* src, float* dst, size_t n, float lo, float hi);

CV_CPU_OPTIMIZATION_NAMESPACE_END
}}

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

// Mish: x * tanh(softplus(x))
// Uses numerically stable form: x * (1 + 2*y) / (1 + 2*y + 2*y*y) where y = exp(-x) for large x
static void activationMish(const void* input, void* output,
                           size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    const float MISH_THRESHOLD = -36.73f;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 v_threshold = vx_setall_f32(MISH_THRESHOLD);
    v_float32 one = vx_setall_f32(1.f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        x = v_select(v_le(x, v_threshold), z, x);
        v_float32 y = v_exp(v_sub(z, x));
        v_float32 _2y = v_add(y, y);
        v_float32 _2ya1 = v_add(_2y, one);
        x = v_div(v_mul(x, _2ya1), v_add(_2ya1, v_mul(_2y, y)));
        vx_store(out + i, x);
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        if (x <= MISH_THRESHOLD) { out[i] = 0.f; continue; }
        float y = expf(-x);
        float _2y = 2.f * y;
        out[i] = x * (1.f + _2y) / (1.f + _2y + _2y * y);
    }
}

// Swish/SiLU: x / (1 + exp(-x))
static void activationSwish(const void* input, void* output,
                            size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        v_float32 t = v_exp(v_sub(z, x));
        t = v_div(x, v_add(one, t));
        vx_store(out + i, t);
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = x / (1.f + expf(-x));
    }
}

// Sigmoid: 1 / (1 + exp(-x))
static void activationSigmoid(const void* input, void* output,
                              size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    const size_t step2 = (size_t)vlanes * 2;

    v_float32 one = vx_setall_f32(1.f);
    v_float32 min_val = vx_setall_f32(-80.f), max_val = vx_setall_f32(88.f);

    // Using identity: 1 / (1 + exp(-x)) == 1 - (1 / (1 + exp(x))).
    // Clamping x to [-80.f, 88.f] prevents v_exp overflow and subnormal underflow.
    for (; i + step2 <= len; i += step2) {
        v_float32 x0 = vx_load(inp + i);
        v_float32 x1 = vx_load(inp + i + vlanes);

        x0 = v_min(v_max(x0, min_val), max_val);
        x1 = v_min(v_max(x1, min_val), max_val);

        v_float32 y0 = v_sub(one, v_div(one, v_add(one, v_exp(x0))));
        v_float32 y1 = v_sub(one, v_div(one, v_add(one, v_exp(x1))));

        vx_store(out + i, y0);
        vx_store(out + i + vlanes, y1);
    }
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        x = v_min(v_max(x, min_val), max_val);
        vx_store(out + i, v_sub(one, v_div(one, v_add(one, v_exp(x)))));
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = 1.f / (1.f + expf(-x));
    }
}

// TanH: uses v_exp SIMD for (exp(2x)-1)/(exp(2x)+1)
static void activationTanH(const void* input, void* output,
                           size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f), two = vx_setall_f32(2.f);
    // Clamp 2x to [-18, 18]: tanh already saturates to +-1.f in float at |x| = 9, so this
    // costs no accuracy, and it keeps exp(2x) out of the range where v_div() breaks down.
    // Same solution as in activationGELUApprox()
    // see details in https://github.com/opencv/opencv/issues/30474
    v_float32 min_val = vx_setall_f32(-18.f), max_val = vx_setall_f32(18.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        v_float32 z = v_min(v_max(v_mul(two, x), min_val), max_val);
        v_float32 e2x = v_exp(z);
        v_float32 t = v_div(v_sub(e2x, one), v_add(e2x, one));
        vx_store(out + i, t);
    }
#endif
    for (; i < len; i++) {
        out[i] = tanhf(inp[i]);
    }
}

// ELU: x >= 0 ? x : alpha*(exp(x)-1)
static void activationELU(const void* input, void* output,
                          size_t len, const float* params)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    float alpha = params[0];
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 v_alpha = vx_setall_f32(alpha);
    v_float32 one = vx_setall_f32(1.f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        v_float32 t = v_mul(v_alpha, v_sub(v_exp(x), one));
        x = v_select(v_ge(x, z), x, t);
        vx_store(out + i, x);
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = x >= 0.f ? x : alpha * (expf(x) - 1.f);
    }
}

// HardSwish: x * clip(x/6 + 0.5, 0, 1)
static void activationHardSwish(const void* input, void* output,
                                size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 zero = vx_setzero_f32(), one = vx_setall_f32(1.f);
    v_float32 half = vx_setall_f32(0.5f), sixth = vx_setall_f32(1.f / 6.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        v_float32 t = v_min(one, v_max(zero, v_add(v_mul(x, sixth), half)));
        vx_store(out + i, v_mul(x, t));
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = x * std::min(std::max(x / 6.f + 0.5f, 0.f), 1.f);
    }
}

// HardSigmoid: clip(alpha*x + beta, 0, 1)
static void activationHardSigmoid(const void* input, void* output,
                                  size_t len, const float* params)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    float alpha = params[0];
    float beta = params[1];
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 v_alpha = vx_setall_f32(alpha), v_beta = vx_setall_f32(beta);
    v_float32 zero = vx_setzero_f32(), one = vx_setall_f32(1.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        x = v_min(one, v_max(zero, v_add(v_mul(v_alpha, x), v_beta)));
        vx_store(out + i, x);
    }
#endif
    for (; i < len; i++) {
        out[i] = std::min(std::max(alpha * inp[i] + beta, 0.f), 1.f);
    }
}

// GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
static void activationGELU(const void* input, void* output,
                           size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 half = vx_setall_f32(0.5f), one = vx_setall_f32(1.f);
    v_float32 rsqrt2 = vx_setall_f32((float)M_SQRT1_2);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        v_float32 t = v_add(one, v_erf(v_mul(rsqrt2, x)));
        vx_store(out + i, v_mul(v_mul(half, x), t));
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = 0.5f * x * (1.f + erff(x * (float)M_SQRT1_2));
    }
}

// GELU approximate: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
static void activationGELUApprox(const void* input, void* output,
                                 size_t len, const float* /*params*/)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    const float sqrt2_pi = 0.7978845834732056f;    // sqrt(2/pi)
    const float coeff = 0.044715f * sqrt2_pi;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 half = vx_setall_f32(0.5f), one = vx_setall_f32(1.f);
    v_float32 v_s2pi = vx_setall_f32(sqrt2_pi), v_coeff = vx_setall_f32(coeff);
    v_float32 two = vx_setall_f32(2.f);
    // Clamp to [-9, 9] to prevent overflow in exp(2*inner); tanh saturates here anyway
    v_float32 clamp_hi = vx_setall_f32(9.f), clamp_lo = vx_setall_f32(-9.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        // inner = sqrt(2/pi) * x + coeff * x^3 = x * (sqrt(2/pi) + coeff * x^2)
        v_float32 inner = v_mul(x, v_add(v_s2pi, v_mul(v_coeff, v_mul(x, x))));
        inner = v_min(v_max(inner, clamp_lo), clamp_hi);
        // tanh via exp: (exp(2*inner)-1)/(exp(2*inner)+1)
        v_float32 e2 = v_exp(v_mul(two, inner));
        v_float32 t = v_div(v_sub(e2, one), v_add(e2, one));
        vx_store(out + i, v_mul(v_mul(half, x), v_add(one, t)));
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        float inner = x * (sqrt2_pi + coeff * x * x);
        out[i] = 0.5f * x * (1.f + tanhf(inner));
    }
}

// ReLU: max(0, x) or LeakyReLU: x >= 0 ? x : alpha*x
// params[0] = negative slope (0 for plain ReLU)
static void activationReLU(const void* input, void* output,
                           size_t len, const float* params)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    float alpha = params ? params[0] : 0.f;
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 v_alpha = vx_setall_f32(alpha), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        x = v_select(v_ge(x, z), x, v_mul(x, v_alpha));
        vx_store(out + i, x);
    }
#endif
    for (; i < len; i++) {
        float x = inp[i];
        out[i] = x >= 0.f ? x : alpha * x;
    }
}

// Clip: clamp(x, minval, maxval)
// params[0] = minval, params[1] = maxval
static void activationClip(const void* input, void* output,
                           size_t len, const float* params)
{
    const float* inp = (const float*)input;
    float* out = (float*)output;
    float minval = params[0];
    float maxval = params[1];
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 v_lo = vx_setall_f32(minval), v_hi = vx_setall_f32(maxval);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        x = v_min(v_max(x, v_lo), v_hi);
        vx_store(out + i, x);
    }
#endif
    for (; i < len; i++) {
        out[i] = std::min(std::max(inp[i], minval), maxval);
    }
}

void clampFloatChunk_(const float* src, float* dst, size_t n, float lo, float hi) {
    size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int lanes = VTraits<v_float32>::vlanes();
    v_float32 vlo = vx_setall_f32(lo);
    v_float32 vhi = vx_setall_f32(hi);
    for (; i + lanes * 4 <= n; i += lanes * 4) {
        v_store(dst + i,             v_min(v_max(vx_load(src + i),             vlo), vhi));
        v_store(dst + i + lanes,     v_min(v_max(vx_load(src + i + lanes),     vlo), vhi));
        v_store(dst + i + lanes * 2, v_min(v_max(vx_load(src + i + lanes * 2), vlo), vhi));
        v_store(dst + i + lanes * 3, v_min(v_max(vx_load(src + i + lanes * 3), vlo), vhi));
    }
    for (; i + lanes <= n; i += lanes)
        v_store(dst + i, v_min(v_max(vx_load(src + i), vlo), vhi));
#endif
    for (; i < n; i++)
        dst[i] = std::min(std::max(src[i], lo), hi);
}

// Softmax of one contiguous row.
static void softmaxRow(const float* src, float* dst, int n, float scale)
{
    int j = 0;
    float maxVal = -FLT_MAX;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    v_float32 m0 = vx_setall_f32(-FLT_MAX), m1 = m0, m2 = m0, m3 = m0;
    for (; j <= n - 4 * nl; j += 4 * nl)
    {
        m0 = v_max(m0, vx_load(src + j));
        m1 = v_max(m1, vx_load(src + j + nl));
        m2 = v_max(m2, vx_load(src + j + 2 * nl));
        m3 = v_max(m3, vx_load(src + j + 3 * nl));
    }
    for (; j <= n - nl; j += nl)
        m0 = v_max(m0, vx_load(src + j));
    maxVal = v_reduce_max(v_max(v_max(m0, m1), v_max(m2, m3)));
#endif
    for (; j < n; j++)
        maxVal = std::max(maxVal, src[j]);

    float s = 0.f;
    j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    {
        const v_float32 vmax = vx_setall_f32(maxVal), vscale = vx_setall_f32(scale);
        v_float32 s0 = vx_setzero_f32(), s1 = s0;
        for (; j <= n - 2 * nl; j += 2 * nl)
        {
            const v_float32 e0 = v_exp(v_mul(v_sub(vx_load(src + j), vmax), vscale));
            const v_float32 e1 = v_exp(v_mul(v_sub(vx_load(src + j + nl), vmax), vscale));
            v_store(dst + j, e0);
            v_store(dst + j + nl, e1);
            s0 = v_add(s0, e0);
            s1 = v_add(s1, e1);
        }
        for (; j <= n - nl; j += nl)
        {
            const v_float32 e = v_exp(v_mul(v_sub(vx_load(src + j), vmax), vscale));
            v_store(dst + j, e);
            s0 = v_add(s0, e);
        }
        s = v_reduce_sum(v_add(s0, s1));
    }
#endif
    for (; j < n; j++)
    {
        dst[j] = expf((src[j] - maxVal) * scale);
        s += dst[j];
    }

    if (s == 0.f || cvIsInf(1.f / s))
    {
        std::fill(dst, dst + n, 0.f);
        return;
    }
    const float r = 1.f / s;
    j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const v_float32 vr = vx_setall_f32(r);
    for (; j <= n - nl; j += nl)
        v_store(dst + j, v_mul(vx_load(dst + j), vr));
#endif
    for (; j < n; j++)
        dst[j] *= r;
}

void softmax_(Mat &dst, const Mat &src, int axis, int axisBias, int axisStep, float scale, bool logSoftmax) {
    CV_Assert(src.type() == CV_32F);
    CV_Assert(src.isContinuous() && dst.isContinuous());
    CV_Assert(src.size == dst.size);
    axis = normalize_axis(axis, src.dims);

    size_t outerSize = src.total(0, axis),
           innerSize = src.total(axis + 1);

    const float *srcPtr = src.ptr<float>();
    float *dstPtr = dst.ptr<float>();

    size_t outerStep = src.total(axis);
    size_t cnStep = src.total(axis + 1);

    // Last axis: rows are contiguous.
    if (!logSoftmax && innerSize == 1 && axisBias == 0 && (size_t)axisStep == outerStep)
    {
        const int n = axisStep;
        // ~8K elements per stripe so small inputs still use several threads,
        // capped so large inputs aren't split into thousands of tiny stripes.
        const double nstripes = std::min(std::max(1.0, (double)outerSize * n / 8192.0),
                                         4.0 * std::max(1, getNumThreads()));
        parallel_for_(Range(0, (int)outerSize), [&](const Range& r) {
            for (int i = r.start; i < r.end; i++)
                softmaxRow(srcPtr + (size_t)i * n, dstPtr + (size_t)i * n, n, scale);
        }, nstripes);
        return;
    }

    // multi-threads: weight by axisStep so axis=-1 with small outerSize*innerSize
    // (e.g. [4,256,13294] -> 1024 tasks of 13294 elems) still parallelizes.
    size_t totalTasks = outerSize * innerSize;
    double nstripes = (double) totalTasks * (double) axisStep / 8192.0;
    if (nstripes < 1.0) nstripes = 1.0;
    size_t channelAxis = (axisStep + 7) & -8;

#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nlanes = VTraits<v_float32>::vlanes();
#endif

    parallel_for_(Range(0, (int) totalTasks), [&](const Range &range) {
        AutoBuffer<float> axisBuf_(channelAxis);
        float *axisBuf = axisBuf_.data();

        for (size_t i = range.start; i < range.end; i++) {
            size_t outerDim = i / innerSize;
            size_t innerDim = i % innerSize;
            size_t srcOffset = outerDim * outerStep + innerDim;
            size_t _cnDim = 0;
#if CV_ENABLE_UNROLLED && defined(_M_ARM64)
            for (; _cnDim + 3 < axisStep; _cnDim += 4) {
                axisBuf[_cnDim + 0] = srcPtr[srcOffset + (_cnDim + 0 + axisBias) * cnStep];
                axisBuf[_cnDim + 1] = srcPtr[srcOffset + (_cnDim + 1 + axisBias) * cnStep];
                axisBuf[_cnDim + 2] = srcPtr[srcOffset + (_cnDim + 2 + axisBias) * cnStep];
                axisBuf[_cnDim + 3] = srcPtr[srcOffset + (_cnDim + 3 + axisBias) * cnStep];
            }
#endif
            for (; _cnDim < axisStep; _cnDim++)
                axisBuf[_cnDim] = srcPtr[srcOffset + (_cnDim + axisBias) * cnStep];

            float maxVal = -FLT_MAX;
            int cnDim = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
            v_float32 vmax = vx_setall_f32(-FLT_MAX);
            for (; cnDim < axisStep; cnDim += nlanes) {
                if (cnDim > axisStep - nlanes) {
                    if (cnDim == 0) { break; }
                    cnDim = axisStep - nlanes;
                }
                v_float32 val = vx_load(axisBuf + cnDim);
                vmax = v_max(vmax, val);
            }
            maxVal = v_reduce_max(vmax);
#endif
            for (; cnDim < axisStep; cnDim++) {
                maxVal = std::max(maxVal, axisBuf[cnDim]);
            }

            // Fuse the input scale into the centered exp: softmax(x*scale) where
            // exp((x - maxVal) * scale) is numerically equivalent to pre-multiplying.
            float s = 0.f;
            cnDim = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
            v_float32 vs = vx_setzero_f32();
            vmax = vx_setall_f32(maxVal);
            v_float32 vscale = vx_setall_f32(scale);
            for (; cnDim <= axisStep - nlanes; cnDim += nlanes) {
                v_float32 val = vx_load(axisBuf + cnDim);
                val = v_mul(v_sub(val, vmax), vscale);
                val = v_exp(val);
                vs = v_add(vs, val);
                v_store(axisBuf + cnDim, val);
            }
            s = v_reduce_sum(vs);
#endif
            for (; cnDim < axisStep; cnDim++) {
                axisBuf[cnDim] = expf((axisBuf[cnDim] - maxVal) * scale);
                s += axisBuf[cnDim];
            }

            if (logSoftmax) {
                // log(softmax(x)) underflows to -inf once x is far below the maximum,
                // so compute (x - max) * scale - log(sum(exp((x - max) * scale))) instead.
                const float logSum = std::log(s);
                for (_cnDim = 0; _cnDim < axisStep; _cnDim++) {
                    const size_t idx = srcOffset + (_cnDim + axisBias) * cnStep;
                    dstPtr[idx] = (srcPtr[idx] - maxVal) * scale - logSum;
                }
                continue;
            }

            _cnDim = 0;
            if (s == 0.f || cvIsInf(1.f / s)) {
                for (; _cnDim < axisStep; _cnDim++)
                    dstPtr[srcOffset + (_cnDim + axisBias) * cnStep] = 0.f;
            } else {
                s = 1.f / s;
#if CV_ENABLE_UNROLLED && defined(_M_ARM64)
                for (; _cnDim + 3 < axisStep; _cnDim += 4) {
                    dstPtr[srcOffset + (_cnDim + 0 + axisBias) * cnStep] = axisBuf[_cnDim + 0] * s;
                    dstPtr[srcOffset + (_cnDim + 1 + axisBias) * cnStep] = axisBuf[_cnDim + 1] * s;
                    dstPtr[srcOffset + (_cnDim + 2 + axisBias) * cnStep] = axisBuf[_cnDim + 2] * s;
                    dstPtr[srcOffset + (_cnDim + 3 + axisBias) * cnStep] = axisBuf[_cnDim + 3] * s;
                }
#endif
                for (; _cnDim < axisStep; _cnDim++)
                    dstPtr[srcOffset + (_cnDim + axisBias) * cnStep] = axisBuf[_cnDim] * s;
            }
        }
    }, nstripes);
}

static void activationLog(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    for (; i + vlanes <= len; i += vlanes) vx_store(out + i, v_log(vx_load(inp + i)));
#endif
    for (; i < len; i++) out[i] = logf(inp[i]);
}
static void activationErf(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    for (; i + vlanes <= len; i += vlanes) vx_store(out + i, v_erf(vx_load(inp + i)));
#endif
    for (; i < len; i++) out[i] = erff(inp[i]);
}
static void activationExp(const void* input, void* output, size_t len, const float* params)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
    const float nscale = params[0], nshift = params[1];
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 vsc = vx_setall_f32(nscale), vsh = vx_setall_f32(nshift);
    for (; i + vlanes <= len; i += vlanes) vx_store(out + i, v_exp(v_fma(vx_load(inp + i), vsc, vsh)));
#endif
    for (; i < len; i++) out[i] = expf(inp[i] * nscale + nshift);
}
static void activationSin(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    for (; i + vlanes <= len; i += vlanes) vx_store(out + i, v_sin(vx_load(inp + i)));
#endif
    for (; i < len; i++) out[i] = sinf(inp[i]);
}
static void activationCos(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    for (; i + vlanes <= len; i += vlanes) vx_store(out + i, v_cos(vx_load(inp + i)));
#endif
    for (; i < len; i++) out[i] = cosf(inp[i]);
}
static void activationSinh(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 half = vx_setall_f32(0.5f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_mul(half, v_sub(v_exp(x), v_exp(v_sub(z, x)))));
    }
#endif
    for (; i < len; i++) out[i] = sinhf(inp[i]);
}
static void activationCosh(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 half = vx_setall_f32(0.5f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_mul(half, v_add(v_exp(x), v_exp(v_sub(z, x)))));
    }
#endif
    for (; i < len; i++) out[i] = coshf(inp[i]);
}
static void activationTan(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_div(v_sin(x), v_cos(x)));
    }
#endif
    for (; i < len; i++) out[i] = tanf(inp[i]);
}
static void activationSoftplus(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_log(v_add(one, v_exp(x))));
    }
#endif
    for (; i < len; i++) out[i] = logf(1.f + expf(inp[i]));
}
static void activationBNLL(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_add(v_max(x, z), v_log(v_add(one, v_exp(v_sub(z, v_abs(x)))))));
    }
#endif
    for (; i < len; i++) { float a = inp[i]; out[i] = std::max(a, 0.f) + logf(1.f + expf(-std::abs(a))); }
}
static void activationAsinh(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f), z = vx_setzero_f32();
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i), ax = v_abs(x);
        v_float32 t = v_log(v_add(ax, v_sqrt(v_add(v_mul(x, x), one))));
        vx_store(out + i, v_select(v_lt(x, z), v_sub(z, t), t));
    }
#endif
    for (; i < len; i++) out[i] = asinhf(inp[i]);
}
static void activationAcosh(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_log(v_add(x, v_sqrt(v_sub(v_mul(x, x), one)))));
    }
#endif
    for (; i < len; i++) out[i] = acoshf(inp[i]);
}
static void activationAtanh(const void* input, void* output, size_t len, const float*)
{
    const float* inp = (const float*)input; float* out = (float*)output; size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    v_float32 one = vx_setall_f32(1.f), half = vx_setall_f32(0.5f);
    for (; i + vlanes <= len; i += vlanes) {
        v_float32 x = vx_load(inp + i);
        vx_store(out + i, v_mul(half, v_log(v_div(v_add(one, x), v_sub(one, x)))));
    }
#endif
    for (; i < len; i++) out[i] = atanhf(inp[i]);
}


ActivationFunc getActivationFunc_(int type)
{
    switch (type) {
    case ACTIV_MISH: return activationMish;
    case ACTIV_SWISH: return activationSwish;
    case ACTIV_SIGMOID: return activationSigmoid;
    case ACTIV_TANH: return activationTanH;
    case ACTIV_ELU: return activationELU;
    case ACTIV_HARDSWISH: return activationHardSwish;
    case ACTIV_HARDSIGMOID: return activationHardSigmoid;
    case ACTIV_GELU: return activationGELU;
    case ACTIV_GELU_APPROX: return activationGELUApprox;
    case ACTIV_RELU: return activationReLU;
    case ACTIV_CLIP: return activationClip;
    case ACTIV_LOG: return activationLog;
    case ACTIV_ERF: return activationErf;
    case ACTIV_EXP: return activationExp;
    case ACTIV_SIN: return activationSin;
    case ACTIV_COS: return activationCos;
    case ACTIV_SINH: return activationSinh;
    case ACTIV_COSH: return activationCosh;
    case ACTIV_TAN: return activationTan;
    case ACTIV_SOFTPLUS: return activationSoftplus;
    case ACTIV_BNLL: return activationBNLL;
    case ACTIV_ASINH: return activationAsinh;
    case ACTIV_ACOSH: return activationAcosh;
    case ACTIV_ATANH: return activationAtanh;
    default: return nullptr;
    }
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
}} // cv::dnn::

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
