// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../conv2_common.hpp"
#include "opencv2/core/hal/intrin.hpp"
#include "../../hal_replacement.hpp"

// === dispatched calls (implemented here)

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

cv::dnn::ConvFunc getConvFunc_(int depth, int C0);

CV_CPU_OPTIMIZATION_NAMESPACE_END
}} // cv::dnn::

// === implementation

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

#define CONV_ENABLE_SIMD 1

#undef CONV_ADD_NO_RESIDUAL2
#define CONV_ADD_NO_RESIDUAL2(idx0, idx1) /* empty */

#if (defined CV_NEON_AARCH64) && CV_NEON_AARCH64

/////////////////////////// AARH64-optimized implementation /////////////////////////////

#undef CONV_INIT_SUMS
#define CONV_INIT_SUMS() \
    float32x4_t zz = vdupq_n_f32(0.f); \
    float32x4_t s0l = zz, s0h = zz, s1l = zz, s1h = zz; \
    float32x4_t s2l = zz, s2h = zz, s3l = zz, s3h = zz; \
    float32x4_t s4l = zz, s4h = zz, s5l = zz, s5h = zz; \
    float32x4_t s6l = zz, s6h = zz, s7l = zz, s7h = zz; \
    float32x4_t s8l = zz, s8h = zz, s9l = zz, s9h = zz

#undef CONV_UPDATE_BLOCK
#define CONV_UPDATE_BLOCK(w_ofs, lane) \
    wl = vld1q_f32(wptr + w_ofs*K0 + 0); \
    wh = vld1q_f32(wptr + w_ofs*K0 + 4); \
    s0l = vfmaq_laneq_f32(s0l, wl, x0, lane); \
    s0h = vfmaq_laneq_f32(s0h, wh, x0, lane); \
    s1l = vfmaq_laneq_f32(s1l, wl, x1, lane); \
    s1h = vfmaq_laneq_f32(s1h, wh, x1, lane); \
    s2l = vfmaq_laneq_f32(s2l, wl, x2, lane); \
    s2h = vfmaq_laneq_f32(s2h, wh, x2, lane); \
    s3l = vfmaq_laneq_f32(s3l, wl, x3, lane); \
    s3h = vfmaq_laneq_f32(s3h, wh, x3, lane); \
    s4l = vfmaq_laneq_f32(s4l, wl, x4, lane); \
    s4h = vfmaq_laneq_f32(s4h, wh, x4, lane); \
    s5l = vfmaq_laneq_f32(s5l, wl, x5, lane); \
    s5h = vfmaq_laneq_f32(s5h, wh, x5, lane); \
    s6l = vfmaq_laneq_f32(s6l, wl, x6, lane); \
    s6h = vfmaq_laneq_f32(s6h, wh, x6, lane); \
    s7l = vfmaq_laneq_f32(s7l, wl, x7, lane); \
    s7h = vfmaq_laneq_f32(s7h, wh, x7, lane); \
    s8l = vfmaq_laneq_f32(s8l, wl, x8, lane); \
    s8h = vfmaq_laneq_f32(s8h, wh, x8, lane); \
    s9l = vfmaq_laneq_f32(s9l, wl, x9, lane); \
    s9h = vfmaq_laneq_f32(s9h, wh, x9, lane)

#undef CONV_UPDATE_LOOP_BODY
#define CONV_UPDATE_LOOP_BODY() \
    float32x4_t x0, x1, x2, x3, x4, x5, x6, x7, x8, x9; \
    float32x4_t wl, wh; \
    \
    x0 = vld1q_f32(inptr[0]); \
    x1 = vld1q_f32(inptr[1]); \
    x2 = vld1q_f32(inptr[2]); \
    x3 = vld1q_f32(inptr[3]); \
    x4 = vld1q_f32(inptr[4]); \
    x5 = vld1q_f32(inptr[5]); \
    x6 = vld1q_f32(inptr[6]); \
    x7 = vld1q_f32(inptr[7]); \
    x8 = vld1q_f32(inptr[8]); \
    x9 = vld1q_f32(inptr[9]); \
    \
    CONV_UPDATE_BLOCK(0, 0); \
    CONV_UPDATE_BLOCK(1, 1); \
    CONV_UPDATE_BLOCK(2, 2); \
    CONV_UPDATE_BLOCK(3, 3); \
    \
    x0 = vld1q_f32(inptr[0] + 4); \
    x1 = vld1q_f32(inptr[1] + 4); \
    x2 = vld1q_f32(inptr[2] + 4); \
    x3 = vld1q_f32(inptr[3] + 4); \
    x4 = vld1q_f32(inptr[4] + 4); \
    x5 = vld1q_f32(inptr[5] + 4); \
    x6 = vld1q_f32(inptr[6] + 4); \
    x7 = vld1q_f32(inptr[7] + 4); \
    x8 = vld1q_f32(inptr[8] + 4); \
    x9 = vld1q_f32(inptr[9] + 4); \
    \
    inptr[0] += inpstep[0]; inptr[1] += inpstep[1]; \
    inptr[2] += inpstep[2]; inptr[3] += inpstep[3]; \
    inptr[4] += inpstep[4]; inptr[5] += inpstep[5]; \
    inptr[6] += inpstep[6]; inptr[7] += inpstep[7]; \
    inptr[8] += inpstep[8]; inptr[9] += inpstep[9]; \
    \
    CONV_UPDATE_BLOCK(4, 0); \
    CONV_UPDATE_BLOCK(5, 1); \
    CONV_UPDATE_BLOCK(6, 2); \
    CONV_UPDATE_BLOCK(7, 3)

#undef CONV_START_FINALIZE_OUT
#define CONV_START_FINALIZE_OUT() \
    float32x4_t vscale_lo = vld1q_f32(scalebuf), vscale_hi = vld1q_f32(scalebuf + 4); \
    float32x4_t vbias_lo = vld1q_f32(biasbuf), vbias_hi = vld1q_f32(biasbuf + 4); \
    float32x4_t valpha_lo = vld1q_f32(alphabuf), valpha_hi = vld1q_f32(alphabuf + 4); \
    float32x4_t vmaxval = vdupq_n_f32(maxval)

#define CONV_ADD_RESIDUAL2(idx0, idx1) \
    s##idx0##l = vaddq_f32(s##idx0##l, vld1q_f32(tmpbuf + idx0*K0)); \
    s##idx0##h = vaddq_f32(s##idx0##h, vld1q_f32(tmpbuf + idx0*K0 + 4)); \
    s##idx1##l = vaddq_f32(s##idx1##l, vld1q_f32(tmpbuf + idx1*K0)); \
    s##idx1##h = vaddq_f32(s##idx1##h, vld1q_f32(tmpbuf + idx1*K0 + 4))

#undef CONV_FINALIZE_OUT2
#define CONV_FINALIZE_OUT2(idx0, idx1, add_residual2) \
    s##idx0##l = vfmaq_f32(vbias_lo, s##idx0##l, vscale_lo); \
    s##idx0##h = vfmaq_f32(vbias_hi, s##idx0##h, vscale_hi); \
    s##idx1##l = vfmaq_f32(vbias_lo, s##idx1##l, vscale_lo); \
    s##idx1##h = vfmaq_f32(vbias_hi, s##idx1##h, vscale_hi); \
    add_residual2(idx0, idx1); \
    s##idx0##l = vbslq_f32(vcgeq_f32(s##idx0##l, zz), s##idx0##l, vmulq_f32(s##idx0##l, valpha_lo)); \
    s##idx0##h = vbslq_f32(vcgeq_f32(s##idx0##h, zz), s##idx0##h, vmulq_f32(s##idx0##h, valpha_hi)); \
    s##idx1##l = vbslq_f32(vcgeq_f32(s##idx1##l, zz), s##idx1##l, vmulq_f32(s##idx1##l, valpha_lo)); \
    s##idx1##h = vbslq_f32(vcgeq_f32(s##idx1##h, zz), s##idx1##h, vmulq_f32(s##idx1##h, valpha_hi)); \
    s##idx0##l = vminq_f32(s##idx0##l, vmaxval); \
    s##idx0##h = vminq_f32(s##idx0##h, vmaxval); \
    s##idx1##l = vminq_f32(s##idx1##l, vmaxval); \
    s##idx1##h = vminq_f32(s##idx1##h, vmaxval); \
    vst1q_f32(outbuf + idx0*K0, s##idx0##l); \
    vst1q_f32(outbuf + idx0*K0 + 4, s##idx0##h); \
    vst1q_f32(outbuf + idx1*K0, s##idx1##l); \
    vst1q_f32(outbuf + idx1*K0 + 4, s##idx1##h)

#undef CONV_FINALIZE_OUT_ALL
#define CONV_FINALIZE_OUT_ALL() \
    CONV_START_FINALIZE_OUT(); \
    if (resptr) { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_RESIDUAL2); \
    } else { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_NO_RESIDUAL2); \
    }

#elif CV_SIMD256

///////////// generic branch for arch's with 256-bit SIMD (however, it's tweaked for AVX2 with just 16 registers) ////////////////

#undef CONV_INIT_SUMS
#define CONV_INIT_SUMS() \
    v_float32x8 zz = v256_setzero_f32(); \
    v_float32x8 s0 = zz, s1 = zz, s2 = zz, s3 = zz, s4 = zz; \
    v_float32x8 s5 = zz, s6 = zz, s7 = zz, s8 = zz, s9 = zz

#undef CONV_UPDATE_BLOCK
#define CONV_UPDATE_BLOCK2x8(ofs, idx0, idx1) \
    x0 = v256_setall_f32(inptr[idx0][ofs]); \
    x1 = v256_setall_f32(inptr[idx1][ofs]); \
    s##idx0 = v_fma(x0, w0, s##idx0); \
    s##idx1 = v_fma(x1, w0, s##idx1); \
    x0 = v256_setall_f32(inptr[idx0][ofs+1]); \
    x1 = v256_setall_f32(inptr[idx1][ofs+1]); \
    s##idx0 = v_fma(x0, w1, s##idx0); \
    s##idx1 = v_fma(x1, w1, s##idx1); \
    x0 = v256_setall_f32(inptr[idx0][ofs+2]); \
    x1 = v256_setall_f32(inptr[idx1][ofs+2]); \
    s##idx0 = v_fma(x0, w2, s##idx0); \
    s##idx1 = v_fma(x1, w2, s##idx1); \
    x0 = v256_setall_f32(inptr[idx0][ofs+3]); \
    x1 = v256_setall_f32(inptr[idx1][ofs+3]); \
    s##idx0 = v_fma(x0, w3, s##idx0); \
    s##idx1 = v_fma(x1, w3, s##idx1)

#undef CONV_UPDATE_LOOP_BODY
#define CONV_UPDATE_LOOP_BODY() \
    v_float32x8 x0, x1; \
    v_float32x8 w0, w1, w2, w3; \
    \
    w0 = v256_load(wptr + 0*K0); \
    w1 = v256_load(wptr + 1*K0); \
    w2 = v256_load(wptr + 2*K0); \
    w3 = v256_load(wptr + 3*K0); \
    \
    CONV_UPDATE_BLOCK2x8(0, 0, 1); \
    CONV_UPDATE_BLOCK2x8(0, 2, 3); \
    CONV_UPDATE_BLOCK2x8(0, 4, 5); \
    CONV_UPDATE_BLOCK2x8(0, 6, 7); \
    CONV_UPDATE_BLOCK2x8(0, 8, 9); \
    \
    w0 = v256_load(wptr + 4*K0); \
    w1 = v256_load(wptr + 5*K0); \
    w2 = v256_load(wptr + 6*K0); \
    w3 = v256_load(wptr + 7*K0); \
    \
    CONV_UPDATE_BLOCK2x8(4, 0, 1); \
    CONV_UPDATE_BLOCK2x8(4, 2, 3); \
    CONV_UPDATE_BLOCK2x8(4, 4, 5); \
    CONV_UPDATE_BLOCK2x8(4, 6, 7); \
    CONV_UPDATE_BLOCK2x8(4, 8, 9); \
    \
    inptr[0] += inpstep[0]; inptr[1] += inpstep[1]; \
    inptr[2] += inpstep[2]; inptr[3] += inpstep[3]; \
    inptr[4] += inpstep[4]; inptr[5] += inpstep[5]; \
    inptr[6] += inpstep[6]; inptr[7] += inpstep[7]; \
    inptr[8] += inpstep[8]; inptr[9] += inpstep[9]

#undef CONV_START_FINALIZE_OUT
#define CONV_START_FINALIZE_OUT() \
    v_float32x8 vscale = v256_load(scalebuf); \
    v_float32x8 vbias = v256_load(biasbuf); \
    v_float32x8 valpha = v256_load(alphabuf); \
    v_float32x8 vmaxval = v256_setall_f32(maxval)

#define CONV_ADD_RESIDUAL2(idx0, idx1) \
    s##idx0 = v_add(s##idx0, v256_load(tmpbuf + idx0*K0)); \
    s##idx1 = v_add(s##idx1, v256_load(tmpbuf + idx1*K0))

#undef CONV_FINALIZE_OUT2
#define CONV_FINALIZE_OUT2(idx0, idx1, add_residual2) \
    s##idx0 = v_fma(s##idx0, vscale, vbias); \
    s##idx1 = v_fma(s##idx1, vscale, vbias); \
    add_residual2(idx0, idx1); \
    s##idx0 = v_select(v_ge(s##idx0, zz), s##idx0, v_mul(s##idx0, valpha)); \
    s##idx1 = v_select(v_ge(s##idx1, zz), s##idx1, v_mul(s##idx1, valpha)); \
    s##idx0 = v_min(s##idx0, vmaxval); \
    s##idx1 = v_min(s##idx1, vmaxval); \
    v_store(outbuf + idx0*K0, s##idx0); \
    v_store(outbuf + idx1*K0, s##idx1)

#undef CONV_FINALIZE_OUT_ALL
#define CONV_FINALIZE_OUT_ALL() \
    CONV_START_FINALIZE_OUT(); \
    if (resptr) { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_RESIDUAL2); \
    } else { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_NO_RESIDUAL2); \
    }


#elif CV_SIMD128

/////////////////////////// generic branch for arch's with 128-bit SIMD /////////////////////////////

#undef CONV_INIT_SUMS
#define CONV_INIT_SUMS() \
    v_float32x4 zz = v_setzero_f32(); \
    v_float32x4 s0l = zz, s0h = zz, s1l = zz, s1h = zz; \
    v_float32x4 s2l = zz, s2h = zz, s3l = zz, s3h = zz; \
    v_float32x4 s4l = zz, s4h = zz, s5l = zz, s5h = zz; \
    v_float32x4 s6l = zz, s6h = zz, s7l = zz, s7h = zz; \
    v_float32x4 s8l = zz, s8h = zz, s9l = zz, s9h = zz

#undef CONV_UPDATE_BLOCK
#define CONV_UPDATE_BLOCK2x8(ofs, idx0, idx1) \
    x0 = v_setall_f32(inptr[idx0][ofs]); \
    x1 = v_setall_f32(inptr[idx1][ofs]); \
    s##idx0##l = v_fma(x0, w0l, s##idx0##l); \
    s##idx0##h = v_fma(x0, w0h, s##idx0##h); \
    s##idx1##l = v_fma(x1, w0l, s##idx1##l); \
    s##idx1##h = v_fma(x1, w0h, s##idx1##h); \
    x0 = v_setall_f32(inptr[idx0][ofs+1]); \
    x1 = v_setall_f32(inptr[idx1][ofs+1]); \
    s##idx0##l = v_fma(x0, w1l, s##idx0##l); \
    s##idx0##h = v_fma(x0, w1h, s##idx0##h); \
    s##idx1##l = v_fma(x1, w1l, s##idx1##l); \
    s##idx1##h = v_fma(x1, w1h, s##idx1##h); \
    x0 = v_setall_f32(inptr[idx0][ofs+2]); \
    x1 = v_setall_f32(inptr[idx1][ofs+2]); \
    s##idx0##l = v_fma(x0, w2l, s##idx0##l); \
    s##idx0##h = v_fma(x0, w2h, s##idx0##h); \
    s##idx1##l = v_fma(x1, w2l, s##idx1##l); \
    s##idx1##h = v_fma(x1, w2h, s##idx1##h); \
    x0 = v_setall_f32(inptr[idx0][ofs+3]); \
    x1 = v_setall_f32(inptr[idx1][ofs+3]); \
    s##idx0##l = v_fma(x0, w3l, s##idx0##l); \
    s##idx0##h = v_fma(x0, w3h, s##idx0##h); \
    s##idx1##l = v_fma(x1, w3l, s##idx1##l); \
    s##idx1##h = v_fma(x1, w3h, s##idx1##h)

#undef CONV_UPDATE_LOOP_BODY
#define CONV_UPDATE_LOOP_BODY() \
    v_float32x4 x0, x1; \
    v_float32x4 w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h; \
    \
    w0l = v_load(wptr + 0*K0); w0h = v_load(wptr + 0*K0 + 4); \
    w1l = v_load(wptr + 1*K0); w1h = v_load(wptr + 1*K0 + 4); \
    w2l = v_load(wptr + 2*K0); w2h = v_load(wptr + 2*K0 + 4); \
    w3l = v_load(wptr + 3*K0); w3h = v_load(wptr + 3*K0 + 4); \
    \
    CONV_UPDATE_BLOCK2x8(0, 0, 1); \
    CONV_UPDATE_BLOCK2x8(0, 2, 3); \
    CONV_UPDATE_BLOCK2x8(0, 4, 5); \
    CONV_UPDATE_BLOCK2x8(0, 6, 7); \
    CONV_UPDATE_BLOCK2x8(0, 8, 9); \
    \
    w0l = v_load(wptr + 4*K0); w0h = v_load(wptr + 4*K0 + 4); \
    w1l = v_load(wptr + 5*K0); w1h = v_load(wptr + 5*K0 + 4); \
    w2l = v_load(wptr + 6*K0); w2h = v_load(wptr + 6*K0 + 4); \
    w3l = v_load(wptr + 7*K0); w3h = v_load(wptr + 7*K0 + 4); \
    \
    CONV_UPDATE_BLOCK2x8(4, 0, 1); \
    CONV_UPDATE_BLOCK2x8(4, 2, 3); \
    CONV_UPDATE_BLOCK2x8(4, 4, 5); \
    CONV_UPDATE_BLOCK2x8(4, 6, 7); \
    CONV_UPDATE_BLOCK2x8(4, 8, 9); \
    \
    inptr[0] += inpstep[0]; inptr[1] += inpstep[1]; \
    inptr[2] += inpstep[2]; inptr[3] += inpstep[3]; \
    inptr[4] += inpstep[4]; inptr[5] += inpstep[5]; \
    inptr[6] += inpstep[6]; inptr[7] += inpstep[7]; \
    inptr[8] += inpstep[8]; inptr[9] += inpstep[9]

#undef CONV_START_FINALIZE_OUT
#define CONV_START_FINALIZE_OUT() \
    v_float32x4 vscale_lo = v_load(scalebuf), vscale_hi = v_load(scalebuf + 4); \
    v_float32x4 vbias_lo = v_load(biasbuf), vbias_hi = v_load(biasbuf + 4); \
    v_float32x4 valpha_lo = v_load(alphabuf), valpha_hi = v_load(alphabuf + 4); \
    v_float32x4 vmaxval = v_setall_f32(maxval)

#define CONV_ADD_RESIDUAL2(idx0, idx1) \
    s##idx0##l = v_add(s##idx0##l, v_load(tmpbuf + idx0*K0)); \
    s##idx0##h = v_add(s##idx0##h, v_load(tmpbuf + idx0*K0 + 4)); \
    s##idx1##l = v_add(s##idx1##l, v_load(tmpbuf + idx1*K0)); \
    s##idx1##h = v_add(s##idx1##h, v_load(tmpbuf + idx1*K0 + 4))

#undef CONV_FINALIZE_OUT2
#define CONV_FINALIZE_OUT2(idx0, idx1, add_residual2) \
    s##idx0##l = v_fma(s##idx0##l, vscale_lo, vbias_lo); \
    s##idx0##h = v_fma(s##idx0##h, vscale_hi, vbias_hi); \
    s##idx1##l = v_fma(s##idx1##l, vscale_lo, vbias_lo); \
    s##idx1##h = v_fma(s##idx1##h, vscale_hi, vbias_hi); \
    add_residual2(idx0, idx1); \
    s##idx0##l = v_select(v_ge(s##idx0##l, zz), s##idx0##l, v_mul(s##idx0##l, valpha_lo)); \
    s##idx0##h = v_select(v_ge(s##idx0##h, zz), s##idx0##h, v_mul(s##idx0##h, valpha_hi)); \
    s##idx1##l = v_select(v_ge(s##idx1##l, zz), s##idx1##l, v_mul(s##idx1##l, valpha_lo)); \
    s##idx1##h = v_select(v_ge(s##idx1##h, zz), s##idx1##h, v_mul(s##idx1##h, valpha_hi)); \
    s##idx0##l = v_min(s##idx0##l, vmaxval); \
    s##idx0##h = v_min(s##idx0##h, vmaxval); \
    s##idx1##l = v_min(s##idx1##l, vmaxval); \
    s##idx1##h = v_min(s##idx1##h, vmaxval); \
    v_store(outbuf + idx0*K0, s##idx0##l); \
    v_store(outbuf + idx0*K0 + 4, s##idx0##h); \
    v_store(outbuf + idx1*K0, s##idx1##l); \
    v_store(outbuf + idx1*K0 + 4, s##idx1##h)

#undef CONV_FINALIZE_OUT_ALL
#define CONV_FINALIZE_OUT_ALL() \
    CONV_START_FINALIZE_OUT(); \
    if (resptr) { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_RESIDUAL2); \
    } else { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_NO_RESIDUAL2); \
    }

// This universal path assumed K0 == vlanes(), which under m1 holds only at VLEN=256,
// so it is disabled on scalable backends as in #29180. The portable re-enable (a
// v_setvlmax<v_float32>(K0) universal intrinsic) was implemented and measured in #29619
// and rejected: capping vlanes() to a non-VLMAX value makes GCC emit a vsetvli per op
// instead of one per region, which slows down every RVV vector op in the library. A
// vector of exactly K0 lanes therefore needs native vsetvl, i.e. an accelerated backend
// behind cv_hal_dnn_conv32f -- which RVV now provides. See #29493 / #29619.
#elif 0  // CV_SIMD_SCALABLE: RVV goes through cv_hal_dnn_conv32f (#29493, #29619)

/////////////////////////// scalable (RVV) implementation /////////////////////////////
// K0 == vlanes(), so each of the 10 spatial positions needs exactly one vector
// accumulator (structurally identical to the AVX2 path, which uses one v_float32x8 per
// position for its K0=8). One K0-wide weight load is reused across all 10 positions, so
// the per-output-point load bottleneck of the scalar tail is amortized away. C0 (= vlanes())
// is a runtime value, so the c0 sweep is a loop rather than a fixed unroll.

#undef CONV_INIT_SUMS
#define CONV_INIT_SUMS() \
    v_float32 zz = vx_setzero_f32(); \
    v_float32 s0 = zz, s1 = zz, s2 = zz, s3 = zz, s4 = zz; \
    v_float32 s5 = zz, s6 = zz, s7 = zz, s8 = zz, s9 = zz

#undef CONV_UPDATE_LOOP_BODY
#define CONV_UPDATE_LOOP_BODY() \
    for (int _c0 = 0; _c0 < C0; _c0++) { \
        v_float32 _w = vx_load(wptr + _c0*K0); \
        s0 = v_fma(vx_setall_f32(inptr[0][_c0]), _w, s0); \
        s1 = v_fma(vx_setall_f32(inptr[1][_c0]), _w, s1); \
        s2 = v_fma(vx_setall_f32(inptr[2][_c0]), _w, s2); \
        s3 = v_fma(vx_setall_f32(inptr[3][_c0]), _w, s3); \
        s4 = v_fma(vx_setall_f32(inptr[4][_c0]), _w, s4); \
        s5 = v_fma(vx_setall_f32(inptr[5][_c0]), _w, s5); \
        s6 = v_fma(vx_setall_f32(inptr[6][_c0]), _w, s6); \
        s7 = v_fma(vx_setall_f32(inptr[7][_c0]), _w, s7); \
        s8 = v_fma(vx_setall_f32(inptr[8][_c0]), _w, s8); \
        s9 = v_fma(vx_setall_f32(inptr[9][_c0]), _w, s9); \
    } \
    inptr[0] += inpstep[0]; inptr[1] += inpstep[1]; \
    inptr[2] += inpstep[2]; inptr[3] += inpstep[3]; \
    inptr[4] += inpstep[4]; inptr[5] += inpstep[5]; \
    inptr[6] += inpstep[6]; inptr[7] += inpstep[7]; \
    inptr[8] += inpstep[8]; inptr[9] += inpstep[9]

#undef CONV_START_FINALIZE_OUT
#define CONV_START_FINALIZE_OUT() \
    v_float32 vscale = vx_load(scalebuf); \
    v_float32 vbias = vx_load(biasbuf); \
    v_float32 valpha = vx_load(alphabuf); \
    v_float32 vmaxval = vx_setall_f32(maxval)

#define CONV_ADD_RESIDUAL2(idx0, idx1) \
    s##idx0 = v_add(s##idx0, vx_load(tmpbuf + idx0*K0)); \
    s##idx1 = v_add(s##idx1, vx_load(tmpbuf + idx1*K0))

#undef CONV_FINALIZE_OUT2
#define CONV_FINALIZE_OUT2(idx0, idx1, add_residual2) \
    s##idx0 = v_fma(s##idx0, vscale, vbias); \
    s##idx1 = v_fma(s##idx1, vscale, vbias); \
    add_residual2(idx0, idx1); \
    s##idx0 = v_select(v_ge(s##idx0, zz), s##idx0, v_mul(s##idx0, valpha)); \
    s##idx1 = v_select(v_ge(s##idx1, zz), s##idx1, v_mul(s##idx1, valpha)); \
    s##idx0 = v_min(s##idx0, vmaxval); \
    s##idx1 = v_min(s##idx1, vmaxval); \
    v_store(outbuf + idx0*K0, s##idx0); \
    v_store(outbuf + idx1*K0, s##idx1)

#undef CONV_FINALIZE_OUT_ALL
#define CONV_FINALIZE_OUT_ALL() \
    CONV_START_FINALIZE_OUT(); \
    if (resptr) { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_RESIDUAL2); \
    } else { \
        CONV_FINALIZE_OUT2(0, 1, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(2, 3, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(4, 5, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(6, 7, CONV_ADD_NO_RESIDUAL2); \
        CONV_FINALIZE_OUT2(8, 9, CONV_ADD_NO_RESIDUAL2); \
    }

#else

#undef CONV_ENABLE_SIMD

#endif

#ifdef CONV_ENABLE_SIMD
static bool simdTailAdjust(int spat_block_size, int& p, int p0, int p1, int K0,
                            float*& outptr, const float*& resptr) {
    if (p + spat_block_size > p1) {
        if (p == p0) return true;
        int _p_new = p1 - spat_block_size;
        int _dp = _p_new - p;
        outptr += _dp * K0;
        if (resptr) resptr += _dp * K0;
        p = _p_new;
    }
    return false;
}

static void copyResidualBlock(bool aligned_k, int k_base, int k_count, int K0shift,
                               int K0, int planeblocks, int planesize, int spat_block_size,
                               float* tmpbuf, const float*& resptr) {
    if (resptr) {
        if (aligned_k) {
            memcpy(tmpbuf, resptr + k_base*planeblocks, spat_block_size*K0*sizeof(float));
        } else {
            for (int _kk = 0; _kk < k_count; ++_kk) {
                const int _k = k_base + _kk;
                int _kofs = (_k >> K0shift) * planesize + (_k & (K0-1));
                for (int _j = 0; _j < spat_block_size; _j++)
                    tmpbuf[_kk + _j*K0] = resptr[_kofs + _j*K0];
            }
        }
        resptr += spat_block_size*K0;
    }
}

static void scatterOutputBlock(bool aligned_k, int k_base, int k_count, int K0shift,
                                int K0, int planeblocks, int planesize, int spat_block_size,
                                float* outptr, const float* tmpbuf) {
    if (!aligned_k) {
        for (int _kk = 0; _kk < k_count; ++_kk) {
            const int _k = k_base + _kk;
            int _kofs = (_k >> K0shift) * planesize + (_k & (K0-1));
            for (int _j = 0; _j < spat_block_size; _j++)
                outptr[_kofs + _j*K0] = tmpbuf[_kk + _j*K0];
        }
    }
}
#endif // CONV_ENABLE_SIMD

static void loadScalarResidual(const float* resptr, int k_base, int k_count, int K0shift,
                                int K0, int planesize, float* resbuf) {
    if (resptr) {
        for (int _kk = 0; _kk < k_count; ++_kk) {
            const int _k = k_base + _kk;
            int _kofs = (_k >> K0shift) * planesize + (_k & (K0-1));
            resbuf[_kk] = resptr[_kofs];
        }
    }
}

static void callActivationScalar(ActivationFunc activation, float* outbuf, int K0, const float* activParams) {
    if (activation) activation(outbuf, outbuf, K0, activParams);
}

static void scatterScalarOut(bool aligned_k, int k_base, int k_count, int K0shift,
                              int K0, int planesize, float* outptr, const float* outbuf) {
    if (!aligned_k) {
        for (int _kk = 0; _kk < k_count; _kk++) {
            const int _k = k_base + _kk;
            int _kofs = (_k >> K0shift) * planesize + (_k & (K0-1));
            outptr[_kofs] = outbuf[_kk];
        }
    }
}

// Architecture-specific: initialize scalar accumulators for a single output point.
#if CV_SIMD256
#define CONV_INIT_SCALAR_SUMS() \
    v_float32x8 zz = v256_setzero_f32(); \
    v_float32x8 s0 = zz
#elif CV_SIMD128
#define CONV_INIT_SCALAR_SUMS() \
    v_float32x4 zz = v_setzero_f32(); \
    v_float32x4 s0 = zz, s1 = zz
#elif 0  // CV_SIMD_SCALABLE: RVV temporarily disabled for the m1 switch (#29493)
#define CONV_INIT_SCALAR_SUMS() \
    v_float32 zz = vx_setzero_f32(); \
    v_float32 s0 = zz
#else
#define CONV_INIT_SCALAR_SUMS() \
    for (int _ks = 0; _ks < K0; _ks++) tmpbuf[_ks] = 0.f
#endif

#if CV_SIMD256
#define CONV_FINALIZE_SCALAR_OUT(outbuf) \
    { \
        v_float32x8 _vsc = v256_load(scalebuf); \
        v_float32x8 _vbi = v256_load(biasbuf); \
        v_float32x8 _val = v256_load(alphabuf); \
        v_float32x8 _vmx = v256_setall_f32(maxval); \
        s0 = v_fma(s0, _vsc, _vbi); \
        s0 = v_add(s0, v256_load(resbuf)); \
        s0 = v_select(v_ge(s0, zz), s0, v_mul(s0, _val)); \
        s0 = v_min(s0, _vmx); \
        v_store((outbuf), s0); \
    }
#elif CV_SIMD128
#define CONV_FINALIZE_SCALAR_OUT(outbuf) \
    { \
        v_float32x4 _vsc_lo = v_load(scalebuf), _vsc_hi = v_load(scalebuf + 4); \
        v_float32x4 _vbi_lo = v_load(biasbuf),  _vbi_hi = v_load(biasbuf + 4); \
        v_float32x4 _val_lo = v_load(alphabuf),  _val_hi = v_load(alphabuf + 4); \
        v_float32x4 _vmx = v_setall_f32(maxval); \
        s0 = v_fma(s0, _vsc_lo, _vbi_lo); \
        s1 = v_fma(s1, _vsc_hi, _vbi_hi); \
        s0 = v_add(s0, v_load(resbuf)); \
        s1 = v_add(s1, v_load(resbuf + 4)); \
        s0 = v_select(v_ge(s0, zz), s0, v_mul(s0, _val_lo)); \
        s1 = v_select(v_ge(s1, zz), s1, v_mul(s1, _val_hi)); \
        s0 = v_min(s0, _vmx); s1 = v_min(s1, _vmx); \
        v_store((outbuf), s0); v_store((outbuf) + 4, s1); \
    }
#elif 0  // CV_SIMD_SCALABLE: RVV temporarily disabled for the m1 switch (#29493)
#define CONV_FINALIZE_SCALAR_OUT(outbuf) \
    { \
        v_float32 _vsc = vx_load(scalebuf); \
        v_float32 _vbi = vx_load(biasbuf); \
        v_float32 _val = vx_load(alphabuf); \
        v_float32 _vmx = vx_setall_f32(maxval); \
        s0 = v_fma(s0, _vsc, _vbi); \
        s0 = v_add(s0, vx_load(resbuf)); \
        s0 = v_select(v_ge(s0, zz), s0, v_mul(s0, _val)); \
        s0 = v_min(s0, _vmx); \
        v_store((outbuf), s0); \
    }
#else
#define CONV_FINALIZE_SCALAR_OUT(outbuf) \
    for (int _kk = 0; _kk < K0; _kk++) { \
        float _v = tmpbuf[_kk]*scalebuf[_kk] + biasbuf[_kk] + resbuf[_kk]; \
        _v = std::min(_v*(_v >= 0 ? 1.f : alphabuf[_kk]), maxval); \
        (outbuf)[_kk] = _v; \
    }
#endif

// RVV uses the generic runtime-C0 path below; the C0=8-specialized kernels are
// unused on scalable backends, so do not compile them there (avoids -Wunused-function).
#if !CV_SIMD_SCALABLE

// Specialized 1x1 convolution kernel with stride=1.
static void conv32fC8_1x1(const void* inp__, const void* residual__, void* out__,
                           const ConvState& cs, const void* weights__,
                           const float* scale__, const float* bias__)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int K_ = outshape.channels();
    int ndims_ = outshape.dims;
    int N = outshape[0];
    int D_ = ndims_ >= 6 ? outshape[ndims_ - 4] : 1;
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = D_*H_*W_;
    size_t outtotal = outshape.total();

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    int total_blocks = N * cs.ngroups * Kblk_;

    if ((K_/cs.ngroups) % inpshape.back() != 0) {
        memset(out__, 0, outtotal*sizeof(float));
    }

    const double pix_macs = convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks, planeblocks_, pix_macs);
    int total_tasks = total_blocks * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int SPAT_BLOCK_SIZE = 10;
        constexpr int C0shift = 3, K0shift = C0shift;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;

        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int ndims = ndims_;
        int Di = ndims >= 6 ? inpshape[ndims-4] : 1;
        int Hi = ndims >= 5 ? inpshape[ndims-3] : 1;
        int Wi = inpshape[ndims-2];
        int iplanesize = Di*Hi*Wi*C0;

        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebuf[K0], biasbuf[K0], alphabuf[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * Kblk);
            const int rem = block_id - n * (ngroups * Kblk);
            const int g = rem / Kblk;
            const int kblk = rem - g * Kblk;

            const int k_base = g * Kg + kblk * K0;
            if (k_base >= K) continue;

            const int k_count = std::min(std::min(K0, Kg - kblk*K0), K - k_base);
            bool aligned_k = (k_base & (K0-1)) == 0 && k_count == K0;

            const int c_start  = g * Cg;
            const int c00      = c_start & (C0-1);
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (c00 + Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptr = (float*)weights__ + (g*Kblk + kblk)*(1*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, k_count, k_base, scaleptr, biasptr, scalebuf, biasbuf, alphabuf, K0);

            float* outptr = (float*)out__ + n*(K1*planesize) + p0*K0;
            const float* resptr = residual__ ? (float*)residual__ + n*(K1*planesize) + p0*K0 : nullptr;
            float tmpbuf[SPAT_BLOCK_SIZE*K0] = {};
            int p = p0;

        #ifdef CONV_ENABLE_SIMD
            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (simdTailAdjust(SPAT_BLOCK_SIZE, p, p0, p1, K0, outptr, resptr)) break;
                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);
                CONV_INIT_SUMS();

                const float* inptr[SPAT_BLOCK_SIZE];
                int inpstep[SPAT_BLOCK_SIZE];
                for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                    inptr[j] = inpbaseptr + (size_t)(p + j) * C0;
                    inpstep[j] = iplanesize;
                }
                const float* wptr = wbaseptr;
                for (int c1 = 0; c1 < cblocks; c1++, wptr += C0*K0) {
                    CONV_UPDATE_LOOP_BODY();
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);
            }
        #endif

            float resbuf[K0] = {};

            for (; p < p1; p++, outptr += K0, resptr += (resptr ? K0 : 0))
            {
                CONV_INIT_SCALAR_SUMS();
                loadScalarResidual(resptr, k_base, k_count, K0shift, K0, planesize, resbuf);

                const float* inptr = inpbaseptr + (size_t)p * C0;
                const float* wptr = wbaseptr;

                for (int c1 = 0; c1 < cblocks; ++c1, inptr += iplanesize, wptr += K0*C0) {
                #if CV_SIMD256
                    v_float32x8 w, x;
                    #undef CONV_UPDATE_BLOCK1
                    #define CONV_UPDATE_BLOCK1(ofs) \
                        w = v256_load(wptr + ofs*K0); \
                        x = v256_setall_f32(inptr[ofs]); \
                        s0 = v_fma(x, w, s0)
                    CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                    CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                    CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                    CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                #elif CV_SIMD128
                    v_float32x4 w0, w1, x;
                    #undef CONV_UPDATE_BLOCK1
                    #define CONV_UPDATE_BLOCK1(ofs) \
                        w0 = v_load(wptr + ofs*K0); w1 = v_load(wptr + ofs*K0 + 4); \
                        x = v_setall_f32(inptr[ofs]); \
                        s0 = v_fma(x, w0, s0); s1 = v_fma(x, w1, s1)
                    CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                    CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                    CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                    CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                #else
                    for (int c0 = 0; c0 < C0; ++c0) {
                        const float xval = inptr[c0];
                        for (int kk = 0; kk < K0; ++kk)
                            tmpbuf[kk] += xval * wptr[c0*K0 + kk];
                    }
                #endif
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_SCALAR_OUT(outbuf);
                callActivationScalar(activation, outbuf, K0, activParams);
                scatterScalarOut(aligned_k, k_base, k_count, K0shift, K0, planesize, outptr, outbuf);
            }
        }
    }, nstripes);
}

#if CV_SIMD256 && defined(__AVX2__)
// 1x1 stride-1 conv, 6x16 AVX2 tile over 2 Kblks (16 Cout) per task.
// Dispatcher requires Kblk even, K%K0==0, ngroups==1.
static void conv32fC8_1x1_kpair(const void* inp__, const void* residual__, void* out__,
                                 const ConvState& cs, const void* weights__,
                                 const float* scale__, const float* bias__)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int ndims_ = outshape.dims;
    int N = outshape[0];
    int D_ = ndims_ >= 6 ? outshape[ndims_ - 4] : 1;
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = D_*H_*W_;

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    CV_Assert((Kblk_ & 1) == 0);
    int Kpair_ = Kblk_ / 2;
    int total_blocks_pair = N * cs.ngroups * Kpair_;

    const double pix_macs = 2 * convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks_pair, planeblocks_, pix_macs);
    int total_tasks = total_blocks_pair * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks_pair * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int SPAT_BLOCK_SIZE = 6;
        constexpr int C0shift = 3;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Kpair = Kpair_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;

        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int ndims = ndims_;
        int Di = ndims >= 6 ? inpshape[ndims-4] : 1;
        int Hi = ndims >= 5 ? inpshape[ndims-3] : 1;
        int Wi = inpshape[ndims-2];
        int iplanesize = Di*Hi*Wi*C0;

        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebufA[K0], biasbufA[K0], alphabufA[K0];
        float scalebufB[K0], biasbufB[K0], alphabufB[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * Kpair);
            const int rem = block_id - n * (ngroups * Kpair);
            const int g = rem / Kpair;
            const int kpair_idx = rem - g * Kpair;
            const int kblkA = kpair_idx * 2;
            const int kblkB = kpair_idx * 2 + 1;

            const int k_baseA = g * Kg + kblkA * K0;
            const int k_baseB = g * Kg + kblkB * K0;
            if (k_baseB >= K) continue;

            const int c_start  = g * Cg;
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptrA = (float*)weights__ + (g*Kblk + kblkA)*(1*C1Max*C0*K0);
            const float* wbaseptrB = (float*)weights__ + (g*Kblk + kblkB)*(1*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, K0, k_baseA, scaleptr, biasptr, scalebufA, biasbufA, alphabufA, K0);
            fillCoeffBufs(fastActivation, activParams, defaultAlpha, K0, k_baseB, scaleptr, biasptr, scalebufB, biasbufB, alphabufB, K0);

            float* outbaseA = (float*)out__ + n*(K1*planesize) + k_baseA*planeblocks;
            float* outbaseB = (float*)out__ + n*(K1*planesize) + k_baseB*planeblocks;
            const float* resbaseA = residual__ ? (float*)residual__ + n*(K1*planesize) + k_baseA*planeblocks : nullptr;
            const float* resbaseB = residual__ ? (float*)residual__ + n*(K1*planesize) + k_baseB*planeblocks : nullptr;

            const __m256 vscaleA = _mm256_loadu_ps(scalebufA);
            const __m256 vbiasA  = _mm256_loadu_ps(biasbufA);
            const __m256 valphaA = _mm256_loadu_ps(alphabufA);
            const __m256 vscaleB = _mm256_loadu_ps(scalebufB);
            const __m256 vbiasB  = _mm256_loadu_ps(biasbufB);
            const __m256 valphaB = _mm256_loadu_ps(alphabufB);
            const __m256 vmaxval = _mm256_set1_ps(maxval);
            const __m256 vzero   = _mm256_setzero_ps();

            int p = p0;
            for (; p + SPAT_BLOCK_SIZE <= p1; p += SPAT_BLOCK_SIZE)
            {
                __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
                __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
                __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
                __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
                __m256 s4a = _mm256_setzero_ps(), s4b = _mm256_setzero_ps();
                __m256 s5a = _mm256_setzero_ps(), s5b = _mm256_setzero_ps();

                const float* inptr[SPAT_BLOCK_SIZE];
                for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                    inptr[j] = inpbaseptr + (size_t)(p + j) * C0;
                }
                const float* wptrA = wbaseptrA;
                const float* wptrB = wbaseptrB;

                for (int c1 = 0; c1 < cblocks; c1++) {
                    #define KPAIR_FMA_STEP(kk) do { \
                        __m256 wa = _mm256_loadu_ps(wptrA + (kk)*K0); \
                        __m256 wb = _mm256_loadu_ps(wptrB + (kk)*K0); \
                        __m256 x; \
                        x = _mm256_broadcast_ss(&inptr[0][kk]); s0a = _mm256_fmadd_ps(x, wa, s0a); s0b = _mm256_fmadd_ps(x, wb, s0b); \
                        x = _mm256_broadcast_ss(&inptr[1][kk]); s1a = _mm256_fmadd_ps(x, wa, s1a); s1b = _mm256_fmadd_ps(x, wb, s1b); \
                        x = _mm256_broadcast_ss(&inptr[2][kk]); s2a = _mm256_fmadd_ps(x, wa, s2a); s2b = _mm256_fmadd_ps(x, wb, s2b); \
                        x = _mm256_broadcast_ss(&inptr[3][kk]); s3a = _mm256_fmadd_ps(x, wa, s3a); s3b = _mm256_fmadd_ps(x, wb, s3b); \
                        x = _mm256_broadcast_ss(&inptr[4][kk]); s4a = _mm256_fmadd_ps(x, wa, s4a); s4b = _mm256_fmadd_ps(x, wb, s4b); \
                        x = _mm256_broadcast_ss(&inptr[5][kk]); s5a = _mm256_fmadd_ps(x, wa, s5a); s5b = _mm256_fmadd_ps(x, wb, s5b); \
                    } while (0)

                    KPAIR_FMA_STEP(0); KPAIR_FMA_STEP(1);
                    KPAIR_FMA_STEP(2); KPAIR_FMA_STEP(3);
                    KPAIR_FMA_STEP(4); KPAIR_FMA_STEP(5);
                    KPAIR_FMA_STEP(6); KPAIR_FMA_STEP(7);
                    #undef KPAIR_FMA_STEP

                    wptrA += C0*K0;
                    wptrB += C0*K0;
                    inptr[0] += iplanesize; inptr[1] += iplanesize;
                    inptr[2] += iplanesize; inptr[3] += iplanesize;
                    inptr[4] += iplanesize; inptr[5] += iplanesize;
                }

                float* outA = outbaseA + (size_t)p * K0;
                float* outB = outbaseB + (size_t)p * K0;

                #define KPAIR_FINALIZE(idx) do { \
                    __m256 sa = _mm256_fmadd_ps(s##idx##a, vscaleA, vbiasA); \
                    __m256 sb = _mm256_fmadd_ps(s##idx##b, vscaleB, vbiasB); \
                    if (resbaseA) { \
                        sa = _mm256_add_ps(sa, _mm256_loadu_ps(resbaseA + (size_t)(p + idx) * K0)); \
                        sb = _mm256_add_ps(sb, _mm256_loadu_ps(resbaseB + (size_t)(p + idx) * K0)); \
                    } \
                    __m256 maskA = _mm256_cmp_ps(sa, vzero, _CMP_GE_OQ); \
                    __m256 maskB = _mm256_cmp_ps(sb, vzero, _CMP_GE_OQ); \
                    sa = _mm256_blendv_ps(_mm256_mul_ps(sa, valphaA), sa, maskA); \
                    sb = _mm256_blendv_ps(_mm256_mul_ps(sb, valphaB), sb, maskB); \
                    sa = _mm256_min_ps(sa, vmaxval); \
                    sb = _mm256_min_ps(sb, vmaxval); \
                    _mm256_storeu_ps(outA + (size_t)idx * K0, sa); \
                    _mm256_storeu_ps(outB + (size_t)idx * K0, sb); \
                } while (0)

                KPAIR_FINALIZE(0); KPAIR_FINALIZE(1); KPAIR_FINALIZE(2);
                KPAIR_FINALIZE(3); KPAIR_FINALIZE(4); KPAIR_FINALIZE(5);
                #undef KPAIR_FINALIZE

                if (activation) {
                    activation(outA, outA, SPAT_BLOCK_SIZE*K0, activParams);
                    activation(outB, outB, SPAT_BLOCK_SIZE*K0, activParams);
                }
            }

            // Scalar tail.
            for (; p < p1; p++)
            {
                __m256 sa = _mm256_setzero_ps();
                __m256 sb = _mm256_setzero_ps();

                const float* inptr = inpbaseptr + (size_t)p * C0;
                const float* wptrA_s = wbaseptrA;
                const float* wptrB_s = wbaseptrB;

                for (int c1 = 0; c1 < cblocks; ++c1, inptr += iplanesize, wptrA_s += K0*C0, wptrB_s += K0*C0) {
                    for (int kk = 0; kk < C0; kk++) {
                        __m256 wa = _mm256_loadu_ps(wptrA_s + kk*K0);
                        __m256 wb = _mm256_loadu_ps(wptrB_s + kk*K0);
                        __m256 x  = _mm256_broadcast_ss(&inptr[kk]);
                        sa = _mm256_fmadd_ps(x, wa, sa);
                        sb = _mm256_fmadd_ps(x, wb, sb);
                    }
                }

                sa = _mm256_fmadd_ps(sa, vscaleA, vbiasA);
                sb = _mm256_fmadd_ps(sb, vscaleB, vbiasB);
                if (resbaseA) {
                    sa = _mm256_add_ps(sa, _mm256_loadu_ps(resbaseA + (size_t)p * K0));
                    sb = _mm256_add_ps(sb, _mm256_loadu_ps(resbaseB + (size_t)p * K0));
                }
                __m256 maskA = _mm256_cmp_ps(sa, vzero, _CMP_GE_OQ);
                __m256 maskB = _mm256_cmp_ps(sb, vzero, _CMP_GE_OQ);
                sa = _mm256_blendv_ps(_mm256_mul_ps(sa, valphaA), sa, maskA);
                sb = _mm256_blendv_ps(_mm256_mul_ps(sb, valphaB), sb, maskB);
                sa = _mm256_min_ps(sa, vmaxval);
                sb = _mm256_min_ps(sb, vmaxval);

                float* outA_s = outbaseA + (size_t)p * K0;
                float* outB_s = outbaseB + (size_t)p * K0;
                _mm256_storeu_ps(outA_s, sa);
                _mm256_storeu_ps(outB_s, sb);

                if (activation) {
                    activation(outA_s, outA_s, K0, activParams);
                    activation(outB_s, outB_s, K0, activParams);
                }
            }
        }
    }, nstripes);
}
#endif // CV_SIMD256 && __AVX2__

// Specialized 2D 3x3 convolution kernel with stride=1, dilation=1.
static void conv32fC8_3x3s1(const void* inp__, const void* residual__, void* out__,
                              const ConvState& cs, const void* weights__,
                              const float* scale__, const float* bias__, int kblk0)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int K_ = outshape.channels();
    int ndims_ = outshape.dims;
    int N = outshape[0];
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = H_*W_;
    size_t outtotal = outshape.total();

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    const int nKblk_ = Kblk_ - kblk0;  // the blocks before kblk0 are done by the caller
    int total_blocks = N * cs.ngroups * nKblk_;

    if ((K_/cs.ngroups) % inpshape.back() != 0) {
        memset(out__, 0, outtotal*sizeof(float));
    }

    const double pix_macs = convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks, planeblocks_, pix_macs);
    int total_tasks = total_blocks * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int SPAT_BLOCK_SIZE = 10;
        constexpr int C0shift = 3, K0shift = C0shift;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;
        int W = W_;
        int Hi = ndims_ >= 5 ? inpshape[ndims_-3] : 1;
        int Wi = inpshape[ndims_-2];
        const int padY = cs.pads[1], padX = cs.pads[2];
        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;
        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int iplanesize = Hi*Wi*C0;

    #ifdef CONV_ENABLE_SIMD
        constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
        int innerY0 = cs.inner[1], innerY1 = cs.inner[MAX_CONV_DIMS+1];
        int innerX0 = cs.inner[2], innerX1 = cs.inner[MAX_CONV_DIMS+2];
    #endif

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebuf[K0], biasbuf[K0], alphabuf[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * nKblk_);
            const int rem = block_id - n * (ngroups * nKblk_);
            const int g = rem / nKblk_;
            const int kblk = kblk0 + rem - g * nKblk_;

            const int k_base = g * Kg + kblk * K0;
            if (k_base >= K) continue;

            const int k_count = std::min(std::min(K0, Kg - kblk*K0), K - k_base);
            bool aligned_k = (k_base & (K0-1)) == 0 && k_count == K0;

            const int c_start  = g * Cg;
            const int c00      = c_start & (C0-1);
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (c00 + Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptr = (float*)weights__ + (g*Kblk + kblk)*(9*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, k_count, k_base, scaleptr, biasptr, scalebuf, biasbuf, alphabuf, K0);

            float* outptr = (float*)out__ + n*(K1*planesize) + p0*K0;
            const float* resptr = residual__ ? (float*)residual__ + n*(K1*planesize) + p0*K0 : nullptr;
            float tmpbuf[SPAT_BLOCK_SIZE*K0] = {};
            int p = p0;

        #ifdef CONV_ENABLE_SIMD
            int inp_ofs[9];
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++)
                    inp_ofs[ky*3 + kx] = (ky * Wi + kx) * C0;
            float zbuf[C0] = {};
            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (simdTailAdjust(SPAT_BLOCK_SIZE, p, p0, p1, K0, outptr, resptr)) break;
                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);

                CONV_INIT_SUMS();

                bool all_inner = false;
                int yi_base, xi_base;

                if ((p % W) + SPAT_BLOCK_SIZE <= W) {
                    int yj = p / W;
                    int xj = p - yj * W;
                    yi_base = yj - padY;
                    xi_base = xj - padX;
                    bool y_inner = (yj >= innerY0 && yj < innerY1);
                    all_inner = y_inner && (xj >= innerX0) &&
                                (xj + SPAT_BLOCK_SIZE - 1 < innerX1);
                } else {
                    int yj = p / W;
                    int xj = p - yj * W;
                    yi_base = yj - padY;
                    xi_base = xj - padX;
                }

                if (all_inner) {
                    const float* inp_yx_base0 = inpbaseptr + (yi_base * Wi + xi_base) * C0;

                    const float* inp_pos[SPAT_BLOCK_SIZE];
                    for (int j = 0; j < SPAT_BLOCK_SIZE; j++)
                        inp_pos[j] = inp_yx_base0 + j * C0;

                    for (int kpos = 0; kpos < 9; kpos++) {
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        const int kofs = inp_ofs[kpos];
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const int c1_ofs = c1 * iplanesize;
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                inptr[j] = inp_pos[j] + kofs + c1_ofs;
                                inpstep[j] = 0;
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                } else {
                    int yi_arr[SPAT_BLOCK_SIZE], xi_arr[SPAT_BLOCK_SIZE];
                    bool inner_arr[SPAT_BLOCK_SIZE];
                    bool same_row = ((p % W) + SPAT_BLOCK_SIZE <= W);

                    if (same_row) {
                        int yj = p / W;
                        int xj = p - yj * W;
                        bool y_inner = (yj >= innerY0 && yj < innerY1);
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            yi_arr[j] = yj - padY;
                            xi_arr[j] = xj + j - padX;
                            inner_arr[j] = y_inner && ((xj + j) >= innerX0 && (xj + j) < innerX1);
                        }
                    } else {
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int pj = p + j;
                            int yj = pj / W;
                            int xj = pj - yj * W;
                            yi_arr[j] = yj - padY;
                            xi_arr[j] = xj - padX;
                            inner_arr[j] = (yj >= innerY0 && yj < innerY1) &&
                                        (xj >= innerX0 && xj < innerX1);
                        }
                    }
                    int inp_spatial_ofs[9][SPAT_BLOCK_SIZE];
                    for (int kpos = 0; kpos < 9; kpos++) {
                        int ky = kpos / 3, kx = kpos % 3;
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int yij = yi_arr[j] + ky;
                            int xij = xi_arr[j] + kx;
                            if (inner_arr[j] ||
                                (((unsigned)yij < (unsigned)Hi) &
                                ((unsigned)xij < (unsigned)Wi))) {
                                inp_spatial_ofs[kpos][j] = (yij * Wi + xij) * C0;
                            } else {
                                inp_spatial_ofs[kpos][j] = -1;
                            }
                        }
                    }

                    for (int kpos = 0; kpos < 9; kpos++) {
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const float* inpbase_c1 = inpbaseptr + c1 * iplanesize;
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                int ofs = inp_spatial_ofs[kpos][j];
                                inptr[j] = (ofs >= 0) ? inpbase_c1 + ofs : zbuf;
                                inpstep[j] = 0;
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);
            }
        #endif // CONV_ENABLE_SIMD

            float resbuf[K0] = {};

            for (; p < p1; p++, outptr += K0, resptr += (resptr ? K0 : 0))
            {
                int yj = p / W;
                int xj = p - yj * W;
                int yi_s = yj - padY;
                int xi_s = xj - padX;

                CONV_INIT_SCALAR_SUMS();
                loadScalarResidual(resptr, k_base, k_count, K0shift, K0, planesize, resbuf);

                for (int ky = 0; ky < 3; ky++) {
                    int yi = yi_s + ky;
                    if ((unsigned)yi >= (unsigned)Hi) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int xi = xi_s + kx;
                        if ((unsigned)xi >= (unsigned)Wi) continue;
                        int kpos = ky*3 + kx;
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        const float* inptr_s = inpbaseptr;
                        for (int c1 = 0; c1 < cblocks; ++c1, inptr_s += iplanesize) {
                            const float* inptr = inptr_s + (yi*Wi + xi)*C0;
                            const float* wptr = kwptr + c1 * C0 * K0;
                        #if CV_SIMD256
                            v_float32x8 w, xv;
                            #undef CONV_UPDATE_BLOCK1
                            #define CONV_UPDATE_BLOCK1(ofs) \
                                w = v256_load(wptr + ofs*K0); \
                                xv = v256_setall_f32(inptr[ofs]); \
                                s0 = v_fma(xv, w, s0)
                            CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                            CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                            CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                            CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                        #elif CV_SIMD128
                            v_float32x4 w0, w1, xv;
                            #undef CONV_UPDATE_BLOCK1
                            #define CONV_UPDATE_BLOCK1(ofs) \
                                w0 = v_load(wptr + ofs*K0); w1 = v_load(wptr + ofs*K0 + 4); \
                                xv = v_setall_f32(inptr[ofs]); \
                                s0 = v_fma(xv, w0, s0); s1 = v_fma(xv, w1, s1)
                            CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                            CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                            CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                            CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                        #else
                            for (int c0 = 0; c0 < C0; ++c0) {
                                const float xval = inptr[c0];
                                for (int kk = 0; kk < K0; ++kk)
                                    tmpbuf[kk] += xval * wptr[c0*K0 + kk];
                            }
                        #endif
                        }
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_SCALAR_OUT(outbuf);
                callActivationScalar(activation, outbuf, K0, activParams);
                scatterScalarOut(aligned_k, k_base, k_count, K0shift, K0, planesize, outptr, outbuf);
            }
        }
    }, nstripes);
}

#if CV_SIMD256 && defined(__AVX2__)
// Fast AVX2/AVX-512 3x3 conv for any stride: computes two blocks of 8 output channels at once.
// Covers the first Kpair_ pairs of full blocks.
static void conv32fC8_3x3_kpair(const void* inp__, const void* residual__, void* out__,
                                const ConvState& cs, const void* weights__,
                                const float* scale__, const float* bias__, int Kpair_)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int ndims_ = outshape.dims;
    int N = outshape[0];
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = H_*W_;

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    int total_blocks_pair = N * cs.ngroups * Kpair_;

    const double pix_macs = 2 * convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks_pair, planeblocks_, pix_macs);
    int total_tasks = total_blocks_pair * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks_pair * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int C0shift = 3;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Kpair = Kpair_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;
        const int W = W_;
        const int Hi = ndims_ >= 5 ? inpshape[ndims_-3] : 1;
        const int Wi = inpshape[ndims_-2];
        const int padY = cs.pads[1], padX = cs.pads[2];
        const int SY = cs.strides[1], SX = cs.strides[2];
        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int iplanesize = Hi*Wi*C0;

        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebufA[K0], biasbufA[K0], alphabufA[K0];
        float scalebufB[K0], biasbufB[K0], alphabufB[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * Kpair);
            const int rem = block_id - n * (ngroups * Kpair);
            const int g = rem / Kpair;
            const int kpair_idx = rem - g * Kpair;
            const int kblkA = kpair_idx * 2;
            const int kblkB = kpair_idx * 2 + 1;

            const int k_baseA = g * Kg + kblkA * K0;
            const int k_baseB = g * Kg + kblkB * K0;
            if (k_baseB >= K) continue;

            const int c_start  = g * Cg;
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptrA = (float*)weights__ + (g*Kblk + kblkA)*(9*C1Max*C0*K0);
            const float* wbaseptrB = (float*)weights__ + (g*Kblk + kblkB)*(9*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, K0, k_baseA, scaleptr, biasptr, scalebufA, biasbufA, alphabufA, K0);
            fillCoeffBufs(fastActivation, activParams, defaultAlpha, K0, k_baseB, scaleptr, biasptr, scalebufB, biasbufB, alphabufB, K0);

            float* outbaseA = (float*)out__ + n*(K1*planesize) + k_baseA*planeblocks;
            float* outbaseB = (float*)out__ + n*(K1*planesize) + k_baseB*planeblocks;
            const float* resbaseA = residual__ ? (float*)residual__ + n*(K1*planesize) + k_baseA*planeblocks : nullptr;
            const float* resbaseB = residual__ ? (float*)residual__ + n*(K1*planesize) + k_baseB*planeblocks : nullptr;

#if CV_AVX512_SKX
            // 10 output positions per step, 16 output channels in each register.
            constexpr int NPOS = 10;
            const __m512 vscale = v512_load_halves(scalebufA, scalebufB).val;
            const __m512 vbias = v512_load_halves(biasbufA, biasbufB).val;
            const __m512 valpha = v512_load_halves(alphabufA, alphabufB).val;
            // Loaded from an array: with _mm512_set1_ps(maxval) MSVC 2019 used 9, the final
            // value of the kpos counter below, as the limit from the second block on.
            float maxvalbuf[K0];
            std::fill_n(maxvalbuf, K0, maxval);
            const __m512 vmaxval = v512_load_halves(maxvalbuf, maxvalbuf).val;
            const float zbuf[C0] = {};
            // The sums are separate variables: Clang keeps an array of them in memory.
            #define KPAIR3_512_POSITIONS(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9)

            for (int p = p0; p < p1; p += NPOS)
            {
                const int npos = std::min(NPOS, p1 - p);
                int yi[NPOS], xi[NPOS];
                for (int j = 0; j < NPOS; j++) {
                    const int yj = (p + j) / W;
                    // Positions past the range read only zeros and are not stored.
                    yi[j] = j < npos ? yj*SY - padY : -3;
                    xi[j] = (p + j - yj*W)*SX - padX;
                }

                #define KPAIR3_512_INIT(j) __m512 s##j = _mm512_setzero_ps();
                KPAIR3_512_POSITIONS(KPAIR3_512_INIT)
                #undef KPAIR3_512_INIT

                for (int kpos = 0; kpos < 9; kpos++) {
                    const float* in[NPOS];
                    int step[NPOS];
                    for (int j = 0; j < NPOS; j++) {
                        const int y = yi[j] + kpos / 3, x = xi[j] + kpos % 3;
                        const bool inside = (unsigned)y < (unsigned)Hi && (unsigned)x < (unsigned)Wi;
                        in[j] = inside ? inpbaseptr + (y*Wi + x)*C0 : zbuf;
                        step[j] = inside ? iplanesize : 0;
                    }
                    const float* wA = wbaseptrA + kpos * C1Max * C0 * K0;
                    const float* wB = wbaseptrB + kpos * C1Max * C0 * K0;
                    for (int c1 = 0; c1 < cblocks; c1++) {
                        #define KPAIR3_512_BASE(j) const float* b##j = in[j];
                        KPAIR3_512_POSITIONS(KPAIR3_512_BASE)
                        #undef KPAIR3_512_BASE
                        for (int kk = 0; kk < C0; kk++, wA += K0, wB += K0) {
                            const __m512 w = v512_load_halves(wA, wB).val;
                            #define KPAIR3_512_FMA(j) s##j = _mm512_fmadd_ps(_mm512_set1_ps(b##j[kk]), w, s##j);
                            KPAIR3_512_POSITIONS(KPAIR3_512_FMA)
                            #undef KPAIR3_512_FMA
                        }
                        for (int j = 0; j < NPOS; j++)
                            in[j] += step[j];
                    }
                }

                const __m512 sum[NPOS] = {s0, s1, s2, s3, s4, s5, s6, s7, s8, s9};
                float* outA = outbaseA + (size_t)p * K0;
                float* outB = outbaseB + (size_t)p * K0;
                for (int j = 0; j < npos; j++) {
                    __m512 v = _mm512_fmadd_ps(sum[j], vscale, vbias);
                    if (resbaseA)
                        v = _mm512_add_ps(v, v512_load_halves(resbaseA + (size_t)(p + j) * K0,
                                                              resbaseB + (size_t)(p + j) * K0).val);
                    const __mmask16 negative = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_NGE_UQ);
                    v = _mm512_min_ps(_mm512_mask_mul_ps(v, negative, v, valpha), vmaxval);
                    _mm256_storeu_ps(outA + j * K0, _mm512_castps512_ps256(v));
                    _mm256_storeu_ps(outB + j * K0, _mm512_extractf32x8_ps(v, 1));
                }

                if (activation) {
                    activation(outA, outA, npos*K0, activParams);
                    activation(outB, outB, npos*K0, activParams);
                }
            }
            #undef KPAIR3_512_POSITIONS
#else
            constexpr int SPAT_BLOCK_SIZE = 6;
            constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
            const int innerY0 = cs.inner[1], innerY1 = cs.inner[MAX_CONV_DIMS+1];
            const int innerX0 = cs.inner[2], innerX1 = cs.inner[MAX_CONV_DIMS+2];

            const __m256 vscaleA = _mm256_loadu_ps(scalebufA);
            const __m256 vbiasA  = _mm256_loadu_ps(biasbufA);
            const __m256 valphaA = _mm256_loadu_ps(alphabufA);
            const __m256 vscaleB = _mm256_loadu_ps(scalebufB);
            const __m256 vbiasB  = _mm256_loadu_ps(biasbufB);
            const __m256 valphaB = _mm256_loadu_ps(alphabufB);
            const __m256 vmaxval = _mm256_set1_ps(maxval);
            const __m256 vzero   = _mm256_setzero_ps();

            int inp_ofs[9];
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++)
                    inp_ofs[ky*3 + kx] = (ky * Wi + kx) * C0;
            float zbuf[C0] = {};

            int p = p0;
            for (; p + SPAT_BLOCK_SIZE <= p1; p += SPAT_BLOCK_SIZE)
            {
                __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
                __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
                __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
                __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
                __m256 s4a = _mm256_setzero_ps(), s4b = _mm256_setzero_ps();
                __m256 s5a = _mm256_setzero_ps(), s5b = _mm256_setzero_ps();

                int yj = p / W;
                int xj = p - yj * W;
                int yi_base = yj*SY - padY;
                int xi_base = xj*SX - padX;
                bool same_row = (xj + SPAT_BLOCK_SIZE <= W);
                bool y_inner = (yj >= innerY0 && yj < innerY1);
                bool all_inner = same_row && y_inner && (xj >= innerX0) &&
                                 (xj + SPAT_BLOCK_SIZE - 1 < innerX1);

                #define KPAIR3_FMA_BODY(getbase) do { \
                    for (int kpos = 0; kpos < 9; kpos++) { \
                        const float* kwptrA = wbaseptrA + kpos * C1Max * C0 * K0; \
                        const float* kwptrB = wbaseptrB + kpos * C1Max * C0 * K0; \
                        for (int c1 = 0; c1 < cblocks; c1++) { \
                            const float* b0 = getbase(0, kpos, c1); \
                            const float* b1 = getbase(1, kpos, c1); \
                            const float* b2 = getbase(2, kpos, c1); \
                            const float* b3 = getbase(3, kpos, c1); \
                            const float* b4 = getbase(4, kpos, c1); \
                            const float* b5 = getbase(5, kpos, c1); \
                            const float* wA = kwptrA + c1 * C0 * K0; \
                            const float* wB = kwptrB + c1 * C0 * K0; \
                            for (int kk = 0; kk < C0; kk++) { \
                                __m256 wa = _mm256_loadu_ps(wA + kk * K0); \
                                __m256 wb = _mm256_loadu_ps(wB + kk * K0); \
                                __m256 x; \
                                x = _mm256_broadcast_ss(&b0[kk]); s0a = _mm256_fmadd_ps(x, wa, s0a); s0b = _mm256_fmadd_ps(x, wb, s0b); \
                                x = _mm256_broadcast_ss(&b1[kk]); s1a = _mm256_fmadd_ps(x, wa, s1a); s1b = _mm256_fmadd_ps(x, wb, s1b); \
                                x = _mm256_broadcast_ss(&b2[kk]); s2a = _mm256_fmadd_ps(x, wa, s2a); s2b = _mm256_fmadd_ps(x, wb, s2b); \
                                x = _mm256_broadcast_ss(&b3[kk]); s3a = _mm256_fmadd_ps(x, wa, s3a); s3b = _mm256_fmadd_ps(x, wb, s3b); \
                                x = _mm256_broadcast_ss(&b4[kk]); s4a = _mm256_fmadd_ps(x, wa, s4a); s4b = _mm256_fmadd_ps(x, wb, s4b); \
                                x = _mm256_broadcast_ss(&b5[kk]); s5a = _mm256_fmadd_ps(x, wa, s5a); s5b = _mm256_fmadd_ps(x, wb, s5b); \
                            } \
                        } \
                    } \
                } while (0)

                if (all_inner) {
                    const float* inp_yx_base = inpbaseptr + (yi_base * Wi + xi_base) * C0;
                    const float* inp_pos[SPAT_BLOCK_SIZE];
                    for (int j = 0; j < SPAT_BLOCK_SIZE; j++)
                        inp_pos[j] = inp_yx_base + j * SX * C0;

                    #define GET_BASE_INNER(j, kpos, c1) (inp_pos[j] + inp_ofs[kpos] + (c1) * iplanesize)
                    KPAIR3_FMA_BODY(GET_BASE_INNER);
                    #undef GET_BASE_INNER
                } else {
                    int yi_arr[SPAT_BLOCK_SIZE], xi_arr[SPAT_BLOCK_SIZE];
                    bool inner_arr[SPAT_BLOCK_SIZE];

                    if (same_row) {
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            yi_arr[j] = yj*SY - padY;
                            xi_arr[j] = (xj + j)*SX - padX;
                            inner_arr[j] = y_inner && ((xj + j) >= innerX0 && (xj + j) < innerX1);
                        }
                    } else {
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int pj = p + j;
                            int yj_ = pj / W;
                            int xj_ = pj - yj_ * W;
                            yi_arr[j] = yj_*SY - padY;
                            xi_arr[j] = xj_*SX - padX;
                            inner_arr[j] = (yj_ >= innerY0 && yj_ < innerY1) &&
                                           (xj_ >= innerX0 && xj_ < innerX1);
                        }
                    }

                    int inp_spatial_ofs[9][SPAT_BLOCK_SIZE];
                    for (int kpos = 0; kpos < 9; kpos++) {
                        int ky = kpos / 3, kx = kpos % 3;
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int yij = yi_arr[j] + ky;
                            int xij = xi_arr[j] + kx;
                            if (inner_arr[j] ||
                                (((unsigned)yij < (unsigned)Hi) &
                                 ((unsigned)xij < (unsigned)Wi))) {
                                inp_spatial_ofs[kpos][j] = (yij * Wi + xij) * C0;
                            } else {
                                inp_spatial_ofs[kpos][j] = -1;
                            }
                        }
                    }

                    #define GET_BASE_OUTER(j, kpos, c1) \
                        (inp_spatial_ofs[kpos][j] >= 0 ? \
                            inpbaseptr + (c1) * iplanesize + inp_spatial_ofs[kpos][j] : zbuf)
                    KPAIR3_FMA_BODY(GET_BASE_OUTER);
                    #undef GET_BASE_OUTER
                }

                #undef KPAIR3_FMA_BODY

                float* outA = outbaseA + (size_t)p * K0;
                float* outB = outbaseB + (size_t)p * K0;

                #define KPAIR3_FIN(idx) do { \
                    __m256 sa = _mm256_fmadd_ps(s##idx##a, vscaleA, vbiasA); \
                    __m256 sb = _mm256_fmadd_ps(s##idx##b, vscaleB, vbiasB); \
                    if (resbaseA) { \
                        sa = _mm256_add_ps(sa, _mm256_loadu_ps(resbaseA + (size_t)(p + idx) * K0)); \
                        sb = _mm256_add_ps(sb, _mm256_loadu_ps(resbaseB + (size_t)(p + idx) * K0)); \
                    } \
                    __m256 maskA = _mm256_cmp_ps(sa, vzero, _CMP_GE_OQ); \
                    __m256 maskB = _mm256_cmp_ps(sb, vzero, _CMP_GE_OQ); \
                    sa = _mm256_blendv_ps(_mm256_mul_ps(sa, valphaA), sa, maskA); \
                    sb = _mm256_blendv_ps(_mm256_mul_ps(sb, valphaB), sb, maskB); \
                    sa = _mm256_min_ps(sa, vmaxval); \
                    sb = _mm256_min_ps(sb, vmaxval); \
                    _mm256_storeu_ps(outA + (size_t)idx * K0, sa); \
                    _mm256_storeu_ps(outB + (size_t)idx * K0, sb); \
                } while (0)

                KPAIR3_FIN(0); KPAIR3_FIN(1); KPAIR3_FIN(2);
                KPAIR3_FIN(3); KPAIR3_FIN(4); KPAIR3_FIN(5);
                #undef KPAIR3_FIN

                if (activation) {
                    activation(outA, outA, SPAT_BLOCK_SIZE*K0, activParams);
                    activation(outB, outB, SPAT_BLOCK_SIZE*K0, activParams);
                }
            }

            // Scalar tail.
            for (; p < p1; p++)
            {
                int yj = p / W;
                int xj = p - yj * W;
                int yi_s = yj*SY - padY;
                int xi_s = xj*SX - padX;

                __m256 sa = _mm256_setzero_ps();
                __m256 sb = _mm256_setzero_ps();

                for (int ky = 0; ky < 3; ky++) {
                    int yi = yi_s + ky;
                    if ((unsigned)yi >= (unsigned)Hi) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int xi = xi_s + kx;
                        if ((unsigned)xi >= (unsigned)Wi) continue;
                        int kpos = ky*3 + kx;
                        const float* kwptrA_s = wbaseptrA + kpos * C1Max * C0 * K0;
                        const float* kwptrB_s = wbaseptrB + kpos * C1Max * C0 * K0;
                        const float* inptr_s = inpbaseptr + (yi*Wi + xi)*C0;
                        for (int c1 = 0; c1 < cblocks; ++c1, inptr_s += iplanesize) {
                            const float* wA = kwptrA_s + c1 * C0 * K0;
                            const float* wB = kwptrB_s + c1 * C0 * K0;
                            for (int kk = 0; kk < C0; kk++) {
                                __m256 wa = _mm256_loadu_ps(wA + kk * K0);
                                __m256 wb = _mm256_loadu_ps(wB + kk * K0);
                                __m256 x = _mm256_broadcast_ss(&inptr_s[kk]);
                                sa = _mm256_fmadd_ps(x, wa, sa);
                                sb = _mm256_fmadd_ps(x, wb, sb);
                            }
                        }
                    }
                }

                sa = _mm256_fmadd_ps(sa, vscaleA, vbiasA);
                sb = _mm256_fmadd_ps(sb, vscaleB, vbiasB);
                if (resbaseA) {
                    sa = _mm256_add_ps(sa, _mm256_loadu_ps(resbaseA + (size_t)p * K0));
                    sb = _mm256_add_ps(sb, _mm256_loadu_ps(resbaseB + (size_t)p * K0));
                }
                __m256 maskA = _mm256_cmp_ps(sa, vzero, _CMP_GE_OQ);
                __m256 maskB = _mm256_cmp_ps(sb, vzero, _CMP_GE_OQ);
                sa = _mm256_blendv_ps(_mm256_mul_ps(sa, valphaA), sa, maskA);
                sb = _mm256_blendv_ps(_mm256_mul_ps(sb, valphaB), sb, maskB);
                sa = _mm256_min_ps(sa, vmaxval);
                sb = _mm256_min_ps(sb, vmaxval);

                float* outA_s = outbaseA + (size_t)p * K0;
                float* outB_s = outbaseB + (size_t)p * K0;
                _mm256_storeu_ps(outA_s, sa);
                _mm256_storeu_ps(outB_s, sb);

                if (activation) {
                    activation(outA_s, outA_s, K0, activParams);
                    activation(outB_s, outB_s, K0, activParams);
                }
            }
#endif // CV_AVX512_SKX
        }
    }, nstripes);
}
#endif // CV_SIMD256 && __AVX2__

// 2D 1x1 convolution with stride > 1 and pad = 0.
static void conv32fC8_1x1_strided(const void* inp__, const void* residual__, void* out__,
                                   const ConvState& cs, const void* weights__,
                                   const float* scale__, const float* bias__)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int K_ = outshape.channels();
    int ndims_ = outshape.dims;
    int N = outshape[0];
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = H_*W_;
    size_t outtotal = outshape.total();

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    int total_blocks = N * cs.ngroups * Kblk_;

    if ((K_/cs.ngroups) % inpshape.back() != 0) {
        memset(out__, 0, outtotal*sizeof(float));
    }

    const double pix_macs = convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks, planeblocks_, pix_macs);
    int total_tasks = total_blocks * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int SPAT_BLOCK_SIZE = 10;
        constexpr int C0shift = 3, K0shift = C0shift;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;
        int W = W_;
        int Hi = ndims_ >= 5 ? inpshape[ndims_-3] : 1;
        int Wi = inpshape[ndims_-2];
        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int iplanesize = Hi*Wi*C0;

        const int Sy = cs.strides[1], Sx = cs.strides[2];
#ifdef CONV_ENABLE_SIMD
        const int x_step = Sx * C0;
#endif

        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebuf[K0], biasbuf[K0], alphabuf[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * Kblk);
            const int rem = block_id - n * (ngroups * Kblk);
            const int g = rem / Kblk;
            const int kblk = rem - g * Kblk;

            const int k_base = g * Kg + kblk * K0;
            if (k_base >= K) continue;

            const int k_count = std::min(std::min(K0, Kg - kblk*K0), K - k_base);
            bool aligned_k = (k_base & (K0-1)) == 0 && k_count == K0;

            const int c_start  = g * Cg;
            const int c00      = c_start & (C0-1);
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (c00 + Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptr = (float*)weights__ + (g*Kblk + kblk)*(1*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, k_count, k_base, scaleptr, biasptr, scalebuf, biasbuf, alphabuf, K0);

            float* outptr = (float*)out__ + n*(K1*planesize) + p0*K0;
            const float* resptr = residual__ ? (float*)residual__ + n*(K1*planesize) + p0*K0 : nullptr;
            float tmpbuf[SPAT_BLOCK_SIZE*K0] = {};
            int p = p0;

        #ifdef CONV_ENABLE_SIMD
            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (simdTailAdjust(SPAT_BLOCK_SIZE, p, p0, p1, K0, outptr, resptr)) break;
                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);
                CONV_INIT_SUMS();

                int yj = p / W;
                int xj = p - yj * W;
                bool same_row = (xj + SPAT_BLOCK_SIZE <= W);

                const float* inptr[SPAT_BLOCK_SIZE];
                int inpstep[SPAT_BLOCK_SIZE];

                if (same_row) {
                    const float* in_base = inpbaseptr + ((size_t)(yj*Sy) * Wi + (size_t)(xj*Sx)) * C0;
                    for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                        inptr[j] = in_base + j * x_step;
                        inpstep[j] = iplanesize;
                    }
                } else {
                    for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                        int pj = p + j;
                        int yj_ = pj / W;
                        int xj_ = pj - yj_ * W;
                        inptr[j] = inpbaseptr + ((size_t)(yj_*Sy) * Wi + (size_t)(xj_*Sx)) * C0;
                        inpstep[j] = iplanesize;
                    }
                }
                const float* wptr = wbaseptr;
                for (int c1 = 0; c1 < cblocks; c1++, wptr += C0*K0) {
                    CONV_UPDATE_LOOP_BODY();
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);
            }
        #endif

            float resbuf[K0] = {};

            for (; p < p1; p++, outptr += K0, resptr += (resptr ? K0 : 0))
            {
                int yj = p / W;
                int xj = p - yj * W;

                CONV_INIT_SCALAR_SUMS();
                loadScalarResidual(resptr, k_base, k_count, K0shift, K0, planesize, resbuf);

                const float* inptr_s = inpbaseptr + ((size_t)(yj*Sy) * Wi + (size_t)(xj*Sx)) * C0;
                const float* wptr = wbaseptr;

                for (int c1 = 0; c1 < cblocks; ++c1, inptr_s += iplanesize, wptr += K0*C0) {
                    const float* inptr = inptr_s;
                #if CV_SIMD256
                    v_float32x8 w, x;
                    #undef CONV_UPDATE_BLOCK1
                    #define CONV_UPDATE_BLOCK1(ofs) \
                        w = v256_load(wptr + ofs*K0); \
                        x = v256_setall_f32(inptr[ofs]); \
                        s0 = v_fma(x, w, s0)
                    CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                    CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                    CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                    CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                #elif CV_SIMD128
                    v_float32x4 w0, w1, x;
                    #undef CONV_UPDATE_BLOCK1
                    #define CONV_UPDATE_BLOCK1(ofs) \
                        w0 = v_load(wptr + ofs*K0); w1 = v_load(wptr + ofs*K0 + 4); \
                        x = v_setall_f32(inptr[ofs]); \
                        s0 = v_fma(x, w0, s0); s1 = v_fma(x, w1, s1)
                    CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                    CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                    CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                    CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                #else
                    for (int c0 = 0; c0 < C0; ++c0) {
                        const float xval = inptr[c0];
                        for (int kk = 0; kk < K0; ++kk)
                            tmpbuf[kk] += xval * wptr[c0*K0 + kk];
                    }
                #endif
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_SCALAR_OUT(outbuf);
                callActivationScalar(activation, outbuf, K0, activParams);
                scatterScalarOut(aligned_k, k_base, k_count, K0shift, K0, planesize, outptr, outbuf);
            }
        }
    }, nstripes);
}

// 2D 3x3 convolution with arbitrary stride and dilation = 1.
static void conv32fC8_3x3_strided(const void* inp__, const void* residual__, void* out__,
                                   const ConvState& cs, const void* weights__,
                                   const float* scale__, const float* bias__, int kblk0)
{
    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int K_ = outshape.channels();
    int ndims_ = outshape.dims;
    int N = outshape[0];
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = H_*W_;
    size_t outtotal = outshape.total();

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    const int nKblk_ = Kblk_ - kblk0;  // the blocks before kblk0 are done by the caller
    int total_blocks = N * cs.ngroups * nKblk_;

    if ((K_/cs.ngroups) % inpshape.back() != 0) {
        memset(out__, 0, outtotal*sizeof(float));
    }

    const double pix_macs = convBlockMacsPerPixel(cs);
    int nSpatChunks_ = computeSpatChunks(total_blocks, planeblocks_, pix_macs);
    int total_tasks = total_blocks * nSpatChunks_;
    const double nstripes = convStripes(total_tasks, pix_macs * total_blocks * planeblocks_);

    parallel_for_(Range(0, total_tasks), [&](const Range& range) {
        constexpr int SPAT_BLOCK_SIZE = 10;
        constexpr int C0shift = 3, K0shift = C0shift;
        constexpr int C0 = 1 << C0shift, K0 = C0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunks_;
        int W = W_;
        int Hi = ndims_ >= 5 ? inpshape[ndims_-3] : 1;
        int Wi = inpshape[ndims_-2];
        const int Sy = cs.strides[1], Sx = cs.strides[2];
        const int padY = cs.pads[1], padX = cs.pads[2];
#ifdef CONV_ENABLE_SIMD
        const int x_step = Sx * C0;
#endif
        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;
        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int iplanesize = Hi*Wi*C0;

    #ifdef CONV_ENABLE_SIMD
        constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
        int innerY0 = cs.inner[1], innerY1 = cs.inner[MAX_CONV_DIMS+1];
        int innerX0 = cs.inner[2], innerX1 = cs.inner[MAX_CONV_DIMS+2];
    #endif

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebuf[K0], biasbuf[K0], alphabuf[K0];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * nKblk_);
            const int rem = block_id - n * (ngroups * nKblk_);
            const int g = rem / nKblk_;
            const int kblk = kblk0 + rem - g * nKblk_;

            const int k_base = g * Kg + kblk * K0;
            if (k_base >= K) continue;

            const int k_count = std::min(std::min(K0, Kg - kblk*K0), K - k_base);
            bool aligned_k = (k_base & (K0-1)) == 0 && k_count == K0;

            const int c_start  = g * Cg;
            const int c00      = c_start & (C0-1);
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (c00 + Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptr = (float*)weights__ + (g*Kblk + kblk)*(9*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, k_count, k_base, scaleptr, biasptr, scalebuf, biasbuf, alphabuf, K0);

            float* outptr = (float*)out__ + n*(K1*planesize) + p0*K0;
            const float* resptr = residual__ ? (float*)residual__ + n*(K1*planesize) + p0*K0 : nullptr;
            float tmpbuf[SPAT_BLOCK_SIZE*K0] = {};
            int p = p0;

        #ifdef CONV_ENABLE_SIMD
            int inp_ofs[9];
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++)
                    inp_ofs[ky*3 + kx] = (ky * Wi + kx) * C0;
            float zbuf[C0] = {};
            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (simdTailAdjust(SPAT_BLOCK_SIZE, p, p0, p1, K0, outptr, resptr)) break;
                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);

                CONV_INIT_SUMS();

                bool all_inner = false;
                int yi_base, xi_base;
                int yj_blk = p / W;
                int xj_blk = p - yj_blk * W;
                bool same_row = (xj_blk + SPAT_BLOCK_SIZE <= W);

                if (same_row) {
                    yi_base = yj_blk * Sy - padY;
                    xi_base = xj_blk * Sx - padX;
                    bool y_inner = (yj_blk >= innerY0 && yj_blk < innerY1);
                    all_inner = y_inner && (xj_blk >= innerX0) &&
                                (xj_blk + SPAT_BLOCK_SIZE - 1 < innerX1);
                } else {
                    yi_base = yj_blk * Sy - padY;
                    xi_base = xj_blk * Sx - padX;
                }

                if (all_inner) {
                    const float* inp_yx_base0 = inpbaseptr + (yi_base * Wi + xi_base) * C0;

                    const float* inp_pos[SPAT_BLOCK_SIZE];
                    for (int j = 0; j < SPAT_BLOCK_SIZE; j++)
                        inp_pos[j] = inp_yx_base0 + j * x_step;

                    for (int kpos = 0; kpos < 9; kpos++) {
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        const int kofs = inp_ofs[kpos];
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const int c1_ofs = c1 * iplanesize;
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                inptr[j] = inp_pos[j] + kofs + c1_ofs;
                                inpstep[j] = 0;
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                } else {
                    int yi_arr[SPAT_BLOCK_SIZE], xi_arr[SPAT_BLOCK_SIZE];
                    bool inner_arr[SPAT_BLOCK_SIZE];

                    if (same_row) {
                        bool y_inner = (yj_blk >= innerY0 && yj_blk < innerY1);
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            yi_arr[j] = yj_blk * Sy - padY;
                            xi_arr[j] = (xj_blk + j) * Sx - padX;
                            inner_arr[j] = y_inner && ((xj_blk + j) >= innerX0 && (xj_blk + j) < innerX1);
                        }
                    } else {
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int pj = p + j;
                            int yj_ = pj / W;
                            int xj_ = pj - yj_ * W;
                            yi_arr[j] = yj_ * Sy - padY;
                            xi_arr[j] = xj_ * Sx - padX;
                            inner_arr[j] = (yj_ >= innerY0 && yj_ < innerY1) &&
                                           (xj_ >= innerX0 && xj_ < innerX1);
                        }
                    }
                    int inp_spatial_ofs[9][SPAT_BLOCK_SIZE];
                    for (int kpos = 0; kpos < 9; kpos++) {
                        int ky = kpos / 3, kx = kpos % 3;
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int yij = yi_arr[j] + ky;
                            int xij = xi_arr[j] + kx;
                            if (inner_arr[j] ||
                                (((unsigned)yij < (unsigned)Hi) &
                                ((unsigned)xij < (unsigned)Wi))) {
                                inp_spatial_ofs[kpos][j] = (yij * Wi + xij) * C0;
                            } else {
                                inp_spatial_ofs[kpos][j] = -1;
                            }
                        }
                    }

                    for (int kpos = 0; kpos < 9; kpos++) {
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const float* inpbase_c1 = inpbaseptr + c1 * iplanesize;
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                int ofs = inp_spatial_ofs[kpos][j];
                                inptr[j] = (ofs >= 0) ? inpbase_c1 + ofs : zbuf;
                                inpstep[j] = 0;
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);
            }
        #endif // CONV_ENABLE_SIMD

            float resbuf[K0] = {};

            for (; p < p1; p++, outptr += K0, resptr += (resptr ? K0 : 0))
            {
                int yj = p / W;
                int xj = p - yj * W;
                int yi_s = yj * Sy - padY;
                int xi_s = xj * Sx - padX;

                CONV_INIT_SCALAR_SUMS();
                loadScalarResidual(resptr, k_base, k_count, K0shift, K0, planesize, resbuf);

                for (int ky = 0; ky < 3; ky++) {
                    int yi = yi_s + ky;
                    if ((unsigned)yi >= (unsigned)Hi) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int xi = xi_s + kx;
                        if ((unsigned)xi >= (unsigned)Wi) continue;
                        int kpos = ky*3 + kx;
                        const float* kwptr = wbaseptr + kpos * C1Max * C0 * K0;
                        const float* inptr_s = inpbaseptr;
                        for (int c1 = 0; c1 < cblocks; ++c1, inptr_s += iplanesize) {
                            const float* inptr = inptr_s + (yi*Wi + xi)*C0;
                            const float* wptr = kwptr + c1 * C0 * K0;
                        #if CV_SIMD256
                            v_float32x8 w, xv;
                            #undef CONV_UPDATE_BLOCK1
                            #define CONV_UPDATE_BLOCK1(ofs) \
                                w = v256_load(wptr + ofs*K0); \
                                xv = v256_setall_f32(inptr[ofs]); \
                                s0 = v_fma(xv, w, s0)
                            CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                            CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                            CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                            CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                        #elif CV_SIMD128
                            v_float32x4 w0, w1, xv;
                            #undef CONV_UPDATE_BLOCK1
                            #define CONV_UPDATE_BLOCK1(ofs) \
                                w0 = v_load(wptr + ofs*K0); w1 = v_load(wptr + ofs*K0 + 4); \
                                xv = v_setall_f32(inptr[ofs]); \
                                s0 = v_fma(xv, w0, s0); s1 = v_fma(xv, w1, s1)
                            CONV_UPDATE_BLOCK1(0); CONV_UPDATE_BLOCK1(1);
                            CONV_UPDATE_BLOCK1(2); CONV_UPDATE_BLOCK1(3);
                            CONV_UPDATE_BLOCK1(4); CONV_UPDATE_BLOCK1(5);
                            CONV_UPDATE_BLOCK1(6); CONV_UPDATE_BLOCK1(7);
                        #else
                            for (int c0 = 0; c0 < C0; ++c0) {
                                const float xval = inptr[c0];
                                for (int kk = 0; kk < K0; ++kk)
                                    tmpbuf[kk] += xval * wptr[c0*K0 + kk];
                            }
                        #endif
                        }
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_SCALAR_OUT(outbuf);
                callActivationScalar(activation, outbuf, K0, activParams);
                scatterScalarOut(aligned_k, k_base, k_count, K0shift, K0, planesize, outptr, outbuf);
            }
        }
    }, nstripes);
}

#endif  // !CV_SIMD_SCALABLE

// GCC 14.x miscompiles the scalable (RVV) blocked path of conv32fC8 at -O3 via the
// -funswitch-loops pass: it produces grossly wrong output. Confirmed broken on GCC 14.2
// and correct on GCC 15.2 (also correct at -O1/-O2). Disable that single pass for this one
// function on affected RISC-V GCC builds (< 15) as a targeted workaround. No effect on
// x86/ARM, clang, or GCC 15+ (the pragmas are skipped there).
#if defined(__GNUC__) && !defined(__clang__) && defined(__riscv) && __GNUC__ < 15
#pragma GCC push_options
#pragma GCC optimize("no-unswitch-loops")
#endif
static void conv32fC8(const void* inp__, const void* residual__, void* out__,
                      const ConvState& cs, const void* weights__,
                      const float* scale__, const float* bias__)
{
#if !CV_SIMD_SCALABLE  // RVV: skip the C0=8-specialized kernels; use the generic runtime-C0 path
    int ksize = cs.wshape[2];
    // ksize is the tap count, so 1x9 and 9x1 kernels also give 9; check the real 3x3 shape.
    const bool is3x3 = cs.kshape[0] == 1 && cs.kshape[1] == 3 && cs.kshape[2] == 3;
    if (ksize == 1 && cs.strides[0]*cs.strides[1]*cs.strides[2] == 1 && !cs.hasPadding()) {
    #if CV_SIMD256 && defined(__AVX2__)
        // Pair-Kblk fast path: 6×16 AVX2 microkernel for wide-C 1x1 stride=1.
        // Requires Kblk even and K aligned to K0 (so both Kblks are full).
        int Kblk = cs.wshape[1];
        int Cg = cs.inpshape.channels() / cs.ngroups;
        int cblocks = (Cg + 7) / 8;
        int K_ = cs.outshape.channels();
        if ((Kblk & 1) == 0 && (K_ % 8) == 0 && cblocks >= 8) {
            return conv32fC8_1x1_kpair(inp__, residual__, out__, cs, weights__, scale__, bias__);
        }
    #endif
        return conv32fC8_1x1(inp__, residual__, out__, cs, weights__, scale__, bias__);
    }
    if (ksize == 1 && cs.strides[0] == 1 &&
        cs.pads[1] == 0 && cs.pads[2] == 0 &&
        cs.pads[ConvState::MAX_CONV_DIMS+1] == 0 && cs.pads[ConvState::MAX_CONV_DIMS+2] == 0 &&
        cs.outshape.dims <= 5) {
        return conv32fC8_1x1_strided(inp__, residual__, out__, cs, weights__, scale__, bias__);
    }
    if (is3x3 && cs.strides[0] == 1 &&
        cs.dilations[1] == 1 && cs.dilations[2] == 1 &&
        cs.outshape.dims <= 5) {
        int Kpair = 0;
    #if CV_SIMD256 && defined(__AVX2__)
        // Any input channel count: also faster on narrow inputs (measured on YOLO26n).
        if (cs.ngroups == 1)
            Kpair = cs.outshape.channels() / 16;
    #endif
        const int kblk0 = 2 * Kpair;
        // An odd or partial block is left over. It goes first: with a partial block the
        // single-block kernel zeroes the whole output.
        if (kblk0 < cs.wshape[1]) {
            if (cs.strides[1] == 1 && cs.strides[2] == 1)
                conv32fC8_3x3s1(inp__, residual__, out__, cs, weights__, scale__, bias__, kblk0);
            else
                conv32fC8_3x3_strided(inp__, residual__, out__, cs, weights__, scale__, bias__, kblk0);
        }
    #if CV_SIMD256 && defined(__AVX2__)
        if (Kpair > 0)
            conv32fC8_3x3_kpair(inp__, residual__, out__, cs, weights__, scale__, bias__, Kpair);
    #endif
        return;
    }
#endif  // !CV_SIMD_SCALABLE

    const MatShape& inpshape = cs.inpshape;
    const MatShape& outshape = cs.outshape;

    CV_Assert_N(inpshape.layout == DATA_LAYOUT_BLOCK, outshape.layout == DATA_LAYOUT_BLOCK);

    int K_ = outshape.channels();
    int ndims_ = outshape.dims;
    int N = outshape[0];
    int D_ = ndims_ >= 6 ? outshape[ndims_ - 4] : 1;
    int H_ = ndims_ >= 5 ? outshape[ndims_ - 3] : 1;
    int W_ = outshape[ndims_-2];
    int planeblocks_ = D_*H_*W_;
    size_t outtotal = outshape.total();

    int Kblk_ = cs.wshape[1];
    int C1Max_ = cs.wshape[3];
    int total_blocks = N * cs.ngroups * Kblk_;

    if ((K_/cs.ngroups) % inpshape.back() != 0) {
        memset(out__, 0, outtotal*sizeof(float));
    }

    const double pix_macs = convBlockMacsPerPixel(cs);
    int nSpatChunksGen_ = computeSpatChunks(total_blocks, planeblocks_, pix_macs);
    int total_tasks_gen = total_blocks * nSpatChunksGen_;
    const double nstripes = convStripes(total_tasks_gen, pix_macs * total_blocks * planeblocks_);

    parallel_for_(Range(0, total_tasks_gen), [&](const Range& range) {
        // Offer this task range to an accelerated HAL first, flattening the descriptor into a
        // stable C argument list (no dnn types cross the boundary). The HAL fuses conv, scale,
        // bias, residual and the fast-activation (out = min(s>=0 ? s : s*alpha, maxval)). A
        // generic activation is a function pointer that cannot cross the ABI, so when one is
        // present we still run the HAL for the heavy convolution and apply the (elementwise)
        // activation over this range's output spans afterwards -- matching the built-in
        // fast-epilogue-then-activation order below. On NOT_IMPLEMENTED fall through.
        {
            const int K0_ = outshape.back();
            int sd = cs.nspatialdims;
            int insize[3]  = { sd > 2 ? inpshape[sd-1] : 1, sd > 1 ? inpshape[sd] : 1, inpshape[sd+1] };
            int outsize[3] = { sd > 2 ? outshape[sd-1] : 1, sd > 1 ? outshape[sd] : 1, outshape[sd+1] };
            float maxval = FLT_MAX, default_alpha = 0.f;
            const float* prelu_slope = nullptr;
            switch (cs.fastActivation) {
                case FAST_ACTIV_CLIP:       maxval = cs.activParams[1]; break;
                case FAST_ACTIV_LEAKY_RELU: default_alpha = cs.activParams[0]; break;
                case FAST_ACTIV_PRELU:      prelu_slope = cs.activParams.data(); break;
                case FAST_ACTIV_NONE:       default_alpha = 1.f; break;
                default: break; // FAST_ACTIV_RELU: maxval = FLT_MAX, default_alpha = 0
            }
            int hal_res = cv_hal_dnn_conv32f(
                    (const float*)inp__, (const float*)residual__, (float*)out__,
                    (const float*)weights__, scale__, bias__,
                    inpshape.channels(), outshape.channels(), inpshape.back(),
                    cs.ngroups, Kblk_, C1Max_,
                    insize, outsize, cs.strides, cs.pads, cs.inner,
                    cs.coordtab.data(), cs.ofstab.data(), (int)cs.ofstab.size(),
                    maxval, default_alpha, prelu_slope,
                    nSpatChunksGen_, range.start, range.end);
            if (hal_res == CV_HAL_ERROR_OK) {
                if (cs.activation) {
                    // The HAL wrote conv + scale/bias/residual with an identity fast-epilogue
                    // (a generic activation always comes with FAST_ACTIV_NONE); apply it in
                    // place over the output span of every task in this range. The HAL only
                    // accepts K0-aligned blocks, so each span is contiguous.
                    const int K = outshape.channels();
                    const int K1 = (K + K0_ - 1)/K0_;
                    const int Kg = K/cs.ngroups;
                    const float* activParams = cs.activParams.data();
                    for (int t = range.start; t < range.end; t++) {
                        int block_id = t/nSpatChunksGen_, chunk_id = t - block_id*nSpatChunksGen_;
                        int p0 = chunk_id*planeblocks_/nSpatChunksGen_;
                        int p1 = (chunk_id + 1)*planeblocks_/nSpatChunksGen_;
                        int n = block_id/(cs.ngroups*Kblk_);
                        int rem = block_id - n*(cs.ngroups*Kblk_);
                        int g = rem/Kblk_, kblk = rem - g*Kblk_;
                        int k_base = g*Kg + kblk*K0_;
                        if (k_base >= K || p1 <= p0)
                            continue;
                        float* obuf = (float*)out__ + (size_t)n*K1*planeblocks_*K0_ +
                                      (size_t)k_base*planeblocks_ + (size_t)p0*K0_;
                        cs.activation(obuf, obuf, (p1 - p0)*K0_, activParams);
                    }
                }
                return;
            }
            else if (hal_res != CV_HAL_ERROR_NOT_IMPLEMENTED)
                CV_Error_(cv::Error::StsInternal,
                    ("HAL implementation dnn_conv32f ==> cv_hal_dnn_conv32f returned %d (0x%08x)", hal_res, hal_res));
        }

        constexpr int SPAT_BLOCK_SIZE = 10;
        // The block size is a fixed property of the blocked layout on every platform,
        // so C0/K0 are compile-time constants here (#29493).
        constexpr int C0shift = 3, K0shift = C0shift;
        constexpr int C0 = 1 << C0shift, K0 = C0;
        constexpr int C0BUF = K0;

        CV_Assert_N(inpshape.back() == C0, outshape.back() == K0);

        const int C = inpshape.channels(), K = outshape.channels();
        const int C1 = (C + C0 - 1)/C0, K1 = (K + K0 - 1)/K0;
        const int ngroups = cs.ngroups, Kblk = Kblk_, C1Max = C1Max_;
        const int Cg = C / ngroups;
        const int Kg = K / ngroups;
        const int nSpatChunks = nSpatChunksGen_;
        int ksize = cs.wshape[2];
        int ndims = ndims_;
        int D = D_, H = H_, W = W_;
        int Di = ndims >= 6 ? inpshape[ndims-4] : 1;
        int Hi = ndims >= 5 ? inpshape[ndims-3] : 1;
        int Wi = inpshape[ndims-2];
        const int Sz = cs.strides[0], Sy = cs.strides[1], Sx = cs.strides[2];
        const int padZ = cs.pads[0], padY = cs.pads[1], padX = cs.pads[2];
        const float* scaleptr = (const float*)scale__;
        const float* biasptr = (const float*)bias__;
        const int* ofsZYX = cs.coordtab.data();
        int planeblocks = planeblocks_;
        int planesize = planeblocks*K0;
        int iplanesize = Di*Hi*Wi*C0;

    #ifdef CONV_ENABLE_SIMD
        constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
        int innerZ0 = cs.inner[0], innerZ1 = cs.inner[MAX_CONV_DIMS];
        int innerY0 = cs.inner[1], innerY1 = cs.inner[MAX_CONV_DIMS+1];
        int innerX0 = cs.inner[2], innerX1 = cs.inner[MAX_CONV_DIMS+2];
        float zbuf[C0BUF] = {};
    #endif

        FastActivation fastActivation;
        const float* activParams;
        ActivationFunc activation;
        float maxval, defaultAlpha;
        float scalebuf[C0BUF], biasbuf[C0BUF], alphabuf[C0BUF];
        setupActivation(cs, K, fastActivation, activParams, activation, maxval, defaultAlpha);

        // 1x1x1 convolution with (1,1,1) strides:
        bool is_1x1s1 = (ksize == 1 && Sz*Sy*Sx == 1 && !cs.hasPadding());
        if (is_1x1s1) {
            W *= D*H;
            Wi *= Di*Hi;
            D = Di = H = Hi = 1;
        #ifdef CONV_ENABLE_SIMD
            innerZ1 = innerY1 = 1;
            innerX1 = W;
        #endif
        }

        for (int t = range.start; t < range.end; t++) {
            const int block_id = t / nSpatChunks;
            const int chunk_id = t % nSpatChunks;
            const int p0 = chunk_id * planeblocks / nSpatChunks;
            const int p1 = (chunk_id + 1) * planeblocks / nSpatChunks;
            const int n = block_id / (ngroups * Kblk);
            const int rem = block_id - n * (ngroups * Kblk);
            const int g = rem / Kblk;
            const int kblk = rem - g * Kblk;

            const int k_base = g * Kg + kblk * K0;
            if (k_base >= K) continue;

            const int k_count = std::min(std::min(K0, Kg - kblk*K0), K - k_base);
            bool aligned_k = (k_base & (K0-1)) == 0 && k_count == K0;

            const int c_start  = g * Cg;
            const int c00      = c_start & (C0-1);
            const int c1_start = c_start >> C0shift;
            const int cblocks  = (c00 + Cg + C0 - 1) >> C0shift;
            const float* inpbaseptr = (float*)inp__ + (n * C1 + c1_start) * iplanesize;
            const float* wbaseptr = (float*)weights__ + (g*Kblk + kblk)*(ksize*C1Max*C0*K0);

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, k_count, k_base, scaleptr, biasptr, scalebuf, biasbuf, alphabuf, K0);

            float* outptr = (float*)out__ + n*(K1*planesize) + p0*K0;
            const float* resptr = residual__ ? (float*)residual__ + n*(K1*planesize) + p0*K0 : nullptr;
            float tmpbuf[SPAT_BLOCK_SIZE*C0BUF] = {};
            int p = p0;

        #ifdef CONV_ENABLE_SIMD
            if (is_1x1s1) {
            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (simdTailAdjust(SPAT_BLOCK_SIZE, p, p0, p1, K0, outptr, resptr)) break;
                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);
                CONV_INIT_SUMS();

                const float* inptr[SPAT_BLOCK_SIZE];
                int inpstep[SPAT_BLOCK_SIZE];
                for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                    inptr[j] = inpbaseptr + (size_t)(p + j) * C0;
                    inpstep[j] = iplanesize;
                }
                const float* wptr = wbaseptr;
                for (int c1 = 0; c1 < cblocks; c1++, wptr += C0*K0) {
                    CONV_UPDATE_LOOP_BODY();
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);
            }
            } else {
            cv::AutoBuffer<int, 64> kofs_tab(ksize);
            for (int i = 0; i < ksize; i++) {
                kofs_tab[i] = ((ofsZYX[i*3] * Hi + ofsZYX[i*3+1]) * Wi + ofsZYX[i*3+2]) * C0;
            }
            int x_step = Sx * C0;

            // Precompute initial (z, y, x) from p to avoid repeated division
            int cur_z, cur_y, cur_x;
            if (D == 1) {
                cur_z = 0; cur_y = p / W; cur_x = p - cur_y * W;
            } else {
                cur_z = p / (H * W);
                int yxj = p - cur_z * (H * W);
                cur_y = yxj / W; cur_x = yxj - cur_y * W;
            }

            for (; p < p1; p += SPAT_BLOCK_SIZE,
                           outptr += SPAT_BLOCK_SIZE*K0)
            {
                if (p + SPAT_BLOCK_SIZE > p1) {
                    if (p == p0)
                        break;
                    int p_new = p1 - SPAT_BLOCK_SIZE;
                    int dp = p_new - p;
                    outptr += dp*K0;
                    resptr += (resptr ? dp*K0 : 0);
                    p = p_new;
                    // Recompute coordinates for the adjusted position
                    if (D == 1) {
                        cur_z = 0; cur_y = p / W; cur_x = p - cur_y * W;
                    } else {
                        cur_z = p / (H * W);
                        int yxj = p - cur_z * (H * W);
                        cur_y = yxj / W; cur_x = yxj - cur_y * W;
                    }
                }

                copyResidualBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, tmpbuf, resptr);
                CONV_INIT_SUMS();

                bool same_row = (cur_x + SPAT_BLOCK_SIZE <= W);
                bool all_inner = same_row &&
                    (cur_z >= innerZ0 && cur_z < innerZ1) &&
                    (cur_y >= innerY0 && cur_y < innerY1) &&
                    (cur_x >= innerX0) && (cur_x + SPAT_BLOCK_SIZE - 1 < innerX1);

                if (all_inner) {
                    int zi_base = cur_z*Sz - padZ;
                    int yi_base = cur_y*Sy - padY;
                    int xi_base = cur_x*Sx - padX;
                    int base_ofs = (zi_base * Hi + yi_base) * Wi * C0 + xi_base * C0;

                    // ksize-outer, c1-inner: matches weight layout [Kblk][ksize][C1Max][C0*K0]
                    for (int i = 0; i < ksize; i++) {
                        const float* kwptr = wbaseptr + i * C1Max * C0 * K0;
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            const float* inp_ki = inpbaseptr + c1 * iplanesize + base_ofs + kofs_tab[i];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                inptr[j] = inp_ki + j * x_step;
                                inpstep[j] = 0;
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                } else {
                    Vec3i pt[SPAT_BLOCK_SIZE];
                    bool inner[SPAT_BLOCK_SIZE];

                    if (same_row) {
                        const bool zy_inner = (cur_z >= innerZ0 && cur_z < innerZ1) && (cur_y >= innerY0 && cur_y < innerY1);
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            pt[j] = Vec3i(cur_z*Sz - padZ, cur_y*Sy - padY, (cur_x+j)*Sx - padX);
                            inner[j] = zy_inner && ((cur_x+j) >= innerX0 && (cur_x+j) < innerX1);
                        }
                    } else {
                        for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                            int pj = p + j;
                            int zj, yj, xj;
                            if (D == 1) {
                                zj = 0; yj = pj / W; xj = pj - yj * W;
                            } else {
                                zj = pj / (H*W);
                                int yxj = pj - zj*(H*W);
                                yj = yxj / W; xj = yxj - yj*W;
                            }
                            pt[j] = Vec3i(zj*Sz - padZ, yj*Sy - padY, xj*Sx - padX);
                            inner[j] = (zj >= innerZ0 && zj < innerZ1) &&
                                       (yj >= innerY0 && yj < innerY1) &&
                                       (xj >= innerX0 && xj < innerX1);
                        }
                    }

                    // ksize-outer, c1-inner: matches weight layout [Kblk][ksize][C1Max][C0*K0]
                    for (int i = 0; i < ksize; i++) {
                        const float* kwptr = wbaseptr + i * C1Max * C0 * K0;
                        for (int c1 = 0; c1 < cblocks; c1++) {
                            const float* inpbase_c1 = inpbaseptr + c1 * iplanesize;
                            const float* inptr[SPAT_BLOCK_SIZE];
                            int inpstep[SPAT_BLOCK_SIZE];
                            for (int j = 0; j < SPAT_BLOCK_SIZE; j++) {
                                Vec3i ptj = pt[j];
                                int zij = ptj[0] + ofsZYX[i*3 + 0];
                                int yij = ptj[1] + ofsZYX[i*3 + 1];
                                int xij = ptj[2] + ofsZYX[i*3 + 2];
                                if (inner[j] || ((((unsigned)zij < (unsigned)Di)&
                                                  ((unsigned)yij < (unsigned)Hi)&
                                                  ((unsigned)xij < (unsigned)Wi)) != 0)) {
                                    inptr[j] = inpbase_c1 + (((zij * Hi) + yij) * Wi + xij) * C0;
                                    inpstep[j] = 0;
                                } else {
                                    inptr[j] = zbuf;
                                    inpstep[j] = 0;
                                }
                            }
                            const float* wptr = kwptr + c1 * C0 * K0;
                            CONV_UPDATE_LOOP_BODY();
                        }
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_OUT_ALL();
                if (activation) { activation(outbuf, outbuf, SPAT_BLOCK_SIZE*K0, activParams); }
                scatterOutputBlock(aligned_k, k_base, k_count, K0shift, K0, planeblocks, planesize, SPAT_BLOCK_SIZE, outptr, tmpbuf);

                cur_x += SPAT_BLOCK_SIZE;
                if (cur_x >= W) {
                    int pn = p + SPAT_BLOCK_SIZE;
                    if (D == 1) {
                        cur_z = 0; cur_y = pn / W; cur_x = pn - cur_y * W;
                    } else {
                        cur_z = pn / (H*W);
                        int yxj = pn - cur_z*(H*W);
                        cur_y = yxj / W; cur_x = yxj - cur_y * W;
                    }
                }
            }
            }
        #endif

            float resbuf[C0BUF] = {};

            for (; p < p1; p++, outptr += K0, resptr += (resptr ? K0 : 0))
            {
                int zj = p / (H*W);
                int yxj = p - zj*(H*W);
                int yj = yxj / W;
                int xj = yxj - yj*W;
                int zi_base = zj*Sz - padZ;
                int yi_base = yj*Sy - padY;
                int xi_base = xj*Sx - padX;

                CONV_INIT_SCALAR_SUMS();
                loadScalarResidual(resptr, k_base, k_count, K0shift, K0, planesize, resbuf);

                // ksize-outer, c1-inner (matching weight layout [Kblk][ksize][C1Max][C0*K0])
                for (int i = 0; i < ksize; i++) {
                    int zi = zi_base + ofsZYX[i*3 + 0];
                    int yi = yi_base + ofsZYX[i*3 + 1];
                    int xi = xi_base + ofsZYX[i*3 + 2];

                    if ((((unsigned)zi >= (unsigned)Di) |
                         ((unsigned)yi >= (unsigned)Hi) |
                         ((unsigned)xi >= (unsigned)Wi)) != 0)
                        continue;

                    const float* kwptr = wbaseptr + i * C1Max * K0 * C0;
                    for (int c1 = 0; c1 < cblocks; ++c1) {
                        const float* inptr = inpbaseptr + c1 * iplanesize + (((zi * Hi) + yi) * Wi + xi) * C0;
                        const float* wptr = kwptr + c1 * K0 * C0;
                    #if CV_SIMD256
                        v_float32x8 w, x;
                        #undef CONV_UPDATE_BLOCK1
                        #define CONV_UPDATE_BLOCK1(ofs) \
                            w = v256_load(wptr + ofs*K0); \
                            x = v256_setall_f32(inptr[ofs]); \
                            s0 = v_fma(x, w, s0)
                        CONV_UPDATE_BLOCK1(0);
                        CONV_UPDATE_BLOCK1(1);
                        CONV_UPDATE_BLOCK1(2);
                        CONV_UPDATE_BLOCK1(3);
                        CONV_UPDATE_BLOCK1(4);
                        CONV_UPDATE_BLOCK1(5);
                        CONV_UPDATE_BLOCK1(6);
                        CONV_UPDATE_BLOCK1(7);
                    #elif CV_SIMD128
                        v_float32x4 w0, w1, x;
                        #undef CONV_UPDATE_BLOCK1
                        #define CONV_UPDATE_BLOCK1(ofs) \
                            w0 = v_load(wptr + ofs*K0); w1 = v_load(wptr + ofs*K0 + 4); \
                            x = v_setall_f32(inptr[ofs]); \
                            s0 = v_fma(x, w0, s0); s1 = v_fma(x, w1, s1)
                        CONV_UPDATE_BLOCK1(0);
                        CONV_UPDATE_BLOCK1(1);
                        CONV_UPDATE_BLOCK1(2);
                        CONV_UPDATE_BLOCK1(3);
                        CONV_UPDATE_BLOCK1(4);
                        CONV_UPDATE_BLOCK1(5);
                        CONV_UPDATE_BLOCK1(6);
                        CONV_UPDATE_BLOCK1(7);
                    #elif 0  // CV_SIMD_SCALABLE: RVV temporarily disabled for the m1 switch (#29493)
                        for (int c0 = 0; c0 < C0; ++c0) {
                            v_float32 w = vx_load(wptr + c0*K0);
                            v_float32 x = vx_setall_f32(inptr[c0]);
                            s0 = v_fma(x, w, s0);
                        }
                    #else
                        for (int c0 = 0; c0 < C0; ++c0) {
                            const float xval = inptr[c0];
                            for (int kk = 0; kk < K0; ++kk)
                                tmpbuf[kk] += xval * wptr[c0*K0 + kk];
                        }
                    #endif
                    }
                }

                float* outbuf = aligned_k ? outptr + k_base*planeblocks : tmpbuf;
                CONV_FINALIZE_SCALAR_OUT(outbuf);
                callActivationScalar(activation, outbuf, K0, activParams);
                scatterScalarOut(aligned_k, k_base, k_count, K0shift, K0, planesize, outptr, outbuf);
            }
        }
    }, nstripes);
}
#if defined(__GNUC__) && !defined(__clang__) && defined(__riscv) && __GNUC__ < 15
#pragma GCC pop_options
#endif

cv::dnn::ConvFunc getConvFunc_(int depth, int C0)
{
    ConvFunc func = nullptr;
    if (depth == CV_32F && C0 == 8) {
        func = conv32fC8;
    }
    return func;
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
}}
#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
