
// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../onnx/onnx_dtype_convert.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace cv
{
namespace dnn
{

// Fast path for per-tensor quantization: float -> uint8 or int8 with AVX2
#if defined(__x86_64__) || defined(_M_X64)
template <typename _OutTp>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
static void quantizeLinearChunk_f32_avx2(const float* src, _OutTp* dst,
                                         float scale, int zp_i, int lo_i, int hi_i,
                                         int64_t len)
{
    __m256 vscale = _mm256_set1_ps(scale);
    // Clamp in float: a value outside int32 range converts to INT_MIN, which then
    // saturates to the wrong end. Bounds carry the zero point so it can be added after.
    __m256 vlo = _mm256_set1_ps((float)(lo_i - zp_i));
    __m256 vhi = _mm256_set1_ps((float)(hi_i - zp_i));
    __m256i vzp = _mm256_set1_epi32(zp_i);

    int64_t j = 0;
    for (; j <= len - 8; j += 8) {
        __m256 v = _mm256_div_ps(_mm256_loadu_ps(src + j), vscale);
        // max then min, so a NaN takes the second operand and lands inside the range.
        v = _mm256_min_ps(_mm256_max_ps(v, vlo), vhi);
        // Round before adding the zero point; an odd one would flip half-to-even ties.
        __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(v), vzp);
        __m128i packed16 = _mm_packs_epi32(_mm256_castsi256_si128(vi),
                                           _mm256_extracti128_si256(vi, 1));
        __m128i packed8 = std::is_signed<_OutTp>::value
                        ? _mm_packs_epi16(packed16, packed16)
                        : _mm_packus_epi16(packed16, packed16);
        _mm_storel_epi64((__m128i*)(dst + j), packed8);
    }
    // Same clamp as the vector loop: out of range cvRound gives INT_MIN and the zero point
    // then overflows. A NaN fails both compares and lands on the low bound, as MAXPS does.
    const float flo = (float)(lo_i - zp_i), fhi = (float)(hi_i - zp_i);
    for (; j < len; j++) {
        float v = src[j] / scale;
        v = v > flo ? v : flo;
        v = v < fhi ? v : fhi;
        dst[j] = (_OutTp)(cvRound(v) + zp_i);
    }
}

template <typename _OutTp>
static void quantizeLinearFast_f32_avx2(const float* inp, _OutTp* out,
                                        float scale, int zp_i, int lo_i, int hi_i,
                                        int64_t total)
{
    const int64_t block = 1024;
    int64_t nblocks = (total + block - 1) / block;

    parallel_for_(Range(0, (int)nblocks), [&](const Range& r) {
        for (int i = r.start; i < r.end; i++) {
            int64_t ofs = i * block;
            int64_t len = std::min(block, total - ofs);
            quantizeLinearChunk_f32_avx2(inp + ofs, out + ofs, scale, zp_i, lo_i, hi_i, len);
        }
    });
}
#endif


/*
    QuantizeLinear layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html

    Opset's 10 to 25 are covered.
*/

template <typename _InpTp, typename _ScaleTp, typename _OutTp>
static void quantizeLinear(const _InpTp* inp_, const _ScaleTp* scale_,
                           const _OutTp* zp_, _OutTp* out_,
                           int64_t nslices, int sz_a_,
                           int64_t slice_size_, int block_size_)
{
    int bsz_ = std::max(block_size_, 1);
    int nblocks_per_axis = (sz_a_ + bsz_ - 1) / bsz_;
    int64_t nmacro_blocks = nslices * nblocks_per_axis;
    CV_Assert(nmacro_blocks <= (int64_t)INT_MAX);

    parallel_for_(Range(0, (int)nmacro_blocks), [&](const Range& r) {
        int sz_a = sz_a_;
        int64_t slice_size = slice_size_;
        int block_size = block_size_;
        int delta = 0;
        int64_t scale_step = block_size > 0 ? slice_size : 1;
        int64_t zp_step = zp_ ? scale_step : 0;

        for (int i = r.start; i < r.end; i += delta) {
            int slice_idx = i / nblocks_per_axis;
            int block_idx = i - slice_idx * nblocks_per_axis;
            int64_t block_ofs, scale_ofs;
            if (block_size > 0) {
                delta = std::min(nblocks_per_axis - block_idx, r.end - i);
                block_ofs = (slice_idx*sz_a + block_idx*block_size)*slice_size;
                scale_ofs = (slice_idx*nblocks_per_axis + block_idx)*slice_size;
            } else {
                delta = std::min(sz_a - block_idx, r.end - i);
                block_ofs = (slice_idx*sz_a + block_idx)*slice_size;
                scale_ofs = block_idx;
            }
            const _InpTp* inp = inp_ + block_ofs;
            const _OutTp* zp = zp_ ? zp_ + scale_ofs : nullptr;
            const _ScaleTp* sc = scale_ + scale_ofs;
            _OutTp* out = out_ + block_ofs;

            // [TODO] vectorize using intrinsics
            if (slice_size > 1) {
                for (int k = 0; k < delta; k++, inp += slice_size, out += slice_size,
                                                sc += scale_step, zp += zp_step) {
                    float scval = (float)(*sc);
                    _OutTp zpval = zp ? *zp : (_InpTp)0;

                    for (int64_t j = 0; j < slice_size; j++)
                        out[j] = saturate_cast<_OutTp>(cvRound((float)inp[j] / scval) + (int)zpval);
                }
            } else if (block_size > 0 ) {
                int bsz = block_size;
                for (int k = 0; k < delta; k++, inp += bsz, out += bsz) {
                    bsz = std::min(bsz, sz_a - (block_idx + k)*block_size);
                    float scval = (float)sc[k];
                    _OutTp zpval = zp ? zp[k] : (_InpTp)0;

                    for (int j = 0; j < bsz; j++)
                        out[j] = saturate_cast<_OutTp>(cvRound((float)inp[j] / scval) + (int)zpval);
                }
                sc += delta;
                zp += zp ? delta : 0;
            } else {
                // scale values have been pre-converted to float32 in the parent function
                if (zp) {
                    for (int j = 0; j < delta; j++) {
                        float scval = (float)sc[j];
                        _OutTp zpval = zp[j];
                        out[j] = saturate_cast<_OutTp>(cvRound((float)inp[j] / scval) + (int)zpval);
                    }
                } else {
                    for (int j = 0; j < delta; j++) {
                        float scval = (float)sc[j];
                        out[j] = saturate_cast<_OutTp>((float)inp[j] / scval);
                    }
                }
                inp += delta;
                out += delta;
            }
        }
    });
}

// Rounding is the fp8-grid snap itself, done by f32ToFp8 - no separate int round step.
template <typename _InpTp, typename _ScaleTp>
static void quantizeLinearToFp8Native(const _InpTp* inp, const _ScaleTp* scale, const uchar* zp,
                                       uchar* out, const onnx_dtype::Fp8Fmt& fmt, bool saturate,
                                       int64_t nslices, int sz_a, int64_t slice_size)
{
    parallel_for_(Range(0, (int)nslices), [&](const Range& r) {
        for (int slice = r.start; slice < r.end; slice++) {
            size_t base = (size_t)slice * sz_a * slice_size;
            for (int a = 0; a < sz_a; a++) {
                float sc = (float)scale[a];
                float zpv = zp ? onnx_dtype::fp8ToF32(zp[a], fmt) : 0.f;
                for (int64_t j = 0; j < slice_size; j++) {
                    size_t idx = base + (size_t)a * slice_size + j;
                    out[idx] = onnx_dtype::f32ToFp8((float)inp[idx] / sc + zpv, fmt, saturate);
                }
            }
        }
    });
}

// E5M2/E5M2FNUZ have no native depth; store the grid-snapped value in CV_16F, or
// in CV_32F when setInput has widened the graph's zero_point and output.
template <typename _InpTp, typename _ScaleTp, typename _OutTp>
static void quantizeLinearToFp8Wide(const _InpTp* inp, const _ScaleTp* scale, const _OutTp* zp,
                                     _OutTp* out, const onnx_dtype::Fp8Fmt& fmt, bool saturate,
                                     int64_t nslices, int sz_a, int64_t slice_size)
{
    parallel_for_(Range(0, (int)nslices), [&](const Range& r) {
        for (int slice = r.start; slice < r.end; slice++) {
            size_t base = (size_t)slice * sz_a * slice_size;
            for (int a = 0; a < sz_a; a++) {
                float sc = (float)scale[a];
                float zpv = zp ? (float)zp[a] : 0.f;
                for (int64_t j = 0; j < slice_size; j++) {
                    size_t idx = base + (size_t)a * slice_size + j;
                    uint8_t code = onnx_dtype::f32ToFp8((float)inp[idx] / sc + zpv, fmt, saturate);
                    out[idx] = _OutTp(onnx_dtype::fp8ToF32(code, fmt));
                }
            }
        }
    });
}

// FLOAT4E2M1 has no native depth; store the grid-snapped value in CV_16F (or
// CV_32F when setInput/widenHalfConstants promoted a graph tensor) across
// per-tensor, per-axis, and blocked modes.
template <typename _InpTp, typename _ScaleTp, typename _OutTp>
static void quantizeLinearToFp4(const _InpTp* inp_, const _ScaleTp* scale_,
                                const void* zp_, bool zp_is_fp16, _OutTp* out_,
                                int64_t nslices, int sz_a_,
                                int64_t slice_size_, int block_size_)
{
    if (nslices <= 0 || sz_a_ <= 0 || slice_size_ <= 0)
        return;
    const size_t sz_a = static_cast<size_t>(sz_a_);
    const size_t slice_size = static_cast<size_t>(slice_size_);
    const size_t bsz_ = static_cast<size_t>(std::max(block_size_, 1));
    const size_t nblocks_per_axis = (sz_a + bsz_ - 1) / bsz_;
    CV_CheckLE(static_cast<size_t>(nslices), SIZE_MAX / nblocks_per_axis, "QuantizeLinear: block count overflow");
    const size_t nmacro_blocks = static_cast<size_t>(nslices) * nblocks_per_axis;
    CV_CheckLE(nmacro_blocks, static_cast<size_t>(INT_MAX), "QuantizeLinear: block count exceeds Range");

    auto readZp = [zp_, zp_is_fp16](size_t ofs) -> float {
        if (!zp_)
            return 0.f;
        return zp_is_fp16 ? static_cast<float>(static_cast<const hfloat*>(zp_)[ofs])
                          : static_cast<const float*>(zp_)[ofs];
    };

    parallel_for_(Range(0, static_cast<int>(nmacro_blocks)), [&](const Range& r) {
        const size_t scale_step = block_size_ > 0 ? slice_size : static_cast<size_t>(1);
        int delta = 0;
        for (int i = r.start; i < r.end; i += delta) {
            const size_t slice_idx = static_cast<size_t>(i) / nblocks_per_axis;
            const size_t block_idx = static_cast<size_t>(i) - slice_idx * nblocks_per_axis;
            size_t block_ofs = 0;
            size_t scale_ofs = 0;
            if (block_size_ > 0) {
                delta = std::min(static_cast<int>(nblocks_per_axis - block_idx), r.end - i);
                block_ofs = (slice_idx * sz_a + block_idx * static_cast<size_t>(block_size_)) * slice_size;
                scale_ofs = (slice_idx * nblocks_per_axis + block_idx) * slice_size;
            } else {
                delta = std::min(static_cast<int>(sz_a - block_idx), r.end - i);
                block_ofs = (slice_idx * sz_a + block_idx) * slice_size;
                scale_ofs = block_idx;
            }
            const _InpTp* inp = inp_ + block_ofs;
            const _ScaleTp* sc = scale_ + scale_ofs;
            size_t zp_ofs = scale_ofs;
            _OutTp* out = out_ + block_ofs;

            if (slice_size > 1 && block_size_ > 0) {
                for (int k = 0; k < delta; k++) {
                    const size_t rows = std::min(static_cast<size_t>(block_size_),
                                                 sz_a - (block_idx + static_cast<size_t>(k)) * static_cast<size_t>(block_size_));
                    for (size_t b = 0; b < rows; b++) {
                        for (size_t j = 0; j < slice_size; j++) {
                            const float scval = static_cast<float>(sc[j]);
                            const float zpval = readZp(zp_ofs + j);
                            const uint8_t code = onnx_dtype::f32ToFp4(static_cast<float>(inp[j]) / scval + zpval);
                            out[j] = _OutTp(onnx_dtype::fp4ToF32(code));
                        }
                        inp += slice_size;
                        out += slice_size;
                    }
                    sc += scale_step;
                    if (zp_)
                        zp_ofs += scale_step;
                }
            } else if (slice_size > 1) {
                for (int k = 0; k < delta; k++, inp += slice_size, out += slice_size, sc += scale_step) {
                    const float scval = static_cast<float>(*sc);
                    const float zpval = readZp(zp_ofs);
                    for (size_t j = 0; j < slice_size; j++) {
                        const uint8_t code = onnx_dtype::f32ToFp4(static_cast<float>(inp[j]) / scval + zpval);
                        out[j] = _OutTp(onnx_dtype::fp4ToF32(code));
                    }
                    if (zp_)
                        zp_ofs += scale_step;
                }
            } else if (block_size_ > 0) {
                for (int k = 0; k < delta; k++) {
                    const size_t rows = std::min(static_cast<size_t>(block_size_),
                                                 sz_a - (block_idx + static_cast<size_t>(k)) * static_cast<size_t>(block_size_));
                    const float scval = static_cast<float>(sc[k]);
                    const float zpval = readZp(zp_ofs + static_cast<size_t>(k));
                    for (size_t j = 0; j < rows; j++) {
                        const uint8_t code = onnx_dtype::f32ToFp4(static_cast<float>(inp[j]) / scval + zpval);
                        out[j] = _OutTp(onnx_dtype::fp4ToF32(code));
                    }
                    inp += rows;
                    out += rows;
                }
            } else {
                for (int j = 0; j < delta; j++) {
                    const float scval = static_cast<float>(sc[j]);
                    const float zpval = readZp(zp_ofs + static_cast<size_t>(j));
                    const uint8_t code = onnx_dtype::f32ToFp4(static_cast<float>(inp[j]) / scval + zpval);
                    out[j] = _OutTp(onnx_dtype::fp4ToF32(code));
                }
            }
        }
    });
}

template <typename _OutTp>
static void dispatchQuantizeLinearFp4Out(const Mat& inp, const Mat& scale,
                                         const void* zpdata, bool zpIsFp16, _OutTp* d,
                                         int64_t nslices, int sz_a, int64_t slice_size, int block_size)
{
    const int inptype = inp.type(), sctype = scale.type();
    if (inptype == CV_32F && sctype == CV_32F)
        quantizeLinearToFp4(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const float*>(scale.data),
                            zpdata, zpIsFp16, d, nslices, sz_a, slice_size, block_size);
    else if (inptype == CV_32F && sctype == CV_16F)
        quantizeLinearToFp4(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                            zpdata, zpIsFp16, d, nslices, sz_a, slice_size, block_size);
    else if (inptype == CV_16F && sctype == CV_32F)
        quantizeLinearToFp4(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const float*>(scale.data),
                            zpdata, zpIsFp16, d, nslices, sz_a, slice_size, block_size);
    else
        quantizeLinearToFp4(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                            zpdata, zpIsFp16, d, nslices, sz_a, slice_size, block_size);
}

// Dequantize INT8/UINT8 to FP32/FP16; out must be preallocated
static void quantizeLinear(const Mat& inp, const Mat& scale_, const Mat& zp,
                           int axis, int block_size, int outputOnnxDtype, bool saturate, Mat& out)
{
    Mat scale = scale_;
    CV_Assert(inp.isContinuous());
    CV_Assert(scale.isContinuous());
    CV_Assert(out.isContinuous());

    int inptype = inp.type();
    int outtype = out.type();
    int sctype = scale.type();
    int zptype = zp.type();
    MatShape inpshape = inp.shape();
    MatShape scshape = scale.shape();
    MatShape zpshape = zp.shape();
    int i, ndims = inpshape.dims;
    int64_t nslices = 1, slice_size = 1;

    CV_Assert(inptype == CV_32F || inptype == CV_16F);
    CV_Assert(sctype == CV_32F || sctype == CV_16F);
    // E5M2/E5M2FNUZ have no native depth, so they travel in CV_16F, or in CV_32F
    // once setInput has widened a graph tensor. Both are ambiguous on their own -
    // FLOAT4E2M1 and FLOAT8E8M0 map onto the same depths - so the raw ONNX dtype
    // has to confirm this really is an FP8 request.
    const bool wideFp8Out = (outtype == CV_16F || outtype == CV_32F) &&
                            onnx_dtype::isFp8(outputOnnxDtype);
    const bool wideFp4Out = (outtype == CV_16F || outtype == CV_32F) &&
                            onnx_dtype::isFp4(outputOnnxDtype);
    // CV_16F/CV_32F are let through here so an unsupported request (FLOAT8E8M0,
    // plain fp16) reaches the descriptive error below instead of tripping a bare
    // assertion.
    CV_Assert(outtype == CV_8U || outtype == CV_8S ||
              outtype == CV_16U || outtype == CV_16S ||
              outtype == CV_8F_E4M3FN || outtype == CV_8F_E4M3FNUZ ||
              outtype == CV_16F || outtype == CV_32F);
    if (outtype == CV_8F_E4M3FN || outtype == CV_8F_E4M3FNUZ || wideFp8Out)
        CV_Assert(block_size == 0);  // block-wise FP8 quantization not yet supported
    if (onnx_dtype::isFp4(outputOnnxDtype))
        CV_Assert(wideFp4Out);
    // INT4/UINT4 travel unpacked in CV_8S/CV_8U. QuantizeLinear saturates to the
    // 4-bit range, which saturate_cast to the 8-bit storage type does not do.
    const bool int4Out = onnx_dtype::isInt4(outputOnnxDtype) || onnx_dtype::isUint4(outputOnnxDtype);
    if (int4Out)
        CV_Assert(outtype == (onnx_dtype::isInt4(outputOnnxDtype) ? CV_8S : CV_8U));

    if (!zp.empty()) {
        CV_Assert(zp.isContinuous());
        if (wideFp4Out)
            CV_Assert(zptype == CV_16F || zptype == CV_32F);
        else
            CV_Assert(zptype == outtype);
        // ONNX's own test data pairs a rank-0 scale with a [1] zero_point.
        CV_Assert(zpshape == scshape || (zpshape.total() == 1 && scshape.total() == 1));
    }

    if (ndims > 0)
        axis = normalize_axis(axis, ndims);
    else
        axis = 0;
    for (i = 0; i < axis; i++)
        nslices *= inpshape[i];
    for (i = axis+1; i < ndims; i++)
        slice_size *= inpshape[i];
    int sz_a = ndims > 0 ? inpshape[axis] : 1;

    if (block_size == 0) {
        size_t sc_total = scshape.total();
        CV_Assert(scale.dims <= 1);
        CV_Assert(sc_total == 1 || sc_total == (size_t)sz_a);

        // unroll the innermost loop if the scale's/zp's are the same
        if (sc_total == 1) {
            slice_size *= sz_a;
            sz_a = 1;
        }

        // avoid repeated inversion and FP16 => FP32 conversion inside the innermost loop
        if (slice_size == 1) {
            Mat temp(scale.size(), CV_32F);
            const float* scdata_32f = reinterpret_cast<const float*>(scale.data);
            const hfloat* scdata_16f = reinterpret_cast<const hfloat*>(scale.data);
            float* tempdata = temp.ptr<float>();

            for (size_t i = 0; i < sc_total; i++)
                tempdata[i] = (sctype == CV_32F ? scdata_32f[i] : (float)scdata_16f[i]);
            scale = temp;
            sctype = CV_32F;
        }
    } else {
        CV_Assert(block_size > 0);
        CV_Assert(scale.dims == ndims);
        for (int i = 0; i < ndims; i++) {
            int inp_i = inpshape[i];
            int sc_i = scshape[i];
            if (i == axis) {
                CV_Assert((inp_i + block_size - 1)/block_size == sc_i);
            } else {
                CV_Assert(sc_i == inp_i);
            }
        }
    }

    // Fast path: per-tensor quantization float to uint8 or int8 with AVX2 + parallelism
#if defined(__x86_64__) || defined(_M_X64)
    if (block_size == 0 && sz_a == 1 && inptype == CV_32F && sctype == CV_32F
        && (outtype == CV_8U || outtype == CV_8S) && checkHardwareSupport(CV_CPU_AVX2)) {
        float scale_f32 = reinterpret_cast<const float*>(scale.data)[0];
        int64_t total = nslices * slice_size;
        // The kernel clamps in float before converting, so the 4-bit range goes in as bounds.
        if (outtype == CV_8U) {
            int zp_i = zp.empty() ? 0 : (int)reinterpret_cast<const uint8_t*>(zp.data)[0];
            quantizeLinearFast_f32_avx2(reinterpret_cast<const float*>(inp.data),
                                        reinterpret_cast<uint8_t*>(out.data),
                                        scale_f32, zp_i, 0, int4Out ? 15 : 255, total);
        } else {
            int zp_i = zp.empty() ? 0 : (int)reinterpret_cast<const int8_t*>(zp.data)[0];
            quantizeLinearFast_f32_avx2(reinterpret_cast<const float*>(inp.data),
                                        reinterpret_cast<int8_t*>(out.data),
                                        scale_f32, zp_i, int4Out ? -8 : -128, int4Out ? 7 : 127, total);
        }
        return;
    }
#endif

    if (outtype == CV_8U && sctype == CV_32F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const uint8_t*>(zp.data),
                         reinterpret_cast<uint8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8U && sctype == CV_16F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const uint8_t*>(zp.data),
                         reinterpret_cast<uint8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8U && sctype == CV_32F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const uint8_t*>(zp.data),
                         reinterpret_cast<uint8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8U && sctype == CV_16F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const uint8_t*>(zp.data),
                         reinterpret_cast<uint8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8S && sctype == CV_32F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const int8_t*>(zp.data),
                         reinterpret_cast<int8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8S && sctype == CV_16F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const int8_t*>(zp.data),
                         reinterpret_cast<int8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8S && sctype == CV_32F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const int8_t*>(zp.data),
                         reinterpret_cast<int8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8S && sctype == CV_16F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const int8_t*>(zp.data),
                         reinterpret_cast<int8_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16U && sctype == CV_32F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const uint16_t*>(zp.data),
                         reinterpret_cast<uint16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16U && sctype == CV_32F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const uint16_t*>(zp.data),
                         reinterpret_cast<uint16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16U && sctype == CV_16F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const uint16_t*>(zp.data),
                         reinterpret_cast<uint16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16U && sctype == CV_16F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const uint16_t*>(zp.data),
                         reinterpret_cast<uint16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16S && sctype == CV_32F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const int16_t*>(zp.data),
                         reinterpret_cast<int16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16S && sctype == CV_32F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const float*>(scale.data),
                         reinterpret_cast<const int16_t*>(zp.data),
                         reinterpret_cast<int16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16S && sctype == CV_16F && inptype == CV_32F)
        quantizeLinear(reinterpret_cast<const float*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const int16_t*>(zp.data),
                         reinterpret_cast<int16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_16S && sctype == CV_16F && inptype == CV_16F)
        quantizeLinear(reinterpret_cast<const hfloat*>(inp.data),
                         reinterpret_cast<const hfloat*>(scale.data),
                         reinterpret_cast<const int16_t*>(zp.data),
                         reinterpret_cast<int16_t*>(out.data),
                         nslices, sz_a, slice_size, block_size);
    else if (outtype == CV_8F_E4M3FN || outtype == CV_8F_E4M3FNUZ) {
        const onnx_dtype::Fp8Fmt fmt = onnx_dtype::fp8FmtFor(outtype == CV_8F_E4M3FN ? 17 : 18);
        const uchar* zpdata = zp.empty() ? nullptr : reinterpret_cast<const uchar*>(zp.data);
        uchar* d = reinterpret_cast<uchar*>(out.data);
        if (inptype == CV_32F && sctype == CV_32F)
            quantizeLinearToFp8Native(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                       zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_32F && sctype == CV_16F)
            quantizeLinearToFp8Native(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                       zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_16F && sctype == CV_32F)
            quantizeLinearToFp8Native(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                       zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else
            quantizeLinearToFp8Native(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                       zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
    }
    else if (wideFp8Out && outtype == CV_16F) {
        const onnx_dtype::Fp8Fmt fmt = onnx_dtype::fp8FmtFor(outputOnnxDtype);
        const hfloat* zpdata = zp.empty() ? nullptr : reinterpret_cast<const hfloat*>(zp.data);
        hfloat* d = reinterpret_cast<hfloat*>(out.data);
        if (inptype == CV_32F && sctype == CV_32F)
            quantizeLinearToFp8Wide(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_32F && sctype == CV_16F)
            quantizeLinearToFp8Wide(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_16F && sctype == CV_32F)
            quantizeLinearToFp8Wide(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else
            quantizeLinearToFp8Wide(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
    }
    else if (wideFp8Out) {
        const onnx_dtype::Fp8Fmt fmt = onnx_dtype::fp8FmtFor(outputOnnxDtype);
        const float* zpdata = zp.empty() ? nullptr : reinterpret_cast<const float*>(zp.data);
        float* d = reinterpret_cast<float*>(out.data);
        if (inptype == CV_32F && sctype == CV_32F)
            quantizeLinearToFp8Wide(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_32F && sctype == CV_16F)
            quantizeLinearToFp8Wide(reinterpret_cast<const float*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else if (inptype == CV_16F && sctype == CV_32F)
            quantizeLinearToFp8Wide(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const float*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
        else
            quantizeLinearToFp8Wide(reinterpret_cast<const hfloat*>(inp.data), reinterpret_cast<const hfloat*>(scale.data),
                                     zpdata, d, fmt, saturate, nslices, sz_a, slice_size);
    }
    else if (wideFp4Out) {
        const void* zpdata = zp.empty() ? nullptr : zp.data;
        const bool zpIsFp16 = !zp.empty() && zptype == CV_16F;
        if (outtype == CV_16F)
            dispatchQuantizeLinearFp4Out(inp, scale, zpdata, zpIsFp16, reinterpret_cast<hfloat*>(out.data),
                                         nslices, sz_a, slice_size, block_size);
        else
            dispatchQuantizeLinearFp4Out(inp, scale, zpdata, zpIsFp16, reinterpret_cast<float*>(out.data),
                                         nslices, sz_a, slice_size, block_size);
    }
    else {
        CV_Error_(Error::StsNotImplemented,
                  ("the following combination of types is not supported in "
                   "QuantizeLinear: inp=%s, scale=%s, out=%s, onnx_output_dtype=%d",
                   typeToString(inptype).c_str(),
                   typeToString(sctype).c_str(),
                   typeToString(outtype).c_str(),
                   outputOnnxDtype));
    }

    if (int4Out) {
        const int64_t total = (int64_t)out.total();
        if (outtype == CV_8S) {
            int8_t* d = out.ptr<int8_t>();
            for (int64_t j = 0; j < total; j++)
                d[j] = (int8_t)std::min(std::max((int)d[j], -8), 7);
        } else {
            uint8_t* d = out.ptr<uint8_t>();
            for (int64_t j = 0; j < total; j++)
                d[j] = (uint8_t)std::min((int)d[j], 15);
        }
    }
}

class QuantizeLinearLayerImpl CV_FINAL : public QuantizeLinearLayer
{
public:
    QuantizeLinearLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);

        axis = params.get<int>("axis", 1);
        block_size = params.get<int>("block_size", 0);
        saturate = params.get<bool>("saturate", true);
        output_dtype = params.get<int>("output_dtype", -1);
        output_onnx_dtype = params.get<int>("output_onnx_dtype", -1);
        CV_Assert(block_size >= 0);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV || backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH;
    }

    // Block layout reorders channels, so only a scalar scale survives it unchanged;
    // a per-channel or blocked one would be indexed against the wrong axis.
    bool isPerTensor() const
    {
        if (block_size != 0 || this->inputs.size() < 2)
            return false;
        Net::Impl* netimpl_ = getNetImpl(this);
        return netimpl_ && netimpl_->isConstArg(this->inputs[1]) &&
               netimpl_->argTensor(this->inputs[1]).total() == 1;
    }

    int getLayouts(const std::vector<DataLayout>& actualInputs,
                   std::vector<DataLayout>& desiredInputs,
                   const int requiredOutputs,
                   std::vector<DataLayout>& outputs) const CV_OVERRIDE
    {
        size_t ninputs = actualInputs.size();
        CV_Assert(ninputs >= 1u);
        desiredInputs.assign(ninputs, DATA_LAYOUT_UNKNOWN);
        const DataLayout keep = isPerTensor() ? actualInputs[0] : DATA_LAYOUT_UNKNOWN;
        desiredInputs[0] = keep;
        outputs.assign(requiredOutputs, keep);
        return 0;
    }

    bool getMemoryShapes(const std::vector<MatShape> &inputs,
                         const int requiredOutputs,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        size_t ninputs = inputs.size();
        CV_Assert(2 <= ninputs && ninputs <= 3);
        CV_Assert(requiredOutputs == 1);
        outputs.assign(1, inputs[0]);
        return true;
    }

    int getOutType(int zptype) const
    {
        return output_dtype >= 0 ? output_dtype : zptype;
    }

    void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        size_t ninputs = inputs.size();
        CV_Assert(2 <= ninputs && ninputs <= 3);
        int zptype = CV_8U;
        if (ninputs == 3) {
            zptype = inputs[2];
        }
        outputs.assign(1, getOutType(zptype));
    }

    virtual void finalize(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr) CV_OVERRIDE
    {
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        int ninputs = inputs_arr.size(-1).area();
        CV_Assert(2 <= ninputs && ninputs <= 3);

        Mat inp = inputs_arr.getMat(0);
        Mat scale = inputs_arr.getMat(1);
        Mat zeropoint;
        int zptype = CV_8U, outtype;
        MatShape inpshape = inp.shape();

        if (ninputs >= 3) {
            zeropoint = inputs_arr.getMat(2);
            zptype = zeropoint.type();
        }

        outtype = getOutType(zptype);
        auto kind = outputs_arr.kind();

        if (kind == _InputArray::STD_VECTOR_MAT) {
            std::vector<Mat>& outs = outputs_arr.getMatVecRef();
            outs.resize(1);
            outs[0].fit(inpshape, outtype);
            quantizeLinear(inp, scale, zeropoint, axis, block_size, output_onnx_dtype, saturate, outs[0]);
        } else if (kind == _InputArray::STD_VECTOR_UMAT) {
            std::vector<UMat>& outs = outputs_arr.getUMatVecRef();
            outs.resize(1);
            outs[0].fit(inpshape, outtype);
            Mat temp(inpshape, outtype);
            quantizeLinear(inp, scale, zeropoint, axis, block_size, output_onnx_dtype, saturate, temp);
            temp.copyTo(outs[0]);
        } else {
            CV_Error(Error::StsNotImplemented, "");
        }
    }
};

Ptr<QuantizeLinearLayer> QuantizeLinearLayer::create(const LayerParams& params)
{
    return Ptr<QuantizeLinearLayer>(new QuantizeLinearLayerImpl(params));
}

/*
    DynamicQuantizeLinear layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html

    Opset 11 to 26 are covered.
*/

class DynamicQuantizeLinearLayerImpl CV_FINAL : public DynamicQuantizeLinearLayer
{
public:
    DynamicQuantizeLinearLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape> &inputs,
                         const int requiredOutputs,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_Assert(inputs.size() == 1);
        outputs.resize(3);
        outputs[0] = inputs[0];           // y         : same shape as x
        outputs[1] = MatShape::scalar();  // y_scale
        outputs[2] = MatShape::scalar();  // y_zero_point
        internals.clear();
        return true;
    }

    void getTypes(const std::vector<MatType>& inputs,
                  const int requiredOutputs,
                  const int requiredInternals,
                  std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_Assert(inputs.size() == 1);
        CV_Assert(inputs[0] == CV_32F);
        outputs.resize(3);
        outputs[0] = CV_8U;   // y
        outputs[1] = CV_32F;  // y_scale
        outputs[2] = CV_8U;   // y_zero_point
        internals.clear();
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        Mat inp = inputs_arr.getMat(0);
        CV_Assert(inp.type() == CV_32F);
        CV_Assert(inp.isContinuous());

        // Data range, forced to include zero (qmin = 0, qmax = 255 for uint8).
        const float qmin = 0.f, qmax = 255.f;
        double minVal = 0.0, maxVal = 0.0;
        minMaxIdx(inp, &minVal, &maxVal);
        float xmin = std::min(0.f, (float)minVal);
        float xmax = std::max(0.f, (float)maxVal);

        float y_scale = (xmax - xmin) / (qmax - qmin);
        if (y_scale == 0.f)
            y_scale = 1.f; // degenerate all-zero input: avoid divide-by-zero

        // round-half-to-even + clamp to [0, 255], same as the ONNX reference.
        float intermediate_zp = qmin - xmin / y_scale;
        uint8_t y_zero_point = saturate_cast<uint8_t>(intermediate_zp);

        MatShape inpshape = inp.shape();
        Mat outY, outScale, outZp;
        auto kind = outputs_arr.kind();
        if (kind == _InputArray::STD_VECTOR_MAT) {
            std::vector<Mat>& outs = outputs_arr.getMatVecRef();
            outs.resize(3);
            outs[0].fit(inpshape, CV_8U);
            outs[1].fit(MatShape::scalar(), CV_32F);
            outs[2].fit(MatShape::scalar(), CV_8U);
            outY = outs[0]; outScale = outs[1]; outZp = outs[2];
        } else if (kind == _InputArray::STD_VECTOR_UMAT) {
            std::vector<UMat>& outs = outputs_arr.getUMatVecRef();
            outs.resize(3);
            outs[0].fit(inpshape, CV_8U);
            outs[1].fit(MatShape::scalar(), CV_32F);
            outs[2].fit(MatShape::scalar(), CV_8U);
            outY = outs[0].getMat(ACCESS_WRITE);
            outScale = outs[1].getMat(ACCESS_WRITE);
            outZp = outs[2].getMat(ACCESS_WRITE);
        } else {
            CV_Error(Error::StsNotImplemented, "");
        }

        // y = saturate(round(x / y_scale) + y_zero_point). Round first, then add the
        // integer zero-point: folding an odd zp in before rounding flips half-to-even ties.
        const float* src = inp.ptr<float>();
        uint8_t* dst = outY.ptr<uint8_t>();
        int64_t total = (int64_t)inp.total();
        int zp_i = (int)y_zero_point;
        const int64_t block = 1024;
        int64_t nblocks = (total + block - 1) / block;
        parallel_for_(Range(0, (int)nblocks), [&](const Range& r) {
            for (int i = r.start; i < r.end; i++) {
                int64_t ofs = i * block;
                int64_t len = std::min(block, total - ofs);
                for (int64_t j = 0; j < len; j++)
                    dst[ofs + j] = saturate_cast<uint8_t>(cvRound(src[ofs + j] / y_scale) + zp_i);
            }
        });

        outScale.ptr<float>()[0] = y_scale;
        outZp.ptr<uint8_t>()[0] = y_zero_point;
    }
};

Ptr<DynamicQuantizeLinearLayer> DynamicQuantizeLinearLayer::create(const LayerParams& params)
{
    return Ptr<DynamicQuantizeLinearLayer>(new DynamicQuantizeLinearLayerImpl(params));
}

}}
