// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Dispatch layer for the element-wise MATH + SELECT kernels (math.simd.hpp) - the sibling of
// arithm.dispatch.cpp: plain functions forwarding to the CPU-optimal kernel via CV_CPU_DISPATCH.
// getElemwiseFunc (arithm.dispatch.cpp) routes the corresponding TOps here.

#include "precomp.hpp"
#include "arithm_expr.hpp"
#include "hal_replacement.hpp"
#include "math.simd.hpp"
#include "math.simd_declarations.hpp"

namespace cv { namespace ew {

// ---- pluggable-HAL bridge for exp/log --------------------------------------------------------
// The raw cv_hal_* entry points return int because a configured HAL may still decline a call
// at runtime by returning CV_HAL_ERROR_NOT_IMPLEMENTED (for example, after cv::ipp::setUseIPP(false)
// or for unsupported sizes/alignments). Detect at link/compile time whether cv_hal_* is wired to
// a non-stub implementation; if so, wrap it in halUnaryKernel so each call tries the HAL first
// and falls back per row to the engine's own v_exp/v_log kernel when declined.
static TKernel getEngineMathFunc(TOp op, int T);

template<typename T, TOp op, int depth>
static int halUnaryKernel(const void* src0_, size_t s0y, size_t s0x,
                          const void*, size_t, size_t, const void*, size_t, size_t,
                          void* dst_, size_t dsty, int width, int height,
                          const double* params, int, void* userdata)
{
    typedef int (*HalFunc)(const T*, T*, int);
    const HalFunc fn = (HalFunc)userdata;
    s0y /= sizeof(T);
    dsty /= sizeof(T);
    CV_Assert(s0x <= 1u);
    const T* src0 = (const T*)src0_;
    T* dst = (T*)dst_;
    if (height > 1 && dsty == (size_t)width && s0y == s0x*(size_t)width) { width *= height; height = 1; }
    const int urows = (s0y == 0 && height > 1) ? 1 : height;   // vertical broadcast: 1 row + copies
    TKernel fallback = {};
    for (int y = 0; y < urows; y++, src0 += s0y, dst += dsty)
    {
        T v = (T)0;
        T* row_dst = (s0x == 0) ? &v : dst;
        const int row_len = (s0x == 0) ? 1 : width;
        int code = fn(src0, row_dst, row_len);
        if (code == CV_HAL_ERROR_NOT_IMPLEMENTED)
        {
            if (!fallback.fptr)
            {
                fallback = getEngineMathFunc(op, depth);
                CV_Assert(fallback.fptr);
            }
            const double noparams[4] = {};
            code = fallback.fptr(src0, 0, 1, nullptr, 0, 0, nullptr, 0, 0, row_dst, 0, row_len, 1,
                                 params ? params : noparams, fallback.flags, fallback.userdata);
            if (code < 0)
                return code;
        }
        else if (code != CV_HAL_ERROR_OK)
        {
            CV_Error_(cv::Error::StsInternal,
                ("HAL implementation returned %d (0x%08x)", code, (unsigned)code));
        }

        if (s0x == 0)                     // broadcast-scalar source: one value covers the row
            for (int x = 0; x < width; x++) dst[x] = v;
    }
    dst = (T*)dst_;
    for (int y = urows; y < height; y++)
        memcpy(dst + (size_t)y*dsty, dst, (size_t)width*sizeof(T));
    return 0;
}

template<typename T, TOp op, int depth>
static TKernel makeHalUnary(int (*fn)(const T*, T*, int), int (*ni_fn)(const T*, T*, int))
{
    if (fn != ni_fn)
        return {halUnaryKernel<T, op, depth>, (void*)fn, 0};
    return {};
}

// The engine's OWN kernel for (op, T) - v_exp/v_log & co, no HAL/IPP tiers. The final fallback of
// getMathFunc, and what hal::exp32f & co use as THEIR built-in implementation (the former table
// kernels are gone), via mathSpanEngine below.
static TKernel getEngineMathFunc(TOp op, int T)
{
    CV_CPU_DISPATCH(getMathFunc_,   (op, T),      CV_CPU_DISPATCH_MODES_ALL);
}

// run the engine's own math kernel over one contiguous span (the shape hal::exp32f & co need)
void mathSpanEngine(TOp op, int depth, const void* src, void* dst, int n)
{
    TKernel k = getEngineMathFunc(op, depth);
    CV_Assert(k.fptr);
    const double noparams[4] = {};
    k.fptr(src, 0, 1, nullptr, 0, 0, nullptr, 0, 0, dst, 0, n, 1, noparams, k.flags, k.userdata);
}

TKernel getMathFunc(TOp op, int T)
{
    if ((op == OP_EXP || op == OP_LOG) && (T == CV_32F || T == CV_64F))
    {
        // IPP now rides the cv_hal_* hooks too (hal/ipp), so wrapping the configured cv_hal_* entry
        // point covers both IPP and any external vendor HAL without one-time runtime probing.
        static const TKernel exp32 = makeHalUnary<float,  OP_EXP, CV_32F>(cv_hal_exp32f, hal_ni_exp32f);
        static const TKernel exp64 = makeHalUnary<double, OP_EXP, CV_64F>(cv_hal_exp64f, hal_ni_exp64f);
        static const TKernel log32 = makeHalUnary<float,  OP_LOG, CV_32F>(cv_hal_log32f, hal_ni_log32f);
        static const TKernel log64 = makeHalUnary<double, OP_LOG, CV_64F>(cv_hal_log64f, hal_ni_log64f);
        const TKernel* k = op == OP_EXP ? (T == CV_32F ? &exp32 : &exp64)
                                        : (T == CV_32F ? &log32 : &log64);
        if (k->fptr)
            return *k;
    }
    return getEngineMathFunc(op, T);
}

TKernel getPowFunc(int T, int R)            { CV_CPU_DISPATCH(getPowFunc_,    (T, R),       CV_CPU_DISPATCH_MODES_ALL); }

}} // namespace cv::ew
