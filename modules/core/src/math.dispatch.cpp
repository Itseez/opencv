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
// The raw cv_hal_* entry points return int for a reason: a HAL may decline ANY individual call
// with CV_HAL_ERROR_NOT_IMPLEMENTED (e.g. the IPP HAL does so on every call while IPP is disabled
// at run time via cv::ipp::setUseIPP(false); a vendor HAL may support only some sizes/alignments).
// So the decision cannot be made once and cached: when a HAL is compiled in, getMathFunc wraps it
// as an engine kernel (the function pointer rides in TKernel::userdata, castKernel-style) and the
// engine adds tiling and parallelism on top of the vendor code; each span the HAL declines is
// computed by the engine's own v_exp/v_log kernel instead - the same contract as CALL_HAL in
// cv::hal::exp32f & co. When no HAL is compiled in (cv_hal_* is the hal_ni_* stub), the engine's
// own kernel is returned directly, with no per-call overhead.
template<typename T, TOp OP>
static int halUnaryKernel(const void* src0_, size_t s0y, size_t s0x,
                          const void*, size_t, size_t, const void*, size_t, size_t,
                          void* dst_, size_t dsty, int width, int height,
                          const double*, int, void* userdata)
{
    typedef int (*HalFunc)(const T*, T*, int);
    const HalFunc fn = (HalFunc)userdata;
    const int depth = traits::Depth<T>::value;
    s0y /= sizeof(T);
    dsty /= sizeof(T);
    CV_Assert(s0x <= 1u);
    const T* src0 = (const T*)src0_;
    T* dst = (T*)dst_;
    if (height > 1 && dsty == (size_t)width && s0y == s0x*(size_t)width) { width *= height; height = 1; }
    const int urows = (s0y == 0 && height > 1) ? 1 : height;   // vertical broadcast: 1 row + copies
    for (int y = 0; y < urows; y++, src0 += s0y, dst += dsty)
    {
        if (s0x == 0)                     // broadcast-scalar source: one value covers the row
        {
            T v;
            int code = fn(src0, &v, 1);
            if (code == CV_HAL_ERROR_NOT_IMPLEMENTED)
                mathSpanEngine(OP, depth, src0, &v, 1);
            else if (code != CV_HAL_ERROR_OK)
                return code;              // a real HAL error - let exec assert
            for (int x = 0; x < width; x++) dst[x] = v;
        }
        else
        {
            int code = fn(src0, dst, width);
            if (code == CV_HAL_ERROR_NOT_IMPLEMENTED)
                mathSpanEngine(OP, depth, src0, dst, width);   // HAL declined this call
            else if (code != CV_HAL_ERROR_OK)
                return code;              // a real HAL error - let exec assert
        }
    }
    dst = (T*)dst_;
    for (int y = urows; y < height; y++)
        memcpy(dst + (size_t)y*dsty, dst, (size_t)width*sizeof(T));
    return 0;
}

// Wrap the HAL entry point `fn` unless it is the built-in "not implemented" stub.
template<typename T, TOp OP>
static TKernel wrapHalUnary(int (*fn)(const T*, T*, int), int (*stub)(const T*, T*, int))
{
    if (fn == stub)
        return {};
    return {halUnaryKernel<T, OP>, (void*)fn, 0};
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
        // IPP now rides the cv_hal_* hooks too (hal/ipp), so this picks it up together with any
        // external vendor HAL - no separate IPP tier needed here. Whether a HAL is compiled in is
        // fixed at build time, so caching is safe; whether it accepts a given call is not, which
        // halUnaryKernel handles per call.
        static const TKernel exp32 = wrapHalUnary<float,  OP_EXP>(cv_hal_exp32f, hal_ni_exp32f);
        static const TKernel exp64 = wrapHalUnary<double, OP_EXP>(cv_hal_exp64f, hal_ni_exp64f);
        static const TKernel log32 = wrapHalUnary<float,  OP_LOG>(cv_hal_log32f, hal_ni_log32f);
        static const TKernel log64 = wrapHalUnary<double, OP_LOG>(cv_hal_log64f, hal_ni_log64f);
        const TKernel* k = op == OP_EXP ? (T == CV_32F ? &exp32 : &exp64)
                                        : (T == CV_32F ? &log32 : &log64);
        if (k->fptr)
            return *k;
    }
    return getEngineMathFunc(op, T);
}

TKernel getPowFunc(int T, int R)            { CV_CPU_DISPATCH(getPowFunc_,    (T, R),       CV_CPU_DISPATCH_MODES_ALL); }

}} // namespace cv::ew
