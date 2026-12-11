// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "limits.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/cast.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class TOut, class TIn>
        struct Converter {
            __device__ static TOut apply(TIn v) { return static_cast<TOut>(v); }
        };

        template <class TIn>
        struct Converter<bool, TIn> {
            __device__ static bool apply(TIn v) { return v != TIn(0); }
        };

        template <>
        struct Converter<std::int32_t, std::int64_t> {
            __device__ static std::int32_t apply(std::int64_t v) {
                return v > INT32_MAX ? INT32_MAX : (v < INT32_MIN ? INT32_MIN : static_cast<std::int32_t>(v));
            }
        };

        // ONNX float->int truncates toward zero, as the CPU Cast does
        template <>
        struct Converter<std::int32_t, float> {
            __device__ static std::int32_t apply(float v) { return __float2int_rz(v); }
        };

        template <>
        struct Converter<std::int64_t, float> {
            __device__ static std::int64_t apply(float v) { return __float2ll_rz(v); }
        };

        // 8-bit outputs saturate like the CPU's saturate_cast; integer sources need no rounding
        template <class T8, class TIn>
        struct Saturate8 {
            __device__ static T8 apply(TIn v) {
                const std::int64_t x = static_cast<std::int64_t>(v);
                const std::int64_t lo = numeric_limits<T8>::lowest(), hi = numeric_limits<T8>::max();
                return static_cast<T8>(x < lo ? lo : (x > hi ? hi : x));
            }
        };

        // float truncates toward zero first, as the CPU Cast does; NaN saturates like saturate_cast(INT_MIN)
        template <class T8>
        struct Saturate8<T8, float> {
            __device__ static T8 apply(float v) {
                const float lo = numeric_limits<T8>::lowest(), hi = numeric_limits<T8>::max();
                if (isnan(v))
                    return static_cast<T8>(lo);
                const float t = truncf(v);
                return static_cast<T8>(t < lo ? lo : (t > hi ? hi : t));
            }
        };

        template <class TIn> struct Converter<std::uint8_t, TIn> : Saturate8<std::uint8_t, TIn> {};
        template <class TIn> struct Converter<std::int8_t, TIn> : Saturate8<std::int8_t, TIn> {};

        // half goes through float, so the float rules above (truncation, saturation, NaN) apply to it unchanged
        template <class T>
        struct Compute {
            using type = T;
            __device__ static T load(T v) { return v; }
            __device__ static T store(T v) { return v; }
        };

        template <>
        struct Compute<__half> {
            using type = float;
            __device__ static float load(__half v) { return __half2float(v); }
            __device__ static __half store(float v) { return __float2half(v); }
        };

        template <class TOut, class TIn>
        __global__ void cast(Span<TOut> output, View<TIn> input) {
            using COut = typename Compute<TOut>::type;
            using CIn = typename Compute<TIn>::type;
            for (auto i : grid_stride_range(output.size()))
                output[i] = Compute<TOut>::store(Converter<COut, CIn>::apply(Compute<TIn>::load(input[i])));
        }
    }

    template <class TOut, class TIn>
    void cast(const Stream& stream, Span<TOut> output, View<TIn> input) {
        CV_Assert(output.size() == input.size());
        if (output.size() == 0)
            return;
        auto kernel = raw::cast<TOut, TIn>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, input);
    }

    template void cast(const Stream&, Span<bool>, View<bool>);
    template void cast(const Stream&, Span<bool>, View<std::int32_t>);
    template void cast(const Stream&, Span<bool>, View<std::int64_t>);
    template void cast(const Stream&, Span<bool>, View<float>);
    template void cast(const Stream&, Span<std::int32_t>, View<bool>);
    template void cast(const Stream&, Span<std::int32_t>, View<std::int32_t>);
    template void cast(const Stream&, Span<std::int32_t>, View<std::int64_t>);
    template void cast(const Stream&, Span<std::int32_t>, View<float>);
    template void cast(const Stream&, Span<std::int64_t>, View<bool>);
    template void cast(const Stream&, Span<std::int64_t>, View<std::int32_t>);
    template void cast(const Stream&, Span<std::int64_t>, View<std::int64_t>);
    template void cast(const Stream&, Span<std::int64_t>, View<float>);
    template void cast(const Stream&, Span<float>, View<bool>);
    template void cast(const Stream&, Span<float>, View<std::int32_t>);
    template void cast(const Stream&, Span<float>, View<std::int64_t>);
    template void cast(const Stream&, Span<float>, View<float>);

#define CV_CUDA_CAST_8BIT(T8) \
    template void cast(const Stream&, Span<T8>, View<bool>); \
    template void cast(const Stream&, Span<T8>, View<std::int32_t>); \
    template void cast(const Stream&, Span<T8>, View<std::int64_t>); \
    template void cast(const Stream&, Span<T8>, View<float>); \
    template void cast(const Stream&, Span<T8>, View<std::uint8_t>); \
    template void cast(const Stream&, Span<T8>, View<std::int8_t>); \
    template void cast(const Stream&, Span<bool>, View<T8>); \
    template void cast(const Stream&, Span<std::int32_t>, View<T8>); \
    template void cast(const Stream&, Span<std::int64_t>, View<T8>); \
    template void cast(const Stream&, Span<float>, View<T8>);
    CV_CUDA_CAST_8BIT(std::uint8_t)
    CV_CUDA_CAST_8BIT(std::int8_t)
#undef CV_CUDA_CAST_8BIT

    // the FP16 target stores float tensors as half
#define CV_CUDA_CAST_HALF(T) \
    template void cast(const Stream&, Span<__half>, View<T>); \
    template void cast(const Stream&, Span<T>, View<__half>);
    CV_CUDA_CAST_HALF(bool)
    CV_CUDA_CAST_HALF(std::int32_t)
    CV_CUDA_CAST_HALF(std::int64_t)
    CV_CUDA_CAST_HALF(float)
    CV_CUDA_CAST_HALF(std::uint8_t)
    CV_CUDA_CAST_HALF(std::int8_t)
#undef CV_CUDA_CAST_HALF
    template void cast(const Stream&, Span<__half>, View<__half>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
