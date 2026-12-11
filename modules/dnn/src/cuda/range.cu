// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "types.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/range.hpp"

#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T>
        __device__ inline double as_double(T v)      { return static_cast<double>(v); }
        __device__ inline double as_double(__half v) { return static_cast<double>(__half2float(v)); }

        template <class T>
        __device__ inline T range_value(T start, T delta, std::size_t i) {
            return static_cast<T>(as_double(start) + static_cast<double>(i) * as_double(delta));
        }

        // int64 stays in integer arithmetic: double holds integers exactly only up to 2^53
        __device__ inline std::int64_t range_value(std::int64_t start, std::int64_t delta, std::size_t i) {
            return start + static_cast<std::int64_t>(i) * delta;
        }

        template <class T>
        __global__ void range(Span<T> output, const T* start_p, const T* delta_p)
        {
            const T start = *start_p;
            const T delta = *delta_p;
            for (auto i : grid_stride_range(output.size()))
                output[i] = range_value(start, delta, static_cast<std::size_t>(i));
        }
    }

    template <class T>
    void range(const Stream& stream, Span<T> output, const T* start, const T* delta)
    {
        if (output.size() == 0)
            return;
        auto kernel = raw::range<T>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, start, delta);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void range(const Stream&, Span<__half>, const __half*, const __half*);
#endif
    template void range(const Stream&, Span<float>, const float*, const float*);
    template void range(const Stream&, Span<int8_t>, const int8_t*, const int8_t*);
    template void range(const Stream&, Span<uint8_t>, const uint8_t*, const uint8_t*);
    template void range(const Stream&, Span<int32_t>, const int32_t*, const int32_t*);
    template void range(const Stream&, Span<int64_t>, const int64_t*, const int64_t*);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
