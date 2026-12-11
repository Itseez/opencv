// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "types.hpp"
#include "grid_stride_range.hpp"
#include "math.hpp"
#include "execution.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/trilu.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {

        template <class T>
        __global__ void trilu(Span<T> output, View<T> input,
                              fast_divmod height, fast_divmod width, int k, bool upper)
        {
            const T* in = input.data().get();
            T* out = output.data().get();

            for (auto id : grid_stride_range(output.size())) {
                int row, c;
                width.divmod(id, row, c);
                const int l = height.mod(row);

                // ONNX keeps c - l >= k (upper) or c - l <= k (lower) on every row, tall matrices included
                const bool zero = upper ? (c - l < k) : (c - l > k);

                out[id] = zero ? static_cast<T>(0.f) : in[id];
            }
        }
    }

    template <class T>
    void trilu(const Stream& stream,
        Span<T> output, View<T> input,
        int height, int width, int k, bool upper)
    {
        if (output.size() == 0)
            return;
        CV_Assert(height > 0 && width > 0);

        auto kernel = raw::trilu<T>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, input, fast_divmod(height), fast_divmod(width), k, upper);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void trilu(const Stream&, Span<__half>, View<__half>, int, int, int, bool);
#endif
    template void trilu(const Stream&, Span<float>, View<float>, int, int, int, bool);
    template void trilu(const Stream&, Span<int32_t>, View<int32_t>, int, int, int, bool);
    template void trilu(const Stream&, Span<int64_t>, View<int64_t>, int, int, int, bool);
    template void trilu(const Stream&, Span<int8_t>, View<int8_t>, int, int, int, bool);
    template void trilu(const Stream&, Span<uint8_t>, View<uint8_t>, int, int, int, bool);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
