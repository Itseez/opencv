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
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/one_hot.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T, class TIdx>
        __global__ void one_hot(Span<T> output, View<TIdx> indices, fast_divmod depth, fast_divmod inner,
                                T off_value, T on_value)
        {
            for (auto id : grid_stride_range(output.size())) {
                int outer, lo, hi, d;
                inner.divmod(id, outer, lo);
                depth.divmod(outer, hi, d);
                // only [-depth, depth-1] is valid; anything else matches no d and stays all off_value
                std::int64_t v = static_cast<std::int64_t>(indices.data().get()[hi * static_cast<int>(inner.d_) + lo]);
                if (v < 0)
                    v += depth.d_;
                output[id] = (v == d) ? on_value : off_value;
            }
        }
    }

    template <class T, class TIdx>
    void one_hot(const Stream& stream, Span<T> output, View<TIdx> indices,
                 std::size_t depth, std::size_t inner, T off_value, T on_value)
    {
        CV_Assert(depth > 0 && inner > 0);
        CV_Assert(output.size() == indices.size() * depth);
        if (output.size() == 0)
            return;

        auto kernel = raw::one_hot<T, TIdx>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, indices, fast_divmod((int)depth), fast_divmod((int)inner),
                      off_value, on_value);
    }

#define CV_ONE_HOT_INST(T) \
    template void one_hot(const Stream&, Span<T>, View<int32_t>, std::size_t, std::size_t, T, T); \
    template void one_hot(const Stream&, Span<T>, View<int64_t>, std::size_t, std::size_t, T, T);

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    CV_ONE_HOT_INST(__half)
#endif
    CV_ONE_HOT_INST(float)
    CV_ONE_HOT_INST(int8_t)
    CV_ONE_HOT_INST(uint8_t)
    CV_ONE_HOT_INST(int32_t)
    CV_ONE_HOT_INST(int64_t)
    CV_ONE_HOT_INST(bool)

#undef CV_ONE_HOT_INST

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
