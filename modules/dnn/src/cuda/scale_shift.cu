// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "types.hpp"
#include "vector_traits.hpp"
#include "fast_divmod.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/tensor.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T, std::size_t N>
        __global__ void biasN_vec(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod bias_dm, View<T> bias) {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            const int nvec = static_cast<int>(output.size() / vector_type::size());
            for (int i : grid_stride_range(nvec)) {
                const int bias_idx = bias_dm.mod(inner_dm.div(i));
                const T bval = bias[bias_idx];

                vector_type vec;
                v_load(vec, input_vPtr[i]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); j++)
                    vec.data[j] = vec.data[j] + bval;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_vec(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod w_dm, View<T> weights)
        {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            const int nvec = static_cast<int>(output.size() / vector_type::size());
            for (int i : grid_stride_range(nvec)) {
                const int scale_idx = w_dm.mod(inner_dm.div(i));
                const T wval = weights[scale_idx];

                vector_type vec;
                v_load(vec, input_vPtr[i]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); j++)
                    vec.data[j] = vec.data[j] * wval;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scale1_with_bias1_vec(Span<T> output, View<T> input, T alpha, T beta)
        {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            for (auto i : grid_stride_range(output.size() / vector_type::size())) {
                vector_type vec;
                v_load(vec, input_vPtr[i]);
                for (int j = 0; j < vec.size(); j++)
                    vec.data[j] = alpha * vec.data[j] + beta;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_with_biasN_vec(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod w_dm, View<T> weights, View<T> bias)
        {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            const int nvec = static_cast<int>(output.size() / vector_type::size());
            for (int i : grid_stride_range(nvec)) {
                const int scale_idx = w_dm.mod(inner_dm.div(i));
                const T wval = weights[scale_idx];
                const T bval = bias[scale_idx];

                vector_type vec;
                v_load(vec, input_vPtr[i]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); j++)
                    vec.data[j] = vec.data[j] * wval + bval;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N, bool HasWeights, bool HasBias>
        __global__ void scale_shift_inner1_vec(
            T* output, const T* input,
            const T* weights, const T* bias,
            int rows, int cols_vec)
        {
            static_assert(HasWeights || HasBias, "scale_shift_inner1_vec requires weights or bias");
            using vector_type = get_vector_type_t<T, N>;
            const int vc = blockIdx.x * blockDim.x + threadIdx.x;
            if (vc >= cols_vec)
                return;
            vector_type wv, bv;
            if (HasWeights)
                v_load(wv, reinterpret_cast<const vector_type*>(weights)[vc]);
            if (HasBias)
                v_load(bv, reinterpret_cast<const vector_type*>(bias)[vc]);
            const auto* in_v = reinterpret_cast<const vector_type*>(input);
            auto* out_v = reinterpret_cast<vector_type*>(output);
            for (int r = blockIdx.y; r < rows; r += gridDim.y) {
                const std::int64_t idx = static_cast<std::int64_t>(r) * cols_vec + vc;
                vector_type vec;
                v_load(vec, in_v[idx]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); ++j) {
                    if (HasWeights && HasBias)
                        vec.data[j] = vec.data[j] * wv.data[j] + bv.data[j];
                    else if (HasWeights)
                        vec.data[j] = vec.data[j] * wv.data[j];
                    else
                        vec.data[j] = vec.data[j] + bv.data[j];
                }
                v_store(out_v[idx], vec);
            }
        }
    }

    template <class T, std::size_t N, bool HasWeights, bool HasBias> static
    void launch_scale_shift_inner1(const Stream& stream, Span<T> output, View<T> input, View<T> weights, View<T> bias) {
        const std::size_t cols = HasWeights ? weights.size() : bias.size();
        const std::size_t rows = output.size() / cols;
        const std::size_t cols_v = cols / N;
        constexpr unsigned int BLOCK = 256;
        const dim3 grid(static_cast<unsigned int>((cols_v + BLOCK - 1) / BLOCK),
                        static_cast<unsigned int>(std::min<std::size_t>(rows, 65535)));
        const dim3 block(BLOCK);
        auto policy = execution_policy(grid, block, stream);
        auto kernel = raw::scale_shift_inner1_vec<T, N, HasWeights, HasBias>;
        launch_kernel(kernel, policy,
                      output.data().get(), input.data().get(),
                      HasWeights ? weights.data().get() : nullptr,
                      HasBias ? bias.data().get() : nullptr,
                      static_cast<int>(rows), static_cast<int>(cols_v));
    }

    template <class T, bool HasWeights, bool HasBias> static
    bool try_launch_scale_shift_inner1(
        const Stream& stream, TensorSpan<T> output, TensorView<T> input,
        std::size_t inner_size, View<T> weights, View<T> bias)
    {
        const std::size_t cols = HasWeights ? weights.size() : bias.size();
        if (inner_size != 1 || cols < 32 || output.size() % cols != 0)
            return false;

        auto aligned = [&](std::size_t N) {
            return cols >= 32 * N &&
                   is_fully_aligned<T>(output, N) &&
                   is_fully_aligned<T>(input, N) &&
                   (!HasWeights || is_fully_aligned<T>(weights, N)) &&
                   (!HasBias || is_fully_aligned<T>(bias, N));
        };

        constexpr std::size_t V16 = 16 / sizeof(T);
        if (aligned(V16)) {
            launch_scale_shift_inner1<T, V16, HasWeights, HasBias>(stream, output, input, weights, bias);
        } else if (V16 > 4 && aligned(4)) {
            launch_scale_shift_inner1<T, 4, HasWeights, HasBias>(stream, output, input, weights, bias);
        } else if (aligned(2)) {
            launch_scale_shift_inner1<T, 2, HasWeights, HasBias>(stream, output, input, weights, bias);
        } else {
            launch_scale_shift_inner1<T, 1, HasWeights, HasBias>(stream, output, input, weights, bias);
        }
        return true;
    }

    template <class T, std::size_t N> static
    void launch_biasN_vec_kernel(const Stream& stream, Span<T> output, View<T> input, std::size_t inner_size, View<T> bias){
        CV_Assert(is_fully_aligned<T>(output, N));
        CV_Assert(is_fully_aligned<T>(input, N));
        CV_Assert(inner_size % N == 0);
        CV_Assert(inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

        auto kernel = raw::biasN_vec<T, N>;
        auto policy = make_policy(kernel, output.size() / N, 0, stream);
        launch_kernel(kernel, policy, output, input,
                      fast_divmod(static_cast<int>(inner_size / N)),
                      fast_divmod(static_cast<int>(bias.size())), bias);
    }

    template <class T>
    void biasN(
        const Stream& stream,
        TensorSpan<T> output,
        TensorView<T> input, std::size_t inner_size,
        TensorView<T> bias)
    {
        CV_Assert(is_shape_same(input, output));
        CV_Assert(output.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
        if (output.size() == 0) return;

        if (try_launch_scale_shift_inner1<T, false, true>(stream, output, input, inner_size, View<T>(), bias))
            return;

        if (is_fully_aligned<T>(output, 4) && is_fully_aligned<T>(input, 4) && inner_size % 4 == 0) {
            launch_biasN_vec_kernel<T, 4>(stream, output, input, inner_size, bias);
        } else if (is_fully_aligned<T>(output, 2) && is_fully_aligned<T>(input, 2) && inner_size % 2 == 0) {
            launch_biasN_vec_kernel<T, 2>(stream, output, input, inner_size, bias);
        } else {
            launch_biasN_vec_kernel<T, 1>(stream, output, input, inner_size, bias);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void biasN<__half>(const Stream&, TensorSpan<__half>, TensorView<__half>, std::size_t, TensorView<__half>);
#endif
    template void biasN<float>(const Stream&, TensorSpan<float>, TensorView<float>, std::size_t, TensorView<float>);

    template <class T, std::size_t N> static
    void launch_scaleN_vec_kernel(const Stream& stream, Span<T> output, View<T> input, std::size_t inner_size, View<T> weights) {
        CV_Assert(is_fully_aligned<T>(output, N));
        CV_Assert(is_fully_aligned<T>(input, N));
        CV_Assert(inner_size % N == 0);
        CV_Assert(inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

        auto kernel = raw::scaleN_vec<T, N>;
        auto policy = make_policy(kernel, output.size() / N, 0, stream);
        launch_kernel(kernel, policy, output, input,
                      fast_divmod(static_cast<int>(inner_size / N)),
                      fast_divmod(static_cast<int>(weights.size())), weights);
    }

    template <class T>
    void scaleN(
        const Stream& stream,
        TensorSpan<T> output,
        TensorView<T> input, std::size_t inner_size,
        TensorView<T> weights)
    {
        CV_Assert(is_shape_same(input, output));
        CV_Assert(output.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
        if (output.size() == 0) return;

        if (try_launch_scale_shift_inner1<T, true, false>(stream, output, input, inner_size, weights, View<T>()))
            return;

        if (is_fully_aligned<T>(output, 4) && is_fully_aligned<T>(input, 4) && inner_size % 4 == 0) {
            launch_scaleN_vec_kernel<T, 4>(stream, output, input, inner_size, weights);
        } else if (is_fully_aligned<T>(output, 2) && is_fully_aligned<T>(input, 2) && inner_size % 2 == 0) {
            launch_scaleN_vec_kernel<T, 2>(stream, output, input, inner_size, weights);
        } else {
            launch_scaleN_vec_kernel<T, 1>(stream, output, input, inner_size, weights);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void scaleN<__half>(const Stream&, TensorSpan<__half>, TensorView<__half>, std::size_t, TensorView<__half>);
#endif
    template void scaleN<float>(const Stream&, TensorSpan<float>, TensorView<float>, std::size_t, TensorView<float>);

    template <class T, std::size_t N> static
    void launch_scale1_with_bias1_vec_kernel(const Stream& stream, Span<T> output, View<T> input, T alpha, T beta) {
        CV_Assert(is_fully_aligned<T>(output, N));
        CV_Assert(is_fully_aligned<T>(input, N));

        auto kernel = raw::scale1_with_bias1_vec<T, N>;
        auto policy = make_policy(kernel, output.size() / N, 0, stream);
        launch_kernel(kernel, policy, output, input, alpha, beta);
    }

    template <class T>
    void scale1_with_bias1(const Stream& stream, Span<T> output, View<T> input, T alpha, T beta) {
        CV_Assert(output.size() == input.size());

        if (is_fully_aligned<T>(output, 4) && is_fully_aligned<T>(input, 4)) {
            launch_scale1_with_bias1_vec_kernel<T, 4>(stream, output, input, alpha, beta);
        } else if (is_fully_aligned<T>(output, 2) && is_fully_aligned<T>(input, 2)) {
            launch_scale1_with_bias1_vec_kernel<T, 2>(stream, output, input, alpha, beta);
        } else {
            launch_scale1_with_bias1_vec_kernel<T, 1>(stream, output, input, alpha, beta);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void scale1_with_bias1<__half>(const Stream&, Span<__half>, View<__half>, __half, __half);
#endif
    template void scale1_with_bias1<float>(const Stream&, Span<float>, View<float>, float, float);

    template <class T, std::size_t N> static
    void launch_scaleN_with_biasN_vec_kernel(const Stream& stream, Span<T> output, View<T> input, std::size_t inner_size, View<T> weights, View<T> bias) {
        CV_Assert(is_fully_aligned<T>(output, N));
        CV_Assert(is_fully_aligned<T>(input, N));
        CV_Assert(inner_size % N == 0);
        CV_Assert(inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

        auto kernel = raw::scaleN_with_biasN_vec<T, N>;
        auto policy = make_policy(kernel, output.size() / N, 0, stream);
        launch_kernel(kernel, policy, output, input,
                      fast_divmod(static_cast<int>(inner_size / N)),
                      fast_divmod(static_cast<int>(weights.size())), weights, bias);
    }

    template <class T>
    void scaleN_with_biasN(
        const Stream& stream,
        TensorSpan<T> output,
        TensorView<T> input, std::size_t inner_size,
        TensorView<T> weights, TensorView<T> bias)
    {
        CV_Assert(is_shape_same(input, output));
        CV_Assert(weights.size() == bias.size());
        CV_Assert(output.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
        if (output.size() == 0) return;

        if (try_launch_scale_shift_inner1<T, true, true>(stream, output, input, inner_size, weights, bias))
            return;

        if (is_fully_aligned<T>(output, 4) && is_fully_aligned<T>(input, 4) && inner_size % 4 == 0) {
            launch_scaleN_with_biasN_vec_kernel<T, 4>(stream, output, input, inner_size, weights, bias);
        } else if (is_fully_aligned<T>(output, 2) && is_fully_aligned<T>(input, 2) && inner_size % 2 == 0) {
            launch_scaleN_with_biasN_vec_kernel<T, 2>(stream, output, input, inner_size, weights, bias);
        } else {
            launch_scaleN_with_biasN_vec_kernel<T, 1>(stream, output, input, inner_size, weights, bias);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void scaleN_with_biasN<__half>(const Stream&, TensorSpan<__half>, TensorView<__half>, std::size_t, TensorView<__half>, TensorView<__half>);
#endif
    template void scaleN_with_biasN<float>(const Stream&, TensorSpan<float>, TensorView<float>, std::size_t, TensorView<float>, TensorView<float>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
