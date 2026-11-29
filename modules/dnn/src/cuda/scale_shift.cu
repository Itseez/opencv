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
        __global__ void biasN_vec(Span<T> output, View<T> input, size_type inner_size, View<T> bias) {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            inner_size /= vector_type::size();
            for (auto i : grid_stride_range(output.size() / vector_type::size())) {
                const index_type bias_idx = (i / inner_size) % bias.size();

                vector_type vec;
                v_load(vec, input_vPtr[i]);
                for(int j = 0; j < vec.size(); j++)
                    vec.data[j] = vec.data[j] + bias[bias_idx];
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_vec(Span<T> output, View<T> input, size_type inner_size, View<T> weights)
        {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            inner_size /= vector_type::size();
            for (auto i : grid_stride_range(output.size() / vector_type::size())) {
                const index_type scale_idx = (i / inner_size) % weights.size();

                vector_type vec;
                v_load(vec, input_vPtr[i]);
                for (int j = 0; j < vec.size(); j++)
                    vec.data[j] = vec.data[j] * weights[scale_idx];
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
        __global__ void scaleN_with_biasN_vec(Span<T> output, View<T> input, size_type inner_size, View<T> weights, View<T> bias)
        {
            using vector_type = get_vector_type_t<T, N>;

            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());

            inner_size /= vector_type::size();
            for (auto i : grid_stride_range(output.size() / vector_type::size())) {
                const index_type scale_idx = (i / inner_size) % weights.size();

                vector_type vec;
                v_load(vec, input_vPtr[i]);
                for (int j = 0; j < vec.size(); j++)
                    vec.data[j] = vec.data[j] * weights[scale_idx] + bias[scale_idx];
                v_store(output_vPtr[i], vec);
            }
        }
        template <class T, std::size_t N>
        __global__ void biasN_inner1_vec(T* output, const T* input,
                                         const T* bias, int rows, int cols_vec) {
            using vector_type = get_vector_type_t<T, N>;
            const int vc = blockIdx.x * blockDim.x + threadIdx.x;
            if (vc >= cols_vec)
                return;
            const auto* bias_v = reinterpret_cast<const vector_type*>(bias);
            vector_type bv;
            v_load(bv, bias_v[vc]);
            const auto* in_v = reinterpret_cast<const vector_type*>(input);
            auto* out_v = reinterpret_cast<vector_type*>(output);
            for (int r = blockIdx.y; r < rows; r += gridDim.y) {
                const std::int64_t idx = static_cast<std::int64_t>(r) * cols_vec + vc;
                vector_type vec;
                v_load(vec, in_v[idx]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] + bv.data[j];
                v_store(out_v[idx], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_inner1_vec(T* output, const T* input,
                                          const T* weights, int rows, int cols_vec) {
            using vector_type = get_vector_type_t<T, N>;
            const int vc = blockIdx.x * blockDim.x + threadIdx.x;
            if (vc >= cols_vec)
                return;
            const auto* w_v = reinterpret_cast<const vector_type*>(weights);
            vector_type wv;
            v_load(wv, w_v[vc]);
            const auto* in_v = reinterpret_cast<const vector_type*>(input);
            auto* out_v = reinterpret_cast<vector_type*>(output);
            for (int r = blockIdx.y; r < rows; r += gridDim.y) {
                const std::int64_t idx = static_cast<std::int64_t>(r) * cols_vec + vc;
                vector_type vec;
                v_load(vec, in_v[idx]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] * wv.data[j];
                v_store(out_v[idx], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_with_biasN_inner1_vec(T* output, const T* input,
                                                     const T* weights, const T* bias,
                                                     int rows, int cols_vec) {
            using vector_type = get_vector_type_t<T, N>;
            const int vc = blockIdx.x * blockDim.x + threadIdx.x;
            if (vc >= cols_vec)
                return;
            const auto* w_v = reinterpret_cast<const vector_type*>(weights);
            const auto* b_v = reinterpret_cast<const vector_type*>(bias);
            vector_type wv, bv;
            v_load(wv, w_v[vc]);
            v_load(bv, b_v[vc]);
            const auto* in_v = reinterpret_cast<const vector_type*>(input);
            auto* out_v = reinterpret_cast<vector_type*>(output);
            for (int r = blockIdx.y; r < rows; r += gridDim.y) {
                const std::int64_t idx = static_cast<std::int64_t>(r) * cols_vec + vc;
                vector_type vec;
                v_load(vec, in_v[idx]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] * wv.data[j] + bv.data[j];
                v_store(out_v[idx], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void biasN_vec_fast(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod bias_dm, View<T> bias) {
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
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] + bval;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_vec_fast(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod w_dm, View<T> weights) {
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
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] * wval;
                v_store(output_vPtr[i], vec);
            }
        }

        template <class T, std::size_t N>
        __global__ void scaleN_with_biasN_vec_fast(Span<T> output, View<T> input, fast_divmod inner_dm, fast_divmod w_dm, View<T> weights, View<T> bias) {
            using vector_type = get_vector_type_t<T, N>;
            auto output_vPtr = vector_type::get_pointer(output.data());
            auto input_vPtr = vector_type::get_pointer(input.data());
            const int nvec = static_cast<int>(output.size() / vector_type::size());
            for (int i : grid_stride_range(nvec)) {
                const int idx = w_dm.mod(inner_dm.div(i));
                const T wval = weights[idx];
                const T bval = bias[idx];
                vector_type vec;
                v_load(vec, input_vPtr[i]);
#pragma unroll
                for (int j = 0; j < static_cast<int>(N); ++j)
                    vec.data[j] = vec.data[j] * wval + bval;
                v_store(output_vPtr[i], vec);
            }
        }
    }

    template <class T, std::size_t N> static
    void launch_biasN_inner1(const Stream& stream, Span<T> output, View<T> input, View<T> bias) {
        const std::size_t rows_sz = output.size() / bias.size();
        const std::size_t cols_v_sz = bias.size() / N;
        constexpr std::size_t BLOCK = 256;
        const dim3 grid(static_cast<unsigned int>((cols_v_sz + BLOCK - 1) / BLOCK),
                        static_cast<unsigned int>(std::min<std::size_t>(rows_sz, 65535)));
        raw::biasN_inner1_vec<T, N><<<grid, static_cast<unsigned int>(BLOCK), 0, stream.get()>>>(
            output.data().get(), input.data().get(), bias.data().get(),
            static_cast<int>(rows_sz), static_cast<int>(cols_v_sz));
    }

    template <class T, std::size_t N> static
    void launch_scaleN_inner1(const Stream& stream, Span<T> output, View<T> input, View<T> weights) {
        const std::size_t rows_sz = output.size() / weights.size();
        const std::size_t cols_v_sz = weights.size() / N;
        constexpr std::size_t BLOCK = 256;
        const dim3 grid(static_cast<unsigned int>((cols_v_sz + BLOCK - 1) / BLOCK),
                        static_cast<unsigned int>(std::min<std::size_t>(rows_sz, 65535)));
        raw::scaleN_inner1_vec<T, N><<<grid, static_cast<unsigned int>(BLOCK), 0, stream.get()>>>(
            output.data().get(), input.data().get(), weights.data().get(),
            static_cast<int>(rows_sz), static_cast<int>(cols_v_sz));
    }

    template <class T, std::size_t N> static
    void launch_scaleN_with_biasN_inner1(const Stream& stream, Span<T> output, View<T> input, View<T> weights, View<T> bias) {
        const std::size_t rows_sz = output.size() / weights.size();
        const std::size_t cols_v_sz = weights.size() / N;
        constexpr std::size_t BLOCK = 256;
        const dim3 grid(static_cast<unsigned int>((cols_v_sz + BLOCK - 1) / BLOCK),
                        static_cast<unsigned int>(std::min<std::size_t>(rows_sz, 65535)));
        raw::scaleN_with_biasN_inner1_vec<T, N><<<grid, static_cast<unsigned int>(BLOCK), 0, stream.get()>>>(
            output.data().get(), input.data().get(), weights.data().get(), bias.data().get(),
            static_cast<int>(rows_sz), static_cast<int>(cols_v_sz));
    }

    template <class T, std::size_t N> static
    void launch_biasN_vec_kernel(const Stream& stream, Span<T> output, View<T> input, std::size_t inner_size, View<T> bias){
        CV_Assert(is_fully_aligned<T>(output, N));
        CV_Assert(is_fully_aligned<T>(input, N));
        CV_Assert(inner_size % N == 0);

        const std::size_t nvec = output.size() / N;
        if (nvec <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            bias.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            auto kernel = raw::biasN_vec_fast<T, N>;
            auto policy = make_policy(kernel, nvec, 0, stream);
            launch_kernel(kernel, policy, output, input,
                          fast_divmod(static_cast<int>(inner_size / N)),
                          fast_divmod(static_cast<int>(bias.size())), bias);
            return;
        }

        auto kernel = raw::biasN_vec<T, N>;
        auto policy = make_policy(kernel, nvec, 0, stream);
        launch_kernel(kernel, policy, output, input, inner_size, bias);
    }

    template <class T>
    void biasN(
        const Stream& stream,
        TensorSpan<T> output,
        TensorView<T> input, std::size_t inner_size,
        TensorView<T> bias)
    {
        CV_Assert(is_shape_same(input, output));
        if (output.size() == 0) return;

        if (inner_size == 1 && bias.size() > 0 && output.size() % bias.size() == 0 &&
            (output.size() / bias.size()) <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            bias.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            constexpr std::size_t V16 = 16 / sizeof(T);
            if (bias.size() >= 32 * V16 && is_fully_aligned<T>(output, V16) &&
                is_fully_aligned<T>(input, V16) && is_fully_aligned<T>(bias, V16)) {
                launch_biasN_inner1<T, V16>(stream, output, input, bias);
                return;
            } else if (V16 > 4 && bias.size() >= 32 * 4 && is_fully_aligned<T>(output, 4) &&
                       is_fully_aligned<T>(input, 4) && is_fully_aligned<T>(bias, 4)) {
                launch_biasN_inner1<T, 4>(stream, output, input, bias);
                return;
            } else if (bias.size() >= 32 * 2 && is_fully_aligned<T>(output, 2) &&
                       is_fully_aligned<T>(input, 2) && is_fully_aligned<T>(bias, 2)) {
                launch_biasN_inner1<T, 2>(stream, output, input, bias);
                return;
            } else if (bias.size() >= 32) {
                launch_biasN_inner1<T, 1>(stream, output, input, bias);
                return;
            }
        }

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

        const std::size_t nvec = output.size() / N;
        if (nvec <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            weights.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            auto kernel = raw::scaleN_vec_fast<T, N>;
            auto policy = make_policy(kernel, nvec, 0, stream);
            launch_kernel(kernel, policy, output, input,
                          fast_divmod(static_cast<int>(inner_size / N)),
                          fast_divmod(static_cast<int>(weights.size())), weights);
            return;
        }

        auto kernel = raw::scaleN_vec<T, N>;
        auto policy = make_policy(kernel, nvec, 0, stream);
        launch_kernel(kernel, policy, output, input, inner_size, weights);
    }

    template <class T>
    void scaleN(
        const Stream& stream,
        TensorSpan<T> output,
        TensorView<T> input, std::size_t inner_size,
        TensorView<T> weights)
    {
        CV_Assert(is_shape_same(input, output));
        if (output.size() == 0) return;

        if (inner_size == 1 && weights.size() > 0 && output.size() % weights.size() == 0 &&
            (output.size() / weights.size()) <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            weights.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            constexpr std::size_t V16 = 16 / sizeof(T);
            if (weights.size() >= 32 * V16 && is_fully_aligned<T>(output, V16) &&
                is_fully_aligned<T>(input, V16) && is_fully_aligned<T>(weights, V16)) {
                launch_scaleN_inner1<T, V16>(stream, output, input, weights);
                return;
            } else if (V16 > 4 && weights.size() >= 32 * 4 && is_fully_aligned<T>(output, 4) &&
                       is_fully_aligned<T>(input, 4) && is_fully_aligned<T>(weights, 4)) {
                launch_scaleN_inner1<T, 4>(stream, output, input, weights);
                return;
            } else if (weights.size() >= 32 * 2 && is_fully_aligned<T>(output, 2) &&
                       is_fully_aligned<T>(input, 2) && is_fully_aligned<T>(weights, 2)) {
                launch_scaleN_inner1<T, 2>(stream, output, input, weights);
                return;
            } else if (weights.size() >= 32) {
                launch_scaleN_inner1<T, 1>(stream, output, input, weights);
                return;
            }
        }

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

        const std::size_t nvec = output.size() / N;
        if (nvec <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            inner_size / N <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            weights.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            auto kernel = raw::scaleN_with_biasN_vec_fast<T, N>;
            auto policy = make_policy(kernel, nvec, 0, stream);
            launch_kernel(kernel, policy, output, input,
                          fast_divmod(static_cast<int>(inner_size / N)),
                          fast_divmod(static_cast<int>(weights.size())), weights, bias);
            return;
        }

        auto kernel = raw::scaleN_with_biasN_vec<T, N>;
        auto policy = make_policy(kernel, nvec, 0, stream);
        launch_kernel(kernel, policy, output, input, inner_size, weights, bias);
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
        if (output.size() == 0) return;

        if (inner_size == 1 && weights.size() > 0 && output.size() % weights.size() == 0 &&
            (output.size() / weights.size()) <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            weights.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            constexpr std::size_t V16 = 16 / sizeof(T);
            if (weights.size() >= 32 * V16 && is_fully_aligned<T>(output, V16) &&
                is_fully_aligned<T>(input, V16) && is_fully_aligned<T>(weights, V16) && is_fully_aligned<T>(bias, V16)) {
                launch_scaleN_with_biasN_inner1<T, V16>(stream, output, input, weights, bias);
                return;
            } else if (V16 > 4 && weights.size() >= 32 * 4 && is_fully_aligned<T>(output, 4) &&
                       is_fully_aligned<T>(input, 4) && is_fully_aligned<T>(weights, 4) && is_fully_aligned<T>(bias, 4)) {
                launch_scaleN_with_biasN_inner1<T, 4>(stream, output, input, weights, bias);
                return;
            } else if (weights.size() >= 32 * 2 && is_fully_aligned<T>(output, 2) &&
                       is_fully_aligned<T>(input, 2) && is_fully_aligned<T>(weights, 2) && is_fully_aligned<T>(bias, 2)) {
                launch_scaleN_with_biasN_inner1<T, 2>(stream, output, input, weights, bias);
                return;
            } else if (weights.size() >= 32) {
                launch_scaleN_with_biasN_inner1<T, 1>(stream, output, input, weights, bias);
                return;
            }
        }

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
