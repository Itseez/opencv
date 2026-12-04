// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cub/block/block_reduce.cuh>

#include "types.hpp"
#include "vector_traits.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/rms_norm.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {

        constexpr int RMS_BLOCK_SIZE = 256;
        constexpr int RMS_WARP_SIZE = 32;

        // this thread's share of a row's sum of squares, read N elements per load
        template <class T, size_type N>
        __device__ float sum_squares(const vector_type<T, N>* row, size_type nvec, int first, int stride) {
            float sum = 0.f;
            for (size_type i = first; i < nvec; i += stride) {
                vector_type<T, N> v;
                v_load(v, row[i]);
                for (int j = 0; j < N; j++) {
                    const float x = static_cast<float>(v.data[j]);
                    sum += x * x;
                }
            }
            return sum;
        }

        template <class T, size_type N>
        __device__ void scale_row(vector_type<T, N>* out, const vector_type<T, N>* in, const vector_type<T, N>* scale,
                                  size_type nvec, int first, int stride, float inv_rms) {
            for (size_type i = first; i < nvec; i += stride) {
                vector_type<T, N> v, s;
                v_load(v, in[i]);
                v_load(s, scale[i]);
                for (int j = 0; j < N; j++)
                    v.data[j] = static_cast<T>(static_cast<float>(s.data[j]) * static_cast<float>(v.data[j]) * inv_rms);
                v_store(out[i], v);
            }
        }

        // rows of up to 1024 elements: one warp per row, so a short row doesn't idle a whole block
        template <class T, size_type N>
        __global__ void rms_norm_warp(Span<T> output, View<T> input, View<T> scale,
                                      size_type rows, size_type nvec, float norm_size, float epsilon)
        {
            using V = vector_type<T, N>;
            const V* in = V::get_pointer(input.data());
            const V* sc = V::get_pointer(scale.data());
            V* out = V::get_pointer(output.data());

            const int lane = threadIdx.x % RMS_WARP_SIZE;
            const size_type warps = gridDim.x * (RMS_BLOCK_SIZE / RMS_WARP_SIZE);
            for (size_type row = blockIdx.x * (RMS_BLOCK_SIZE / RMS_WARP_SIZE) + threadIdx.x / RMS_WARP_SIZE;
                 row < rows; row += warps) {
                float sum = sum_squares<T, N>(in + row * nvec, nvec, lane, RMS_WARP_SIZE);
                for (int offset = RMS_WARP_SIZE / 2; offset > 0; offset /= 2)
                    sum += __shfl_xor_sync(0xffffffff, sum, offset);
                // recenter=false collapses the variance to the mean square
                const float inv_rms = 1.f / sqrtf(sum / norm_size + epsilon);
                scale_row<T, N>(out + row * nvec, in + row * nvec, sc, nvec, lane, RMS_WARP_SIZE, inv_rms);
            }
        }

        template <class T, size_type N>
        __global__ void rms_norm_block(Span<T> output, View<T> input, View<T> scale,
                                       size_type rows, size_type nvec, float norm_size, float epsilon)
        {
            using V = vector_type<T, N>;
            using BlockReduce = cub::BlockReduce<float, RMS_BLOCK_SIZE>;
            __shared__ typename BlockReduce::TempStorage reduce_storage;
            __shared__ float inv_rms;

            const V* in = V::get_pointer(input.data());
            const V* sc = V::get_pointer(scale.data());
            V* out = V::get_pointer(output.data());

            for (size_type row = blockIdx.x; row < rows; row += gridDim.x) {
                const float sum = BlockReduce(reduce_storage).Sum(
                    sum_squares<T, N>(in + row * nvec, nvec, threadIdx.x, RMS_BLOCK_SIZE));
                if (threadIdx.x == 0)
                    inv_rms = 1.f / sqrtf(sum / norm_size + epsilon);
                __syncthreads();  // publishes inv_rms and frees reduce_storage for the next row
                scale_row<T, N>(out + row * nvec, in + row * nvec, sc, nvec, threadIdx.x, RMS_BLOCK_SIZE, inv_rms);
                __syncthreads();
            }
        }
    }

    template <class T, size_type N>
    static void launch_rms_norm(const Stream& stream, Span<T> output, View<T> input, View<T> scale,
                                std::size_t loops, std::size_t norm_size, float epsilon)
    {
        constexpr std::size_t max_blocks = 65535;
        const size_type rows = static_cast<size_type>(loops), nvec = static_cast<size_type>(norm_size / N);
        if (norm_size <= 1024) {
            constexpr std::size_t rows_per_block = raw::RMS_BLOCK_SIZE / raw::RMS_WARP_SIZE;
            const auto grid = static_cast<unsigned int>(std::min(max_blocks, (loops + rows_per_block - 1) / rows_per_block));
            launch_kernel(raw::rms_norm_warp<T, N>, execution_policy(dim3(grid), dim3(raw::RMS_BLOCK_SIZE), 0, stream),
                          output, input, scale, rows, nvec, static_cast<float>(norm_size), epsilon);
        } else {
            const auto grid = static_cast<unsigned int>(std::min(max_blocks, loops));
            launch_kernel(raw::rms_norm_block<T, N>, execution_policy(dim3(grid), dim3(raw::RMS_BLOCK_SIZE), 0, stream),
                          output, input, scale, rows, nvec, static_cast<float>(norm_size), epsilon);
        }
    }

    template <class T>
    void rms_norm(const Stream& stream,
        Span<T> output, View<T> input, View<T> scale,
        std::size_t loops, std::size_t norm_size, float epsilon)
    {
        // an empty output is a legal no-op, not an error
        if (loops == 0 || norm_size == 0)
            return;
        CV_Assert(scale.size() >= norm_size);

        // a row starts aligned only if the row length is a multiple of the vector width
        auto aligned = [&](std::size_t n) {
            return norm_size % n == 0 && is_fully_aligned<T>(output, n) && is_fully_aligned<T>(input, n) &&
                   is_address_aligned<T>(scale, n);
        };
        if (aligned(4))
            launch_rms_norm<T, 4>(stream, output, input, scale, loops, norm_size, epsilon);
        else if (aligned(2))
            launch_rms_norm<T, 2>(stream, output, input, scale, loops, norm_size, epsilon);
        else
            launch_rms_norm<T, 1>(stream, output, input, scale, loops, norm_size, epsilon);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void rms_norm(const Stream&, Span<__half>, View<__half>, View<__half>, std::size_t, std::size_t, float);
#endif
    template void rms_norm(const Stream&, Span<float>, View<float>, View<float>, std::size_t, std::size_t, float);
    template void rms_norm(const Stream&, Span<int8_t>, View<int8_t>, View<int8_t>, std::size_t, std::size_t, float);
    template void rms_norm(const Stream&, Span<uint8_t>, View<uint8_t>, View<uint8_t>, std::size_t, std::size_t, float);
    template void rms_norm(const Stream&, Span<int32_t>, View<int32_t>, View<int32_t>, std::size_t, std::size_t, float);
    template void rms_norm(const Stream&, Span<int64_t>, View<int64_t>, View<int64_t>, std::size_t, std::size_t, float);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
