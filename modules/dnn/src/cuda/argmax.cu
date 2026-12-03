// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cub/block/block_reduce.cuh>

#include "types.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/argmax.hpp"

#include <algorithm>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T, bool IsArgMax, bool SelectLast>
        __global__ void arg_min_max(View<T> input, Span<std::int64_t> output, size_type num_outputs, int axis_size,
                                    int inner_size, fast_divmod inner) {
            for (auto id : grid_stride_range(num_outputs)) {
                int outer_index, inner_index;
                inner.divmod(id, outer_index, inner_index);
                std::int64_t base = (static_cast<std::int64_t>(outer_index) * axis_size) * inner_size + inner_index;

                const T* p_input = input.data().get();
                T best_value = p_input[base];
                std::int64_t best_index = 0;
                for (int k = 1; k < axis_size; ++k) {
                    const T value = p_input[base + static_cast<std::int64_t>(k) * inner_size];
                    if (IsArgMax) {
                        if (SelectLast ? value >= best_value : value > best_value) {
                            best_value = value;
                            best_index = k;
                        }
                    } else {
                        if (SelectLast ? value <= best_value : value < best_value) {
                            best_value = value;
                            best_index = k;
                        }
                    }
                }

                output[id] = best_index;
            }
        }

        template <class T>
        struct ArgCandidate {
            T value;
            int index;  // -1 until a value is seen
        };

        // keeps the better candidate under the serial scan's tie rule: first or last index of the extreme value
        template <class T, bool IsArgMax, bool SelectLast>
        struct ArgPick {
            __device__ ArgCandidate<T> operator()(const ArgCandidate<T>& a, const ArgCandidate<T>& b) const {
                if (a.index < 0 || b.index < 0)
                    return a.index < 0 ? b : a;
                if (a.value == b.value)
                    return (SelectLast ? a.index > b.index : a.index < b.index) ? a : b;
                return (IsArgMax ? a.value > b.value : a.value < b.value) ? a : b;
            }
        };

        constexpr int ARG_ROW_BLOCK_SIZE = 256;

        // inner_size == 1: one block per row, so a long axis is read coalesced by the whole block
        template <class T, bool IsArgMax, bool SelectLast>
        __global__ void arg_min_max_rows(View<T> input, Span<std::int64_t> output, size_type rows, int axis_size) {
            using Candidate = ArgCandidate<T>;
            using BlockReduce = cub::BlockReduce<Candidate, ARG_ROW_BLOCK_SIZE>;
            __shared__ typename BlockReduce::TempStorage storage;
            const ArgPick<T, IsArgMax, SelectLast> pick;

            for (size_type row = blockIdx.x; row < rows; row += gridDim.x) {
                const T* p = input.data().get() + static_cast<std::int64_t>(row) * axis_size;
                Candidate best;
                best.index = -1;
                for (int k = threadIdx.x; k < axis_size; k += ARG_ROW_BLOCK_SIZE) {
                    const T v = p[k];
                    if (v == v)  // the serial scan never moves to a NaN
                        best = pick(best, Candidate{v, k});
                }
                const Candidate winner = BlockReduce(storage).Reduce(best, pick);
                if (threadIdx.x == 0)  // the serial scan stays on index 0 when that value is NaN
                    output[row] = (p[0] == p[0] && winner.index >= 0) ? winner.index : 0;
                __syncthreads();  // frees storage for the next row
            }
        }
    }

    template <class T, bool IsArgMax, bool SelectLast>
    static void launch_arg_min_max(const Stream& stream, Span<std::int64_t> output, View<T> input,
                                   int outer_size, int axis_size, int inner_size)
    {
        if (inner_size == 1 && axis_size >= raw::ARG_ROW_BLOCK_SIZE) {
            auto kernel = raw::arg_min_max_rows<T, IsArgMax, SelectLast>;
            const unsigned int grid = static_cast<unsigned int>(std::min(outer_size, 65535));
            launch_kernel(kernel, execution_policy(dim3(grid), dim3(raw::ARG_ROW_BLOCK_SIZE), 0, stream),
                          input, output, static_cast<size_type>(outer_size), axis_size);
            return;
        }
        const size_type num_outputs = static_cast<size_type>(outer_size) * inner_size;
        auto kernel = raw::arg_min_max<T, IsArgMax, SelectLast>;
        auto policy = make_policy(kernel, num_outputs, 0, stream);
        launch_kernel(kernel, policy, input, output, num_outputs, axis_size, inner_size, fast_divmod(inner_size));
    }

    template <class T>
    void arg_min_max(const Stream& stream,
        Span<std::int64_t> output, View<T> input,
        int outer_size, int axis_size, int inner_size, bool is_argmax, bool select_last_index)
    {
        if (axis_size <= 0 || outer_size <= 0 || inner_size <= 0)
            return;

        if (is_argmax && select_last_index)
            launch_arg_min_max<T, true, true>(stream, output, input, outer_size, axis_size, inner_size);
        else if (is_argmax)
            launch_arg_min_max<T, true, false>(stream, output, input, outer_size, axis_size, inner_size);
        else if (select_last_index)
            launch_arg_min_max<T, false, true>(stream, output, input, outer_size, axis_size, inner_size);
        else
            launch_arg_min_max<T, false, false>(stream, output, input, outer_size, axis_size, inner_size);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<__half>, int, int, int, bool, bool);
#endif
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<float>, int, int, int, bool, bool);
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<int8_t>, int, int, int, bool, bool);
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<uint8_t>, int, int, int, bool, bool);
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<int32_t>, int, int, int, bool, bool);
    template void arg_min_max(const Stream&, Span<std::int64_t>, View<int64_t>, int, int, int, bool, bool);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
