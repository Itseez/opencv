// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "array.hpp"
#include "types.hpp"
#include "vector_traits.hpp"
#include "fast_divmod.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "kernel_dispatcher.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/tensor.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/fill_copy.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <iostream>
#include <algorithm>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T, std::size_t Rank>
        __global__ void slice(
            Span<T> output, array<size_type, Rank> out_strides,
            View<T> input, array<size_type, Rank> in_strides, array<index_type, Rank> in_offset)
        {
            for (auto i : grid_stride_range(output.size())) {
                index_type out_index = i / out_strides[0];
                index_type in_index = in_offset[0] + out_index;
                index_type iidx = in_index * in_strides[0];
                for (int j = 1; j < Rank; j++) {
                    out_index = (i % out_strides[j - 1]) / out_strides[j];
                    in_index = in_offset[j] + out_index;
                    iidx += in_index * in_strides[j];
                }

                output[i] = input[iidx];
            }
        }

        template <class T, std::size_t Rank>
        __global__ void slice_strided(
            Span<T> output, array<size_type, Rank> out_strides,
            View<T> input, array<size_type, Rank> in_strides,
            array<index_type, Rank> in_offset, array<index_type, Rank> in_step)
        {
            for (auto i : grid_stride_range(output.size())) {
                index_type out_index = i / out_strides[0];
                index_type in_index = in_offset[0] + out_index * in_step[0];
                index_type iidx = in_index * in_strides[0];
                for (int j = 1; j < Rank; j++) {
                    out_index = (i % out_strides[j - 1]) / out_strides[j];
                    in_index = in_offset[j] + out_index * in_step[j];
                    iidx += in_index * in_strides[j];
                }

                output[i] = input[iidx];
            }
        }

        template <class T, std::size_t Rank>
        __global__ void slice_fast(
            Span<T> output, array<fast_divmod, Rank> out_dm,
            View<T> input, array<size_type, Rank> in_strides, array<index_type, Rank> in_offset)
        {
            const int n = static_cast<int>(output.size());
            for (int i : grid_stride_range(n)) {
                int rem = i;
                index_type iidx = 0;
#pragma unroll
                for (int j = 0; j < static_cast<int>(Rank) - 1; j++) {
                    int coord = 0;
                    out_dm[j].divmod(rem, coord, rem);
                    iidx += (in_offset[j] + coord) * in_strides[j];
                }
                iidx += (in_offset[Rank - 1] + rem) * in_strides[Rank - 1];
                output[i] = input[iidx];
            }
        }

        template <class T, std::size_t V, std::size_t Rank>
        __global__ void slice_vec_fast(
            T* output, array<fast_divmod, Rank> out_dm,
            const T* input, array<size_type, Rank> in_strides_v, array<index_type, Rank> in_offset,
            int total_vecs)
        {
            using vec_t = get_vector_type_t<T, V>;
            auto* out_v = reinterpret_cast<vec_t*>(output);
            const auto* in_v = reinterpret_cast<const vec_t*>(input);
            for (int i : grid_stride_range(total_vecs)) {
                int rem = i;
                index_type iidx = 0;
#pragma unroll
                for (int j = 0; j < static_cast<int>(Rank) - 1; j++) {
                    int coord = 0;
                    out_dm[j].divmod(rem, coord, rem);
                    iidx += (in_offset[j] + coord) * in_strides_v[j];
                }
                iidx += (in_offset[Rank - 1] + rem);
                vec_t val;
                v_load(val, in_v[iidx]);
                v_store(out_v[i], val);
            }
        }

        template <class T, std::size_t Rank>
        __global__ void slice_strided_fast(
            Span<T> output, array<fast_divmod, Rank> out_dm,
            View<T> input, array<size_type, Rank> in_strides,
            array<index_type, Rank> in_offset, array<index_type, Rank> in_step)
        {
            const int n = static_cast<int>(output.size());
            for (int i : grid_stride_range(n)) {
                int rem = i;
                index_type iidx = 0;
#pragma unroll
                for (int j = 0; j < static_cast<int>(Rank) - 1; j++) {
                    int coord = 0;
                    out_dm[j].divmod(rem, coord, rem);
                    iidx += (in_offset[j] + static_cast<index_type>(coord) * in_step[j]) * in_strides[j];
                }
                iidx += (in_offset[Rank - 1] + static_cast<index_type>(rem) * in_step[Rank - 1]) * in_strides[Rank - 1];
                output[i] = input[iidx];
            }
        }
    }

    template <class T, std::size_t Rank> static
    void launch_slice(
        const Stream& stream,
        Span<T> output, const std::vector<std::size_t>& outStride,
        View<T> input, const std::vector<std::size_t>& inStride, const std::vector<std::size_t>& inOffset)
    {
        CV_Assert(outStride.size() == Rank);
        CV_Assert(inStride.size() == Rank);
        CV_Assert(inOffset.size() == Rank);

        array<size_type, Rank> outStride_k, inStride_k;
        outStride_k.assign(std::begin(outStride), std::end(outStride));
        inStride_k.assign(std::begin(inStride), std::end(inStride));

        array<index_type, Rank> inOffset_k;
        inOffset_k.assign(std::begin(inOffset), std::end(inOffset));

        const std::size_t total_elems = output.size();
        const bool can_fast = (total_elems <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

        if (can_fast && Rank >= 2 && inStride[Rank - 1] == 1) {
            constexpr std::size_t V = (sizeof(T) <= 4) ? 4 : 2;
            bool ok = (inOffset[Rank - 1] % V == 0) &&
                      is_fully_aligned<T>(output, V) && is_fully_aligned<T>(input, V);
            for (std::size_t j = 0; j + 1 < Rank && ok; ++j) {
                if (outStride[j] % V != 0 || inStride[j] % V != 0)
                    ok = false;
            }
            if (ok) {
                array<fast_divmod, Rank> outDm;
                array<size_type, Rank> inS_v;
                array<index_type, Rank> inOff_v;
                for (std::size_t j = 0; j + 1 < Rank; ++j) {
                    outDm[j] = fast_divmod(static_cast<int>(outStride[j] / V));
                    inS_v[j] = inStride[j] / V;
                    inOff_v[j] = inOffset[j];
                }
                outDm[Rank - 1] = fast_divmod(1);
                inS_v[Rank - 1] = 1;
                inOff_v[Rank - 1] = inOffset[Rank - 1] / V;
                const int total_vecs = static_cast<int>(total_elems / V);
                auto kernel = raw::slice_vec_fast<T, V, Rank>;
                auto policy = make_policy(kernel, total_vecs, 0, stream);
                launch_kernel(kernel, policy, output.data().get(), outDm, input.data().get(), inS_v, inOff_v, total_vecs);
                return;
            }
        }

        if (can_fast) {
            array<fast_divmod, Rank> outDm;
            for (std::size_t j = 0; j < Rank; ++j)
                outDm[j] = fast_divmod(static_cast<int>(outStride[j]));
            auto kernel = raw::slice_fast<T, Rank>;
            auto policy = make_policy(kernel, total_elems, 0, stream);
            launch_kernel(kernel, policy, output, outDm, input, inStride_k, inOffset_k);
            return;
        }

        auto kernel = raw::slice<T, Rank>;
        auto policy = make_policy(kernel, total_elems, 0, stream);
        launch_kernel(kernel, policy, output, outStride_k, input, inStride_k, inOffset_k);
    }

    GENERATE_KERNEL_DISPATCHER(slice_dispatcher, launch_slice);

    template <class T, std::size_t Rank> static
    void launch_slice_strided(
        const Stream& stream,
        Span<T> output, const std::vector<std::size_t>& outStride,
        View<T> input, const std::vector<std::size_t>& inStride,
        const std::vector<std::size_t>& inOffset, const std::vector<std::int64_t>& inStep)
    {
        CV_Assert(outStride.size() == Rank);
        CV_Assert(inStride.size() == Rank);
        CV_Assert(inOffset.size() == Rank);
        CV_Assert(inStep.size() == Rank);

        array<size_type, Rank> outStride_k, inStride_k;
        outStride_k.assign(std::begin(outStride), std::end(outStride));
        inStride_k.assign(std::begin(inStride), std::end(inStride));

        array<index_type, Rank> inOffset_k, inStep_k;
        inOffset_k.assign(std::begin(inOffset), std::end(inOffset));
        inStep_k.assign(std::begin(inStep), std::end(inStep));

        const std::size_t total_elems = output.size();
        if (total_elems <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            array<fast_divmod, Rank> outDm;
            for (std::size_t j = 0; j < Rank; ++j)
                outDm[j] = fast_divmod(static_cast<int>(outStride[j]));
            auto kernel = raw::slice_strided_fast<T, Rank>;
            auto policy = make_policy(kernel, total_elems, 0, stream);
            launch_kernel(kernel, policy, output, outDm, input, inStride_k, inOffset_k, inStep_k);
            return;
        }

        auto kernel = raw::slice_strided<T, Rank>;
        auto policy = make_policy(kernel, total_elems, 0, stream);
        launch_kernel(kernel, policy, output, outStride_k, input, inStride_k, inOffset_k, inStep_k);
    }

    GENERATE_KERNEL_DISPATCHER(slice_strided_dispatcher, launch_slice_strided);

    template <class T>
    void slice(const Stream& stream,
        TensorSpan<T> output, TensorView<T> input,
        std::vector<std::size_t> offsets,
        std::vector<std::int64_t> steps)
    {
        CV_Assert(output.rank() == input.rank());
        CV_Assert(output.rank() == offsets.size());

        bool has_stride = std::any_of(std::begin(steps), std::end(steps),
                                       [](std::int64_t s) { return s != 1; });
        if (has_stride)
        {
            CV_Assert(steps.size() == offsets.size());

            auto inShape = input.shape_as_vector();
            auto outShape = output.shape_as_vector();
            auto rank = inShape.size();

            std::vector<std::size_t> inStride(rank), outStride(rank);
            inStride.back() = 1;
            outStride.back() = 1;
            std::copy(std::begin(inShape) + 1, std::end(inShape), std::begin(inStride));
            std::copy(std::begin(outShape) + 1, std::end(outShape), std::begin(outStride));
            std::partial_sum(inStride.rbegin(), inStride.rend(), inStride.rbegin(), std::multiplies<std::size_t>());
            std::partial_sum(outStride.rbegin(), outStride.rend(), outStride.rbegin(), std::multiplies<std::size_t>());

            CV_Assert(1 <= rank && rank <= CSL_MAX_TENSOR_RANK);
            slice_strided_dispatcher<T, 1, CSL_MAX_TENSOR_RANK>(rank, stream, output, outStride, input, inStride, offsets, steps);
            return;
        }

        /* copy directly if no slicing is required */
        if (is_shape_same(output, input))
        {
            CV_Assert(std::all_of(std::begin(offsets), std::end(offsets), [] (std::size_t x) { return x == 0; }));
            kernels::copy<T>(stream, output, input);
            return;
        }

        /* squeezable axes at the beginning of both tensors can be eliminated
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the output tensor is [o1, o2, ...]. The indices in the input
         * tensor will be [o1 + off1, o2 + off2, ...]. The rest of the elements in the input are ignored.
         *
         * If the size of the first axis of the input and output tensor is unity, the input and output indices
         * for all the elements will be of the form be [0, o2 + off2, ...] and [0, o2, ...] respectively. Note that
         * there cannot be any ignored items since the axes have unit size. The first index does not contribute to the
         * element's address calculation and hence does nothing apart from eating up few cycles.
         */
        while (input.get_axis_size(0) == 1 && output.get_axis_size(0) == 1) {
            CV_Assert(offsets[0] == 0);

            input.squeeze(0);
            output.squeeze(0);
            offsets.erase(std::begin(offsets));

            CV_Assert(output.rank() == input.rank());
            CV_Assert(output.rank() == offsets.size());
        }

        auto inShape = input.shape_as_vector();
        auto outShape = output.shape_as_vector();

        /* contiguous axes which do not undergo slicing can be combined into one axis
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the output tensor is [o1, o2, o3, ...]. Let the first two axes not undergo any
         * slicing. The indices in the input tensor will be [o1, o2, o3 + off3, ...].
         *
         * Each axis in the contiguous unsliced axes sequence will add an offset of iN * strideN. In the above example,
         * the two axes add a total offset of `o1 * stride1 + o2 * stride2`. We can merge the two axes into one axis with
         * a size of `size1 * size2`. The new offset added will be o12 * stride2` as the kernel iterates through `o12`.
         * Note that `o12` is actually `(o1 * size2 + o2)` in the original tensor.
         */
        for (int i = 0; i < inShape.size(); i++) {
            /* check if axis `i` requires any slicing */
            if (offsets[i] == 0 && inShape[i] == outShape[i]) {
                /* loop invariant: `i` is the first axis in the contiguous unsliced axis sequence */

                int j = i + 1; /* `j` is the axis which we will attempt to merge */
                while (j < inShape.size() && offsets[j] == 0 && inShape[j] == outShape[j]) {
                    /* `j` axis is also unsliced; merge `i` and `j` */
                    auto new_size = inShape[i] * inShape[j];
                    inShape[i] = new_size;
                    outShape[i] = new_size;
                    offsets[i] = 0; /* redundant */

                    /* delete axis `j` */
                    inShape.erase(std::begin(inShape) + j);
                    outShape.erase(std::begin(outShape) + j);
                    offsets.erase(std::begin(offsets) + j);

                    /* optimizations should not break the invariants */
                    CV_Assert(inShape.size() == outShape.size());
                    CV_Assert(inShape.size() == offsets.size());
                    CV_Assert(inShape[i] == outShape[i]);
                    CV_Assert(offsets[i] == 0);
                }
            }
        }

        auto rank = inShape.size();

        /* We can do a copy if the reduced rank is two and only the first axis is sliced.
         * The general requirement is that only one axis is sliced and all the axes that
         * precede the sliced axis are singleton. However, the reductions above will remove
         * all the leading singleton axes and merge the trailing unsliced axes into one, or
         * zero if there are no trailing unsliced axes. The latter is handled separately.
         */
        if (rank == 2 && offsets[0] != 0 && offsets[1] == 0)
        {
            auto stride = inShape[1];
            auto sliced_input = View<T>(input.get() + offsets[0] * stride, output.size());
            kernels::copy<T>(stream, output, sliced_input);
            return;
        }

        if (rank == 1)
        {
            auto sliced_input = View<T>(input.get() + offsets[0], output.size());
            kernels::copy<T>(stream, output, sliced_input);
            return;
        }

        std::vector<std::size_t> inStride(rank), outStride(rank);
        inStride.back() = 1;
        outStride.back() = 1;
        /* garbage, ..., garbage, 1 */

        std::copy(std::begin(inShape) + 1, std::end(inShape), std::begin(inStride));
        std::copy(std::begin(outShape) + 1, std::end(outShape), std::begin(outStride));
        /* dim[0], dim[1], ..., dim[-1], 1 */

        std::partial_sum(inStride.rbegin(), inStride.rend(), inStride.rbegin(), std::multiplies<std::size_t>());
        std::partial_sum(outStride.rbegin(), outStride.rend(), outStride.rbegin(), std::multiplies<std::size_t>());
        /* stride[0], stride[1], ..., stride[-2], 1 */

        CV_Assert(1 <= rank && rank <= CSL_MAX_TENSOR_RANK);
        slice_dispatcher<T, 1, CSL_MAX_TENSOR_RANK>(rank, stream, output, outStride, input, inStride, offsets);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void slice(const Stream&, TensorSpan<__half>, TensorView<__half>, std::vector<std::size_t>, std::vector<std::int64_t>);
#endif
    template void slice(const Stream&, TensorSpan<float>, TensorView<float>, std::vector<std::size_t>, std::vector<std::int64_t>);
    template void slice(const Stream&, TensorSpan<int8_t>, TensorView<int8_t>, std::vector<std::size_t>, std::vector<std::int64_t>);
    template void slice(const Stream&, TensorSpan<uint8_t>, TensorView<uint8_t>, std::vector<std::size_t>, std::vector<std::int64_t>);
    template void slice(const Stream&, TensorSpan<int32_t>, TensorView<int32_t>, std::vector<std::size_t>, std::vector<std::int64_t>);
    template void slice(const Stream&, TensorSpan<int64_t>, TensorView<int64_t>, std::vector<std::size_t>, std::vector<std::int64_t>);
    template void slice(const Stream&, TensorSpan<bool>, TensorView<bool>, std::vector<std::size_t>, std::vector<std::int64_t>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
