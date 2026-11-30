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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T, std::size_t Rank>
        __global__ void permute(
            array<index_type, Rank> axis_order,
            Span<T> output, array<fast_divmod, Rank> outStrides_dm,
            View<T> input, array<size_type, Rank> inStrides)
        {
            const int n = static_cast<int>(input.size());
            for (int i : grid_stride_range(n)) {
                index_type oldPosition = 0;
                int rem = i;
#pragma unroll
                for (int j = 0; j < static_cast<int>(Rank) - 1; j++) {
                    int coord = 0;
                    outStrides_dm[j].divmod(rem, coord, rem);
                    oldPosition += static_cast<index_type>(coord) * inStrides[axis_order[j]];
                }
                oldPosition += static_cast<index_type>(rem) * inStrides[axis_order[Rank - 1]];
                output[i] = input[oldPosition];
            }
        }

        template <class T, std::size_t V, std::size_t Rank>
        __global__ void permute_vec_last(
            array<index_type, Rank> axis_order,
            T* output, array<fast_divmod, Rank> outStrides_dm,
            const T* input, array<size_type, Rank> inStrides,
            int total_vecs)
        {
            using vec_t = get_vector_type_t<T, V>;
            auto* out_v = reinterpret_cast<vec_t*>(output);
            const auto* in_v = reinterpret_cast<const vec_t*>(input);
            for (int i : grid_stride_range(total_vecs)) {
                index_type oldPos = 0;
                int rem = i;
#pragma unroll
                for (int j = 0; j < static_cast<int>(Rank) - 1; j++) {
                    int coord = 0;
                    outStrides_dm[j].divmod(rem, coord, rem);
                    oldPos += static_cast<index_type>(coord) * inStrides[axis_order[j]];
                }
                oldPos += static_cast<index_type>(rem); // last axis unpermuted, stride=1 in vec units
                vec_t val;
                v_load(val, in_v[oldPos]);
                v_store(out_v[i], val);
            }
        }

        template <class T, int TILE_SIZE, int ROWS_PER_THREAD>
        __global__ void transpose(Span<T> output, View<T> input, size_type batch, size_type in_width, size_type out_width, size_type num_tiles_y)
        {
            __shared__ T tile[TILE_SIZE][TILE_SIZE + 1];

            /* blockDim.y = TILE_SIZE / ROWS_PER_THREAD, blockDim.x = TILE_SIZE */
            const index_type in_x = blockIdx.x * TILE_SIZE + threadIdx.x;
            const index_type out_y_begin = blockIdx.x * TILE_SIZE + threadIdx.y;
            const index_type mat_size = in_width * out_width;

            for (size_type b = blockIdx.z; b < batch; b += gridDim.z)
            {
                const index_type batch_offset = b * mat_size;

                for (size_type tile_y = blockIdx.y; tile_y < num_tiles_y; tile_y += gridDim.y)
                {
                    const index_type in_y_begin = tile_y * TILE_SIZE + threadIdx.y;

                    /* Every valid input location has a corresponding output location and vice versa.
                     * Hence, if we do not load values into the shared memory for a given location, we
                     * also won't read them for storing in the output.
                     */
                    for (int j = 0; j < TILE_SIZE; j += TILE_SIZE / ROWS_PER_THREAD)
                    {
                        const auto in_y_current = in_y_begin + j;
                        if (in_x < in_width && in_y_current < out_width)
                            tile[threadIdx.y + j][threadIdx.x] = input[batch_offset + in_y_current * in_width + in_x];
                    }

                    __syncthreads();

                    /* We interchange `threadIdx.x` and `threadIdx.y` so that consecutive output indices map to
                     * consecutive threads. This would allow writes across threads in a warp to be coalesced.
                     */
                    const index_type out_x = tile_y * TILE_SIZE + threadIdx.x;

                    for (int j = 0; j < TILE_SIZE; j += TILE_SIZE / ROWS_PER_THREAD)
                    {
                        const auto out_y_current = out_y_begin + j;
                        if (out_x < out_width && out_y_current < in_width)
                            output[batch_offset + out_y_current * out_width + out_x] = tile[threadIdx.x][threadIdx.y + j];
                    }

                    __syncthreads();
                }
            }
        }
    }

    template <class T> static
    void launch_transpose(const Stream& stream, Span<T> output, View<T> input, std::size_t batch, std::size_t in_width, std::size_t out_width)
    {
        /* Each block processes a TILE_SIZE x TILE_SIZE piece */
        constexpr int TILE_SIZE = 32;

        /* Each thread processes ROWS_PER_THREAD rows. We do this to decrease the number of threads required
         * in a block so that the cost of the block-wide synchronization is minimized.
         */
        constexpr int ROWS_PER_THREAD = 4;

        constexpr std::size_t max_blocks = 65535;

        const std::size_t num_tiles_y = (out_width + TILE_SIZE - 1) / TILE_SIZE;
        dim3 grid_size((in_width + TILE_SIZE - 1) / TILE_SIZE,
                       std::min(num_tiles_y, max_blocks),
                       std::min(batch, max_blocks));
        dim3 block_size(TILE_SIZE, TILE_SIZE / ROWS_PER_THREAD);
        auto policy = execution_policy(grid_size, block_size, stream);

        auto kernel = raw::transpose<T, TILE_SIZE, ROWS_PER_THREAD>;
        launch_kernel(kernel, policy, output, input, batch, in_width, out_width, num_tiles_y);
    }

    template <class T>
    void transpose(const Stream& stream, Span<T> output, View<T> input, std::size_t in_width, std::size_t out_width)
    {
        launch_transpose<T>(stream, output, input, 1, in_width, out_width);
    }

    template void transpose(const Stream&, Span<__half>, View<__half>, std::size_t, std::size_t);
    template void transpose(const Stream&, Span<float>, View<float>, std::size_t, std::size_t);
    template void transpose(const Stream&, Span<int8_t>, View<int8_t>, std::size_t, std::size_t);
    template void transpose(const Stream&, Span<uint8_t>, View<uint8_t>, std::size_t, std::size_t);
    template void transpose(const Stream&, Span<int32_t>, View<int32_t>, std::size_t, std::size_t);
    template void transpose(const Stream&, Span<int64_t>, View<int64_t>, std::size_t, std::size_t);

    template <class T, std::size_t Rank> static
    void launch_permute_kernel(
        const Stream& stream,
        const std::vector<std::size_t>& order,
        Span<T> output, const std::vector<std::size_t>& outStride,
        View<T> input, const std::vector<std::size_t>& inStride)
    {
        CV_Assert(order.size() == Rank);
        CV_Assert(outStride.size() == Rank);
        CV_Assert(inStride.size() == Rank);

        array<index_type, Rank> order_k;
        order_k.assign(std::begin(order), std::end(order));

        array<size_type, Rank> inStride_k;
        inStride_k.assign(std::begin(inStride), std::end(inStride));

        const std::size_t total_elems = input.size();

        // Vectorized fast path when the innermost axis is unpermuted (e.g. [B,S,N,D] <-> [B,N,S,D])
        if (order[Rank - 1] == Rank - 1) {
            constexpr std::size_t V = (sizeof(T) <= 4) ? 4 : 2;
            const std::size_t last_dim = outStride[Rank - 2];
            bool strides_div = (last_dim % V == 0);
            for (std::size_t j = 0; j + 1 < Rank && strides_div; ++j) {
                if (outStride[j] % V != 0 || inStride[j] % V != 0)
                    strides_div = false;
            }
            if (strides_div && is_fully_aligned<T>(output, V) && is_fully_aligned<T>(input, V)) {
                array<fast_divmod, Rank> outDm;
                array<size_type, Rank> inS_v;
                for (std::size_t j = 0; j + 1 < Rank; ++j) {
                    outDm[j] = fast_divmod(static_cast<int>(outStride[j] / V));
                    inS_v[j] = static_cast<size_type>(inStride[j] / V);
                }
                outDm[Rank - 1] = fast_divmod(1);
                inS_v[Rank - 1] = 1;
                const int total_vecs = static_cast<int>(total_elems / V);
                auto kernel = raw::permute_vec_last<T, V, Rank>;
                auto policy = make_policy(kernel, total_vecs, 0, stream);
                launch_kernel(kernel, policy, order_k, output.data().get(), outDm, input.data().get(), inS_v, total_vecs);
                return;
            }
        }

        array<fast_divmod, Rank> outDm;
        for (std::size_t j = 0; j < Rank; ++j)
            outDm[j] = fast_divmod(static_cast<int>(outStride[j]));
        auto kernel = raw::permute<T, Rank>;
        auto policy = make_policy(kernel, total_elems, 0, stream);
        launch_kernel(kernel, policy, order_k, output, outDm, input, inStride_k);
    }

    GENERATE_KERNEL_DISPATCHER(permute_dispatcher, launch_permute_kernel);

    template <class T>
    void permute(
        const Stream& stream,
        TensorSpan<T> output, TensorView<T> input,
        std::vector<std::size_t> order)
    {
        CV_Assert(output.rank() == input.rank());
        CV_Assert(input.rank() == order.size());
        CV_Assert(input.size() == output.size());
        CV_Assert(input.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));

        auto rank = output.rank();
        auto inShape = input.shape_as_vector();
        auto outShape = output.shape_as_vector();

        /* singleton axes do not contribute towards address calculation
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the input tensor is [i1, i2, ...]. The indices in the
         * output tensor will be some permutation of the input tensor indices. Let the output
         * tensor indices be [o1, o2, ...]. The permutation operation essentially copies items
         * from the input tensor to new locations in the output tensor as dictated by the indices.
         *
         * If the size of the nth axis (say i2) of the input is one the input and output indices for
         * all the elements will be of the form be [i1, 0, ...] and [..., 0, ...] respectively.
         * The index does not contribute to the element's address calculation and hence would give
         * identical result if it weren't there.
         */
        for (int i = 0; i < rank; i++)
        {
            /* index `i` corresponds to the axis index in the output; order[i] has the corresponding axis index in the input */
            while (i < rank && outShape[i] == 1)
            {
                int in_i = order[i];
                CV_Assert(inShape[in_i] == 1);

                /* delete axis `i` */
                inShape.erase(std::begin(inShape) + in_i);
                outShape.erase(std::begin(outShape) + i);

                /* deletion of an axis reduces an axis in the input tensor which would cause the indices
                 * of the axes that come after the deleted axis to reduce by one
                 */
                order.erase(order.begin() + i);
                for (auto& axis : order)
                    if (axis > in_i)
                        axis--;

                rank--;

                /* optimizations should not break the invariants */
                CV_Assert(rank == order.size());
                CV_Assert(inShape.size() == order.size());
                CV_Assert(outShape.size() == order.size());
                CV_Assert(input.size() == output.size());
            }
        }

        /* contiguous axes whose relative ordering stays same before and after permutation can be merged into one axis
         * example: in permute order 0 2 3 1, axes 2 and 3 can be grouped into a single axis
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the input tensor is [i0, i1, i2, i3, ...]. Let the permutation order be [0, 3, 1, 2, ...].
         * Note that i1 and i2 are adjacent axes in the same order in input as well as output. The indices in the output tensor
         * will be [i0, i3, i1, i2, ...].
         *
         * Each axis in the contiguous axes sequence will add an offset of iN * strideN. In the above example,
         * the two axes add a total offset of `i1 * (size2 * stride2) + i2 * stride2` which is `(i1 * size2 + i2) * stride2`,
         * in both input and output. Note stride2 can be different in the input and output. We can merge the two axes into one axis
         * with a size of `size1 * size2`. The new offset added will be `i12 * stride12` as the kernel iterates through `i12`. Note
         * that `i12` is actually `(i1 * size2 + i2)` and `stride12` is `stride2`.
         */
         for (int i = 0; i < rank; i++) {
            /* the indices used in the loops such as `i` and `j` are axis indices in the output tensor */
            /* the corresponding input axis indices are `order[i]` and `order[j]`*/

            /* loop invariant: `i` is the first axis in the contiguous unpermuted axis sequence */

            int j = i + 1; /* `j` is the axis which we will attempt to merge */
            while (j < rank && (order[i] + 1) == order[j]) {
                /* axis `i` and axis `j` do not change relative order */

                auto in_i = order[i], in_j = order[j];

                auto new_size = inShape[in_i] * inShape[in_j];
                inShape[in_i] = new_size;
                outShape[i] = new_size;

                /* delete axis `j` */
                inShape.erase(std::begin(inShape) + in_j);
                outShape.erase(std::begin(outShape) + j);

                /* deletion of an axis reduces an axis in the input tensor which would cause the indices
                 * of the axes that come after the deleted axis to reduce by one
                 */
                order.erase(order.begin() + j);
                for (auto& axis : order)
                    if (axis > order[i])
                        axis--;

                rank--;

                /* optimizations should not break the invariants */
                CV_Assert(rank == order.size());
                CV_Assert(inShape.size() == order.size());
                CV_Assert(outShape.size() == order.size());
                CV_Assert(input.size() == output.size());
            }
        }

        if (rank == 0) {
            kernels::copy<T>(stream, output, input);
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

        const bool is_in_order = [&order] {
            for (int i = 0; i < order.size(); i++)
                if (order[i] != i)
                    return false;
            return true;
        }();

        if (is_in_order)
        {
            kernels::copy<T>(stream, output, input);
        }
        else if(rank == 2)
        {
            /* use the more efficient transpose kernel */
            launch_transpose<T>(stream, output, input, 1, inShape[1], outShape[1]);
        }
        else if (rank == 3 && order[0] == 0 && order[1] == 2 && order[2] == 1)
        {
            launch_transpose<T>(stream, output, input, inShape[0], inShape[2], outShape[2]);
        }
        else
        {
            CV_Assert(3 <= rank && rank <= CSL_MAX_TENSOR_RANK);
            permute_dispatcher<T, 3, CSL_MAX_TENSOR_RANK>(rank, stream, order, output, outStride, input, inStride);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void permute(const Stream&, TensorSpan<__half>, TensorView<__half>, std::vector<std::size_t>);
#endif
    template void permute(const Stream&, TensorSpan<float>, TensorView<float>, std::vector<std::size_t>);
    template void permute(const Stream&, TensorSpan<int8_t>, TensorView<int8_t>, std::vector<std::size_t>);
    template void permute(const Stream&, TensorSpan<uint8_t>, TensorView<uint8_t>, std::vector<std::size_t>);
    template void permute(const Stream&, TensorSpan<int32_t>, TensorView<int32_t>, std::vector<std::size_t>);
    template void permute(const Stream&, TensorSpan<int64_t>, TensorView<int64_t>, std::vector<std::size_t>);
    template void permute(const Stream&, TensorSpan<bool>, TensorView<bool>, std::vector<std::size_t>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
