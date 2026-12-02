// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_KERNELS_ROTARY_EMBEDDING_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_KERNELS_ROTARY_EMBEDDING_HPP

#include "../csl/stream.hpp"
#include "../csl/span.hpp"

#include <cstdint>

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    template <class T>
    void rotary_embedding(
        const csl::Stream& stream,
        csl::Span<T> output,
        csl::View<T> input,
        csl::View<T> cos_cache,
        csl::View<T> sin_cache,
        const std::int64_t* position_ids,
        int batch_size,
        int seq_len,
        int seq_len_max,
        int n_heads,
        int dim_head,
        int rotary_dim,
        bool is_data_4d,
        bool interleaved,
        bool start_pos_only,
        int* error_flag);

}}}} // namespace cv::dnn::cuda4dnn::kernels

#endif // OPENCV_DNN_SRC_CUDA4DNN_KERNELS_ROTARY_EMBEDDING_HPP
