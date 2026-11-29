// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ROTARY_EMBEDDING_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ROTARY_EMBEDDING_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/span.hpp"
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/rotary_embedding.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class RotaryEmbeddingOp final : public CUDABackendNode {
    public:
        RotaryEmbeddingOp(csl::Stream stream_, int num_heads_, int rotary_embedding_dim_, int interleaved_, int* error_flag_)
            : stream(std::move(stream_)),
              num_heads(num_heads_),
              rotary_embedding_dim(rotary_embedding_dim_),
              interleaved(interleaved_ != 0),
              error_flag(error_flag_)
        {
            CV_Assert(error_flag);
        }

        void forward(const std::vector<UMat>& inputs,
                     const std::vector<UMat>& outputs,
                     csl::Workspace& workspace) override {
            CV_UNUSED(workspace);
            CV_Assert(inputs.size() >= 3 && inputs.size() <= 4 && outputs.size() == 1);
            CV_Assert(inputs[0].dims == 3 || inputs[0].dims == 4);

            const bool is_data_4d = (inputs[0].dims == 4);
            const int batch_size = inputs[0].size[0];
            const int n_heads = is_data_4d ? inputs[0].size[1] : num_heads;
            const int seq_len = is_data_4d ? inputs[0].size[2] : inputs[0].size[1];
            if (batch_size == 0 || seq_len == 0)
                return;

            CV_Assert(batch_size > 0 && seq_len > 0 && n_heads > 0);
            if (!is_data_4d)
                CV_Assert(inputs[0].size[2] % n_heads == 0);
            const int dim_head = is_data_4d ? inputs[0].size[3] : (inputs[0].size[2] / n_heads);
            CV_Assert(dim_head > 0);
            const int rotary_dim = rotary_embedding_dim > 0 ? rotary_embedding_dim : dim_head;
            CV_CheckTrue(rotary_dim > 0 && rotary_dim <= dim_head && rotary_dim % 2 == 0,
                         "RotaryEmbedding/CUDA: rotary_dim must be positive, even, and <= dim_head");

            auto input = csl::viewOf<T>(inputs[0]);
            auto cos_cache = csl::viewOf<T>(inputs[1]);
            auto sin_cache = csl::viewOf<T>(inputs[2]);
            auto output = csl::spanOf<T>(outputs[0]);
            CV_Assert(output.size() == input.size());
            CV_Assert(cos_cache.size() == sin_cache.size());

            const std::int64_t* pos_ids = nullptr;
            int seq_len_max = 0;
            if (inputs.size() > 3) {
                CV_CheckType(inputs[3].depth(), inputs[3].depth() == CV_64S,
                             "RotaryEmbedding/CUDA: position_ids must be int64");
                CV_Assert(!inputs[3].empty() && inputs[3].u && inputs[3].u->handle && inputs[3].isContinuous());
                CV_Assert(inputs[3].total() == static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len));
                CV_Assert(inputs[1].dims >= 2);
                pos_ids = reinterpret_cast<const std::int64_t*>(
                    reinterpret_cast<const uchar*>(inputs[3].u->handle) + inputs[3].offset);
                seq_len_max = inputs[1].size[0];
                CV_Assert(cos_cache.size() >= static_cast<std::size_t>(seq_len_max) * static_cast<std::size_t>(rotary_dim / 2));
            } else {
                CV_Assert(cos_cache.size() >= static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(rotary_dim / 2));
            }

            kernels::rotary_embedding<T>(
                stream, output, input, cos_cache, sin_cache, pos_ids,
                batch_size, seq_len, seq_len_max, n_heads, dim_head, rotary_dim,
                is_data_4d, interleaved, error_flag);
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return 0; }

    private:
        csl::Stream stream;
        int num_heads;
        int rotary_embedding_dim;
        bool interleaved;
        int* error_flag;
    };

}}} // namespace cv::dnn::cuda4dnn

#endif // OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ROTARY_EMBEDDING_HPP
