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

            const bool is_data_4d = (inputs[0].dims == 4);
            const int batch_size = inputs[0].size[0];
            const int seq_len = is_data_4d ? inputs[0].size[2] : inputs[0].size[1];
            const int dim_head = is_data_4d ? inputs[0].size[3]
                : (num_heads > 0 ? inputs[0].size[2] / num_heads
                                 : 2 * inputs[1].size[inputs[1].dims - 1]);
            const int n_heads = is_data_4d ? inputs[0].size[1]
                : (num_heads > 0 ? num_heads : inputs[0].size[2] / dim_head);
            if (batch_size == 0 || seq_len == 0 || n_heads == 0)
                return;

            const int rotary_dim = rotary_embedding_dim > 0 ? rotary_embedding_dim : dim_head;

            auto input = csl::viewOf<T>(inputs[0]);
            auto cos_cache = csl::viewOf<T>(inputs[1]);
            auto sin_cache = csl::viewOf<T>(inputs[2]);
            auto output = csl::spanOf<T>(outputs[0]);

            const std::int64_t* pos_ids = nullptr;
            int seq_len_max = 0;
            bool start_pos_only = false;
            if (inputs.size() > 3) {
                CV_CheckType(inputs[3].depth(), inputs[3].depth() == CV_64S,
                             "RotaryEmbedding/CUDA: position_ids must be int64");
                const MatShape pos_shape = inputs[3].shape();
                start_pos_only = (pos_shape.dims <= 1 && pos_shape.total() == 1);
                pos_ids = csl::viewOf<std::int64_t>(inputs[3]).get().get();
                seq_len_max = inputs[1].size[0];
            }

            kernels::rotary_embedding<T>(
                stream, output, input, cos_cache, sin_cache, pos_ids,
                batch_size, seq_len, seq_len_max, n_heads, dim_head, rotary_dim,
                is_data_4d, interleaved, start_pos_only, error_flag);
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
