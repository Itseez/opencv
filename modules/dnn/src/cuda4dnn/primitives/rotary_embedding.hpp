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
        // the layer works out n_heads and start_pos_only from the input shapes
        RotaryEmbeddingOp(csl::Stream stream_, int n_heads_, int rotary_embedding_dim_, bool interleaved_,
                          bool start_pos_only_, int* error_flag_)
            : stream(std::move(stream_)),
              n_heads(n_heads_),
              rotary_embedding_dim(rotary_embedding_dim_),
              interleaved(interleaved_),
              start_pos_only(start_pos_only_),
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
            if (batch_size == 0 || seq_len == 0 || n_heads == 0)
                return;
            const int dim_head = is_data_4d ? inputs[0].size[3] : inputs[0].size[2] / n_heads;

            const int rotary_dim = rotary_embedding_dim > 0 ? rotary_embedding_dim : dim_head;

            auto input = csl::viewOf<T>(inputs[0]);
            auto cos_cache = csl::viewOf<T>(inputs[1]);
            auto sin_cache = csl::viewOf<T>(inputs[2]);
            auto output = csl::spanOf<T>(outputs[0]);

            const std::int64_t* pos_ids = nullptr;
            int seq_len_max = 0;
            if (inputs.size() > 3) {
                CV_CheckType(inputs[3].depth(), inputs[3].depth() == CV_64S,
                             "RotaryEmbedding/CUDA: position_ids must be int64");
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
        int n_heads;
        int rotary_embedding_dim;
        bool interleaved;
        bool start_pos_only;
        int* error_flag;
    };

}}} // namespace cv::dnn::cuda4dnn

#endif // OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ROTARY_EMBEDDING_HPP
