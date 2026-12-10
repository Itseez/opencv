// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/cublas.hpp"
#include "../csl/cudnn.hpp"
#if defined(HAVE_CUDNNJIT) || (defined(HAVE_CUDNN) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 90000))
#define OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH 1
#include "../csl/cudnn/graph.hpp"
#endif
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/permute.hpp"
#include "../kernels/softmax.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    struct SDPAConfiguration {
        std::size_t batch_size = 0;
        std::size_t num_heads = 0;
        std::size_t seq_len_q = 0;
        std::size_t seq_len_kv = 0;
        std::size_t head_dim_qk = 0;
        std::size_t head_dim_v = 0;
        float scale = 1.0f;
    };

    /** CUDA Scaled-Dot-Product Attention on pre-projected Q [B,H,Sq,D], K^T [B,H,D,Skv], V [B,H,Skv,Dv]
     *  producing Y [B, Sq, H*Dv].
     *
     *  FP16 uses cuDNN 9+ Graph-API FlashAttention (O(S) memory, direct BSHD output);
     *  FP32 (and FP16 shapes declined by cuDNN) uses Q-tiled cuBLAS + kernels::softmax into a [B,H,Sq,Dv]
     *  context buffer, then one kernels::permute to Y.
     */
    template <class T>
    class SDPAOp final : public CUDABackendNode {
    public:
        SDPAOp(csl::Stream stream_, csl::cublas::Handle cublas_, csl::cudnn::Handle cudnn_,
               const SDPAConfiguration& cfg)
            : stream(std::move(stream_)),
              cublasHandle(std::move(cublas_)),
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
              cudnnHandle(std::move(cudnn_)),
#endif
              config(cfg)
        {
#ifndef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            CV_UNUSED(cudnn_);
#endif
            const std::size_t B = cfg.batch_size;
            const std::size_t H = cfg.num_heads;
            const std::size_t S_q = cfg.seq_len_q;
            const std::size_t S_kv = cfg.seq_len_kv;
            const std::size_t D = cfg.head_dim_qk;
            const std::size_t D_v = cfg.head_dim_v;

#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (std::is_same<T, half>::value && cudnnHandle) {
                csl::cudnn::SDPAGraphParams sp;
                sp.B = static_cast<int64_t>(B);
                sp.H = static_cast<int64_t>(H);
                sp.S_q = static_cast<int64_t>(S_q);
                sp.S_kv = static_cast<int64_t>(S_kv);
                sp.D_qk = static_cast<int64_t>(D);
                sp.D_v = static_cast<int64_t>(D_v);
                sp.q_stride = { static_cast<int64_t>(H * S_q * D),    static_cast<int64_t>(S_q * D),    static_cast<int64_t>(D),   1 };
                sp.k_stride = { static_cast<int64_t>(H * S_kv * D),   static_cast<int64_t>(S_kv * D),   static_cast<int64_t>(D),   1 };
                sp.v_stride = { static_cast<int64_t>(H * S_kv * D_v), static_cast<int64_t>(S_kv * D_v), static_cast<int64_t>(D_v), 1 };
                const int64_t hd_v = static_cast<int64_t>(H * D_v);
                sp.o_stride = { static_cast<int64_t>(S_q) * hd_v, static_cast<int64_t>(D_v), hd_v, 1 };
                sp.scale = cfg.scale;
                if (sdpaGraph.tryBuild(cudnnHandle, sp))
                    use_cudnn_sdpa = true;
            }
#endif

            csl::WorkspaceBuilder builder;
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (use_cudnn_sdpa) {
                builder.require<T>(B * H * S_kv * D); // K permuted from K^T [B,H,D,Skv] -> [B,H,Skv,D]
                if (sdpaGraph.get_workspace_size() > 0)
                    builder.require(sdpaGraph.get_workspace_size());
            } else
#endif
            if (B > 0 && H > 0 && S_q > 0 && S_kv > 0 && D > 0 && D_v > 0) {
                const std::size_t max_score_bytes = 64u * 1024u * 1024u;
                const std::size_t row_bytes = std::max<std::size_t>(1, B * H * S_kv * sizeof(T));
                q_tile = std::min<std::size_t>(S_q, 256);
                if (q_tile * row_bytes > max_score_bytes) {
                    const std::size_t fitted = max_score_bytes / row_bytes;
                    q_tile = std::min<std::size_t>(S_q, std::max<std::size_t>(1, fitted));
                }
                CV_Assert(S_kv <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
                CV_Assert(B * H * q_tile <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
                builder.require<T>(B * H * q_tile * S_kv); // scores_tile
                builder.require<T>(B * H * S_q * D_v);     // context [B,H,Sq,Dv]
            }
            scratch_mem_in_bytes = builder.required_workspace_size();
        }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            CV_Assert(inputs.size() == 3);
            CV_Assert(outputs.size() == 1);

            const std::size_t B = config.batch_size;
            const std::size_t H = config.num_heads;
            const std::size_t S_q = config.seq_len_q;
            const std::size_t S_kv = config.seq_len_kv;
            const std::size_t D = config.head_dim_qk;
            const std::size_t D_v = config.head_dim_v;

            if (B == 0 || H == 0 || S_q == 0 || D_v == 0)
                return;
            CV_Assert(S_kv > 0 && D > 0);

            auto Q = csl::viewOf<T>(inputs[0]);
            auto KT = csl::viewOf<T>(inputs[1]);
            auto V = csl::viewOf<T>(inputs[2]);
            auto Y = csl::spanOf<T>(outputs[0]);

            csl::WorkspaceAllocator allocator(workspace);

#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (use_cudnn_sdpa) {
                const std::array<std::size_t, 4> k_shape = { B, H, S_kv, D };
                auto K_buf = allocator.get_tensor_span<T>(k_shape.begin(), k_shape.end());
                kernels::permute<T>(stream, K_buf, KT, { 0, 1, 3, 2 });

                void* sdpa_ws = nullptr;
                if (sdpaGraph.get_workspace_size() > 0)
                    sdpa_ws = allocator.get_instance(sdpaGraph.get_workspace_size()).get().get();

                csl::DevicePtr<const T> k_ptr(K_buf.get().get());
                sdpaGraph.execute(cudnnHandle, Q.get(), k_ptr, V.get(), Y.get(), sdpa_ws);
                return;
            }
#endif

            auto scores_tile = allocator.get_span<T>(B * H * q_tile * S_kv);
            const std::array<std::size_t, 4> ctx_shape = { B, H, S_q, D_v };
            auto context = allocator.get_tensor_span<T>(ctx_shape.begin(), ctx_shape.end());

            for (std::size_t q_start = 0; q_start < S_q; q_start += q_tile) {
                const std::size_t qlen = std::min(q_tile, S_q - q_start);

                // Q_tile [B*H, qlen, D] @ KT [B*H, D, S_kv] * scale -> scores_tile [B*H, qlen, S_kv]
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    false, false,
                    S_kv, qlen, D,
                    static_cast<T>(config.scale),
                    KT.get(), S_kv, D * S_kv,
                    Q.get() + q_start * D, D, S_q * D,
                    static_cast<T>(0.0),
                    scores_tile.data(), S_kv, qlen * S_kv,
                    B * H);

                const std::size_t tile_scores_elems = B * H * qlen * S_kv;
                csl::Span<T> scores_span(scores_tile.data(), tile_scores_elems);
                csl::View<T> scores_view(scores_tile.data(), tile_scores_elems);
                kernels::softmax<T>(
                    stream, scores_span, scores_view,
                    static_cast<int>(S_kv), static_cast<int>(B * H * qlen), 1, false);

                // scores_tile [B*H, qlen, S_kv] @ V [B*H, S_kv, D_v] -> context[:, :, q_start:q_start+qlen, :]
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    false, false,
                    D_v, qlen, S_kv,
                    static_cast<T>(1.0),
                    V.get(), D_v, S_kv * D_v,
                    scores_tile.data(), S_kv, qlen * S_kv,
                    static_cast<T>(0.0),
                    context.get() + q_start * D_v, D_v, S_q * D_v,
                    B * H);
            }

            // context [B, H, S_q, D_v] -> Y [B, S_q, H, D_v]
            auto out4 = csl::TensorSpan<T>(Y);
            while (out4.rank() < 4) out4.unsqueeze();
            out4.reshape(B, S_q, H, D_v);
            kernels::permute<T>(stream, out4, csl::TensorView<T>(context), { 0, 2, 1, 3 });
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

    private:
        csl::Stream stream;
        csl::cublas::Handle cublasHandle;
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
        csl::cudnn::Handle cudnnHandle;
        csl::cudnn::SDPAGraph<T> sdpaGraph;
        bool use_cudnn_sdpa = false;
#endif
        SDPAConfiguration config;
        std::size_t q_tile = 256;
        std::size_t scratch_mem_in_bytes = 0;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#undef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP */
