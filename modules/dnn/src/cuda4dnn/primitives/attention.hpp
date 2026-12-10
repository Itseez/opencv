// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/cublas.hpp"
#include "../csl/tensor.hpp"
#include "../csl/tensor_ops.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/scale_shift.hpp"
#include "../kernels/permute.hpp"
#include "../kernels/softmax.hpp"
#include "../kernels/eltwise_ops.hpp"
#include "../kernels/slice.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>
#include <utility>

namespace cv { namespace dnn { namespace cuda4dnn {

    struct AttentionConfiguration {
        std::size_t num_heads;
        std::vector<std::size_t> qkv_hidden_sizes;
        std::size_t input_hidden_size;
        std::size_t batch_size;
        std::size_t seq_len;
        float scale;
        std::vector<std::size_t> mask_shape;  // empty without a mask
    };

    template <class T>
    class AttentionOp final : public CUDABackendNode {
        // one query tile's scores, [B*N, qTile, S], take at most this many bytes (one row if a row alone is larger)
        static constexpr std::size_t ATTN_SCORES_BUDGET = std::size_t(64) << 20;

    public:
        AttentionOp(csl::Stream stream_, csl::cublas::Handle handle,
                    const Mat& weight, const Mat& bias, const AttentionConfiguration& cfg)
            : stream(std::move(stream_)), cublasHandle(std::move(handle)), config(cfg)
        {
            const int K = static_cast<int>(cfg.input_hidden_size);
            std::size_t offset = 0;
            for (int i = 0; i < 3; i++) {
                const int width = static_cast<int>(cfg.qkv_hidden_sizes[i]);
                Mat part = weight.rowRange(0, K).colRange(static_cast<int>(offset), static_cast<int>(offset) + width).clone();
                weightTensor[i] = csl::makeTensorHeader<T>(part);
                csl::copyMatToTensor<T>(part, weightTensor[i], stream);

                Mat biasPart = bias.reshape(1, 1).colRange(static_cast<int>(offset),
                                                           static_cast<int>(offset) + width).clone();
                biasTensor[i] = csl::makeTensorHeader<T>(biasPart);
                csl::copyMatToTensor<T>(biasPart, biasTensor[i], stream);
                offset += cfg.qkv_hidden_sizes[i];
            }

            const std::size_t B = cfg.batch_size, S = cfg.seq_len, N = cfg.num_heads;
            const std::size_t headV = cfg.qkv_hidden_sizes[2] / N;
            const std::size_t maxProjWidth = std::max(cfg.qkv_hidden_sizes[0],
                                                      std::max(cfg.qkv_hidden_sizes[1], cfg.qkv_hidden_sizes[2]));
            const std::size_t qTile = queryTile(B, N, S);

            // one require() per span forward() acquires: the allocator rounds each to 256, so the
            // total must be a sum of rounded sizes, not a rounded sum
            csl::WorkspaceBuilder builder;
            builder.require<T>(B * S * maxProjWidth);   // proj scratch reused across Q, K, V
            for (int i = 0; i < 3; i++)
                builder.require<T>(B * N * S * (cfg.qkv_hidden_sizes[i] / N)); // headMajor[i]
            builder.require<T>(B * N * qTile * S);      // tiled scores [B*N, qTile, S]
            builder.require<T>(B * N * S * headV);      // context [B*N, S, headV]
            const auto& ms = cfg.mask_shape;            // right-aligned to [mB, mN, mQ, mK]
            auto maskAxis = [&](std::size_t i) { return ms.size() + i >= 4 ? ms[ms.size() + i - 4] : 1; };
            const std::size_t rows = maskRowsSize(maskAxis(0), maskAxis(1), maskAxis(2), maskAxis(3), B, N, S, qTile);
            if (rows)
                builder.require<T>(rows);               // mask rows of one tile [mB, mN, qTile, mK]
            scratch_mem_in_bytes = builder.required_workspace_size();
        }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            CV_Check(inputs.size(), inputs.size() == 1 || inputs.size() == 2,
                     "DNN/CUDA Attention: rotary and non-constant weight inputs are not supported");
            CV_Assert(outputs.size() == 1);

            const std::size_t B = config.batch_size, S = config.seq_len, N = config.num_heads;
            if (B == 0 || S == 0)
                return;

            auto input = csl::viewOf<T>(inputs[0]);
            auto output = csl::spanOf<T>(outputs[0]);

            const std::size_t K = config.input_hidden_size;
            const std::size_t headSize[3] = { config.qkv_hidden_sizes[0] / N,
                                              config.qkv_hidden_sizes[1] / N,
                                              config.qkv_hidden_sizes[2] / N };
            const std::size_t maxProjWidth = std::max(config.qkv_hidden_sizes[0],
                                                      std::max(config.qkv_hidden_sizes[1], config.qkv_hidden_sizes[2]));
            const std::size_t qTile = queryTile(B, N, S);

            csl::WorkspaceAllocator allocator(workspace);

            auto projBuf = allocator.get_span<T>(B * S * maxProjWidth);
            csl::TensorSpan<T> headMajor[3];
            for (int i = 0; i < 3; i++) {
                std::vector<std::size_t> hm = { B, N, S, headSize[i] };
                headMajor[i] = allocator.get_tensor_span<T>(std::begin(hm), std::end(hm));
            }
            auto scoresBuf = allocator.get_span<T>(B * N * qTile * S);
            std::vector<std::size_t> ctxShape = { B * N, S, headSize[2] };
            auto context = allocator.get_tensor_span<T>(std::begin(ctxShape), std::end(ctxShape));

            auto input2d = csl::TensorView<T>(input);
            while (input2d.rank() < 2) input2d.unsqueeze();
            input2d.reshape(B * S, K);

            for (int i = 0; i < 3; i++) {
                std::size_t flat[2] = { B * S, config.qkv_hidden_sizes[i] };
                csl::TensorSpan<T> proj(projBuf.data(), flat, flat + 2);
                csl::tensor_ops::gemm<T>(cublasHandle, 0.0, proj, 1.0,
                                         false, input2d, false, csl::TensorView<T>(weightTensor[i]));
                kernels::biasN<T>(stream, proj, csl::TensorView<T>(proj), 1,
                                  csl::TensorView<T>(biasTensor[i]));

                auto asHeads = csl::TensorView<T>(proj);
                while (asHeads.rank() < 4) asHeads.unsqueeze();
                asHeads.reshape(B, S, N, headSize[i]);
                kernels::permute<T>(stream, headMajor[i], asHeads, { 0, 2, 1, 3 });
            }

            csl::TensorView<T> mask;
            std::size_t mB = 1, mN = 1, mQ = 1, mK = 1;
            if (inputs.size() == 2) {
                mask = csl::viewOf<T>(inputs[1]);
                if (mask.rank() > 4)
                    mask.squeeze_to(4);  // extra leading dims must be 1
                while (mask.rank() < 4)
                    mask.unsqueeze();
                mB = mask.get_axis_size(0);
                mN = mask.get_axis_size(1);
                mQ = mask.get_axis_size(2);
                mK = mask.get_axis_size(3);
                // the tiles index the mask by these sizes, so each must broadcast onto [B, N, S, S], as on CPU
                CV_Check(mB, mB == 1 || mB == B, "DNN/CUDA Attention: the mask batch axis must be 1 or the batch size");
                CV_Check(mN, mN == 1 || mN == N, "DNN/CUDA Attention: the mask head axis must be 1 or the number of heads");
                CV_Check(mQ, mQ == 1 || mQ == S, "DNN/CUDA Attention: the mask query axis must be 1 or the sequence length");
                CV_Check(mK, mK == 1 || mK == S, "DNN/CUDA Attention: the mask key axis must be 1 or the sequence length");
            }
            // a mask the size of the scores: the first GEMM of each tile adds onto a copy of the tile's mask rows
            const bool maskAsScores = inputs.size() == 2 && mB == B && mN == N && mQ == S && mK == S;
            csl::Span<T> maskRows;
            if (const std::size_t rows = maskRowsSize(mB, mN, mQ, mK, B, N, S, qTile))
                maskRows = allocator.get_span<T>(rows);

            const std::size_t dQK = headSize[0], dV = headSize[2];
            const std::size_t batchCount = B * N;

            // Process the query positions qTile at a time: the scores stay within ATTN_SCORES_BUDGET, not O(B*N*S^2).
            for (std::size_t q0 = 0; q0 < S; q0 += qTile) {
                const std::size_t qlen = std::min(qTile, S - q0);
                std::size_t s4[4] = { B, N, qlen, S };
                csl::TensorSpan<T> scores4(scoresBuf.data(), s4, s4 + 4);
                if (maskAsScores)
                    kernels::slice<T>(stream, scores4, mask, { 0, 0, q0, 0 });

                // Row-major Q_tile [B*N, qlen, dQK] * K^T [B*N, dQK, S] (+ mask rows) -> scoresTile [B*N, qlen, S]
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    true, false,
                    S, qlen, dQK,
                    static_cast<T>(config.scale),
                    csl::DevicePtr<const T>(headMajor[1].get()), dQK, S * dQK,
                    csl::DevicePtr<const T>(headMajor[0].get()) + static_cast<std::ptrdiff_t>(q0 * dQK), dQK, S * dQK,
                    static_cast<T>(maskAsScores ? 1.0f : 0.0f),
                    scoresBuf.data(), S, qlen * S,
                    batchCount);

                if (inputs.size() == 2 && !maskAsScores) {
                    // one add per tile: the whole mask when it has one query row or the tile covers them all, else
                    // the tile's rows, in place when they are contiguous and copied side by side when they are not
                    csl::TensorView<T> maskTile = mask;
                    if (mQ != 1 && qlen != mQ) {
                        std::size_t m4[4] = { mB, mN, qlen, mK };
                        if (mB * mN == 1) {
                            maskTile = csl::TensorView<T>(mask.get() + static_cast<std::ptrdiff_t>(q0 * mK), m4, m4 + 4);
                        } else {
                            csl::TensorSpan<T> rows(maskRows.data(), m4, m4 + 4);
                            kernels::slice<T>(stream, rows, mask, { 0, 0, q0, 0 });
                            maskTile = csl::TensorView<T>(rows);
                        }
                    }
                    kernels::eltwise_sum_2<T>(stream, scores4, csl::TensorView<T>(scores4), maskTile);
                }

                kernels::softmax<T>(stream,
                                    csl::Span<T>(scoresBuf.data(), batchCount * qlen * S),
                                    csl::View<T>(scoresBuf.data(), batchCount * qlen * S),
                                    static_cast<int>(S), static_cast<int>(batchCount * qlen), 1, false);

                // Row-major scoresTile [B*N, qlen, S] * V [B*N, S, dV] -> context[:, q0:q0+qlen, :]
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    false, false,
                    dV, qlen, S,
                    static_cast<T>(1.0f),
                    csl::DevicePtr<const T>(headMajor[2].get()), dV, S * dV,
                    csl::DevicePtr<const T>(scoresBuf.data()), S, qlen * S,
                    static_cast<T>(0.0f),
                    context.get() + static_cast<std::ptrdiff_t>(q0 * dV), dV, S * dV,
                    batchCount);
            }

            auto ctx4 = csl::TensorView<T>(context);
            while (ctx4.rank() < 4) ctx4.unsqueeze();
            ctx4.reshape(B, N, S, headSize[2]);
            auto out4 = csl::TensorSpan<T>(output);
            while (out4.rank() < 4) out4.unsqueeze();
            out4.reshape(B, S, N, headSize[2]);
            kernels::permute<T>(stream, out4, ctx4, { 0, 2, 1, 3 });
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

    private:
        // Query rows per tile: all S while the [B*N, S, S] scores fit ATTN_SCORES_BUDGET, else the fewest tiles that
        // fit it, of equal size but the last
        static std::size_t queryTile(std::size_t B, std::size_t N, std::size_t S)
        {
            const std::size_t rowBytes = B * N * S * sizeof(T);  // the scores of one query row
            const std::size_t fit = rowBytes ? std::max<std::size_t>(ATTN_SCORES_BUDGET / rowBytes, 1) : S;
            if (fit >= S)
                return S;
            const std::size_t tiles = (S + fit - 1) / fit;
            return (S + tiles - 1) / tiles;
        }

        // Elements of the buffer that holds one tile's mask rows side by side. Needed when the mask has a row per
        // query and more than one [S, S] slice, is smaller than the scores, and the sequence spans more than one tile.
        static std::size_t maskRowsSize(std::size_t mB, std::size_t mN, std::size_t mQ, std::size_t mK,
                                        std::size_t B, std::size_t N, std::size_t S, std::size_t qTile)
        {
            const bool asScores = mB == B && mN == N && mQ == S && mK == S;
            return (!asScores && mQ != 1 && mB * mN > 1 && S > qTile) ? mB * mN * qTile * mK : 0;
        }

        csl::Stream stream;
        csl::cublas::Handle cublasHandle;
        csl::Tensor<T> weightTensor[3], biasTensor[3];
        AttentionConfiguration config;
        std::size_t scratch_mem_in_bytes = 0;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_HPP */
