// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#include "cpu_kernels/mlas_gemm.hpp"
#include "cpu_kernels/flash_attention.hpp"

#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/sdpa.hpp"
#endif

namespace cv { namespace dnn {

// Scaled-Dot-Product Attention on pre-projected Q, K^T, V. Fuses
// QK^T -> [scale] -> softmax -> ·V -> Transpose -> Reshape into one
// flash attention call. Used by the SR-attention fusion pass.
class SDPALayerImpl CV_FINAL : public SDPALayer {
public:
    SDPALayerImpl(const LayerParams &params) {
        setParamsFrom(params);
        scale = params.get<float>("scale", 1.f);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || this->inputs.size() != 3 || this->outputs.size() != 1)
                return false;
            for (const Arg& a : this->inputs) {
                const int t = netimpl_->argData(a).type;
                if (t >= 0 && t != CV_32F)
                    return false;
            }
            return true;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV;
    }

#ifdef HAVE_CUDA
    virtual void finalize(InputArrayOfArrays inputs_arr, OutputArrayOfArrays) CV_OVERRIDE {
        std::vector<Mat> inputs;
        inputs_arr.getMatVector(inputs);
        CV_CheckEQ(inputs.size(), 3u, "DNN/SDPA: expects Q, K^T, V");
        const Mat& Q = inputs[0];
        const Mat& V = inputs[2];
        CV_CheckEQ(Q.dims, 4, "DNN/SDPA: Q must be 4D");
        CV_CheckEQ(V.dims, 4, "DNN/SDPA: V must be 4D");
        cuda_B = static_cast<size_t>(Q.size[0]);
        cuda_H = static_cast<size_t>(Q.size[1]);
        cuda_Sq = static_cast<size_t>(Q.size[2]);
        cuda_D = static_cast<size_t>(Q.size[3]);
        cuda_Skv = static_cast<size_t>(V.size[2]);
        cuda_Dv = static_cast<size_t>(V.size[3]);
    }

    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        cuda4dnn::SDPAConfiguration cfg;
        cfg.batch_size = cuda_B;
        cfg.num_heads = cuda_H;
        cfg.seq_len_q = cuda_Sq;
        cfg.seq_len_kv = cuda_Skv;
        cfg.head_dim_qk = cuda_D;
        cfg.head_dim_v = cuda_Dv;
        cfg.scale = (scale > 0.f) ? (1.f / scale) : 1.f;
        return make_cuda_node<cuda4dnn::SDPAOp>(preferableTarget, std::move(context->stream),
                                                std::move(context->cublas_handle),
                                                std::move(context->cudnn_handle), cfg);
    }
#endif

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE {
        CV_CheckEQ(inputs.size(), 3u, "DNN/SDPA: expects Q, K^T, V");
        const auto &q  = inputs[0];   // (B, H, S_q,  D)
        const auto &kT = inputs[1];   // (B, H, D,    S_kv)
        const auto &v  = inputs[2];   // (B, H, S_kv, D_v)
        CV_CheckEQ(q.dims, 4, "DNN/SDPA: Q must be 4D");
        CV_CheckEQ(kT.dims, 4, "DNN/SDPA: K must be 4D");
        CV_CheckEQ(v.dims, 4, "DNN/SDPA: V must be 4D");
        const int B  = q[0], H = q[1], S_q = q[2], D = q[3];
        const int S_kv = v[2], D_v = v[3];
        CV_CheckEQ(kT[0], B,    "DNN/SDPA: K batch");
        CV_CheckEQ(kT[1], H,    "DNN/SDPA: K heads");
        CV_CheckEQ(kT[2], D,    "DNN/SDPA: K^T inner dim must equal Q's head_dim");
        CV_CheckEQ(kT[3], S_kv, "DNN/SDPA: K^T outer dim must equal V's seq len");
        CV_CheckEQ(v[0], B,     "DNN/SDPA: V batch");
        CV_CheckEQ(v[1], H,     "DNN/SDPA: V heads");

        outputs.assign(1, MatShape{B, S_q, H * D_v});
        // Scratch for K^T re-transposed to (B, H, S_kv, D); only the MLAS path uses it.
        // Without it, forward() skips MLAS and flashAttention() reads K^T as it is.
        internals.clear();
        if (mlasAvailable() && !flashAttentionEnabled())
            internals.push_back(MatShape{B * H * S_kv * D});
        return false;
    }

    virtual int64 getFLOPS(const std::vector<MatShape> &inputs,
                           const std::vector<MatShape> &outputs) const CV_OVERRIDE {
        const auto &q = inputs[0];
        const auto &v = inputs[2];
        const int64 B = q[0], H = q[1], S_q = q[2], D = q[3];
        const int64 S_kv = v[2], D_v = v[3];
        return B * H * (CV_BIG_INT(2) * S_q * S_kv * D + 4 * S_q * S_kv
                        + CV_BIG_INT(2) * S_q * S_kv * D_v);
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        if (inputs_arr.depth() == CV_16F) {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        std::vector<Mat> inputs, outputs, internals;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        internals_arr.getMatVector(internals);

        const Mat& Q  = inputs[0];   // (B, H, S_q,  D)
        const Mat& KT = inputs[1];   // (B, H, D,    S_kv)
        const Mat& V  = inputs[2];   // (B, H, S_kv, D_v)
        Mat&       Y  = outputs[0];  // (B, S_q, H*D_v)

        const int B   = Q.size[0];
        const int H   = Q.size[1];
        const int S_q = Q.size[2];
        const int D   = Q.size[3];
        const int S_kv = V.size[2];
        const int D_v  = V.size[3];

        const int q_block  = std::min(256, S_q);
        const int kv_block = std::min(256, S_kv);
        const int threads  = std::max(1, cv::getNumThreads());

        const float effective_scale = (scale > 0.f) ? (1.f / scale) : 1.f;
        const size_t per_thread =
            mlasFlashAttentionBufferBytesPerThread(q_block, kv_block, D_v);
        if (mlasAvailable() && per_thread > 0 && !internals.empty()) {
            // MlasFlashAttention needs K as (B,H,S_kv,D), so re-transpose K^T (B,H,D,S_kv).
            Mat &K = internals[0];
            const float* kT_data = KT.ptr<const float>();
            float*       k_data  = K.ptr<float>();
            const size_t kT_bhd_stride = (size_t)D * S_kv;
            const size_t k_bhd_stride  = (size_t)S_kv * D;
            cv::parallel_for_(cv::Range(0, B * H), [&](const cv::Range& r) {
                for (int bh = r.start; bh < r.end; bh++) {
                    const float* src = kT_data + (size_t)bh * kT_bhd_stride;
                    float*       dst = k_data  + (size_t)bh * k_bhd_stride;
                    for (int s = 0; s < S_kv; s++) {
                        for (int d = 0; d < D; d++) {
                            dst[(size_t)s * D + d] = src[(size_t)d * S_kv + s];
                        }
                    }
                }
            });

            flash_scratch.resize((size_t)threads * per_thread);
            if (mlasFlashAttention(Q.ptr<float>(), K.ptr<float>(), V.ptr<float>(),
                                   Y.ptr<float>(),
                                   B, H, S_q, S_kv, D, D_v, effective_scale,
                                   q_block, kv_block,
                                   flash_scratch.data(), threads))
            {
                return;
            }
        }

        // flashAttention reads K^T as it is, without the re-transpose.
        flashAttention(Q.ptr<float>(), KT.ptr<float>(), V.ptr<float>(), Y.ptr<float>(),
                       B, H, S_q, S_kv, D, D_v, effective_scale, nullptr, nullptr, /*k_transposed=*/true);
    }

private:
    float scale;
#ifdef HAVE_CUDA
    size_t cuda_B = 0, cuda_H = 0, cuda_Sq = 0, cuda_Skv = 0, cuda_D = 0, cuda_Dv = 0;
#endif
    std::vector<unsigned char> flash_scratch;
};

Ptr<SDPALayer> SDPALayer::create(const LayerParams &params) {
    return makePtr<SDPALayerImpl>(params);
}

}} // cv::dnn
