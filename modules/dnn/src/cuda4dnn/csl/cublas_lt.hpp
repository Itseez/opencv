// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP

#include "cublas.hpp"
#include "pointer.hpp"
#include "stream.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cv { namespace dnn { namespace cuda4dnn { namespace csl { namespace cublasLt {

    enum class Epilogue {
        NONE,
        BIAS,
        RELU,
        RELU_BIAS,
        GELU,
        GELU_BIAS
    };

    inline bool epilogueHasBias(Epilogue e) noexcept {
        return e == Epilogue::BIAS || e == Epilogue::RELU_BIAS || e == Epilogue::GELU_BIAS;
    }

#if defined(HAVE_CUBLASLT) && CUDART_VERSION >= 11000

    namespace detail {
        template <class T> inline cudaDataType_t getCudaDataType();
        template <> inline cudaDataType_t getCudaDataType<float>() { return CUDA_R_32F; }
        template <> inline cudaDataType_t getCudaDataType<half>() { return CUDA_R_16F; }

        inline bool toLtEpilogue(Epilogue e, cublasLtEpilogue_t& out) noexcept {
            switch (e) {
            case Epilogue::NONE:      out = CUBLASLT_EPILOGUE_DEFAULT;   return true;
            case Epilogue::BIAS:      out = CUBLASLT_EPILOGUE_BIAS;      return true;
            case Epilogue::RELU:      out = CUBLASLT_EPILOGUE_RELU;      return true;
            case Epilogue::RELU_BIAS: out = CUBLASLT_EPILOGUE_RELU_BIAS; return true;
#if CUDART_VERSION >= 11030
            case Epilogue::GELU:      out = CUBLASLT_EPILOGUE_GELU;      return true;
            case Epilogue::GELU_BIAS: out = CUBLASLT_EPILOGUE_GELU_BIAS; return true;
#endif
            default:                  return false;
            }
        }

        inline bool isAligned16(const void* ptr) noexcept {
            return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
        }
    }

    /** Cached cuBLASLt row-major GEMM plan with fused epilogue (BIAS, RELU, GELU).
     *
     * Computes row-major C[M, N] = epilogue(opA(A)[M, K] @ opB(B)[K, N] + bias[N])
     * in a single kernel launch. Falls back cleanly via tryBuild() -> false or
     * tryExecute() -> false if heuristics decline a shape, CUDA < 11.3 requests GELU,
     * or runtime pointers are not 16-byte aligned.
     */
    template <class T>
    class MatmulPlan {
    public:
        static constexpr uint32_t kMinAlignBytes = 16u;

        MatmulPlan() noexcept = default;
        MatmulPlan(const MatmulPlan&) = delete;
        MatmulPlan& operator=(const MatmulPlan&) = delete;

        MatmulPlan(MatmulPlan&& o) noexcept { moveFrom(o); }
        MatmulPlan& operator=(MatmulPlan&& o) noexcept {
            if (this != &o) {
                destroy();
                moveFrom(o);
            }
            return *this;
        }
        ~MatmulPlan() noexcept { destroy(); }

        bool valid() const noexcept { return has_algo; }
        std::size_t get_workspace_size() const noexcept { return workspace_size; }

        bool matches(int64_t M, int64_t N, int64_t K, bool transA_row, bool transB_row, Epilogue ep) const noexcept {
            return has_algo && cached_M == M && cached_N == N && cached_K == K &&
                   cached_transA == transA_row && cached_transB == transB_row && cached_epilogue == ep;
        }

        bool tryBuild(const cublas::Handle& handle,
                      bool transA_row, bool transB_row,
                      int64_t M, int64_t N, int64_t K,
                      Epilogue epilogue,
                      const void* bias_ptr,
                      std::size_t max_workspace_bytes = 4u * 1024u * 1024u) noexcept
        {
            destroy();
            if (!handle || M <= 0 || N <= 0 || K <= 0)
                return false;
            cublasLtHandle_t lt = handle.getLt();
            if (!lt)
                return false;
            if (epilogueHasBias(epilogue) && (bias_ptr == nullptr || !detail::isAligned16(bias_ptr)))
                return false;

            cublasLtEpilogue_t ltEp = CUBLASLT_EPILOGUE_DEFAULT;
            if (!detail::toLtEpilogue(epilogue, ltEp))
                return false;

            const cudaDataType_t dtype = detail::getCudaDataType<T>();
            const cudaDataType_t scaleType = CUDA_R_32F;
            const cublasComputeType_t compType =
                std::is_same<T, half>::value
                    ? CUBLAS_COMPUTE_32F
                    : (handle.allowTF32() ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F);

            if (cublasLtMatmulDescCreate(&matmulDesc, compType, scaleType) != CUBLAS_STATUS_SUCCESS)
                return fail();

            // Row-major C[M,N] = opA(A)[M,K] * opB(B)[K,N]  <==>  Col-major C^T[N,M] = opB(B)^T[N,K] * opA(A)^T[K,M]
            const cublasOperation_t opFirst = transB_row ? CUBLAS_OP_T : CUBLAS_OP_N;  // B_cm
            const cublasOperation_t opSecond = transA_row ? CUBLAS_OP_T : CUBLAS_OP_N; // A_cm
            if (cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opFirst, sizeof(opFirst)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opSecond, sizeof(opSecond)) != CUBLAS_STATUS_SUCCESS)
                return fail();

            if (cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ltEp, sizeof(ltEp)) != CUBLAS_STATUS_SUCCESS)
                return fail();

            if (epilogueHasBias(epilogue)) {
                if (cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS)
                    return fail();
#if CUDART_VERSION >= 11080
                if (cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dtype, sizeof(dtype)) != CUBLAS_STATUS_SUCCESS)
                    return fail();
#endif
            }

            // Matrix layouts (column-major):
            // B_row [B_r, B_c] -> B_cm [B_c, B_r], ldb = B_c
            const uint64_t b_rows_cm = static_cast<uint64_t>(transB_row ? K : N);
            const uint64_t b_cols_cm = static_cast<uint64_t>(transB_row ? N : K);
            // A_row [A_r, A_c] -> A_cm [A_c, A_r], lda = A_c
            const uint64_t a_rows_cm = static_cast<uint64_t>(transA_row ? M : K);
            const uint64_t a_cols_cm = static_cast<uint64_t>(transA_row ? K : M);
            // C_row [M, N] -> C_cm [N, M], ldc = N
            const uint64_t c_rows_cm = static_cast<uint64_t>(N);
            const uint64_t c_cols_cm = static_cast<uint64_t>(M);

            if (cublasLtMatrixLayoutCreate(&bLayout, dtype, b_rows_cm, b_cols_cm, static_cast<int64_t>(b_rows_cm)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&aLayout, dtype, a_rows_cm, a_cols_cm, static_cast<int64_t>(a_rows_cm)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&cLayout, dtype, c_rows_cm, c_cols_cm, static_cast<int64_t>(c_rows_cm)) != CUBLAS_STATUS_SUCCESS)
                return fail();

            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS)
                return fail();

            const uint32_t minAlign = kMinAlignBytes;
            const bool prefOk =
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace_bytes, sizeof(max_workspace_bytes)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &minAlign, sizeof(minAlign)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &minAlign, sizeof(minAlign)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &minAlign, sizeof(minAlign)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &minAlign, sizeof(minAlign)) == CUBLAS_STATUS_SUCCESS;
            if (!prefOk) {
                cublasLtMatmulPreferenceDestroy(pref);
                return fail();
            }

            cublasLtMatmulHeuristicResult_t results[4];
            int returned = 0;
            const cublasStatus_t hSt = cublasLtMatmulAlgoGetHeuristic(
                lt, matmulDesc, bLayout, aLayout, cLayout, cLayout, pref, 4, results, &returned);
            cublasLtMatmulPreferenceDestroy(pref);

            if (hSt != CUBLAS_STATUS_SUCCESS || returned <= 0)
                return fail();

            const int count = (returned < 4) ? returned : 4;
            for (int i = 0; i < count; ++i) {
                if (results[i].state == CUBLAS_STATUS_SUCCESS) {
                    algo = results[i].algo;
                    workspace_size = results[i].workspaceSize;
                    has_algo = true;
                    cached_M = M;
                    cached_N = N;
                    cached_K = K;
                    cached_transA = transA_row;
                    cached_transB = transB_row;
                    cached_epilogue = epilogue;
                    cached_bias_ptr = bias_ptr;
                    return true;
                }
            }
            return fail();
        }

        bool tryExecute(const cublas::Handle& handle,
                        const Stream& stream,
                        DevicePtr<const T> A,
                        DevicePtr<const T> B,
                        DevicePtr<T> C,
                        const void* bias_ptr,
                        void* workspace,
                        std::size_t workspace_bytes) noexcept
        {
            if (!has_algo || !handle.getLt())
                return false;
            if (!detail::isAligned16(A.get()) || !detail::isAligned16(B.get()) || !detail::isAligned16(C.get()))
                return false;
            if (epilogueHasBias(cached_epilogue)) {
                if (bias_ptr == nullptr || !detail::isAligned16(bias_ptr))
                    return false;
                if (bias_ptr != cached_bias_ptr) {
                    if (cublasLtMatmulDescSetAttribute(
                            matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS)
                        return false;
                    cached_bias_ptr = bias_ptr;
                }
            }
            const float alpha = 1.0f;
            const float beta = 0.0f;
            return cublasLtMatmul(
                handle.getLt(),
                matmulDesc,
                &alpha,
                B.get(), bLayout,
                A.get(), aLayout,
                &beta,
                C.get(), cLayout,
                C.get(), cLayout,
                &algo,
                workspace,
                workspace_bytes,
                stream.get()) == CUBLAS_STATUS_SUCCESS;
        }

    private:
        void destroy() noexcept {
            if (cLayout)    { cublasLtMatrixLayoutDestroy(cLayout);    cLayout = nullptr; }
            if (aLayout)    { cublasLtMatrixLayoutDestroy(aLayout);    aLayout = nullptr; }
            if (bLayout)    { cublasLtMatrixLayoutDestroy(bLayout);    bLayout = nullptr; }
            if (matmulDesc) { cublasLtMatmulDescDestroy(matmulDesc);   matmulDesc = nullptr; }
            has_algo = false;
            workspace_size = 0;
            cached_bias_ptr = nullptr;
        }

        void moveFrom(MatmulPlan& o) noexcept {
            matmulDesc = o.matmulDesc; o.matmulDesc = nullptr;
            aLayout = o.aLayout;       o.aLayout = nullptr;
            bLayout = o.bLayout;       o.bLayout = nullptr;
            cLayout = o.cLayout;       o.cLayout = nullptr;
            algo = o.algo;
            workspace_size = o.workspace_size; o.workspace_size = 0;
            has_algo = o.has_algo;             o.has_algo = false;
            cached_M = o.cached_M;
            cached_N = o.cached_N;
            cached_K = o.cached_K;
            cached_transA = o.cached_transA;
            cached_transB = o.cached_transB;
            cached_epilogue = o.cached_epilogue;
            cached_bias_ptr = o.cached_bias_ptr; o.cached_bias_ptr = nullptr;
        }

        bool fail() noexcept {
            destroy();
            return false;
        }

        cublasLtMatmulDesc_t matmulDesc = nullptr;
        cublasLtMatrixLayout_t aLayout = nullptr;
        cublasLtMatrixLayout_t bLayout = nullptr;
        cublasLtMatrixLayout_t cLayout = nullptr;
        cublasLtMatmulAlgo_t algo{};
        std::size_t workspace_size = 0;
        bool has_algo = false;
        int64_t cached_M = 0, cached_N = 0, cached_K = 0;
        bool cached_transA = false, cached_transB = false;
        Epilogue cached_epilogue = Epilogue::NONE;
        const void* cached_bias_ptr = nullptr;
    };

#else

    template <class T>
    class MatmulPlan {
    public:
        bool valid() const noexcept { return false; }
        std::size_t get_workspace_size() const noexcept { return 0; }
        bool matches(int64_t, int64_t, int64_t, bool, bool, Epilogue) const noexcept { return false; }
        bool tryBuild(const cublas::Handle&, bool, bool, int64_t, int64_t, int64_t, Epilogue, const void*, std::size_t = 0) noexcept { return false; }
        bool tryExecute(const cublas::Handle&, const Stream&, DevicePtr<const T>, DevicePtr<const T>, DevicePtr<T>, const void*, void*, std::size_t) noexcept {
            return false;
        }
    };

#endif

}}}}} /* namespace cv::dnn::cuda4dnn::csl::cublasLt */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP */
