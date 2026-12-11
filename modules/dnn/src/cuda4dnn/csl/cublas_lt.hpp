// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP

#include "cublas.hpp"
#include "pointer.hpp"
#include "stream.hpp"
#include "workspace.hpp"

#ifdef HAVE_CUBLASLT
#include <cublasLt.h>
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cv { namespace dnn { namespace cuda4dnn { namespace csl { namespace cublasLt {

    /** activation that follows a GEMM and its bias; GELU is the tanh approximation */
    enum class Activation { NONE, RELU, GELU };

#ifdef HAVE_CUBLASLT

    /** @brief runs C = activation(A * B^T + bias) as a single kernel
     *
     * The matrices are row-major: A is [M, K], B is [N, K] and C is [M, N]. bias has N elements, or is null.
     */
    template <class T>
    class GemmPlan {
    public:
        /** returns false if cuBLASLt has no such kernel for this shape */
        bool create(const cublas::Handle& handle, std::size_t M, std::size_t N, std::size_t K,
                    DevicePtr<const T> bias, Activation activation)
        {
            std::uint32_t epilogue = bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
            if (activation == Activation::RELU)
                epilogue |= CUBLASLT_EPILOGUE_RELU;
            if (activation == Activation::GELU)
#if CUDART_VERSION >= 11040
                epilogue |= CUBLASLT_EPILOGUE_GELU;
#else
                return false;
#endif

            cublasMath_t math_mode;
            CUDA4DNN_CHECK_CUBLAS(cublasGetMathMode(handle.get(), &math_mode));
            const bool use_tf32 = std::is_same<T, float>::value && math_mode == CUBLAS_TF32_TENSOR_OP_MATH;
            const auto type = std::is_same<T, float>::value ? CUDA_R_32F : CUDA_R_16F;

            /* cuBLASLt is column-major, so it computes C^T = B * A^T with B as the transposed first operand */
            const auto trans = CUBLAS_OP_T;
            const auto bias_ptr = bias.get();
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulDescInit(&desc, use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUDA_R_32F));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatrixLayoutInit(&layout_a, type, K, M, K));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatrixLayoutInit(&layout_b, type, K, N, K));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatrixLayoutInit(&layout_c, type, N, M, N));

            /* Without a workspace, which is the default, the kernels can take twice as long as those of cublasGemm.
             * More than 4 MiB made none of the cases in perf_gemm.cpp faster.
             */
            const std::uint64_t max_workspace_size = 4 * 1024 * 1024;
            cublasLtMatmulPreferenceOpaque_t preference;
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulPreferenceInit(&preference));
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(&preference,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace_size, sizeof(max_workspace_size)));

            cublasLtMatmulHeuristicResult_t result;
            int count = 0;
            const auto status = cublasLtMatmulAlgoGetHeuristic(get_lt_handle(handle), &desc, &layout_b, &layout_a, &layout_c, &layout_c,
                                                               &preference, 1, &result, &count);
            if (status != CUBLAS_STATUS_SUCCESS || count == 0 || result.state != CUBLAS_STATUS_SUCCESS)
                return false;
            algorithm = result.algo;
            workspace_size = result.workspaceSize;
            return true;
        }

        std::size_t get_workspace_size() const noexcept { return workspace_size; }

        /** returns false if a matrix is not aligned to 256 bytes, which the kernel may rely on */
        bool gemm(const cublas::Handle& handle, const Stream& stream,
                  DevicePtr<const T> A, DevicePtr<const T> B, DevicePtr<T> C, const WorkspaceInstance& workspace)
        {
            if (!is_aligned<T>(A, 256) || !is_aligned<T>(B, 256) || !is_aligned<T>(C, 256))
                return false;

            const float alpha = 1.0f, beta = 0.0f;
            CUDA4DNN_CHECK_CUBLAS(cublasLtMatmul(get_lt_handle(handle), &desc, &alpha, B.get(), &layout_b, A.get(), &layout_a,
                                                 &beta, C.get(), &layout_c, C.get(), &layout_c, &algorithm,
                                                 workspace.get().get(), workspace.size_in_bytes(), stream.get()));
            return true;
        }

    private:
        /* a cuBLAS handle holds a cuBLASLt handle; NVIDIA documents this cast */
        static cublasLtHandle_t get_lt_handle(const cublas::Handle& handle) {
            return reinterpret_cast<cublasLtHandle_t>(handle.get());
        }

        cublasLtMatmulDescOpaque_t desc;
        cublasLtMatrixLayoutOpaque_t layout_a, layout_b, layout_c;
        cublasLtMatmulAlgo_t algorithm;
        std::size_t workspace_size = 0;
    };

#else

    template <class T>
    class GemmPlan {
    public:
        bool create(const cublas::Handle&, std::size_t, std::size_t, std::size_t, DevicePtr<const T>, Activation) { return false; }
        std::size_t get_workspace_size() const noexcept { return 0; }
        bool gemm(const cublas::Handle&, const Stream&, DevicePtr<const T>, DevicePtr<const T>, DevicePtr<T>, const WorkspaceInstance&) { return false; }
    };

#endif

}}}}} /* namespace cv::dnn::cuda4dnn::csl::cublasLt */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_CSL_CUBLAS_LT_HPP */
