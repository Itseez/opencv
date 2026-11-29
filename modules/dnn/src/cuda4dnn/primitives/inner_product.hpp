// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_INNER_PRODUCT_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_INNER_PRODUCT_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/cublas.hpp"
#include "../csl/cublas_lt.hpp"
#include "../csl/tensor.hpp"
#include "../csl/tensor_ops.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/activations.hpp"
#include "../kernels/scale_shift.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>
#include <utility>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class InnerProductOp final : public CUDABackendNode {
    public:
        InnerProductOp(csl::Stream stream_, csl::cublas::Handle handle, std::size_t axis,
                       const Mat& weights, const Mat& bias,
                       std::size_t initial_batch_size = 0,
                       csl::cublasLt::Epilogue requested_epilogue = csl::cublasLt::Epilogue::NONE)
            : stream(std::move(stream_)), cublasHandle(std::move(handle)), axis{ axis }
        {
            weightsTensor = csl::makeTensorHeader<T>(weights);
            CV_Assert(get_effective_rank(weightsTensor) <= 2);
            csl::copyMatToTensor<T>(weights, weightsTensor, stream);

            if (!bias.empty())
            {
                biasTensor = csl::makeTensorHeader<T>(bias);
                csl::copyMatToTensor<T>(bias, biasTensor, stream);
                CV_Assert(weightsTensor.get_axis_size(-2) == biasTensor.size());
            }

            if (requested_epilogue == csl::cublasLt::Epilogue::NONE && !biasTensor.empty())
                epilogue = csl::cublasLt::Epilogue::BIAS;
            else
                epilogue = requested_epilogue;

            const std::size_t N = weightsTensor.get_axis_size(-2);
            const std::size_t K = weightsTensor.get_axis_size(-1);
            const void* bptr = biasTensor.empty() ? nullptr : static_cast<const void*>(biasTensor.get().get());

            if (initial_batch_size > 0 && epilogue != csl::cublasLt::Epilogue::NONE) {
                if (ltPlan.tryBuild(cublasHandle, false, true,
                                    static_cast<int64_t>(initial_batch_size),
                                    static_cast<int64_t>(N),
                                    static_cast<int64_t>(K),
                                    epilogue, bptr))
                {
                    csl::WorkspaceBuilder builder;
                    if (ltPlan.get_workspace_size() > 0)
                        builder.require(ltPlan.get_workspace_size());
                    scratch_mem_in_bytes = builder.required_workspace_size();
                } else {
                    // If cuBLASLt declined an activation epilogue, fall back cleanly to BIAS or NONE
                    // so the caller attaches the standalone activation post-op instead.
                    epilogue = biasTensor.empty() ? csl::cublasLt::Epilogue::NONE
                                                  : csl::cublasLt::Epilogue::BIAS;
                    if (epilogue == csl::cublasLt::Epilogue::BIAS &&
                        ltPlan.tryBuild(cublasHandle, false, true,
                                        static_cast<int64_t>(initial_batch_size),
                                        static_cast<int64_t>(N),
                                        static_cast<int64_t>(K),
                                        epilogue, bptr))
                    {
                        csl::WorkspaceBuilder builder;
                        if (ltPlan.get_workspace_size() > 0)
                            builder.require(ltPlan.get_workspace_size());
                        scratch_mem_in_bytes = builder.required_workspace_size();
                    }
                }
            }
            // Ensure epilogue never retains an activation when hasFusedActivation() is false
            // (for example when initial_batch_size == 0 at initCUDA time).
            if (!ltPlan.valid()) {
                epilogue = biasTensor.empty() ? csl::cublasLt::Epilogue::NONE
                                              : csl::cublasLt::Epilogue::BIAS;
            }
        }

        bool hasFusedActivation() const noexcept {
            return ltPlan.valid() &&
                   (epilogue == csl::cublasLt::Epilogue::RELU ||
                    epilogue == csl::cublasLt::Epilogue::RELU_BIAS ||
                    epilogue == csl::cublasLt::Epilogue::GELU ||
                    epilogue == csl::cublasLt::Epilogue::GELU_BIAS);
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            const void* bptr = biasTensor.empty() ? nullptr : static_cast<const void*>(biasTensor.get().get());

            for (size_t i = 0; i < inputs.size(); i++)
            {
                auto input = csl::viewOf<T>(inputs[i]);
                auto output = csl::spanOf<T>(outputs[i]);

                std::size_t batch_size = input.size_range(0, axis);

                auto input_size = input.size() / batch_size;
                CV_Assert(input_size == weightsTensor.get_axis_size(-1));

                auto output_size = output.size() / batch_size;
                CV_Assert(output_size == weightsTensor.get_axis_size(-2));

                input.reshape(batch_size, input_size);
                output.reshape(batch_size, output_size);

                bool useLt = ltPlan.matches(static_cast<int64_t>(batch_size),
                                            static_cast<int64_t>(output_size),
                                            static_cast<int64_t>(input_size),
                                            false, true, epilogue);
                if (!useLt && epilogue != csl::cublasLt::Epilogue::NONE) {
                    useLt = ltPlan.tryBuild(cublasHandle, false, true,
                                            static_cast<int64_t>(batch_size),
                                            static_cast<int64_t>(output_size),
                                            static_cast<int64_t>(input_size),
                                            epilogue, bptr, workspace.size());
                }

                if (useLt && ltPlan.get_workspace_size() <= workspace.size()) {
                    void* ws_ptr = (ltPlan.get_workspace_size() > 0)
                                       ? static_cast<void*>(workspace.get().get())
                                       : nullptr;
                    if (ltPlan.tryExecute(cublasHandle, stream, input.get(), weightsTensor.get(),
                                          output.get(), bptr, ws_ptr, ltPlan.get_workspace_size()))
                        continue;
                }

                csl::tensor_ops::gemm<T>(cublasHandle, 0.0, output, 1.0, false, input, true, weightsTensor);

                if (!biasTensor.empty())
                    kernels::biasN<T>(stream, output, output, 1, biasTensor);

                if (epilogue == csl::cublasLt::Epilogue::RELU || epilogue == csl::cublasLt::Epilogue::RELU_BIAS) {
                    kernels::relu<T>(stream, output, output, static_cast<T>(0.0));
                } else if (epilogue == csl::cublasLt::Epilogue::GELU || epilogue == csl::cublasLt::Epilogue::GELU_BIAS) {
                    kernels::gelu_approximation<T>(stream, output, output);
                }
            }
        }

    private:
        csl::Stream stream;
        csl::cublas::Handle cublasHandle;
        csl::Tensor<T> weightsTensor, biasTensor;
        csl::cublasLt::MatmulPlan<T> ltPlan;
        csl::cublasLt::Epilogue epilogue = csl::cublasLt::Epilogue::NONE;
        std::size_t axis;
        std::size_t scratch_mem_in_bytes = 0;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_INNER_PRODUCT_HPP */
