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
        /* batch_size is that of the first input; both engines create the node again when the input shape changes */
        InnerProductOp(csl::Stream stream_, csl::cublas::Handle handle, std::size_t axis, const Mat& weights, const Mat& bias,
                       std::size_t batch_size, csl::cublasLt::Activation activation_ = csl::cublasLt::Activation::NONE)
            : stream(std::move(stream_)), cublasHandle(std::move(handle)), axis{ axis }, activation{ activation_ }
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

            if ((!biasTensor.empty() || activation != csl::cublasLt::Activation::NONE) &&
                plan.create(cublasHandle, batch_size, weightsTensor.get_axis_size(-2), weightsTensor.get_axis_size(-1),
                            biasTensor.get(), activation))
            {
                plan_batch_size = batch_size;
                csl::WorkspaceBuilder builder;
                builder.require(plan.get_workspace_size());
                scratch_mem_in_bytes = builder.required_workspace_size();
            }
        }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            for (int i = 0; i < inputs.size(); i++)
            {
                auto input = csl::viewOf<T>(inputs[i]);
                auto output = csl::spanOf<T>(outputs[i]);

                std::size_t batch_size = input.size_range(0, axis);

                auto input_size = input.size() / batch_size;
                CV_Assert(input_size == weightsTensor.get_axis_size(-1));

                auto output_size = output.size() / batch_size;
                CV_Assert(output_size == weightsTensor.get_axis_size(-2));

                /* we treat the input and output as a matrix with dimensions (batch_size, input_size)
                 * and (batch_size, output_size) respectively
                 *
                 * weight matrix dimensions: (output_size, input_size)
                 *
                 * I(W^T) = O
                 * (batch_size, input_size) * (input_size, output_size) = (batch_size, output_size)
                 */
                input.reshape(batch_size, input_size);
                output.reshape(batch_size, output_size);

                csl::WorkspaceAllocator allocator(workspace);
                if (batch_size == plan_batch_size &&
                    plan.gemm(cublasHandle, stream, input.get(), weightsTensor.get(), output.get(), allocator.get_instance()))
                    continue;

                csl::tensor_ops::gemm<T>(cublasHandle, 0.0, output, 1.0, false, input, true, weightsTensor);

                if (!biasTensor.empty())
                    kernels::biasN<T>(stream, output, output, 1, biasTensor);

                if (activation == csl::cublasLt::Activation::RELU)
                    kernels::relu<T>(stream, output, output, 0.0);
                else if (activation == csl::cublasLt::Activation::GELU)
                    kernels::gelu_approximation<T>(stream, output, output);
            }
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

    private:
        csl::Stream stream;
        csl::cublas::Handle cublasHandle;
        csl::Tensor<T> weightsTensor, biasTensor;
        std::size_t axis;
        csl::cublasLt::Activation activation;
        csl::cublasLt::GemmPlan<T> plan;
        std::size_t plan_batch_size = 0; // 0 if there is no plan
        std::size_t scratch_mem_in_bytes = 0;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_INNER_PRODUCT_HPP */
