// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/span.hpp"
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/rms_norm.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class RMSNormOp final : public CUDABackendNode {
    public:
        using wrapper_type = GetCUDABackendWrapperType<T>;

        RMSNormOp(csl::Stream stream_, int axis_, float epsilon_)
            : stream(std::move(stream_)), axis(axis_), epsilon(epsilon_) {}

        void forward(const std::vector<cv::Ptr<BackendWrapper>>& inputs,
                     const std::vector<cv::Ptr<BackendWrapper>>& outputs,
                     csl::Workspace& workspace) override {
            CV_UNUSED(workspace);
            CV_Assert(inputs.size() == 2 && outputs.size() == 1);
            auto input = inputs[0].dynamicCast<wrapper_type>()->getView();
            auto scale = inputs[1].dynamicCast<wrapper_type>()->getView();
            auto output = outputs[0].dynamicCast<wrapper_type>()->getSpan();

            const std::size_t norm_axis = static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.rank())));
            const std::size_t loops = input.size_range(0, norm_axis);
            const std::size_t norm_size = input.size_range(norm_axis, input.rank());
            kernels::fused_rmsnorm<T>(stream, output, input, scale, loops, norm_size, epsilon);
        }

        void forward(const std::vector<UMat>& inputs,
                     const std::vector<UMat>& outputs,
                     csl::Workspace& workspace) override {
            CV_UNUSED(workspace);
            CV_Assert(inputs.size() == 2 && outputs.size() == 1);
            auto input = csl::viewOf<T>(inputs[0]);
            auto scale = csl::viewOf<T>(inputs[1]);
            auto output = csl::spanOf<T>(outputs[0]);

            const std::size_t norm_axis = static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.rank())));
            const std::size_t loops = input.size_range(0, norm_axis);
            const std::size_t norm_size = input.size_range(norm_axis, input.rank());
            kernels::fused_rmsnorm<T>(stream, output, input, scale, loops, norm_size, epsilon);
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return 0; }

    private:
        csl::Stream stream;
        int axis;
        float epsilon;
    };

}}} // namespace cv::dnn::cuda4dnn

#endif // OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP
