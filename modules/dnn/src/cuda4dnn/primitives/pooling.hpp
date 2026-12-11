// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_POOLING_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_POOLING_HPP

#include "../../op_cuda.hpp"

#include "../csl/cudnn.hpp"
#include "../csl/stream.hpp"
#include "../csl/tensor.hpp"
#include "../csl/tensor_ops.hpp"

#include "../kernels/eltwise_ops.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>
#include <utility>
#include <algorithm>

namespace cv { namespace dnn { namespace cuda4dnn {

    struct PoolingConfiguration {
        enum class PoolingMode {
            MAX,
            AVERAGE_INCLUDE_PADDING, /* include padding while calculating average */
            AVERAGE_EXCLUDE_PADDING /* exclude padding while calculating average */
        };

        PoolingMode poolMode;

        /* the size of the following vectors must be equal to the window size */
        std::vector<std::size_t> window_size;
        std::vector<std::size_t> strides;

        enum class PaddingMode {
            MANUAL, /* uses explicit padding values provided in `pads_begin` and `pads_end` */
            VALID, /* no padding is added */
            SAME /* TensorFlow logic is used for same padding */
        };

        PaddingMode padMode;

        /* explicit paddings are used if and only if padMode is set to manual */
        std::vector<std::size_t> pads_begin, pads_end;

        /* the output shape is calculated using the following formula:
         * output_dim = func[(input_dim + padding_left + padding_right - kernel_dim)/stride] + 1
         *
         * rounding mode decides what is used as `func`
         */
        enum class RoundingMode {
            CEIL, /* uses ceil */
            FLOOR
        };

        RoundingMode roundMode;

        /* full shape inclusive of channel and batch axis */
        std::vector<std::size_t> input_shape;
    };

    template <class T>
    class PoolingOp final : public CUDABackendNode {
    public:
        using wrapper_type = GetCUDABackendWrapperType<T>;

        PoolingOp(csl::Stream stream_, csl::cudnn::Handle handle, const PoolingConfiguration& config)
            : stream(std::move(stream_)), cudnnHandle(std::move(handle))
        {
            const auto& window_size = config.window_size;

            const auto pooling_order = window_size.size();
            CV_Assert(pooling_order >= 1);

            const auto& strides = config.strides;
            CV_Assert(pooling_order == strides.size());

            const auto& input_shape = config.input_shape;
            CV_Assert(input_shape.size() == pooling_order + 2);

            if (pooling_order > 3)
                CV_Error(Error::StsNotImplemented, "Only 1D/2D/3D pooling are supported.");

            const auto rank = input_shape.size();

            /* left and right are misleading as the padding is applicable for any number of dimensions
             * but we use those identifiers to avoid confusion with `pads_begin` and `pads_end`
             *
             * `common_padding` contains the amount of padding that has to be added to both sides
             * `padding_left` and `padding_right` contains the amount of padding that needs to be added
             * to a particular side in addition to the common padding
             */
            std::vector<std::size_t> common_padding(rank, 0);
            std::vector<std::size_t> padding_left(rank, 0), padding_right(rank, 0);
            if (config.padMode == PoolingConfiguration::PaddingMode::MANUAL)
            {
                const auto& pads_begin = config.pads_begin;
                const auto& pads_end = config.pads_end;

                CV_Assert(pooling_order == pads_begin.size());
                CV_Assert(pooling_order == pads_end.size());

                /* cuDNN rounds down by default; hence, if ceilMode is false, we do nothing
                 * otherwise, we add extra padding towards the end so that the convolution arithmetic yields
                 * the correct output size without having to deal with fancy fractional sizes
                 */
                auto pads_end_modified = pads_end;
                if (config.roundMode == PoolingConfiguration::RoundingMode::CEIL)
                {
                    for (int i = 0; i < window_size.size(); i++) {
                        auto rem = (input_shape[i + 2] + pads_begin[i] + pads_end[i] - window_size[i]) % strides[i];
                        if (rem)
                            pads_end_modified[i] += strides[i] - rem;
                    }
                }

                for (int i = 2; i < common_padding.size(); i++)
                {
                    common_padding[i] = std::min(pads_begin[i - 2], pads_end_modified[i - 2]);
                    padding_left[i] = pads_begin[i - 2] - common_padding[i];
                    padding_right[i] = pads_end_modified[i - 2] - common_padding[i];
                }
            }
            else if (config.padMode == PoolingConfiguration::PaddingMode::VALID)
            {
                /* nothing to do as the paddings are already preset to zero */
            }
            else if (config.padMode == PoolingConfiguration::PaddingMode::SAME)
            {
                /* TensorFlow Logic:
                 * total_padding[i] = (o[i] - 1) * s[i] + effective_k[i] - i[i]
                 *
                 * if total padding is odd, the extra is added towards the end
                 */
                for (int i = 2; i < rank; i++)
                {
                    const auto j = i - 2; /* filter index */
                    const auto output_dim = (input_shape[i] - 1 + strides[j]) / strides[j];
                    const auto required_total_padding =
                        std::max<std::int64_t>(0, (output_dim - 1) * strides[j] + window_size[j] - input_shape[i]);

                    common_padding[i] = required_total_padding / 2;
                    padding_left[i] = 0;
                    padding_right[i] = required_total_padding % 2;
                }
            }

            /* in some scenarios, the extra padding at the end may not change the output at all */
            for (int i = 2; i < rank; i++) {
                const auto j = i - 2; /* filter idx */
                const auto total_padding = common_padding[i] * 2 + padding_left[i] + padding_right[i];
                std::int64_t rem = (input_shape[i] + total_padding - window_size[j]) % strides[j];

                /* the output shape doesn't change if we decrease the total padding by at most `rem`
                 * provided that we decrease from the right
                 */
                if (rem && padding_right[i] > 0)
                    padding_right[i] = std::max<std::int64_t>(0, padding_right[i] - rem);
            }

            auto is_not_zero = [](std::size_t i) { return i != 0; };
            const bool has_left_padding =
                std::any_of(std::begin(padding_left), std::end(padding_left), is_not_zero);
            const bool has_right_padding =
                std::any_of(std::begin(padding_right), std::end(padding_right), is_not_zero);
            const bool exclude_padding =
                config.poolMode == PoolingConfiguration::PoolingMode::AVERAGE_EXCLUDE_PADDING;
            if (has_left_padding || has_right_padding)
            {
                /* csl::Pooling does not fully support asymmetric padding; hence, we deal with asymmetric padding by
                 * copying the input to a bigger tensor and padding the ends manually
                 *
                 * But we first try to avoid the transformation using cuDNN's flexibility. cuDNN can accept a smaller or
                 * a bigger output shape. This effectively allows us to have arbitrary padding at the right.
                 *
                 * Average pooling that excludes padding cannot use that flexibility: the divisor
                 * cuDNN applies is derived from the padding declared in the pooling descriptor, so
                 * asymmetric padding has to be materialised by the transform (and then corrected
                 * for, see below) instead of being left implicit in the output shape.
                 */
                if (has_left_padding || exclude_padding)
                {
                    /* there is padding on the left and we are forced to transform */
                    auto transformed_input_shape = input_shape;
                    for (int i = 0; i < rank; i++)
                        transformed_input_shape[i] += padding_left[i] + padding_right[i];

                    transformedInput.resize(std::begin(transformed_input_shape), std::end(transformed_input_shape));
                    inputTransformer = csl::TensorTransform<T>(cudnnHandle, padding_left, padding_right);
                }
            }

            typename csl::Pooling<T>::params_type params;
            if (transformedInput.empty())
            {
                /* no transform => use original input shape */
                params.input_shape.assign(std::begin(input_shape), std::end(input_shape));
            }
            else
            {
                /* the pooling operation will be seeing the transformed input */
                auto transformed_input_shape = transformedInput.shape_as_vector();
                params.input_shape.assign(std::begin(transformed_input_shape), std::end(transformed_input_shape));
            }

            auto output_shape = input_shape;
            for (int i = 2; i < rank; i++)
            {
                auto total_padding = common_padding[i] * 2 + padding_left[i] + padding_right[i];
                /* use the original input shape here, not params.input_shape: when the input is
                 * transformed, params.input_shape already includes padding_left/padding_right,
                 * so adding total_padding to it would count the asymmetric padding twice
                 */
                output_shape[i] = (input_shape[i] + total_padding - window_size[i - 2]) / strides[i - 2] + 1;
            }

            params.output_shape.assign(std::begin(output_shape), std::end(output_shape));
            params.window_size = window_size;
            params.padding.assign(std::begin(common_padding) + 2, std::end(common_padding));
            params.stride = strides;

            if (config.poolMode == PoolingConfiguration::PoolingMode::MAX)
            {
                params.type = csl::Pooling<T>::PoolingType::MAX;
            }
            else if (config.poolMode == PoolingConfiguration::PoolingMode::AVERAGE_INCLUDE_PADDING)
            {
                params.type = csl::Pooling<T>::PoolingType::AVERAGE_INCLUDE_PADDING;
            }
            else if (config.poolMode == PoolingConfiguration::PoolingMode::AVERAGE_EXCLUDE_PADDING)
            {
                params.type = csl::Pooling<T>::PoolingType::AVERAGE_EXCLUDE_PADDING;
            }

            pooler = csl::Pooling<T>(cudnnHandle, params);

            if (exclude_padding && !transformedInput.empty())
            {
                /* The transform materialises the asymmetric padding as zeros in the input, so
                 * cuDNN cannot tell those zeros apart from real data: with
                 * AVERAGE_EXCLUDE_PADDING it only excludes the symmetric common padding declared
                 * in the pooling descriptor, and the divisor it applies counts the materialised
                 * padding as well. The correct divisor counts only the window cells that overlap
                 * the original input. Both counts are known statically for every output
                 * position, so precompute their ratio and scale the pooled output by it.
                 *
                 * The correction depends only on the spatial position, hence the tensor holds
                 * just the spatial output shape and broadcasts over batch and channel axes.
                 */
                std::vector<std::vector<float>> axis_correction(pooling_order);
                std::vector<int> correction_shape(pooling_order);
                for (int j = 0; j < pooling_order; j++)
                {
                    const auto i = j + 2;
                    const auto in = static_cast<std::int64_t>(input_shape[i]);
                    const auto kernel = static_cast<std::int64_t>(window_size[j]);
                    const auto stride = static_cast<std::int64_t>(strides[j]);
                    const auto common = static_cast<std::int64_t>(common_padding[i]);
                    const auto left = static_cast<std::int64_t>(padding_left[i]);
                    const auto right = static_cast<std::int64_t>(padding_right[i]);

                    correction_shape[j] = static_cast<int>(output_shape[i]);
                    axis_correction[j].resize(output_shape[i]);
                    for (std::size_t idx = 0; idx < output_shape[i]; idx++)
                    {
                        /* window extent in original input coordinates */
                        const auto start = static_cast<std::int64_t>(idx) * stride - (common + left);
                        const auto valid = std::max<std::int64_t>(0,
                            std::min(start + kernel, in) - std::max<std::int64_t>(start, 0));

                        /* window extent in transformed input coordinates; this is the count
                         * cuDNN uses for this axis, as it excludes only the common padding
                         */
                        const auto start_transformed = static_cast<std::int64_t>(idx) * stride - common;
                        const auto counted = std::max<std::int64_t>(0,
                            std::min(start_transformed + kernel, in + left + right) -
                                std::max<std::int64_t>(start_transformed, 0));

                        axis_correction[j][idx] = valid > 0
                            ? static_cast<float>(counted) / static_cast<float>(valid)
                            : 1.0f;
                    }
                }

                Mat correction(static_cast<int>(correction_shape.size()), correction_shape.data(), CV_32F);
                auto* correction_data = correction.ptr<float>();
                std::vector<std::size_t> index(pooling_order, 0);
                for (std::size_t flat = 0; flat < correction.total(); flat++)
                {
                    auto remainder = flat;
                    float scale = 1.0f;
                    for (int j = static_cast<int>(pooling_order) - 1; j >= 0; j--)
                    {
                        index[j] = remainder % output_shape[j + 2];
                        remainder /= output_shape[j + 2];
                        scale *= axis_correction[j][index[j]];
                    }
                    correction_data[flat] = scale;
                }

                divisorCorrection.resize(std::begin(output_shape) + 2, std::end(output_shape));
                csl::copyMatToTensor<T>(correction, divisorCorrection, stream);
            }
        }

        void forward(
            const std::vector<cv::Ptr<BackendWrapper>>& inputs,
            const std::vector<cv::Ptr<BackendWrapper>>& outputs,
            csl::Workspace& workspace) override
        {
            CV_Assert(inputs.size() == 1 && outputs.size() == 1);

            auto input_wrapper = inputs[0].dynamicCast<wrapper_type>();
            auto input = input_wrapper->getView();

            if (!transformedInput.empty())
            {
                /* 1D pooling is promoted to 2D in the configuration (a unit axis is
                 * inserted before the last axis, see PoolingLayer::initCUDA), so the
                 * transformed tensor has one more axis than the input view. Express the
                 * input in the same axes before transforming: the cuDNN tensor descriptor
                 * for a rank-3 view is promoted to [N, C, W, 1], while the transform
                 * descriptor and the transformed tensor use [N, C, 1, W], and
                 * cudnnTransformTensorEx rejects the mismatch with CUDNN_STATUS_BAD_PARAM.
                 */
                if (input.rank() < transformedInput.rank())
                    input.unsqueeze(static_cast<int>(input.rank()) - 1);

                inputTransformer.transform(input, transformedInput);
                input = csl::TensorView<T>(transformedInput);
            }

            auto output_wrapper = outputs[0].dynamicCast<wrapper_type>();
            auto output = output_wrapper->getSpan();

            pooler.pool(input, output);

            if (!divisorCorrection.empty())
            {
                /* undo the divisor overcount from the materialised asymmetric padding;
                 * the correction broadcasts over the batch and channel axes
                 */
                kernels::eltwise_prod_2<T>(stream, output, output, csl::TensorView<T>(divisorCorrection));
            }
        }

    private:
        csl::Stream stream;
        csl::cudnn::Handle cudnnHandle;
        csl::Pooling<T> pooler;

        csl::Tensor<T> transformedInput;
        csl::TensorTransform<T> inputTransformer;

        /* per-spatial-position divisor correction for average pooling that excludes
         * asymmetric padding; empty when no correction is needed
         */
        csl::Tensor<T> divisorCorrection;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_POOLING_HPP */
