// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/cum_scan.hpp"
#endif

#include <opencv2/dnn/shape_utils.hpp>

namespace cv {
namespace dnn {

/*
    Implementation of CumProd, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__CumProd.html

    Opset 26 is covered.
*/
class CumProdLayerImpl CV_FINAL : public CumProdLayer
{
public:
    CumProdLayerImpl(const LayerParams& params)
    {
        axis_raw = params.get<int>("axis", 0);
        exclusive_raw = params.get<int>("exclusive", 0);
        reverse_raw = params.get<int>("reverse", 0);
        setParamsFrom(params);
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || this->inputs.empty())
                return false;
            // the axis is baked into the node, so it must be a constant
            if (this->inputs.size() > 1 && !netimpl_->isConstArg(this->inputs[1]))
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known unsupported one
            const int t = netimpl_->argData(this->inputs[0]).type;
            return t < 0 || t == CV_32F || t == CV_16F || t == CV_32S || t == CV_64S;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV;
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays inputs_arr,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        int axis = axis_raw;
        if (this->inputs.size() > 1) {
            Net::Impl* netimpl_ = getNetImpl(this);
            CV_Assert(netimpl_ && netimpl_->isConstArg(this->inputs[1]));
            std::vector<int> av;
            tensorToIntVec(netimpl_->argTensor(this->inputs[1]), av);
            CV_Assert(av.size() == 1);
            axis = av[0];
        }
        return make_cuda_node_with_type<cuda4dnn::CumScanOp>(preferableTarget, inputs_arr.type(0),
                                                             std::move(context->stream), axis, true,
                                                             exclusive_raw == 1, reverse_raw == 1);
    }
#endif

    bool getMemoryShapes(const std::vector<MatShape>& inputs, const int,
                         std::vector<MatShape>& outputs, std::vector<MatShape>&) const CV_OVERRIDE
    {
        outputs.assign(1, inputs[0]);
        return false;
    }

    void getTypes(const std::vector<MatType>& inputs, const int, const int,
                  std::vector<MatType>& outputs, std::vector<MatType>&) const CV_OVERRIDE
    {
        CV_CheckType(inputs[0], inputs[0] == CV_32F || inputs[0] == CV_64F ||
                     inputs[0] == CV_32S || inputs[0] == CV_64S ||
                     inputs[0] == CV_32U || inputs[0] == CV_64U || inputs[0] == CV_16F, "");
        outputs.assign(1, inputs[0]);
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        if (inputs_arr.depth() == CV_16F)
        {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }
        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        CV_CheckTypeEQ(inputs[0].depth(), outputs[0].depth(), "");

        switch (inputs[0].depth())
        {
            case CV_32F: forwardImpl<float>(inputs, outputs); break;
            case CV_32S: forwardImpl<int32_t>(inputs, outputs); break;
            case CV_64S: forwardImpl<int64_t>(inputs, outputs); break;
            case CV_64F: forwardImpl<double>(inputs, outputs); break;
            case CV_32U: forwardImpl<uint32_t>(inputs, outputs); break;
            case CV_64U: forwardImpl<uint64_t>(inputs, outputs); break;
            default: CV_Error(Error::BadDepth, "");
        }
    }

    template <typename T>
    void forwardImpl(const std::vector<Mat>& inputs, std::vector<Mat>& outputs)
    {
        const Mat& src_mat = inputs[0];
        const T* src_ptr = src_mat.ptr<T>();

        int axis = inputs.size() > 1 ? parseAxis(inputs[1]) : axis_raw;
        axis = normalize_axis(axis, src_mat.dims);

        // An empty input (e.g. an axis of length 0) has nothing to scan; the output is already empty.
        if (src_mat.empty())
            return;

        Mat& dst_mat = outputs[0];
        T* dst_ptr = dst_mat.ptr<T>();

        const bool exclusive = exclusive_raw == 1;
        const bool reverse = reverse_raw == 1;

        // View data as [outer_size, target_size, inner_size] around the scan axis.
        const size_t outer_size = src_mat.total(0, axis);
        const size_t target_size = src_mat.size[axis];
        const size_t inner_size = src_mat.total(axis + 1);
        const size_t outer_step_length = target_size * inner_size;

        const int target_start = reverse ? (int)target_size - 1 : 0;
        const int target_stop = reverse ? -1 : (int)target_size;
        const int target_delta = reverse ? -1 : 1;
        const int target_step = target_delta * (int)inner_size;
        const int exclusive_delta = exclusive ? target_step : 0;

        // Each outer slice holds independent scans, so parallelize over it.
        parallel_for_(Range(0, (int)outer_size), [&](const Range& range)
        {
            for (int outer_idx = range.start; outer_idx < range.end; outer_idx++)
            {
                const size_t target_offset = (size_t)outer_idx * outer_step_length;

                // First element: multiplicative identity when exclusive, else the source value.
                size_t first_inner_offset = target_offset + (size_t)target_start * inner_size;
                if (exclusive)
                    for (size_t inner_idx = 0; inner_idx < inner_size; inner_idx++)
                        dst_ptr[first_inner_offset + inner_idx] = (T)1;
                else
                    for (size_t inner_idx = 0; inner_idx < inner_size; inner_idx++)
                        dst_ptr[first_inner_offset + inner_idx] = src_ptr[first_inner_offset + inner_idx];

                for (int target_idx = target_start + target_delta; target_idx != target_stop; target_idx += target_delta)
                {
                    const size_t inner_offset = target_offset + (size_t)target_idx * inner_size;
                    for (size_t inner_idx = 0; inner_idx < inner_size; inner_idx++)
                    {
                        dst_ptr[inner_offset + inner_idx] = dst_ptr[inner_offset - target_step + inner_idx] *
                            src_ptr[inner_offset - exclusive_delta + inner_idx];
                    }
                }
            }
        });
    }

    int64 getFLOPS(const std::vector<MatShape>& inputs, const std::vector<MatShape>&) const CV_OVERRIDE
    {
        return (int64)total(inputs[0]);  // one multiply per element
    }

    int parseAxis(const Mat& axis_mat)
    {
        CV_CheckEQ(axis_mat.total(), 1u, "Axis tensor should contain single value");
        if (axis_mat.type() == CV_32SC1)
            return axis_mat.at<int32_t>(0);
        Mat axis_mat_int;
        axis_mat.convertTo(axis_mat_int, CV_32SC1);
        return axis_mat_int.at<int32_t>(0);
    }

    int axis_raw;
    int exclusive_raw;
    int reverse_raw;
};

Ptr<CumProdLayer> CumProdLayer::create(const LayerParams& params)
{
    return makePtr<CumProdLayerImpl>(params);
}

}} // namespace cv::dnn
