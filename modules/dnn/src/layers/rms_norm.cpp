// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "cpu_kernels/fast_norm.hpp"

namespace cv { namespace dnn {

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#LayerNormalization
class RMSNormLayerImpl CV_FINAL : public RMSNormLayer
{
#ifdef HAVE_OPENCL
    UMat weight_umat, bias_umat;
#endif

public:
    int axis0;

    RMSNormLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);

        // standard attr
        axis = params.get<int>("axis", -1);
        epsilon = params.get<float>("epsilon", 1e-5);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        const int n_inputs = inputs.size();
        CV_Check(n_inputs, n_inputs == 2, "RMSNorm: require two (x, scale) inputs");

        const MatShape& x = inputs[0];
        const MatShape& scale = inputs[1];
        normalize_axis(axis, static_cast<int>(x.size()));
        CV_CheckLE(scale.size(), x.size(), "RMSNorm: scale rank exceeds input rank");
        const size_t offset = x.size() - scale.size();
        for (size_t i = 0; i < scale.size(); ++i)
            CV_Check(scale[i], scale[i] == 1 || scale[i] == x[offset + i],
                     "RMSNorm: scale must broadcast to input");

        outputs.assign(1, inputs[0]);
        return true;
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        if (inputs_arr.depth() == CV_16F)
        {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        const auto &input = inputs[0];
        const auto &scale = inputs[1];
        auto &output = outputs[0];

        const int normalizedAxis = normalize_axis(axis, input.dims);
        const MatShape xShape = shape(input);
        const MatShape scaleShape = shape(scale);
        const size_t offset = xShape.size() - scaleShape.size();
        const int prefixDims = std::max(0, normalizedAxis - (int)offset);
        const bool perGroup = total(scaleShape, 0, prefixDims) > 1;
        const MatShape target(xShape.begin() + (perGroup ? 0 : normalizedAxis), xShape.end());
        Mat weights = scale;
        if (weights.total() != total(target))
        {
            // Strip leading singleton axes before broadcasting to the normalized suffix.
            Mat compact = scale;
            if (!perGroup && prefixDims > 0)
                compact = scale.reshape(1, (int)scaleShape.size() - prefixDims, scaleShape.data() + prefixDims);
            Mat expanded;
            cv::broadcast(compact, target, expanded);
            weights = expanded;
        }
        fastNorm(input, weights, output, epsilon, static_cast<size_t>(normalizedAxis), false, perGroup);
    }
private:
    int axis;
    float epsilon;
};

Ptr<RMSNormLayer> RMSNormLayer::create(const LayerParams& params)
{
    return makePtr<RMSNormLayerImpl>(params);
}

}} // cv::dnn
