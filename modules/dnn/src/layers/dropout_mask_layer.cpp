// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "layers_common.hpp"

namespace cv {
namespace dnn {

/*
    Dropout layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__Dropout.html

    Inputs: data, optional ratio (default 0.5), optional training_mode (default false).
    Outputs: output, optional mask.

    In eval mode the input is passed through and the mask is all-true. In training mode
    each element is kept when a uniform [0, 1) draw is >= ratio, and kept elements are
    scaled by 1 / (1 - ratio). The draws come from RNG_MT19937 seeded with the `seed`
    attribute, which gives the same sequence as numpy's np.random.seed(seed) followed by
    np.random.uniform, used by the ONNX reference implementation.
*/
class DropoutMaskLayerImpl CV_FINAL : public DropoutMaskLayer
{
public:
    DropoutMaskLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        hasSeed = params.has("seed");
        seed = hasSeed ? (unsigned)params.get<int64>("seed") : 0u;
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs,
                         const int requiredOutputs,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>& internals) const CV_OVERRIDE
    {
        CV_Assert(!inputs.empty() && requiredOutputs >= 1);
        outputs.assign(requiredOutputs, inputs[0]);
        internals.clear();
        return true;
    }

    void getTypes(const std::vector<MatType>& inputs,
                  const int requiredOutputs,
                  const int /*requiredInternals*/,
                  std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_Assert(!inputs.empty() && requiredOutputs >= 1);
        outputs.assign(requiredOutputs, MatType(CV_Bool));
        outputs[0] = inputs[0];
        internals.clear();
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays /*internals_arr*/) CV_OVERRIDE
    {
        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        CV_Assert(!inputs.empty() && !outputs.empty());
        const Mat& x = inputs[0];
        Mat* mask = outputs.size() > 1 ? &outputs[1] : nullptr;

        // ONNX allows a float16, float, double or bfloat16 ratio. Keep it in double: a valid double ratio
        // just below 1, such as 1 - 2^-30, would round to 1 in float.
        double ratio = 0.5;
        if (inputs.size() > 1 && !inputs[1].empty())
        {
            Mat r;
            inputs[1].convertTo(r, CV_64F);
            ratio = r.ptr<double>()[0];
        }
        bool training = false;
        if (inputs.size() > 2 && !inputs[2].empty())
        {
            CV_CheckTypeEQ(inputs[2].type(), CV_Bool, "Dropout: training_mode must be a bool tensor");
            training = inputs[2].ptr<uchar>()[0] != 0;
        }

        if (!training || ratio == 0.0)
        {
            if (outputs[0].data != x.data)
                x.copyTo(outputs[0]);
            if (mask)
                mask->setTo(true);
            return;
        }

        CV_CheckGE(ratio, 0.0, "Dropout: ratio must be in [0, 1)");
        CV_CheckLT(ratio, 1.0, "Dropout: ratio must be in [0, 1)");
        CV_Assert(x.isContinuous() && outputs[0].isContinuous());

        RNG_MT19937 rng(hasSeed ? seed : (unsigned)theRNG());
        switch (x.depth())
        {
        case CV_32F: dropout<float>(x, outputs[0], mask, ratio, rng); break;
        case CV_64F: dropout<double>(x, outputs[0], mask, ratio, rng); break;
        case CV_16F: dropout<hfloat>(x, outputs[0], mask, ratio, rng); break;
        case CV_16BF: dropout<bfloat>(x, outputs[0], mask, ratio, rng); break;
        default:
            CV_Error(Error::StsNotImplemented, "Dropout: training mode supports only floating-point data");
        }
    }

private:
    template<typename T>
    static void dropout(const Mat& x, Mat& y, Mat* mask, double ratio, RNG_MT19937& rng)
    {
        const double scale = 1.0 / (1.0 - ratio);
        const T* src = x.ptr<T>();
        T* dst = y.ptr<T>();
        uchar* m = mask ? mask->ptr<uchar>() : nullptr;
        const size_t total = x.total();
        for (size_t i = 0; i < total; ++i)
        {
            // Draw in element order, as np.random.uniform(0, 1, x.shape) does.
            const bool keep = (double)rng >= ratio;
            dst[i] = keep ? saturate_cast<T>(static_cast<double>(src[i]) * scale) : T(0.f);
            if (m)
                m[i] = keep;
        }
    }

    bool hasSeed;
    unsigned seed;
};

Ptr<DropoutMaskLayer> DropoutMaskLayer::create(const LayerParams& params)
{
    return Ptr<DropoutMaskLayer>(new DropoutMaskLayerImpl(params));
}

}}
