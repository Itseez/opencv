// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/reshape.hpp"
#endif
//#include "../op_inf_engine.hpp"
//#include "../ie_ngraph.hpp"
//#include "../op_webnn.hpp"
//#include "../op_timvx.hpp"
//#include "../op_cann.hpp"

//#include <opencv2/dnn/shape_utils.hpp>

namespace cv
{
namespace dnn
{

/*
    Unsqueeze layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__Unsqueeze.html

    Opset's 1 to 23 are covered.

    See description in reshape2_layer.cpp
    for more some common implementation details.
*/
class UnsqueezeLayerImpl CV_FINAL : public UnsqueezeLayer
{
    int legacyBroadcastAxis;

public:
    UnsqueezeLayerImpl(const LayerParams& params)
    {
        legacyBroadcastAxis = params.get<int>("legacy_broadcast_axis", -1);
        setParamsFrom(params);
        axes = params.getVector<int>("axes");
    }

    virtual bool dynamicOutputShapes() const CV_OVERRIDE
    {
        Net::Impl* netimpl_ = getNetImpl(this);
        return legacyBroadcastAxis < 0 && inputs.size() == 2 && !netimpl_->isConstArg(inputs[1]);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || inputs.empty())
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known unsupported one
            const int t = netimpl_->argData(inputs[0]).type;
            return t < 0 || isCudaNodeType(t);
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
        if (inputs_arr.depth(0) == CV_Bool)
            return make_cuda_node_bool<cuda4dnn::ReshapeOp>(std::move(context->stream));
        return make_cuda_node_with_type<cuda4dnn::ReshapeOp>(preferableTarget, inputs_arr.type(0),
                                                             std::move(context->stream));
    }
#endif

    virtual bool alwaysSupportInplace() const CV_OVERRIDE { return true; }

    MatShape getOutShape(const MatShape& inpShape, const std::vector<int>& axes_) const
    {
        return inpShape.unsqueeze(axes_);
    }

    // The second operand supplies the target rank, including for intermediate tensors.
    MatShape legacyBroadcastShape(const MatShape& rhs, const MatShape& lhs) const
    {
        if (rhs.total() == 1)
            return MatShape::scalar();
        CV_CheckLE(rhs.dims, lhs.dims, "Legacy broadcast operand rank");
        CV_CheckLE(legacyBroadcastAxis, lhs.dims - rhs.dims, "Legacy broadcast axis");
        std::vector<int> inserted;
        for (int d = 0; d < lhs.dims; ++d)
            if (d < legacyBroadcastAxis || d >= legacyBroadcastAxis + rhs.dims)
                inserted.push_back(d);
        return inserted.empty() ? rhs : rhs.unsqueeze(inserted);
    }

    bool isDataShuffling() const CV_OVERRIDE { return true; }

    bool getMemoryShapes(const std::vector<MatShape> &inputs,
                         const int,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_Assert((inputs.size() == 1 && !axes.empty()) ||
                  (inputs.size() == 2 && axes.empty()));
        if (legacyBroadcastAxis >= 0)
        {
            CV_Assert(inputs.size() == 2);
            outputs.assign(1, legacyBroadcastShape(inputs[0], inputs[1]));
            internals.clear();
            return true;
        }
        MatShape outShape;
        std::vector<int> tempAxes;
        const std::vector<int>* axes_ = &axes;

        if (inputs.size() == 2)
        {
            Net::Impl* netimpl_ = getNetImpl(this);
            Mat axesTensor = netimpl_->argTensor(this->inputs[1]);
            tensorToIntVec(axesTensor, tempAxes);
            axes_ = &tempAxes;
        }
        outputs.assign(1, getOutShape(inputs[0], *axes_));
        internals.clear();
        return true;
    }

    void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        size_t ninputs = inputs.size();
        CV_Assert(ninputs == 1 || ninputs == 2);
        outputs.assign(requiredOutputs, inputs[0]);
        CV_Assert(requiredInternals == 0);
        internals.clear();
    }

    void finalize(InputArrayOfArrays, OutputArrayOfArrays outputs_arr) CV_OVERRIDE
    {
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        Size size = inputs_arr.size();
        int ninputs = size.area();
        CV_Assert((ninputs == 1 && !axes.empty()) ||
                  (ninputs == 2 && axes.empty()));

        MatShape inpShape = inputs_arr.shape(0);
        if (legacyBroadcastAxis >= 0)
        {
            CV_Assert(ninputs == 2);
            reshapeAndCopyFirst(inputs_arr, outputs_arr, legacyBroadcastShape(inpShape, inputs_arr.shape(1)));
            return;
        }
        std::vector<int> tempAxes;
        const std::vector<int>* axes_ = &axes;

        if (ninputs == 2)
        {
            CV_Assert(axes.empty()); // if we have a dedicated 'axes' input,
                                     // we should not have 'axes' attribute at the same time
            Mat axesTensor = inputs_arr.getMat(1);
            tensorToIntVec(axesTensor, tempAxes);
            axes_ = &tempAxes;
        }
        MatShape outShape = getOutShape(inpShape, *axes_);
        reshapeAndCopyFirst(inputs_arr, outputs_arr, outShape);
    }
};

Ptr<UnsqueezeLayer> UnsqueezeLayer::create(const LayerParams& params)
{
    return Ptr<UnsqueezeLayer>(new UnsqueezeLayerImpl(params));
}

}
}
