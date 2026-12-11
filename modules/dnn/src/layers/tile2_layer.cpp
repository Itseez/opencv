// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/broadcast_copy.hpp"
#endif

namespace cv
{
namespace dnn
{

static constexpr int TILE_MAX_DIMS = MatShape::MAX_DIMS;

/*
    Tile layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__Tile.html

    Opset's 1 to 13 are covered.
*/

class Tile2LayerImpl CV_FINAL : public Tile2Layer
{
public:
    Tile2LayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || this->inputs.empty() || this->outputs.empty())
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known unsupported one
            const int t = netimpl_->argData(this->inputs[0]).type;
            if (t >= 0 && !isCudaNodeType(t, false))
                return false;
            return netimpl_->argData(this->outputs[0]).shape.dims <= cuda4dnn::kernels::kMaxBroadcastRank;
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
        return make_cuda_node_with_type<cuda4dnn::BroadcastCopyOp>(preferableTarget, inputs_arr.type(0),
                                                                   std::move(context->stream));
    }
#endif

    bool isDataShuffling() const CV_OVERRIDE { return true; }

    virtual bool dynamicOutputShapes() const CV_OVERRIDE
    {
        Net::Impl* netimpl_ = getNetImpl(this);
        CV_Assert(netimpl_);
        size_t ninputs = this->inputs.size();
        CV_Assert(ninputs == 2 || ninputs == 3);
        return  !netimpl_->isConstArg(this->inputs[1]) ||
                (ninputs == 3 && !netimpl_->isConstArg(this->inputs[2]));
    }

    void getRepeats(const Mat& repeats_, const Mat& axes_, int ndims, int* repeats) const
    {
        int atype = axes_.type(), rtype = repeats_.type();
        CV_Assert(ndims <= TILE_MAX_DIMS);

        const int32_t* adata_i32 = nullptr;
        const int64_t* adata_i64 = nullptr;
        const int32_t* rdata_i32 = nullptr;
        const int64_t* rdata_i64 = nullptr;

        bool axismask[TILE_MAX_DIMS];

        CV_Assert(repeats_.dims == 1);
        CV_Assert(rtype == CV_32S || rtype == CV_64S);

        if (rtype == CV_32S)
            rdata_i32 = reinterpret_cast<const int32_t*>(repeats_.data);
        else
            rdata_i64 = reinterpret_cast<const int64_t*>(repeats_.data);

        if (!axes_.empty()) {
            CV_Assert(axes_.dims == 1);
            CV_Assert(atype == CV_32S || atype == CV_64S);
            CV_Assert(repeats_.total() == axes_.total());
            CV_Assert(axes_.total() <= (size_t)ndims);

            if (atype == CV_32S)
                adata_i32 = reinterpret_cast<const int32_t*>(axes_.data);
            else
                adata_i64 = reinterpret_cast<const int64_t*>(axes_.data);
        } else {
            CV_Assert(repeats_.total() == (size_t)ndims);
        }

        for (int i = 0; i < ndims; i++) {
            repeats[i] = 1;
            axismask[i] = false;
        }

        int nrepeats = (int)repeats_.total();
        for (int i = 0; i < nrepeats; i++) {
            int64_t a64 = adata_i32 ? static_cast<int64_t>(adata_i32[i])
                                    : adata_i64 ? adata_i64[i] : static_cast<int64_t>(i);
            if (a64 < -static_cast<int64_t>(ndims) || a64 >= static_cast<int64_t>(ndims))
                CV_Error_(Error::StsOutOfRange,
                          ("Tile2: axis is out of range [-%d, %d), got %lld",
                           ndims, ndims, (long long)a64));
            int a = normalize_axis(static_cast<int>(a64), ndims);
            if (axismask[a]) {
                CV_Error_(Error::StsBadArg, ("duplicate axis %d in Tile", a));
            }
            axismask[a] = true;
            int64_t r64 = rdata_i32 ? static_cast<int64_t>(rdata_i32[i])
                                    : rdata_i64 ? rdata_i64[i] : int64_t{1};
            if (r64 < 0)
                CV_Error_(Error::StsOutOfRange,
                          ("Tile2: repeat count must be non-negative, got %lld", (long long)r64));
            if (r64 > static_cast<int64_t>(std::numeric_limits<int>::max()))
                CV_Error_(Error::StsOutOfRange,
                          ("Tile2: repeat count exceeds INT_MAX, got %lld", (long long)r64));
            repeats[a] = static_cast<int>(r64);
        }
    }

    MatShape getOutShape(const MatShape& inpshape, const int* repeats) const
    {
        MatShape outshape = inpshape;
        for (int i = 0; i < outshape.dims; i++) {
            const int r = repeats[i];
            if (r > 0)
                CV_CheckLE(outshape[i], std::numeric_limits<int>::max() / r,
                           "Tile2: output dimension exceeds INT_MAX");
            outshape[i] *= r;
        }
        return outshape;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs,
                         const int,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        size_t ninputs = inputs.size();
        CV_Assert(ninputs == (size_t)2 || ninputs == (size_t)3);
        Net::Impl* netimpl_ = getNetImpl(this);

        int repeats[TILE_MAX_DIMS];

        Mat repeatsTensor = netimpl_->argTensor(this->inputs[1]);
        Mat axesTensor;
        if (ninputs > 2)
            axesTensor = netimpl_->argTensor(this->inputs[2]);
        // dynamic repeats/axes are readable once their values are on the host (CUDA downloads them first)
        CV_Assert(!dynamicOutputShapes() || (!repeatsTensor.empty() && (ninputs < 3 || !axesTensor.empty())));

        int ndims = inputs[0].dims;
        getRepeats(repeatsTensor, axesTensor, ndims, repeats);

        outputs.assign(1, getOutShape(inputs[0], repeats));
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
        CV_Assert(ninputs == (size_t)2 || ninputs == (size_t)3);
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
        CV_Assert(ninputs == 2 || ninputs == 3);

        Mat inp = inputs_arr.getMat(0);
        Mat repeatsTensor = inputs_arr.getMat(1);
        Mat axesTensor;
        int repeats[TILE_MAX_DIMS];
        int inptype = inp.type();
        int ndims = inp.dims;

        if (ninputs > 2)
            axesTensor = inputs_arr.getMat(2);

        getRepeats(repeatsTensor, axesTensor, ndims, repeats);
        MatShape outshape = getOutShape(inp.shape(), repeats);

        auto kind = outputs_arr.kind();
        if (kind == _InputArray::STD_VECTOR_MAT) {
            std::vector<Mat>& outs = outputs_arr.getMatVecRef();
            outs.resize(1);
            outs[0].fit(outshape, inptype);
            cv::repeat(inp, std::vector<int>(repeats, repeats + ndims), outs[0]);
        } else if (kind == _InputArray::STD_VECTOR_UMAT) {
            std::vector<UMat>& outs = outputs_arr.getUMatVecRef();
            outs.resize(1);
            outs[0].fit(outshape, inptype);
            Mat temp(outshape, inptype);
            cv::repeat(inp, std::vector<int>(repeats, repeats + ndims), temp);
            temp.copyTo(outs[0]);
        } else {
            CV_Error(Error::StsNotImplemented, "");
        }
    }
};

Ptr<Tile2Layer> Tile2Layer::create(const LayerParams& params)
{
    return Ptr<Tile2Layer>(new Tile2LayerImpl(params));
}

}
}
