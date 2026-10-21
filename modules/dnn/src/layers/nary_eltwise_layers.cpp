// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"

#include "../net_impl.hpp"
#include "../adjacency_graph.hpp"
#include "layers_common.hpp"
#include "../op_cuda.hpp"
#include "../op_cann.hpp"
#include "../ie_ngraph.hpp"
#include "../op_vkcom.hpp"

#include <opencv2/dnn/shape_utils.hpp>
#include "opencv2/core/hal/intrin.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>

#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/eltwise.hpp"
#include "../cuda4dnn/primitives/logical.hpp"
using namespace cv::dnn::cuda4dnn;
#endif

namespace cv
{
namespace dnn
{

namespace {
// ONNX Mod with fmod=0: the remainder takes the sign of the divisor (Python/NumPy "%").
template<typename T>
static inline typename std::enable_if<std::is_integral<T>::value, T>::type _mod(T x, T y) {
    // min % -1 overflows (and traps on x86); the remainder is 0 for any x.
    if (std::is_signed<T>::value && y == static_cast<T>(-1))
        return T(0);
    T res = static_cast<T>(x % y);
    if ((res < 0 && y > 0) || (res > 0 && y < 0)) {
        res = static_cast<T>(res + y);
    }
    return res;
}

template<typename T>
static inline typename std::enable_if<!std::is_integral<T>::value, T>::type _mod(T x, T y) {
    T res = static_cast<T>(std::fmod((double)x, (double)y));
    if (res != T(0) && ((res < T(0)) != (y < T(0)))) {
        res = static_cast<T>(res + y);
    }
    return res;
}

}

class NaryEltwiseHelper CV_FINAL
{
public:
    int ninputs;
    int narrays;
    int max_ndims;
    std::vector<int> all_ndims;
    std::vector<std::vector<int>> orig_shapes;
    std::vector<std::vector<size_t>> orig_steps;
    std::vector<std::vector<int>> shapes;
    std::vector<std::vector<size_t>> steps;
    std::vector<size_t> elemsize;

    NaryEltwiseHelper() {}

    void init(const std::vector<Mat>& inputs, const std::vector<Mat>& outputs)
    {
        narrays = 0;
        max_ndims = 0;
        all_ndims.clear();
        orig_shapes.clear();
        orig_steps.clear();
        shapes.clear();
        steps.clear();
        elemsize.clear();

        ninputs = inputs.size();
        narrays = ninputs + 1;

        // collect ndims
        std::vector<int> v_inp_dims;
        std::transform(inputs.begin(), inputs.end(), std::back_inserter(v_inp_dims), [] (const Mat& m) { return m.dims; });
        const int* inp_ndims = v_inp_dims.data();
        int out_ndims = outputs[0].dims;

        // find max ndims for broadcasting
        int i;
        max_ndims = out_ndims > 2 ? out_ndims : 2;
        for(i = 0; i < ninputs; i++)
            max_ndims = max_ndims > inp_ndims[i] ? max_ndims : inp_ndims[i];

        shapes = std::vector<std::vector<int>>(narrays, std::vector<int>(max_ndims, 0));
        steps = std::vector<std::vector<size_t>>(narrays, std::vector<size_t>(max_ndims, 0));

        for(i = 0; i <= ninputs; i++) {
            all_ndims.push_back(i == 0 ? out_ndims : inp_ndims[i-1]);
            std::vector<int> _size;
            std::vector<size_t> _step;
            if (!i) {
                std::transform(outputs[0].size.p, outputs[0].size.p + outputs[0].dims, std::back_inserter(_size), [](int s) { return s; });
                std::transform(outputs[0].step.p, outputs[0].step.p + outputs[0].dims, std::back_inserter(_step), [](size_t s) { return s; });
            }
            else {
                std::transform(inputs[i-1].size.p, inputs[i-1].size.p + inputs[i-1].dims, std::back_inserter(_size), [](int s) { return s; });
                std::transform(inputs[i-1].step.p, inputs[i-1].step.p + inputs[i-1].dims, std::back_inserter(_step), [](size_t s) { return s; });
            }
            orig_shapes.push_back(_size);
            orig_steps.push_back(_step);

            int esz = i == 0 ? outputs[0].elemSize() : inputs[i - 1].elemSize();
            elemsize.push_back(esz);
        }
    }

    bool prepare_for_broadcast_op()
    {
        int i, j, k;

        // step 1.
        // * make all inputs and the output max_ndims-dimensional.
        // ** prepend dimension 1 to the mat of less dims
        // * compute proper step's
        for (i = this->max_ndims-1; i >= 0; i--) {
            for (k = 0; k < this->narrays; k++) {
                j = this->all_ndims[k] - (this->max_ndims - i);
                int sz_i = j >= 0 ? this->orig_shapes[k][j] : 1;
                size_t st_i = j >= 0 && this->orig_steps[k][j] > 0 ? this->orig_steps[k][j] :
                    i == this->max_ndims-1 ? elemsize[k] : this->steps[k][i+1]*this->shapes[k][i+1];
                assert(st_i % elemsize[k] == 0);
                this->shapes[k][i] = sz_i;
                this->steps[k][i] = st_i;
            }
        }

        // step 3. Let's do the flattening first,
        // since we'd need proper values of steps to check continuity.
        // this loop is probably the most tricky part
        // in the whole implementation of broadcasting.
        j = this->max_ndims > 0 ? this->max_ndims-1 : 0;
        for (i = j - 1; i >= 0; i--) {
            bool all_contiguous = true, all_scalars = true, all_consistent = true;
            for(k = 0; k < this->narrays; k++) {
                size_t st = this->steps[k][j]*this->shapes[k][j];
                bool prev_scalar = this->shapes[k][j] == 1;
                bool scalar = this->shapes[k][i] == 1;
                all_contiguous = all_contiguous && (st == this->steps[k][i]);
                all_scalars = all_scalars && scalar;
                all_consistent = all_consistent && (scalar == prev_scalar);
            }
            if (all_contiguous && (all_consistent || all_scalars)) {
                for(k = 0; k < this->narrays; k++)
                    this->shapes[k][j] *= this->shapes[k][i];
            } else {
                j--;
                if (i < j) {
                    for(k = 0; k < this->narrays; k++) {
                        this->shapes[k][j] = this->shapes[k][i];
                        this->steps[k][j] = this->steps[k][i];
                    }
                }
            }
        }

        // step 2. Set some step's to 0's.
        for (i = this->max_ndims-1; i >= j; i--) {
            for (k = 0; k < this->narrays; k++)
                this->steps[k][i] = this->shapes[k][i] == 1 ? 0 : this->steps[k][i];
        }
        if (this->max_ndims == 0)
            i = 0;
        for (; i >= 0; i--) {
            for (k = 0; k < this->narrays; k++) {
                this->steps[k][i] = 0;
                this->shapes[k][i] = 1;
            }
        }
        return true;
    }
};

class NaryEltwiseLayerImpl CV_FINAL : public NaryEltwiseLayer
{
    NaryEltwiseHelper helper;
    bool computeInNCHW = false;
public:
    std::string operation;

    static bool unfoldOp(const Layer* self, LayerMath& r, const ConstOperand& side)
    {
        return static_cast<const NaryEltwiseLayerImpl*>(self)->unfoldMath(r, side);
    }

    bool unfoldMath(LayerMath& r, const ConstOperand& side) const
    {
        if (side.count != 1) return false;
        if (inputs.size() != 2) return false;
        if (op == OPERATION::SUB && !side.flowIsFirstInput) return false;

        FusionEltwiseOp o;
        switch (op) {
        case OPERATION::ADD:
        case OPERATION::SUM:  o = FusionEltwiseOp::ADD; break;
        case OPERATION::SUB:  o = FusionEltwiseOp::SUB; break;
        case OPERATION::PROD: o = FusionEltwiseOp::MUL; break;
        case OPERATION::MAX:  o = FusionEltwiseOp::MAX; break;
        case OPERATION::MIN:  o = FusionEltwiseOp::MIN; break;
        default: return false;
        }

        const FusionConst& k = side.at(0);
        if (k.isTensor()) {
            // Only a plain sum is order-independent enough for the host to place freely.
            if (o != FusionEltwiseOp::ADD)
                return false;
            r.binary(o, LayerMath::INPUT_VALUE, r.tensorOperand(k.tensorId));
            return true;
        }

        if (o == FusionEltwiseOp::MAX && !k.isBuffer() && k.value == 0.f)
            r.setKernel(cv::dnn::getActivationFunc(ACTIV_RELU), { 0.f });

        const int operand = k.isBuffer() ? r.perChannelConstant(k.bufferId)
                                         : r.constant(k.value);
        r.binary(o, LayerMath::INPUT_VALUE, operand);
        return true;
    }

    NaryEltwiseLayerImpl(const LayerParams& params)
    {
        registerFusionOpsOnce<NaryEltwiseLayerImpl>({ &NaryEltwiseLayerImpl::unfoldOp, nullptr });
        setParamsFrom(params);
        operation = toLowerCase(params.get<String>("operation", "sum"));

        if (operation == "equal")
            op = OPERATION::EQUAL;
        else if (operation == "not_equal")
            op = OPERATION::NOT_EQUAL;
        else if (operation == "greater")
            op = OPERATION::GREATER;
        else if (operation == "greaterorequal")
            op = OPERATION::GREATER_EQUAL;
        else if (operation == "less")
            op = OPERATION::LESS;
        else if (operation == "lessorequal")
            op = OPERATION::LESS_EQUAL;
        else if (operation == "pow")
            op = OPERATION::POW;
        else if (operation == "bitshift")
            op = OPERATION::BITSHIFT;
        else if (operation == "max")
            op = OPERATION::MAX;
        else if (operation == "mean")
            op = OPERATION::MEAN;
        else if (operation == "min")
            op = OPERATION::MIN;
        else if (operation == "mod")
            op = OPERATION::MOD;
        else if (operation == "fmod")
            op = OPERATION::FMOD;
        else if (operation == "mul")
            op = OPERATION::PROD;
        else if (operation == "sub")
            op = OPERATION::SUB;
        else if (operation == "sum")
            op = OPERATION::SUM;
        else if (operation == "add")
            op = OPERATION::ADD;
        else if (operation == "div")
            op = OPERATION::DIV;
        else if (operation == "and")
            op = OPERATION::AND;
        else if (operation == "or")
            op = OPERATION::OR;
        else if (operation == "xor")
            op = OPERATION::XOR;
        else if (operation == "where")
            op = OPERATION::WHERE;
        else if (operation == "bitwise_and")
            op = OPERATION::BITWISE_AND;
        else if (operation == "bitwise_or")
            op = OPERATION::BITWISE_OR;
        else if (operation == "bitwise_xor")
            op = OPERATION::BITWISE_XOR;
        else if (operation == "prelu")
            op = OPERATION::PRELU;
        else
            CV_Error(cv::Error::StsBadArg, "Unknown operation type \"" + operation + "\"");
    }

    virtual std::ostream& dumpAttrs(std::ostream& strm, int indent) const CV_OVERRIDE
    {
        prindent(strm, indent);
        strm << "operation: \"" << operation << "\",\n";
        return strm;
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CANN
        if (backendId == DNN_BACKEND_CANN)
            return op == OPERATION::ADD || op == OPERATION::PROD || op == OPERATION::SUB ||
                   op == OPERATION::DIV || op == OPERATION::MAX  || op == OPERATION::MIN ||
                   op == OPERATION::MOD || op == OPERATION::FMOD || op == OPERATION::POW;
#endif
        if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
            return (op == OPERATION::ADD ||
                    op == OPERATION::PROD ||
                    op == OPERATION::EQUAL ||
                    op == OPERATION::GREATER ||
                    op == OPERATION::GREATER_EQUAL ||
                    op == OPERATION::LESS ||
                    op == OPERATION::LESS_EQUAL ||
                    op == OPERATION::AND ||
                    op == OPERATION::OR ||
                    op == OPERATION::XOR ||
                    op == OPERATION::WHERE ||
                    op == OPERATION::MOD ||
                    op == OPERATION::FMOD
            );

#ifdef HAVE_VULKAN
        if (backendId == DNN_BACKEND_VKCOM)
            return op == OPERATION::ADD || op == OPERATION::PROD || op == OPERATION::SUB ||
                   op == OPERATION::DIV;
#endif

#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            if (op == OPERATION::EQUAL || op == OPERATION::GREATER || op == OPERATION::GREATER_EQUAL ||
                op == OPERATION::LESS || op == OPERATION::LESS_EQUAL || op == OPERATION::AND ||
                op == OPERATION::OR || op == OPERATION::XOR || op == OPERATION::WHERE) {
                Net::Impl* netimpl_ = getNetImpl(this);
                if (!netimpl_)
                    return false;
                std::vector<int> types;
                for (const Arg& a : inputs)
                    types.push_back(netimpl_->argData(a).type);
                // an intermediate arg has no type until the first forward; refuse only known mismatches
                auto isCudaType = [](int t) { return t < 0 || isCudaNodeType(t); };
                auto isBool = [](int t) { return t < 0 || t == CV_Bool; };
                auto sameType = [](int a, int b) { return a < 0 || b < 0 || a == b; };
                if (op == OPERATION::WHERE)
                    return types.size() == 3 && isBool(types[0]) && sameType(types[1], types[2]) &&
                           isCudaType(types[1]) && isCudaType(types[2]);
                if (types.size() != 2 || !sameType(types[0], types[1]))
                    return false;
                if (op == OPERATION::AND || op == OPERATION::OR || op == OPERATION::XOR)
                    return isBool(types[0]) && isBool(types[1]);
                return isCudaType(types[0]) && isCudaType(types[1]);
            }
            if (op == OPERATION::BITWISE_AND || op == OPERATION::BITWISE_OR || op == OPERATION::BITWISE_XOR ||
                op == OPERATION::PRELU || op == OPERATION::MEAN) {
                // EltwiseOp reads every input as one element type
                Net::Impl* netimpl_ = getNetImpl(this);
                if (!netimpl_ || inputs.size() < 2 || (op != OPERATION::MEAN && inputs.size() != 2))
                    return false;
                int t0 = -1;
                for (const Arg& a : inputs) {
                    const int t = netimpl_->argData(a).type;
                    if (t < 0)
                        continue;
                    if (t0 >= 0 && t != t0)
                        return false;
                    t0 = t;
                }
                if (t0 < 0)
                    return true;
                if (op == OPERATION::MEAN)
                    return t0 == CV_32F || t0 == CV_16F;  // integer 1/n weights would truncate to 0
                const bool isInt = t0 == CV_8S || t0 == CV_8U || t0 == CV_32S || t0 == CV_64S;
                if (op == OPERATION::PRELU)
                    return isInt || t0 == CV_32F || t0 == CV_16F;
                return isInt;
            }
            if (op == OPERATION::POW) {
                // EltwiseOp reads base and exponent as one float type
                Net::Impl* netimpl_ = getNetImpl(this);
                if (!netimpl_ || inputs.size() != 2)
                    return false;
                const int tb = netimpl_->argData(inputs[0]).type, te = netimpl_->argData(inputs[1]).type;
                auto isFloat = [](int t) { return t < 0 || t == CV_32F || t == CV_16F; };
                return isFloat(tb) && isFloat(te) && (tb < 0 || te < 0 || tb == te);
            }
            return op == OPERATION::MAX  || op == OPERATION::MIN  || op == OPERATION::SUM ||
                   op == OPERATION::PROD || op == OPERATION::DIV  || op == OPERATION::ADD ||
                   op == OPERATION::SUB  || op == OPERATION::MOD || op == OPERATION::FMOD;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV;
    }

    // [TODO] move it to MatShape
    static MatShape findCommonShape(const std::vector<MatShape>& shapes)
    {
        size_t i, ninputs = shapes.size();
        CV_Assert(ninputs > 0u);

        int dims0 = shapes[0].dims, maxdims = dims0, maxC = 0;
        for (i = 0; i < ninputs; i++)
            maxC = std::max(maxC, shapes[i].C);
        // a 1-channel block input broadcasts over the channels, forward() fills its lanes
        bool broadcastableC = true;
        bool allBlock = true;
        bool constDims = true;
        for (i = 0; i < ninputs; i++) {
            const MatShape& inpShape = shapes[i];
            int dims = inpShape.dims;
            allBlock = allBlock && inpShape.layout == DATA_LAYOUT_BLOCK;
            broadcastableC = broadcastableC && (inpShape.C == maxC || inpShape.C == 1);
            constDims = constDims && dims == dims0;
            maxdims = std::max(maxdims, dims);
        }

        MatShape outShape(maxdims, 1);
        if (allBlock && broadcastableC && constDims) {
            outShape.layout = DATA_LAYOUT_BLOCK;
            outShape.C = maxC;
        }

        for (i = 0; i < ninputs; i++)
        {
            const MatShape& inpShape = shapes[i];
            int dims = inpShape.dims, delta = maxdims - dims;
            for (int j = 0; j < maxdims; j++) {
                int inpsz = j < delta ? 1 : inpShape[j - delta];
                int outsz = outShape[j];
                if (inpsz == outsz || inpsz == 1 || outsz == 1) {
                    outShape[j] = inpsz != 1 ? inpsz : outsz;
                } else {
                    // Clamp to minimum to tolerate off-by-1 spatial mismatches from Caffe→ONNX export.
                    CV_LOG_WARNING(NULL, "NaryEltwiseLayer: Shape mismatch detected at dimension " << j << " (" << inpsz << " vs " << outsz << "). Clamping to " << std::min(inpsz, outsz) << ".");
                    outShape[j] = std::min(inpsz, outsz);
                }
            }
        }

        return outShape;
    }

    virtual void finalize(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr) CV_OVERRIDE {
        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        computeInNCHW = outputs[0].size.layout == DATA_LAYOUT_BLOCK &&
                        needsNCHW(inputs, outputs[0]);
        helper.init(inputs, outputs);
        CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
    }

    // a block input broadcast to another C or rank is computed in NCHW
    static bool needsNCHW(const std::vector<Mat>& inputs, const Mat& out)
    {
        bool hasConst = false, fits = true;
        for (const Mat& t : inputs) {
            if (t.size.layout != DATA_LAYOUT_BLOCK) {
                hasConst = true;
                fits = fits && t.total() == 1;
            } else {
                fits = fits && t.dims == out.dims && t.size.C == out.size.C;
            }
        }
        return hasConst && !fits;
    }

    void forwardInNCHW(const std::vector<Mat>& inputs, Mat& out)
    {
        DataLayout origLayout = getNetImpl(this)->originalLayout;
        const int C0 = out.size[out.dims - 1];
        std::vector<Mat> plainInputs(inputs.size()), plainOutputs(1);
        for (size_t i = 0; i < inputs.size(); i++) {
            if (inputs[i].size.layout == DATA_LAYOUT_BLOCK)
                transformLayout(inputs[i], plainInputs[i], origLayout, origLayout, C0);
            else
                plainInputs[i] = inputs[i];
        }
        MatShape outShape = out.size;
        plainOutputs[0].fit(outShape.toLayout(origLayout), out.type());
        helper.init(plainInputs, plainOutputs);
        CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
        forward(plainInputs, plainOutputs, noArray());
        transformLayout(plainOutputs[0], out, DATA_LAYOUT_BLOCK, origLayout, C0);
    }

    bool getMemoryShapes(const std::vector<MatShape> &inputs,
                         const int requiredOutputs,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        bool anyBlock = false, allBlock = true;
        for (const MatShape& s : inputs) {
            anyBlock = anyBlock || s.layout == DATA_LAYOUT_BLOCK;
            allBlock = allBlock && s.layout == DATA_LAYOUT_BLOCK;
        }
        if (inputs.size() == 1) {
            outputs.assign(1, inputs.front());
        } else if (anyBlock && !allBlock) {
            // constants broadcast in NCHW, the result is in block layout
            DataLayout origLayout = getNetImpl(this)->originalLayout;
            std::vector<MatShape> shapes = inputs;
            int C0 = 0;
            for (MatShape& s : shapes) {
                if (s.layout == DATA_LAYOUT_BLOCK) {
                    C0 = s.back();
                    s = s.toLayout(origLayout);
                }
            }
            MatShape outShape = findCommonShape(shapes);
            outShape.layout = origLayout;
            outputs.assign(1, outShape.toLayout(DATA_LAYOUT_BLOCK, C0));
        } else {
            MatShape outShape = findCommonShape(inputs);
            outputs.assign(1, outShape);
        }
        return false;
    }

    void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        if (op == OPERATION::WHERE)
        {
            CV_CheckTypeEQ(inputs[0], CV_Bool, "");
            CV_CheckTypeEQ(inputs[1], inputs[2], "");
            outputs.assign(1, inputs[1]);
            return;
        }

        if (op == OPERATION::AND || op == OPERATION::OR || op == OPERATION::XOR)
        {
            CV_CheckTypeEQ(inputs[0], CV_Bool, "");
            CV_CheckTypeEQ(inputs[1], CV_Bool, "");
            outputs.assign(1, CV_Bool);
            return;
        }

        if (op == OPERATION::BITWISE_AND || op == OPERATION::BITWISE_OR || op == OPERATION::BITWISE_XOR)
        {
            CV_Assert(inputs.size());
            for (auto input : inputs)
            {
                CV_CheckTypeEQ(inputs[0], input, "All inputs should have equal types");
                CV_CheckType(input, input == CV_8S || input == CV_8U || input == CV_16S || input == CV_16U || input == CV_32S || input == CV_32U || input == CV_64S || input == CV_64U, "");
            }
            outputs.assign(requiredOutputs, inputs[0]);
            return;
        }

        if (op == OPERATION::POW) {
            CV_Assert(inputs.size() == 2);
            auto isIntegerType = [](int t) {
                return t == CV_8S || t == CV_8U || t == CV_16S || t == CV_16U || t == CV_32S || t == CV_32U || t == CV_64S || t == CV_64U;
            };
            auto isFloatType = [](int t) {
                return t == CV_32F || t == CV_64F || t == CV_16F || t == CV_16BF;
            };

            int out_type;
            const bool baseIsInt   = isIntegerType(inputs[0]);
            const bool expIsInt    = isIntegerType(inputs[1]);
            const bool baseIsFloat = isFloatType(inputs[0]);
            const bool expIsFloat  = isFloatType(inputs[1]);

            if ((baseIsInt && expIsInt) || (baseIsFloat && expIsFloat))
            {
                out_type = (inputs[0] == inputs[1]) ? inputs[0] : CV_32F;
            }
            else if (baseIsFloat && !expIsFloat)
            {
                out_type = inputs[0];
            }
            else if (!baseIsFloat && expIsFloat)
            {
                // ONNX Pow output type follows the base (X): integer base -> integer output.
                out_type = inputs[0];
            }
            else
            {
                out_type = CV_32F;
            }
            outputs.assign(1, out_type);
            return;
        }

        CV_Assert(inputs.size());
        for (auto input : inputs)
        {
            CV_CheckTypeEQ(inputs[0], input, "All inputs should have equal types");
            if (preferableTarget == DNN_TARGET_OPENCL_FP16)
                CV_CheckType(input, input == CV_16F || input == CV_32F || input == CV_64F || input == CV_8S || input == CV_8U || input == CV_16S || input == CV_16U || input == CV_32S || input == CV_32U || input == CV_64S || input == CV_64U, "");
            else
                CV_CheckType(input, input == CV_32F || input == CV_64F || input == CV_8S || input == CV_8U || input == CV_16S || input == CV_16U || input == CV_32S || input == CV_32U || input == CV_64S || input == CV_64U, "");
        }

        if (op == OPERATION::EQUAL || op == OPERATION::NOT_EQUAL || op == OPERATION::GREATER || op == OPERATION::GREATER_EQUAL || op == OPERATION::LESS || op == OPERATION::LESS_EQUAL)
            outputs.assign(1, CV_Bool);
        else
            outputs.assign(requiredOutputs, inputs[0]);
    }

    // a scalar keeps its meaning in block layout; a Div numerator would divide by zero padding
    bool isBlockConstant(size_t i) const
    {
        Net::Impl* netimpl_ = getNetImpl(this);
        bool opOk = op == OPERATION::ADD || op == OPERATION::SUM || op == OPERATION::SUB ||
                    op == OPERATION::PROD || op == OPERATION::MAX || op == OPERATION::MIN ||
                    (op == OPERATION::DIV && i > 0);
        return opOk && netimpl_->originalLayout == DATA_LAYOUT_NCHW &&
               netimpl_->isConstArg(inputs[i]) && netimpl_->argTensor(inputs[i]).total() == 1;
    }

    int getLayouts(const std::vector<DataLayout>& actualInputs,
                   std::vector<DataLayout>& desiredInputs,
                   const int requiredOutputs,
                   std::vector<DataLayout>& outputs) const CV_OVERRIDE
    {
        auto* netimpl_ = getNetImpl(this);
        DataLayout defaultLayout = netimpl_->originalLayout;
        size_t ninputs = actualInputs.size(), nblockInputs = 0, nconstInputs = 0;
        CV_Assert(ninputs >= 1u);
        for (size_t i = 0; i < ninputs; i++) {
            DataLayout layout = actualInputs[i];
            nblockInputs += layout == DATA_LAYOUT_BLOCK;
            nconstInputs += layout != DATA_LAYOUT_BLOCK && isBlockConstant(i);
        }

        desiredInputs = actualInputs;
        if (nblockInputs > 0 && nblockInputs + nconstInputs == ninputs) {
            outputs.assign(requiredOutputs, DATA_LAYOUT_BLOCK);
        } else {
            if (nblockInputs < ninputs) {
                for (size_t i = 0; i < ninputs; i++) {
                    DataLayout layout = actualInputs[i];
                    desiredInputs[i] = layout == DATA_LAYOUT_BLOCK ? defaultLayout : layout;
                }
            }
            outputs.assign(requiredOutputs, DATA_LAYOUT_UNKNOWN);
        }
        return outputs[0] == DATA_LAYOUT_BLOCK ? netimpl_->defaultC0 : 0;
    }

    template <typename T, typename RESULT_T, typename Functor>
    void binary_forward_impl(const Functor& op, int ndims, const std::vector<int>& shape_in,
                             const char* data1, const std::vector<size_t>& step1_in,
                             const char* data2, const std::vector<size_t>& step2_in,
                             char* data, const std::vector<size_t>& step_in, size_t block_size) {
        // Collapse consecutive dims that are contiguous in all three tensors.
        std::vector<int> shape(shape_in.begin(), shape_in.begin() + ndims);
        std::vector<size_t> step1(step1_in.begin(), step1_in.begin() + ndims);
        std::vector<size_t> step2(step2_in.begin(), step2_in.begin() + ndims);
        std::vector<size_t> step (step_in .begin(), step_in .begin() + ndims);
        for (int k = (int)shape.size() - 2; k >= 0; k--) {
            size_t e1 = (size_t)shape[k + 1] * step1[k + 1];
            size_t e2 = (size_t)shape[k + 1] * step2[k + 1];
            size_t e  = (size_t)shape[k + 1] * step [k + 1];
            if (step1[k] == e1 && step2[k] == e2 && step[k] == e) {
                shape[k] *= shape[k + 1];
                step1[k] = step1[k + 1];
                step2[k] = step2[k + 1];
                step [k] = step [k + 1];
                shape.erase(shape.begin() + k + 1);
                step1.erase(step1.begin() + k + 1);
                step2.erase(step2.begin() + k + 1);
                step .erase(step .begin() + k + 1);
            }
        }
        ndims = (int)shape.size();

        size_t dp1 = 0, dp2 = 0, dp = 0;
        int plane_size = 1;
        size_t nplanes = 1;

        if (ndims >= 1) {
            dp1 = step1.back() / sizeof(T);
            dp2 = step2.back() / sizeof(T);
            dp = step.back() / sizeof(RESULT_T);
            plane_size = shape.back();

            if (ndims >= 2) {
                nplanes = std::accumulate(shape.begin(), shape.end() - 1, 1, std::multiplies<size_t>());
            }
        }

        if (nplanes == 1) { // parallelize within the plane
            const T* ptr1 = (const T*)data1;
            const T* ptr2 = (const T*)data2;
            RESULT_T* ptr = (RESULT_T*)data;
            auto worker = [&](const Range &r) {
                if (dp1 == 1 && dp2 == 1 && dp == 1) {
                    for (int i = r.start; i < r.end; i++)
                        ptr[i] = op(ptr1[i], ptr2[i]);
                } else if (dp1 == 1 && dp2 == 0 && dp == 1){
                    T x2 = *ptr2;
                    for(int i = r.start; i < r.end; i++) {
                        ptr[i] = op(ptr1[i], x2);
                    }
                } else if (dp1 == 0 && dp2 == 1 && dp == 1){
                    T x1 = *ptr1;
                    for(int i = r.start; i < r.end; i++) {
                        ptr[i] = op(x1, ptr2[i]);
                    }
                } else {
                    for(int i = r.start; i < r.end; i++, ptr1 += dp1, ptr2 += dp2, ptr += dp) {
                        *ptr = op(*ptr1, *ptr2);
                    }
                }
            };

            double nstripes = plane_size * (1.0 / double(block_size));
            parallel_for_(Range(0, plane_size), worker, nstripes);
        } else { // parallelize across planes
            auto worker = [&](const Range &r) {
                for (int plane_idx = r.start; plane_idx < r.end; plane_idx++) {
                    const char* ptr1_ = data1;
                    const char* ptr2_ = data2;
                    char* ptr_ = data;
                    size_t idx = plane_idx;
                    for (int k = ndims - 2; k >= 0; k--) {
                        size_t next_idx = idx / shape[k];
                        size_t i_k = (int)(idx - next_idx * shape[k]);
                        ptr1_ += i_k * step1[k];
                        ptr2_ += i_k * step2[k];
                        ptr_ += i_k * step[k];
                        idx = next_idx;
                    }

                    const T* ptr1 = (const T*)ptr1_;
                    const T* ptr2 = (const T*)ptr2_;
                    RESULT_T* ptr = (RESULT_T*)ptr_;
                    if (dp1 == 1 && dp2 == 1 && dp == 1) {
                        for (int i = 0; i < plane_size; i++)
                            ptr[i] = op(ptr1[i], ptr2[i]);
                    } else if (dp1 == 1 && dp2 == 0 && dp == 1){
                        T x2 = *ptr2;
                        for(int i = 0; i < plane_size; i++) {
                            ptr[i] = op(ptr1[i], x2);
                        }
                    } else if (dp1 == 0 && dp2 == 1 && dp == 1){
                        T x1 = *ptr1;
                        for(int i = 0; i < plane_size; i++) {
                            ptr[i] = op(x1, ptr2[i]);
                        }
                    } else {
                        for(int i = 0; i < plane_size; i++, ptr1 += dp1, ptr2 += dp2, ptr += dp) {
                            *ptr = op(*ptr1, *ptr2);
                        }
                    }
                }
            };
            // Use total work (planes * plane_size) so large broadcasts parallelize
            // even when nplanes alone is below the old nstripes threshold. Target
            // ~16KB of output work per stripe so even tiny plane_size ops (e.g.
            // 2-element broadcast rows) spread across threads instead of running
            // serially.
            double nstripes = (double)nplanes * plane_size * sizeof(T) / 16384.0;
            if (nstripes < 1.0) nstripes = 1.0;
            (void)block_size;
            parallel_for_(Range(0, nplanes), worker, nstripes);
        }
    }

    /*
        Elementwise binary operator (like +, -, x, /, etc.) which takes two operands
    */
    template <typename T, typename RESULT_T,  typename Functor>
    void binary_forward(const Functor& f, const std::vector<Mat>& inputs, std::vector<Mat>& outputs, size_t block_size = 6e6) {
        const Mat& a = inputs[0];
        const Mat& b = inputs[1];
        Mat& out = outputs[0];

        if (op == OPERATION::POW && std::is_same<T, RESULT_T>::value && b.total() == 1) {
            cv::pow(a, (double)(*(const T*)b.data), out);
            return;
        }

        CV_Assert(helper.shapes.size() == 3 && helper.steps.size() == 3);
        binary_forward_impl<T, RESULT_T, Functor>(f, helper.max_ndims, helper.shapes[0], a.ptr<char>(), helper.steps[1],
                                        b.ptr<char>(), helper.steps[2], out.ptr<char>(), helper.steps[0], block_size);
    }

    template<typename T, typename Functor>
    void nary_forward_impl(const Functor& op, const T scale, int ninputs, int ndims, const std::vector<int>& shape,
                           const char** inp, char* out, const std::vector<std::vector<size_t>>& steps, size_t block_size) {
        CV_Assert(ndims >= 2);
        size_t dp  = steps[0].back() / sizeof(T);
        size_t dp1 = steps[1].back() / sizeof(T);
        size_t dp2 = steps[2].back() / sizeof(T);

        int plane_size = shape.back();
        int nplanes = std::accumulate(shape.begin(), shape.end() - 1, 1, std::multiplies<int>());

        if (nplanes == 1) { // parallelize within the plane
            AutoBuffer<char*> buf_ptrs(steps.size());
            char** ptrs = buf_ptrs.data();
            ptrs[0] = out;
            for (int i = 0; i < ninputs; i++) {
                ptrs[i+1] = (char*)inp[i];
            }
            auto worker = [&](const Range &r) {
                const T* ptr1 = (const T*)(ptrs[1]);
                const T* ptr2 = (const T*)(ptrs[2]);
                T* ptr = (T*)(ptrs[0]);
                if (dp == 1 && dp1 == 1 && dp2 == 1) {
                    for (int i = r.start; i < r.end; i++) {
                        ptr[i] = op(ptr1[i], ptr2[i]);
                    }
                    for (int j = 2; j < ninputs; j++) {
                        size_t dpj = steps[j + 1].back() / sizeof(T);
                        const T* ptrj = (const T*)(ptrs[j + 1]);
                        if (dpj == 1) {
                            for (int i = r.start; i < r.end; i++) {
                                ptr[i] = saturate_cast<T>(op(ptr[i], ptrj[i]) * scale);
                            }
                        } else {
                            for (int i = r.start; i < r.end; i++, ptrj += dpj) {
                                ptr[i] = saturate_cast<T>(op(ptr[i], *ptrj) * scale);
                            }
                        }
                    }
                } else {
                    auto *tmp = ptr;
                    for (int i = r.start; i < r.end; i++, ptr += dp, ptr1 += dp1, ptr2 += dp2) {
                        *ptr = op(*ptr1, *ptr2);
                    }
                    ptr = tmp;
                    for (int j = 2; j < ninputs; j++) {
                        size_t dpj = steps[j + 1].back() / sizeof(T);
                        const T* ptr_j = (const T*)(ptrs[j + 1]);
                        for (int i = r.start; i < r.end; i++, ptr += dp, ptr_j += dpj) {
                            *ptr = saturate_cast<T>(op(*ptr, *ptr_j) * scale);
                        }
                    }
                }
            };
            double nstripes = plane_size * (1.0 / double(block_size));
            parallel_for_(Range(0, plane_size), worker, nstripes);
        } else { // parallelize across the plane
            auto worker = [&](const Range &r) {
                AutoBuffer<char*> buf_ptrs(steps.size());
                char** ptrs = buf_ptrs.data();
                for (int plane_idx = r.start; plane_idx < r.end; plane_idx++) {
                    ptrs[0] = out;
                    for (int i = 0; i < ninputs; i++) ptrs[i+1] = (char*)inp[i];
                    size_t idx = plane_idx;
                    for (int k = ndims - 2; k >= 0; k--) {
                        size_t next_idx = idx / shape[k];
                        int i_k = (int)(idx - next_idx * shape[k]);
                        for (int i = 0; i <= ninputs; i++) {
                            ptrs[i] += i_k * steps[i][k];
                        }
                        idx = next_idx;
                    }

                    const T* ptr1 = (const T*)(ptrs[1]);
                    const T* ptr2 = (const T*)(ptrs[2]);
                    T* ptr = (T*)(ptrs[0]);
                    if (dp == 1 && dp1 == 1 && dp2 == 1) {
                        for (int i = 0; i < plane_size; i++) {
                            ptr[i] = saturate_cast<T>(op(ptr1[i], ptr2[i]) * scale);
                        }
                        for (int j = 2; j < ninputs; j++) {
                            size_t dpj = steps[j + 1].back() / sizeof(T);
                            const T* ptrj = (const T*)(ptrs[j + 1]);
                            if (dpj == 1) {
                                for (int i = 0; i < plane_size; i++) {
                                    ptr[i] = op(ptr[i], saturate_cast<T>(ptrj[i] * scale));
                                }
                            } else {
                                for (int i = 0; i < plane_size; i++, ptrj += dpj) {
                                    ptr[i] = op(ptr[i], saturate_cast<T>(*ptrj * scale));
                                }
                            }
                        }
                    } else {
                        auto *tmp = ptr;
                        for (int i = 0; i < plane_size; i++, ptr += dp, ptr1 += dp1, ptr2 += dp2) {
                            *ptr = saturate_cast<T>(op(*ptr1, *ptr2) * scale);
                        }
                        ptr = tmp;
                        for (int j = 2; j < ninputs; j++) {
                            size_t dpj = steps[j + 1].back() / sizeof(T);
                            const T* ptrj = (const T*)(ptrs[j + 1]);
                            for (int i = 0; i < plane_size; i++, ptr += dp, ptrj += dpj) {
                                *ptr = op(*ptr, saturate_cast<T>(*ptrj * scale));
                            }
                        }
                    }
                }
            };
            double nstripes = (double)nplanes * plane_size * sizeof(T) / 16384.0;
            if (nstripes < 1.0) nstripes = 1.0;
            (void)block_size;
            parallel_for_(Range(0, nplanes), worker, nstripes);
        }
    }

    /*
        Elementwise nary operator (like sum, mean, etc.) which takes at least one operand
    */
    template <typename T, typename Functor>
    void nary_forward(const Functor& f, T scale,
                      const std::vector<Mat>& inputs, std::vector<Mat>& outputs,
                      size_t block_size = 6e6) {
        // collect all input info
        std::vector<const char*> v_inp;
        std::transform(inputs.begin(), inputs.end(), std::back_inserter(v_inp), [] (const Mat& m) { return m.template ptr<const char>(); });
        const char** inp = v_inp.data();

        // collect output info
        char* out = outputs[0].ptr<char>();

        nary_forward_impl<T, Functor>(f, scale, helper.ninputs, helper.max_ndims, helper.shapes[0], inp, out, helper.steps, block_size);
    }

    /*
        Elementwise ternary operator (like where) which takes three operands
    */
    template <typename T_INP1, typename T_INP2, typename T_INP3, typename T_OUT, typename Functor>
    void ternary_forward(const Functor& f, const std::vector<Mat>& inputs, std::vector<Mat>& outputs, size_t block_size = 6e6) {
        const Mat& a = inputs[0];
        const Mat& b = inputs[1];
        const Mat& c = inputs[2];
        Mat& out = outputs[0];

        CV_Assert(helper.shapes.size() == 4 && helper.steps.size() == 4);

        ternary_forward_impl<T_INP1, T_INP2, T_INP3, T_OUT, Functor>(f, helper.max_ndims, helper.shapes[0],
                                                                     a.ptr<char>(), helper.steps[1],
                                                                     b.ptr<char>(), helper.steps[2],
                                                                     c.ptr<char>(), helper.steps[3],
                                                                     out.ptr<char>(), helper.steps[0], block_size);
    }

    template <typename T_INP1, typename T_INP2, typename T_INP3, typename T_OUT, typename Functor>
    void ternary_forward_impl(
            const Functor& op, int ndims, const std::vector<int>& shape,
            const char* data1, const std::vector<size_t>& step1,
            const char* data2, const std::vector<size_t>& step2,
            const char* data3, const std::vector<size_t>& step3,
            char* data, const std::vector<size_t>& step, size_t block_size) {
        CV_Assert(ndims >= 2);
        size_t dp1 = step1.back() / sizeof(T_INP1);
        size_t dp2 = step2.back() / sizeof(T_INP2);
        size_t dp3 = step3.back() / sizeof(T_INP3);
        size_t dp = step.back() / sizeof(T_OUT);
        int plane_size = shape.back();
        int nplanes = std::accumulate(shape.begin(), shape.end() - 1, 1, std::multiplies<int>());

        if (nplanes == 1) { // parallelize within the plane
            const auto *ptr1 = (const T_INP1*)data1;
            const auto *ptr2 = (const T_INP2*)data2;
            const auto *ptr3 = (const T_INP3*)data3;
            auto* ptr = (T_OUT*)data;
            auto worker = [&](const Range &r) {
                if (dp1 == 1 && dp2 == 1 && dp3 == 1 && dp == 1) {
                    for (int i = r.start; i < r.end; i++) {
                        ptr[i] = op(ptr1[i], ptr2[i], ptr3[i]);
                    }
                } else if (dp1 == 0 && dp2 == 1 && dp3 == 1 && dp == 1){
                    auto x1 = *ptr1;
                    for (int i = r.start; i < r.end; i++) {
                        ptr[i] = op(x1, ptr2[i], ptr3[i]);
                    }
                } else if (dp1 == 1 && dp2 == 0 && dp3 == 1 && dp == 1){
                    auto x2 = *ptr2;
                    for (int i = r.start; i < r.end; i++) {
                        ptr[i] = op(ptr1[i], x2, ptr3[i]);
                    }
                } else if (dp1 == 1 && dp2 == 1 && dp3 == 1 && dp == 1) {
                    auto x3 = *ptr3;
                    for (int i = r.start; i < r.end; i++) {
                        ptr[i] = op(ptr1[i], ptr2[i], x3);
                    }
                } else {
                    for(int i = r.start; i < r.end; i++, ptr1 += dp1, ptr2 += dp2, ptr3 += dp3, ptr += dp) {
                        *ptr = op(*ptr1, *ptr2, *ptr3);
                    }
                }
            };
            double nstripes = plane_size * (1.0 / double(block_size));
            parallel_for_(Range(0, plane_size), worker, nstripes);
        } else { // parallelize across planes
            auto worker = [&](const Range &r) {
                for (int plane_idx = r.start; plane_idx < r.end; plane_idx++) {
                    const char* ptr1_ = data1;
                    const char* ptr2_ = data2;
                    const char* ptr3_ = data3;
                    char* ptr_ = data;
                    size_t idx = plane_idx;
                    for (int k = ndims - 2; k >= 0; k--)
                    {
                        size_t next_idx = idx / shape[k];
                        int i_k = (int)(idx - next_idx * shape[k]);
                        ptr1_ += i_k * step1[k];
                        ptr2_ += i_k * step2[k];
                        ptr3_ += i_k * step3[k];
                        ptr_ += i_k * step[k];
                        idx = next_idx;
                    }

                    const auto *ptr1 = (const T_INP1*)ptr1_;
                    const auto *ptr2 = (const T_INP2*)ptr2_;
                    const auto *ptr3 = (const T_INP3*)ptr3_;
                    auto* ptr = (T_OUT*)ptr_;
                    if (dp1 == 1 && dp2 == 1 && dp3 == 1 && dp == 1) {
                        for (int i = 0; i < plane_size; i++) {
                            ptr[i] = op(ptr1[i], ptr2[i], ptr3[i]);
                        }
                    } else if (dp1 == 0 && dp2 == 1 && dp3 == 1 && dp == 1){
                        auto x1 = *ptr1;
                        for (int i = 0; i < plane_size; i++) {
                            ptr[i] = op(x1, ptr2[i], ptr3[i]);
                        }
                    } else if (dp1 == 1 && dp2 == 0 && dp3 == 1 && dp == 1){
                        auto x2 = *ptr2;
                        for (int i = 0; i < plane_size; i++) {
                            ptr[i] = op(ptr1[i], x2, ptr3[i]);
                        }
                    } else if (dp1 == 1 && dp2 == 1 && dp3 == 1 && dp == 1) {
                        auto x3 = *ptr3;
                        for (int i = 0; i < plane_size; i++) {
                            ptr[i] = op(ptr1[i], ptr2[i], x3);
                        }
                    } else {
                        for(int i = 0; i < plane_size; i++, ptr1 += dp1, ptr2 += dp2, ptr3 += dp3, ptr += dp) {
                            *ptr = op(*ptr1, *ptr2, *ptr3);
                        }
                    }
                }
            };
            double nstripes = (double)nplanes * plane_size * (sizeof(T_INP1) + sizeof(T_OUT)) / 16384.0;
            if (nstripes < 1.0) nstripes = 1.0;
            (void)block_size;
            parallel_for_(Range(0, nplanes), worker, nstripes);
        }
    }

    static std::string naryExpr(size_t n, const char* sep, const char* open, const char* close)
    {
        std::string e = "{0}";
        for (size_t i = 1; i < n; i++)
            e = open + e + sep + "{" + std::to_string(i) + "}" + close;
        return e;
    }

    static void runExpr(const std::string& expr, const std::vector<Mat>& inps, Mat& out)
    {
        std::vector<Mat> res{out};
        cv::texpr(expr, inps, res);
        CV_Assert(res[0].data == out.data);
    }

    // the output header may describe the buffer with another shape; the core functions would reallocate
    static Mat broadcastHeader(const std::vector<Mat>& inps, const Mat& out, int type)
    {
        int dims = 1;
        for (const Mat& m : inps)
            dims = std::max(dims, m.dims);
        int shape[CV_MAX_DIM];
        for (int i = 0; i < dims; i++)
        {
            shape[i] = 1;
            for (const Mat& m : inps)
            {
                int j = i - (dims - m.dims);
                if (j >= 0 && m.size[j] != 1)
                    shape[i] = m.size[j];
            }
        }
        return Mat(dims, shape, type, out.data);
    }

    // Returns false to use the kernels below: integer add/sub/mul/div (the engine saturates,
    // this layer wraps around), mod, fmod, bitshift, prelu, 2-input mean, broadcasting comparisons.
    bool forwardCore(const std::vector<Mat>& inputs, const Mat& output) const
    {
        // Mat::create() would reallocate a 0-d output
        std::vector<Mat> inps(inputs);
        for (Mat& m : inps)
            if (m.dims == 0)
            {
                int one = 1;
                m = Mat(1, &one, m.type(), m.data);
            }
        const size_t n = inps.size();
        const bool boolOut = op == OPERATION::EQUAL || op == OPERATION::GREATER || op == OPERATION::GREATER_EQUAL ||
                             op == OPERATION::LESS || op == OPERATION::LESS_EQUAL;
        if (output.total() == 0 || !output.isContinuous())
            return false;
        // comparisons give 0/255 masks, turned into 0/1 bools
        Mat out = broadcastHeader(inps, output, boolOut ? CV_8U : output.type());
        if (out.total() != output.total())
            return false;
        const int depth = inps[0].depth();
        const bool isFloat = depth == CV_32F || depth == CV_64F;
        const bool isInt = depth == CV_8U || depth == CV_8S || depth == CV_16U || depth == CV_16S ||
                           depth == CV_32U || depth == CV_32S || depth == CV_64U || depth == CV_64S;

        switch (op)
        {
        case OPERATION::ADD:
        case OPERATION::SUM:
            if (!isFloat) return false;
            if (n == 2) cv::add(inps[0], inps[1], out);
            else runExpr(naryExpr(n, "+", "", ""), inps, out);
            break;
        case OPERATION::SUB:
            if (!isFloat || n != 2) return false;
            cv::subtract(inps[0], inps[1], out);
            break;
        case OPERATION::PROD:
            if (!isFloat) return false;
            if (n == 2) cv::multiply(inps[0], inps[1], out);
            else runExpr(naryExpr(n, "*", "", ""), inps, out);
            break;
        case OPERATION::DIV:
            if (!isFloat || n != 2) return false;
            cv::divide(inps[0], inps[1], out);
            break;
        case OPERATION::MAX:
        case OPERATION::MIN:
            if (!isFloat && !isInt) return false;
            if (n == 2)
            {
                if (op == OPERATION::MAX) cv::max(inps[0], inps[1], out);
                else cv::min(inps[0], inps[1], out);
            }
            else
                runExpr(naryExpr(n, ",", op == OPERATION::MAX ? "max(" : "min(", ")"), inps, out);
            break;
        case OPERATION::MEAN:
            // two inputs: the kernel below is faster
            if (!isFloat || n < 3) return false;
            runExpr("(" + naryExpr(n, "+", "", "") + ")/" + std::to_string(n), inps, out);
            break;
        case OPERATION::POW:
            // a single exponent goes to cv::pow below
            if (!isFloat || n != 2 || inps[1].total() == 1) return false;
            // float pow is not precise enough
            runExpr(depth == CV_32F ? "float(double({0})**double({1}))" : "{0}**{1}", inps, out);
            break;
        case OPERATION::EQUAL:
        case OPERATION::GREATER:
        case OPERATION::GREATER_EQUAL:
        case OPERATION::LESS:
        case OPERATION::LESS_EQUAL:
        {
            // with broadcasting, the kernel below is faster
            if ((!isFloat && !isInt) || n != 2 || inps[0].size != inps[1].size) return false;
            const char* cmp = op == OPERATION::EQUAL ? "==" : op == OPERATION::GREATER ? ">" :
                              op == OPERATION::GREATER_EQUAL ? ">=" : op == OPERATION::LESS ? "<" : "<=";
            runExpr(std::string("uint8({0} ") + cmp + " {1}) & 1", inps, out);
            break;
        }
        case OPERATION::WHERE:
        {
            const int vdepth = inps[1].depth();
            const bool vok = vdepth == CV_32F || vdepth == CV_64F || vdepth == CV_8U || vdepth == CV_8S ||
                             vdepth == CV_16U || vdepth == CV_16S || vdepth == CV_32S || vdepth == CV_64S;
            if (n != 3 || inps[0].depth() != CV_Bool || !vok || inps[2].depth() != vdepth)
                return false;
            runExpr("{0} ? {1} : {2}", inps, out);
            break;
        }
        case OPERATION::AND:
        case OPERATION::OR:
        case OPERATION::XOR:
            if (depth != CV_Bool || n != 2) return false;
            if (op == OPERATION::AND) cv::bitwise_and(inps[0], inps[1], out);
            else if (op == OPERATION::OR) cv::bitwise_or(inps[0], inps[1], out);
            else cv::bitwise_xor(inps[0], inps[1], out);
            break;
        case OPERATION::BITWISE_AND:
        case OPERATION::BITWISE_OR:
        case OPERATION::BITWISE_XOR:
            if (!isInt || n != 2) return false;
            if (op == OPERATION::BITWISE_AND) cv::bitwise_and(inps[0], inps[1], out);
            else if (op == OPERATION::BITWISE_OR) cv::bitwise_or(inps[0], inps[1], out);
            else cv::bitwise_xor(inps[0], inps[1], out);
            break;
        default:
            return false;
        }
        CV_Assert(out.data == output.data);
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

        if (outputs[0].total() == 0)
            return;

        if (inputs.size() == 1) {
            inputs[0].copyTo(outputs[0]);
            return;
        }

        if (computeInNCHW && outputs[0].size.layout == DATA_LAYOUT_BLOCK) {
            forwardInNCHW(inputs, outputs[0]);
            return;
        }

        std::vector<Mat> used_inputs = inputs;

        const Mat& out0 = outputs[0];
        bool needsCrop = false;
        for (const auto& inp : used_inputs) {
            int delta = out0.dims - inp.dims;
            for (int d = 0; d < inp.dims; d++) {
                int od = d + delta;
                if (od >= 0 && inp.size[d] > 1 && out0.size[od] > 1 &&
                    inp.size[d] != out0.size[od]) {
                    needsCrop = true; break;
                }
            }
            if (needsCrop) break;
        }
        if (needsCrop) {
            std::vector<Range> ranges;
            for (size_t k = 0; k < used_inputs.size(); k++) {
                Mat& inp = used_inputs[k];
                int delta = out0.dims - inp.dims;
                bool modified = false;
                ranges.assign(inp.dims, Range::all());
                for (int d = 0; d < inp.dims; d++) {
                    int od = d + delta;
                    if (od >= 0 && inp.size[d] > out0.size[od] &&
                        inp.size[d] > 1 && out0.size[od] > 1) {
                        ranges[d] = Range(0, out0.size[od]);
                        modified = true;
                    }
                }
                if (modified)
                    inp = inp(ranges).clone();
            }
            helper.init(used_inputs, outputs);
            CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
        }

        // a 1-channel block tensor keeps its value in lane 0 only, so copy it into every lane before broadcasting
        const MatShape outShape0 = out0.shape();
        bool filledLanes = false;
        if (outShape0.layout == DATA_LAYOUT_BLOCK && outShape0.C > 1) {
            for (Mat& inp : used_inputs) {
                const MatShape s = inp.shape();
                if (s.layout != DATA_LAYOUT_BLOCK || s.C != 1)
                    continue;
                std::vector<Range> lane0(s.dims, Range::all());
                lane0[s.dims - 1] = Range(0, 1);
                std::vector<int> reps(s.dims, 1);
                reps[s.dims - 1] = s[s.dims - 1];
                Mat full;
                cv::repeat(inp(lane0), reps, full);
                inp = full;
                filledLanes = true;
            }
        }
        if (filledLanes) {
            helper.init(used_inputs, outputs);
            CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
        }

        if (op == OPERATION::POW) {
            CV_Assert(used_inputs.size() == 2);
            const int out_type = outputs[0].type();
            // A float exponent cast to an integer base type would lose its fraction (x^0.5 -> x^0),
            // so compute in double and truncate toward zero, as onnxruntime does. Call std::pow
            // directly: a single exponent would otherwise go to cv::pow, whose exp(y*log(x)) can
            // land one ulp below an exact integer (4^1.5 = 7.99..), and truncation would then
            // give 7 instead of 8.
            if (CV_IS_INT_TYPE(out_type) && CV_IS_FLOAT_TYPE(used_inputs[1].type())) {
                std::vector<Mat> in64(2), out64(1);
                used_inputs[0].convertTo(in64[0], CV_64F);
                used_inputs[1].convertTo(in64[1], CV_64F);
                out64[0].create(outputs[0].shape(), CV_64F);
                helper.init(in64, out64);
                CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
                auto truncPow = [](const double& a, const double& b) { return std::trunc(std::pow(a, b)); };
                binary_forward_impl<double, double>(truncPow, helper.max_ndims, helper.shapes[0],
                                                    in64[0].ptr<char>(), helper.steps[1],
                                                    in64[1].ptr<char>(), helper.steps[2],
                                                    out64[0].ptr<char>(), helper.steps[0], 1e5);
                out64[0].convertTo(outputs[0], out_type);
                return;
            }
            if (used_inputs[0].type() != out_type || used_inputs[1].type() != out_type) {
                Mat a_conv, b_conv;
                used_inputs[0].convertTo(a_conv, out_type);
                used_inputs[1].convertTo(b_conv, out_type);
                used_inputs = {a_conv, b_conv};
                helper.init(used_inputs, outputs);
                CV_CheckTrue(helper.prepare_for_broadcast_op(), "NaryEltwiseLayer: Preparation for broadcasting failed");
            }
        }

        if (forwardCore(used_inputs, outputs[0]))
            return;

        int type_for_dispatch = (op == OPERATION::WHERE || op == OPERATION::POW) ? outputs.front().type() : used_inputs.front().type();
        typeDispatch(type_for_dispatch, used_inputs.size(), used_inputs, outputs);
    }

    template<typename T, typename... Args>
    inline typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value, void>::type opDispatch(size_t ninputs, Args&&... args)
    {
        if (ninputs == 2) {
            switch (op) {
                case OPERATION::EQUAL: {
                    auto equal = [](const T &a, const T &b) { return a == b; };
                    binary_forward<T, bool>(equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::NOT_EQUAL: {
                    auto not_equal = [](const T &a, const T &b) { return a != b; };
                    binary_forward<T, bool>(not_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::GREATER: {
                    auto greater = [](const T &a, const T &b) { return a > b; };
                    binary_forward<T, bool>(greater, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::GREATER_EQUAL: {
                    auto greater_equal = [](const T &a, const T &b) { return a >= b; };
                    binary_forward<T, bool>(greater_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::LESS: {
                    auto less = [](const T &a, const T &b) { return a < b; };
                    binary_forward<T, bool>(less, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::LESS_EQUAL: {
                    auto less_equal = [](const T &a, const T &b) { return a <= b; };
                    binary_forward<T, bool>(less_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::POW: {
                    auto pow = [] (const T& a, const T& b) { return saturate_cast<T>(std::pow((double)a, (double)b)); };
                    binary_forward<T, T>(pow, std::forward<Args>(args)..., 1e5);
                    break;
                }
                case OPERATION::BITSHIFT: {
                    auto bitshift = [] (const uint8_t &a, const uint8_t &b) { return a << b; };
                    binary_forward<T, T>(bitshift, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MAX: {
                    auto max = [](const T &a, const T &b) { return std::max(a, b); };
                    binary_forward<T, T>(max, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MEAN: {
                    auto mean = [](const T &a, const T &b) { return (a + b) / T{2}; };
                    binary_forward<T, T>(mean, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MIN: {
                    auto min = [](const T &a, const T &b) { return std::min(a, b); };
                    binary_forward<T, T>(min, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MOD: {
                    auto mod = [] (const T &a, const T &b) { return _mod<T>(a, b); };
                    binary_forward<T, T>(mod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::FMOD: {
                    auto fmod = [](const T &a, const T &b) { return std::fmod(a, b); };
                    binary_forward<T, T>(fmod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::PROD: {
                    auto prod = [](const T &a, const T &b) { return a * b; };
                    binary_forward<T, T>(prod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::SUB: {
                    auto sub = [](const T &a, const T &b) { return a - b; };
                    binary_forward<T, T>(sub, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::ADD:
                case OPERATION::SUM: {
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    binary_forward<T, T>(sum, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::DIV: {
                    auto div = [](const T &a, const T &b) { return a / b; };
                    binary_forward<T, T>(div, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::BITWISE_AND: {
                    auto band = [](const T &a, const T &b) { return (T)(a & b); };
                    binary_forward<T, T>(band, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::BITWISE_OR: {
                    auto bor = [](const T &a, const T &b) { return (T)(a | b); };
                    binary_forward<T, T>(bor, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::BITWISE_XOR: {
                    auto bxor = [](const T &a, const T &b) { return (T)(a ^ b); };
                    binary_forward<T, T>(bxor, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::PRELU: {
                    auto prelu = [](const T &a, const T &b) { return a < T{0} ? (T)(a * b) : a; };
                    binary_forward<T, T>(prelu, std::forward<Args>(args)...);
                    break;
                }
                default: CV_Error(Error::StsBadArg, "Unsupported operation");
            }
        } else if (ninputs == 3 && op == OPERATION::WHERE) {
            auto where = [](const T &a, const T &b, const T &c) { return a ? b : c; };
            ternary_forward<bool, T, T, T>(where, std::forward<Args>(args)...);
        } else {
            switch (op)
            {
                case OPERATION::MAX: {
                    auto max = [](const T &a, const T &b) { return std::max(a, b); };
                    nary_forward<T>(max, T{1}, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MEAN: {
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    nary_forward<T>(sum, T{1} / ninputs, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MIN: {
                    auto min = [](const T &a, const T &b) { return std::min(a, b); };
                    nary_forward<T>(min, T{1}, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::SUM: {
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    nary_forward<T>(sum, T{1}, std::forward<Args>(args)...);
                    break;
                }
                default:
                    CV_Error(Error::StsBadArg, "Unsupported operation.");
            }
        };
    }

    template<typename T, typename... Args>
    inline typename std::enable_if<!std::is_integral<T>::value || std::is_same<T, bool>::value, void>::type opDispatch(size_t ninputs, Args&&... args)
    {
        if (ninputs == 2) { // Operators that take two operands
            switch (op) {
                case OPERATION::EQUAL: {
                    auto equal = [](const T &a, const T &b) { return a == b; };
                    binary_forward<T, bool>(equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::NOT_EQUAL: {
                    auto not_equal = [](const T &a, const T &b) { return a != b; };
                    binary_forward<T, bool>(not_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::GREATER: {
                    auto greater = [](const T &a, const T &b) { return a > b; };
                    binary_forward<T, bool>(greater, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::GREATER_EQUAL: {
                    auto greater_equal = [](const T &a, const T &b) { return a >= b; };
                    binary_forward<T, bool>(greater_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::LESS: {
                    auto less = [](const T &a, const T &b) { return a < b; };
                    binary_forward<T, bool>(less, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::LESS_EQUAL: {
                    auto less_equal = [](const T &a, const T &b) { return a <= b; };
                    binary_forward<T, bool>(less_equal, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::POW: {
                    auto pow = [] (const T& a, const T& b) { return saturate_cast<T>(std::pow((double)a, (double)b)); };
                    binary_forward<T, T>(pow, std::forward<Args>(args)..., 1e5);
                    break;
                }
                case OPERATION::MAX: {
                    auto max = [](const T &a, const T &b) { return std::max(a, b); };
                    binary_forward<T, T>(max, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MEAN: {
                    auto mean = [](const T &a, const T &b) { return (a + b) / T{2}; };
                    binary_forward<T, T>(mean, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MIN: {
                    auto min = [](const T &a, const T &b) { return std::min(a, b); };
                    binary_forward<T, T>(min, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MOD: {
                    auto mod = [] (const T &a, const T &b) { return _mod<T>(a, b); };
                    binary_forward<T, T>(mod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::FMOD: {
                    auto fmod = [](const T &a, const T &b) { return std::fmod(a, b); };
                    binary_forward<T, T>(fmod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::PROD: {
                    auto prod = [](const T &a, const T &b) { return a * b; };
                    binary_forward<T, T>(prod, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::SUB: {
                    auto sub = [](const T &a, const T &b) { return a - b; };
                    binary_forward<T, T>(sub, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::ADD:
                case OPERATION::SUM: {
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    binary_forward<T, T>(sum, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::DIV: {
                    auto div = [](const T &a, const T &b) { return a / b; };
                    binary_forward<T, T>(div, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::PRELU: {
                    auto prelu = [](const T &a, const T &b) { return a < T{0} ? (T)(a * b) : a; };
                    binary_forward<T, T>(prelu, std::forward<Args>(args)...);
                    break;
                }
                default: CV_Error(Error::StsBadArg, "Unsupported operation");
            }
        } else if (ninputs == 3 && op == OPERATION::WHERE) { // Operators that take three operands
            auto where = [](const T &a, const T &b, const T &c) { return a ? b : c; };
            ternary_forward<bool, T, T, T>(where, std::forward<Args>(args)...);
        } else { // Operators that can take multiple (>= 3) operands
            switch (op)
            {
                case OPERATION::MAX: {
                    auto max = [](const T &a, const T &b) { return std::max(a, b); };
                    nary_forward<T>(max, T{1}, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MEAN: {
                    // Sum up inputs and then calculate mean by scale = 1 / ninputs
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    nary_forward<T>(sum, T{1} / ninputs, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::MIN: {
                    auto min = [](const T &a, const T &b) { return std::min(a, b); };
                    nary_forward<T>(min, T{1}, std::forward<Args>(args)...);
                    break;
                }
                case OPERATION::SUM: {
                    auto sum = [](const T &a, const T &b) { return a + b; };
                    nary_forward<T>(sum, T{1}, std::forward<Args>(args)...);
                    break;
                }
                default:
                    CV_Error(Error::StsBadArg, "Unsupported operation.");
            }
        };
    }

    template<typename... Args>
    inline void boolOpDispatch(size_t ninputs, Args&&... args)
    {
        switch (op)
        {
            case OPERATION::AND:
            {
                auto op_and = [](const bool &a, const bool &b) { return a && b; };
                binary_forward<bool, bool>(op_and, std::forward<Args>(args)...);
                break;
            }
            case OPERATION::OR:
            {
                auto op_or = [](const bool &a, const bool &b) { return a || b; };
                binary_forward<bool, bool>(op_or, std::forward<Args>(args)...);
                break;
            }
            case OPERATION::XOR:
            {
                auto op_xor = [](const bool &a, const bool &b) { return a != b; };
                binary_forward<bool, bool>(op_xor, std::forward<Args>(args)...);
                break;
            }
            default:
                CV_Error(Error::StsBadArg, "Unsupported operation.");
        };
    }

    template<typename... Args>
    inline void typeDispatch(const int type, Args&&... args)
    {
        switch (type)
        {
            case CV_Bool:
                boolOpDispatch(std::forward<Args>(args)...);
                break;
            case CV_8U:
                opDispatch<uint8_t>(std::forward<Args>(args)...);
                break;
            case CV_8S:
                opDispatch<int8_t>(std::forward<Args>(args)...);
                break;
            case CV_32S:
                opDispatch<int32_t>(std::forward<Args>(args)...);
                break;
            case CV_64S:
                opDispatch<int64_t>(std::forward<Args>(args)...);
                break;
            case CV_32F:
                CV_Assert(op != OPERATION::BITSHIFT && op != OPERATION::AND &&
                          op != OPERATION::OR && op != OPERATION::XOR &&
                          op != OPERATION::BITWISE_AND && op != OPERATION::BITWISE_OR &&
                          op != OPERATION::BITWISE_XOR);
                opDispatch<float>(std::forward<Args>(args)...);
                break;
            case CV_64F:
                CV_Assert(op != OPERATION::BITSHIFT && op != OPERATION::AND &&
                          op != OPERATION::OR && op != OPERATION::XOR &&
                          op != OPERATION::BITWISE_AND && op != OPERATION::BITWISE_OR &&
                          op != OPERATION::BITWISE_XOR);
                opDispatch<double>(std::forward<Args>(args)...);
                break;
            case CV_16S:
                opDispatch<int16_t>(std::forward<Args>(args)...);
                break;
            case CV_16U:
                opDispatch<uint16_t>(std::forward<Args>(args)...);
                break;
            case CV_32U:
                opDispatch<uint32_t>(std::forward<Args>(args)...);
                break;
            case CV_64U:
                opDispatch<uint64_t>(std::forward<Args>(args)...);
                break;
            default:
                CV_Error(cv::Error::BadDepth, "Unsupported type.");
        };
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(
        void *context_,
        InputArrayOfArrays inputs_,
        InputArrayOfArrays outputs
    ) override
    {
        auto context = reinterpret_cast<csl::CSLContext*>(context_);
        std::vector<UMat> inputs;
        inputs_.getUMatVector(inputs);

        if (op == OPERATION::WHERE) {
            if (inputs[1].depth() == CV_Bool)
                return make_cuda_node_bool<cuda4dnn::WhereOp>(std::move(context->stream));
            return make_cuda_node_with_type<cuda4dnn::WhereOp>(preferableTarget, inputs[1].type(), std::move(context->stream));
        }
        if (op == OPERATION::AND || op == OPERATION::OR || op == OPERATION::XOR) {
            const cuda4dnn::LogicalOpType logicalOp = op == OPERATION::AND ? cuda4dnn::LogicalOpType::AND :
                                                      op == OPERATION::OR  ? cuda4dnn::LogicalOpType::OR :
                                                                             cuda4dnn::LogicalOpType::XOR;
            return make_cuda_node_bool<cuda4dnn::LogicalOp>(std::move(context->stream), logicalOp);
        }
        if (op == OPERATION::EQUAL || op == OPERATION::GREATER || op == OPERATION::GREATER_EQUAL ||
            op == OPERATION::LESS || op == OPERATION::LESS_EQUAL) {
            const cuda4dnn::CompareOpType compareOp =
                op == OPERATION::EQUAL         ? cuda4dnn::CompareOpType::EQUAL :
                op == OPERATION::GREATER       ? cuda4dnn::CompareOpType::GREATER :
                op == OPERATION::GREATER_EQUAL ? cuda4dnn::CompareOpType::GREATER_EQUAL :
                op == OPERATION::LESS          ? cuda4dnn::CompareOpType::LESS :
                                                 cuda4dnn::CompareOpType::LESS_EQUAL;
            if (inputs[0].depth() == CV_Bool)
                return make_cuda_node_bool<cuda4dnn::CompareOp>(std::move(context->stream), compareOp);
            return make_cuda_node_with_type<cuda4dnn::CompareOp>(preferableTarget, inputs[0].type(), std::move(context->stream), compareOp);
        }

        cuda4dnn::EltwiseOpType op_ = cuda4dnn::EltwiseOpType::SUM;
        switch (op) {
            case OPERATION::MAX:
                op_ = cuda4dnn::EltwiseOpType::MAX;
                break;
            case OPERATION::MIN:
                op_ = cuda4dnn::EltwiseOpType::MIN;
                break;
            case OPERATION::SUM:
                op_ = cuda4dnn::EltwiseOpType::SUM;
                break;
            case OPERATION::PROD:
                op_ = cuda4dnn::EltwiseOpType::PRODUCT;
                break;
            case OPERATION::DIV:
                op_ = cuda4dnn::EltwiseOpType::DIV;
                break;
            case OPERATION::ADD:
                op_ = cuda4dnn::EltwiseOpType::SUM;
                break;
            case OPERATION::SUB:
                op_ = cuda4dnn::EltwiseOpType::SUB;
                break;
            case OPERATION::MOD:
                op_ = cuda4dnn::EltwiseOpType::MOD;
                break;
            case OPERATION::FMOD:
                op_ = cuda4dnn::EltwiseOpType::FMOD;
                break;
            case OPERATION::POW:
                op_ = cuda4dnn::EltwiseOpType::POW;
                break;
            case OPERATION::PRELU:
                op_ = cuda4dnn::EltwiseOpType::PRELU;
                break;
            case OPERATION::BITWISE_AND:
                op_ = cuda4dnn::EltwiseOpType::BIT_AND;
                break;
            case OPERATION::BITWISE_OR:
                op_ = cuda4dnn::EltwiseOpType::BIT_OR;
                break;
            case OPERATION::BITWISE_XOR:
                op_ = cuda4dnn::EltwiseOpType::BIT_XOR;
                break;
            case OPERATION::MEAN:
                op_ = cuda4dnn::EltwiseOpType::SUM;
                break;
            default: return Ptr<BackendNode>(); // return empty cuda_node if the EltwiseOpType is unsupported type.
        };

        // Mean is a sum weighted by 1/n
        std::vector<float> coeffs;
        if (op == OPERATION::MEAN)
            coeffs.assign(inputs.size(), 1.f / (float)inputs.size());
        return make_cuda_node_with_type<cuda4dnn::EltwiseOp>(preferableTarget, CV_MAT_DEPTH(inputs[0].type()), std::move(context->stream), op_, coeffs);
    }
#endif

#ifdef HAVE_CANN
    virtual Ptr<BackendNode> initCann(const std::vector<Ptr<BackendWrapper> > &inputs,
                                      const std::vector<Ptr<BackendWrapper> > &outputs,
                                      const std::vector<Ptr<BackendNode> >& nodes) CV_OVERRIDE
    {
        CV_Assert(inputs.size() == 2);
        CV_Assert(nodes.size() == 2);

        auto op_x1 = nodes[0].dynamicCast<CannBackendNode>()->getOp();
        auto x1 = inputs[0].dynamicCast<CannBackendWrapper>();
        auto x1_desc = x1->getTensorDesc();
        auto op_x2 = nodes[1].dynamicCast<CannBackendNode>()->getOp();
        auto x2 = inputs[1].dynamicCast<CannBackendWrapper>();
        auto x2_desc = x2->getTensorDesc();
        auto output_desc = std::make_shared<ge::TensorDesc>(ge::Shape(), ge::FORMAT_NCHW, ge::DT_FLOAT);

        std::shared_ptr<ge::Operator> eltwise_operator = nullptr;
        // add, mul, sub, div, max, min
        switch (op)
        {
#define BUILD_CANN_ELTWISE_OP(op_type, class_name, op_name)                 \
            case op_type: {                                                 \
                auto eltwise_op =                                           \
                  std::make_shared<ge::op::class_name>(op_name);            \
                eltwise_op->set_input_x1_by_name(*op_x1, x1->name.c_str()); \
                eltwise_op->set_input_x2_by_name(*op_x2, x2->name.c_str()); \
                eltwise_op->update_input_desc_x1(*x1_desc);                 \
                eltwise_op->update_input_desc_x2(*x2_desc);                 \
                eltwise_op->update_output_desc_y(*output_desc);             \
                eltwise_operator = eltwise_op;                              \
            } break;
            BUILD_CANN_ELTWISE_OP(OPERATION::ADD,  Add,     name);
            BUILD_CANN_ELTWISE_OP(OPERATION::PROD, Mul,     name);
            BUILD_CANN_ELTWISE_OP(OPERATION::SUB,  Sub,     name);
            BUILD_CANN_ELTWISE_OP(OPERATION::DIV,  Xdivy,   name);
            BUILD_CANN_ELTWISE_OP(OPERATION::MAX,  Maximum, name);
            BUILD_CANN_ELTWISE_OP(OPERATION::MIN,  Minimum, name);
            BUILD_CANN_ELTWISE_OP(OPERATION::MOD,  Mod,     name);
            BUILD_CANN_ELTWISE_OP(OPERATION::FMOD, Mod,     name);
            BUILD_CANN_ELTWISE_OP(OPERATION::POW,  Pow,     name);
#undef BUILD_CANN_ELTWISE_OP
            default: CV_Error(Error::StsNotImplemented, "Unsupported eltwise operation");
        }

        return Ptr<BackendNode>(new CannBackendNode(eltwise_operator));
    }
#endif // HAVE_CANN

    virtual int64 getFLOPS(const std::vector<MatShape> &inputs,
                           const std::vector<MatShape> &outputs) const CV_OVERRIDE
    {
        CV_Assert(inputs.size());
        return inputs.size() * total(outputs[0]);
    }

#ifdef HAVE_DNN_NGRAPH
    virtual Ptr<BackendNode> initNgraph(const std::vector<Ptr<BackendWrapper> >& inputs, const std::vector<Ptr<BackendNode> >& nodes) CV_OVERRIDE
    {
        // In case only one input
        if (inputs.size() == 1) {
            auto &ieInpNode = nodes[0].dynamicCast<InfEngineNgraphNode>()->node;
            ov::OutputVector inp{ieInpNode};
            auto blank = std::make_shared<ov::op::v0::Concat>(inp, 0);
            return Ptr<BackendNode>(new InfEngineNgraphNode(blank));
        }

        // TODO: Support multiple (>=3) inputs

        if (op == OPERATION::WHERE)
            CV_CheckEQ(inputs.size(), 3u, "");
        else
            CV_CheckEQ(inputs.size(), 2u, "");
        auto& inp0 = nodes[0].dynamicCast<InfEngineNgraphNode>()->node;
        auto& inp1 = nodes[1].dynamicCast<InfEngineNgraphNode>()->node;

        if (op != OPERATION::WHERE && inp0.get_element_type() != inp1.get_element_type()) {
            CV_Assert(inp0.get_element_type() == ov::element::f16 || inp0.get_element_type() == ov::element::f32);
            CV_Assert(inp1.get_element_type() == ov::element::f16 || inp1.get_element_type() == ov::element::f32);
            auto dtype = preferableTarget == DNN_TARGET_OPENCL_FP16 || preferableTarget == DNN_TARGET_MYRIAD ?
                        ov::element::f16 : ov::element::f32;
            if (inp0.get_element_type() != dtype)
                inp0 = std::make_shared<ov::op::v0::Convert>(inp0, dtype);
            if (inp1.get_element_type() != dtype)
                inp1 = std::make_shared<ov::op::v0::Convert>(inp1, dtype);
        }

        std::shared_ptr<ov::Node> node;
        if (op == OPERATION::ADD)
            node = std::make_shared<ov::op::v1::Add>(inp0, inp1);
        else if (op == OPERATION::PROD)
            node = std::make_shared<ov::op::v1::Multiply>(inp0, inp1);
        else if (op == OPERATION::EQUAL)
            node = std::make_shared<ov::op::v1::Equal>(inp0, inp1);
        else if (op == OPERATION::GREATER)
            node = std::make_shared<ov::op::v1::Greater>(inp0, inp1);
        else if (op == OPERATION::GREATER_EQUAL)
            node = std::make_shared<ov::op::v1::GreaterEqual>(inp0, inp1);
        else if (op == OPERATION::LESS)
            node = std::make_shared<ov::op::v1::Less>(inp0, inp1);
        else if (op == OPERATION::LESS_EQUAL)
            node = std::make_shared<ov::op::v1::LessEqual>(inp0, inp1);
        else if (op == OPERATION::AND)
            node = std::make_shared<ov::op::v1::LogicalAnd>(inp0, inp1);
        else if (op == OPERATION::OR)
            node = std::make_shared<ov::op::v1::LogicalOr>(inp0, inp1);
        else if (op == OPERATION::XOR)
            node = std::make_shared<ov::op::v1::LogicalXor>(inp0, inp1);
        else if (op == OPERATION::WHERE)
        {
            auto& inp2 = nodes[2].dynamicCast<InfEngineNgraphNode>()->node;
            node = std::make_shared<ov::op::v1::Select>(inp0, inp1, inp2);
        }
        // Ideally we should do this but int32 internal blobs are converted to float32 data type in inference.
        // TODO: Remove data type conversion when we have type inference.
        else if (op == OPERATION::MOD) {
            auto inp0_i64 = std::make_shared<ov::op::v0::Convert>(inp0, ov::element::i64);
            auto inp1_i64 = std::make_shared<ov::op::v0::Convert>(inp1, ov::element::i64);
            auto mod = std::make_shared<ov::op::v1::FloorMod>(inp0_i64, inp1_i64);
            node = std::make_shared<ov::op::v0::Convert>(mod, ov::element::f32);
        }
        else if (op == OPERATION::FMOD)
            node = std::make_shared<ov::op::v1::Mod>(inp0, inp1);
        else
            CV_Error(Error::StsNotImplemented, "Operation is not implemented for nGraph backend");
        return Ptr<BackendNode>(new InfEngineNgraphNode(node));
    }
#endif

#ifdef HAVE_VULKAN
    virtual Ptr<BackendNode> initVkCom(const std::vector<Ptr<BackendWrapper> > &inputs,
                                       std::vector<Ptr<BackendWrapper> > &outputs) CV_OVERRIDE
    {
        Ptr<vkcom::OpBase> op = makePtr<vkcom::OpNary>((vkcom::OpNary::OPERATION) this->op, helper.ninputs, helper.max_ndims, helper.shapes, helper.steps);
        return Ptr<BackendNode>(makePtr<VkComBackendNode>(inputs, op, outputs));
    }
#endif

};

Ptr<NaryEltwiseLayer> NaryEltwiseLayer::create(const LayerParams& params)
{
    return Ptr<NaryEltwiseLayer>(new NaryEltwiseLayerImpl(params));
}

}
}
