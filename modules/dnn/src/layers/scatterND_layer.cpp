// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "../op_inf_engine.hpp"
#include "../ie_ngraph.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/scatter_nd.hpp"
#endif

#include <algorithm> // for std::max & std::min
#include <atomic>

namespace cv { namespace dnn {

class ScatterNDLayerImpl CV_FINAL : public ScatterNDLayer
{
public:
    enum class REDUCTION
    {
        NONE = 1,
        ADD,
        MUL,
        MAX,
        MIN
    } reduction;

    ScatterNDLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);

        String reduction_name = toLowerCase(params.get<String>("reduction", "none"));
        if (reduction_name == "none")
            reduction = REDUCTION::NONE;
        else if (reduction_name == "add")
            reduction = REDUCTION::ADD;
        else if (reduction_name == "mul")
            reduction = REDUCTION::MUL;
        else if (reduction_name == "max")
            reduction = REDUCTION::MAX;
        else if (reduction_name == "min")
            reduction = REDUCTION::MIN;
        else
            CV_Error(cv::Error::StsBadArg, "Unknown reduction \"" + reduction_name + "\"");
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            // the CUDA kernel only overwrites, it has no reduction
            if (!netimpl_ || this->inputs.size() != 3 || reduction != REDUCTION::NONE)
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known unsupported one
            const int t = netimpl_->argData(this->inputs[0]).type;
            const int it = netimpl_->argData(this->inputs[1]).type;
            if (it >= 0 && it != CV_32S && it != CV_64S)
                return false;
            return t < 0 || t == CV_32F || t == CV_16F || t == CV_8S || t == CV_8U || t == CV_32S || t == CV_64S;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV ||
               (backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && reduction == REDUCTION::NONE);
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays inputs_arr,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        if (inputs_arr.depth(1) == CV_32S)
            return make_cuda_node_with_indices<cuda4dnn::ScatterNDOp, int32_t>(preferableTarget, inputs_arr.type(0),
                                                                                std::move(context->stream));
        CV_CheckDepthEQ(inputs_arr.depth(1), CV_64S, "ScatterND: indices must be int32 or int64");
        return make_cuda_node_with_indices<cuda4dnn::ScatterNDOp, int64_t>(preferableTarget, inputs_arr.type(0),
                                                                            std::move(context->stream));
    }
#endif

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), 3ull, "ScatterND: require three inputs.");

        size_t r = inputs[0].size(), q = inputs[1].size(), p = inputs[2].size(), k = inputs[1].back();
        CV_CheckEQ(r + q - inputs[1].back() - 1, p, "ScatterND: updates should have rank of data.dims + indices.dims - indices.size[-1] - 1");
        CV_CheckLE(k, r, "ScatterND: indices.shape[-1] must be less than (or equal to) the rank of input data.");

        for (int i = 0; i < q - 1; i++) // np.ndindex(indices.shape[-1])
        {
            CV_CheckEQ(inputs[2][i], inputs[1][i], "ScatterND: updates.shape[0 : rank(indices)-1] must equal to indices.shape[0 : rank(indices)-1].");
        }
        for (int i = q - 1, j = k, m = 0; i + m < p; m++)
        {
            CV_CheckEQ(inputs[2][i + m], inputs[0][j + m], "ScatterND: updates.shape[rank(indices)-1 : ] must equal to data[indices.shape[-1] : rank(data)-1].");
        }

        outputs.assign(1, inputs[0]);
        return false;
    }

    virtual void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)3, "");
        CV_CheckType(inputs[0], inputs[0] == CV_32F || inputs[0] == CV_32S || inputs[0] == CV_64S || inputs[0] == CV_16F || inputs[0] == CV_8U || inputs[0] == CV_8S || inputs[0] == CV_Bool ||
                                inputs[0] == CV_64F || inputs[0] == CV_16U || inputs[0] == CV_16S || inputs[0] == CV_32U || inputs[0] == CV_64U, "");
        CV_CheckType(inputs[1], inputs[1] == CV_64S || inputs[1] == CV_32S, "");
        CV_CheckTypeEQ(inputs[2], inputs[0], "");
        outputs.assign(1, inputs[0]);
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        if (inputs_arr.depth() == CV_16F) {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        const Mat& data = inputs[0];
        const Mat& indices = inputs[1];
        const Mat& updates = inputs[2];
        Mat& out = outputs[0];

        indexTypeDispatch(outputs[0].type(), indices.type(), data, indices, updates, out);
    }

    // NOTE: This impl does not check whether indices have duplicate entries.
    //       The last duplicate entry will overwrite the previous.
    template<typename T, typename T_INDEX, typename Functor>
    void forward_impl(const Functor &reduce_operation, const Mat &input_mat, const Mat &indices_mat, const Mat &updates_mat, Mat& output_mat) {
        input_mat.copyTo(output_mat);

        const auto &input_mat_shape = shape(input_mat);
        std::vector<size_t> input_mat_step(input_mat_shape.size());
        for (int i = 0; i < input_mat.dims; i++) {
            input_mat_step[i] = static_cast<size_t>(input_mat.step.p[i] / sizeof(T));
        }

        const int indices_mat_ndims = indices_mat.dims;
        const auto &indices_mat_shape = shape(indices_mat);

        const int updates_mat_ndims = updates_mat.dims;
        const auto &updates_mat_shape = shape(updates_mat);

        int indices_last_dim = indices_mat_shape[indices_mat_ndims - 1]; // last dim of indices

        size_t updates_size = 1;
        for (int i = indices_mat_ndims - 1; i < updates_mat_ndims; i++)
            updates_size *= updates_mat_shape[i];

        std::atomic<bool> outOfRange(false);
        auto fn = [&](const Range &r) {
            if (outOfRange.load(std::memory_order_relaxed))
                return;
            size_t indices_offset = static_cast<size_t>(r.start) * indices_last_dim,
                   updates_offset = static_cast<size_t>(r.start) * updates_size;
            const T_INDEX* indices_base = indices_mat.ptr<const T_INDEX>();
            const T* updates_base = updates_mat.ptr<const T>();
            T* output_base = output_mat.ptr<T>();
            bool localOutOfRange = false;
            for (int i = r.start; i < r.end && !localOutOfRange; i++) {
                const T_INDEX* indices = indices_base + indices_offset;
                size_t input_offset = 0;
                for (int j = 0; j < indices_last_dim; j++) {
                    const int64_t dim = input_mat_shape[j];
                    int64_t index = static_cast<int64_t>(indices[j]);
                    if (index < 0)
                        index += dim;
                    if (index < 0 || index >= dim) {
                        localOutOfRange = true;
                        break;
                    }
                    input_offset += static_cast<size_t>(index) * input_mat_step[j];
                }
                if (localOutOfRange)
                    break;

                const T* updates = updates_base + updates_offset;
                T* output = output_base + input_offset;
                for (size_t j = 0; j < updates_size; j++) {
                    output[j] = reduce_operation(output[j], updates[j]);
                }

                indices_offset += indices_last_dim;
                updates_offset += updates_size;
            }
            if (localOutOfRange)
                outOfRange.store(true, std::memory_order_relaxed);
        };

        size_t total = (size_t)(indices_mat.total() / indices_last_dim);
        double nstripes = (size_t)total * (indices_last_dim + updates_size) * (1 / 1024.0);
        parallel_for_(Range(0, total), fn, nstripes);

        if (outOfRange.load(std::memory_order_relaxed))
            CV_Error(Error::StsOutOfRange, "ScatterND: index out of range");
    }

    template<typename... Args>
    inline void indexTypeDispatch(const int type, const int index_type, Args&&... args)
    {
        switch (index_type)
        {
        case CV_32S:
            typeDispatch<int32_t>(type, std::forward<Args>(args)...);
            break;
        case CV_64S:
            typeDispatch<int64_t>(type, std::forward<Args>(args)...);
            break;
        default:
            CV_Error(cv::Error::BadDepth, "Unsupported type.");
        };
    }


    template<typename T_INDEX, typename... Args>
    inline void typeDispatch(const int type, Args&&... args)
    {
        switch (type)
        {
            case CV_Bool:
                reductionDispatch<bool, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_8U:
                reductionDispatch<uint8_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_8S:
                reductionDispatch<int8_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_16U:
                reductionDispatch<uint16_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_16S:
                reductionDispatch<int16_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32U:
                reductionDispatch<uint32_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32S:
                reductionDispatch<int32_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64U:
                reductionDispatch<uint64_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64S:
                reductionDispatch<int64_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32F:
                reductionDispatch<float, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64F:
                reductionDispatch<double, T_INDEX>(std::forward<Args>(args)...);
                break;
            default:
                CV_Error(cv::Error::BadDepth, "Unsupported type.");
        };
    }

    template<typename T, typename T_INDEX, typename... Args>
    inline void reductionDispatch(Args&&... args)
    {
        switch (reduction)
        {
            case REDUCTION::NONE:
            {
                auto rd = [](const T& a, const T& b) { return b; }; // a from input data, b from updates
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::ADD:
            {
                auto rd = [](const T& a, const T& b) { return a + b; };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MUL:
            {
                auto rd = [](const T& a, const T& b) { return a * b; };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MAX:
            {
                auto rd = [](const T& a, const T& b) { return std::max(a, b); };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MIN:
            {
                auto rd = [](const T& a, const T& b) { return std::min(a, b); };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            default:
                CV_Error(Error::StsBadArg, "Unsupported reduction.");
        };
    }

#ifdef HAVE_DNN_NGRAPH
    virtual Ptr<BackendNode> initNgraph(const std::vector<Ptr<BackendWrapper> >& inputs,
                                        const std::vector<Ptr<BackendNode> >& nodes) CV_OVERRIDE
    {
        auto scatterND = std::make_shared<ov::op::v3::ScatterNDUpdate>(
            nodes[0].dynamicCast<InfEngineNgraphNode>()->node,
            nodes[1].dynamicCast<InfEngineNgraphNode>()->node,
            nodes[2].dynamicCast<InfEngineNgraphNode>()->node);
        return Ptr<BackendNode>(new InfEngineNgraphNode(scatterND));
    }
#endif  // HAVE_DNN_NGRAPH
};

Ptr<ScatterNDLayer> ScatterNDLayer::create(const LayerParams& params)
{
    return makePtr<ScatterNDLayerImpl>(params);
}

}} // namespace cv::dnn
