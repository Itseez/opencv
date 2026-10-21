#include "../precomp.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/gather_nd.hpp"
#endif
#include <opencv2/dnn/shape_utils.hpp>

namespace cv { namespace dnn {

// elements per parallel_for_ stripe
static const double PARALLEL_GRANULARITY = 65536;

class GatherNDLayerImpl CV_FINAL : public GatherNDLayer
{
public:
    GatherNDLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        batch_dims = params.get<int>("batch_dims", 0);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || this->inputs.size() != 2)
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known unsupported one
            const int t = netimpl_->argData(this->inputs[0]).type;
            const int it = netimpl_->argData(this->inputs[1]).type;
            if (it >= 0 && it != CV_32S && it != CV_64S)
                return false;
            return t < 0 || t == CV_32F || t == CV_16F || t == CV_8S || t == CV_8U || t == CV_32S || t == CV_64S;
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
        return make_cuda_node_with_type<cuda4dnn::GatherNDOp>(preferableTarget, inputs_arr.type(0),
                                                              std::move(context->stream), batch_dims);
    }
#endif

    void getTypes(const std::vector<MatType>& inputs,
              const int requiredOutputs,
              const int requiredInternals,
              std::vector<MatType>& outputs,
              std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_Assert(inputs.size() == 2);

        MatType dataType = inputs[0];
        MatType indicesType = inputs[1];

        // Check that indices are always integer type
        CV_CheckType(indicesType, indicesType == CV_32S || indicesType == CV_64S,
                     "GatherND: indices must be CV_32S or CV_64S");

        CV_CheckType(dataType, dataType == CV_16F || dataType == CV_32F || dataType == CV_64F ||
                               dataType == CV_8S || dataType == CV_8U || dataType == CV_16U ||
                               dataType == CV_16S || dataType == CV_32U || dataType == CV_32S ||
                               dataType == CV_64U || dataType == CV_64S || dataType == CV_Bool,
                     "GatherND: unsupported data type");

        outputs.resize(1, dataType);
        internals.clear();
    }

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), 2ull, "GatherND: requires two inputs");
        const MatShape& data = inputs[0];
        const MatShape& indices = inputs[1];

        int r = data.size();
        int q = indices.size();
        int last_indices_dim = indices[q - 1];

        CV_CheckGE(r, 1, "GatherND: data rank must be >= 1");
        CV_CheckGE(q, 1, "GatherND: indices rank must be >= 1");
        CV_CheckLE(batch_dims, std::min(q, r), "GatherND: batch_dims must be <= min(q, r)");
        CV_CheckGE(last_indices_dim, 1, "GatherND: last dimension of indices must be >= 1");
        CV_CheckLE(last_indices_dim, r - batch_dims, "GatherND: last dimension of indices must be <= r - batch_dims");

        MatShape output_shape;
        output_shape.reserve(q - 1 + r - batch_dims - last_indices_dim);
        for (int i = 0; i < q - 1; ++i)
            output_shape.push_back(indices[i]);
        for (int i = batch_dims + last_indices_dim; i < r; ++i)
            output_shape.push_back(data[i]);

        outputs.assign(1, output_shape);
        return false;
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        const Mat& data = inputs[0];
        const Mat& indices = inputs[1];
        Mat& out = outputs[0];

        int itype = indices.depth();

        switch (itype) {
            case CV_32S: widthDispatch<int32_t>(data, indices, out); break;
            case CV_64S: widthDispatch<int64_t>(data, indices, out); break;
            default: CV_Error(Error::StsNotImplemented, "Unsupported indices type");
        }

    }

    // Gathering copies elements without interpreting them, so only the width matters.
    template <typename iT>
    void widthDispatch(const Mat& data, const Mat& indices, Mat& out)
    {
        switch (data.elemSize()) {
            case 1: forward_impl<iT, uint8_t>(data, indices, out); break;
            case 2: forward_impl<iT, uint16_t>(data, indices, out); break;
            case 4: forward_impl<iT, uint32_t>(data, indices, out); break;
            case 8: forward_impl<iT, uint64_t>(data, indices, out); break;
            default: CV_Error(Error::StsNotImplemented, "Unsupported data type");
        }
    }

    template <typename iT, typename dT>
    void forward_impl(const Mat& data, const Mat& indices, Mat& out)
    {
        CV_Assert(out.isContinuous());
        CV_Assert(indices.isContinuous());
        CV_Assert(data.isContinuous());


        const iT* indices_ptr = indices.ptr<iT>();
        const dT* data_ptr = data.ptr<dT>();
        dT* out_ptr = out.ptr<dT>();

        size_t r = data.dims;
        size_t q = indices.dims;
        size_t last_indices_dim = indices.size[q - 1];

        std::vector<int> data_strides(r);
        data_strides[r - 1] = 1;
        for (int i = r - 2; i >= 0; --i)
            data_strides[i] = data_strides[i + 1] * data.size[i + 1];

        std::vector<int> indices_strides(q);
        indices_strides[q - 1] = 1;
        for (int i = q - 2; i >= 0; --i)
            indices_strides[i] = indices_strides[i + 1] * indices.size[i + 1];

        if (out.total() == 0)
            return;

        const int outer_size = indices.total() / last_indices_dim;
        const int inner_size = out.total() / outer_size;
        const double nstripes = (double)outer_size * inner_size / PARALLEL_GRANULARITY;

        size_t num_slices_per_batch = 1;
        for (int d = batch_dims; d < static_cast<int>(q) - 1; ++d)
            num_slices_per_batch *= indices.size[d];

        parallel_for_(Range(0, outer_size), [&](const Range& range) {
            for (size_t i = range.start; i < range.end; ++i)
            {
                const iT* sliced_indices = indices_ptr + i * last_indices_dim;

                size_t offset = 0;
                for (size_t j = 0; j < last_indices_dim; ++j)
                {
                    offset += sliced_indices[j] * data_strides[batch_dims + j];
                }

                if (batch_dims > 0)
                {
                    const int batch_idx = i / num_slices_per_batch;
                    offset += (size_t)batch_idx * data_strides[batch_dims - 1];
                }
                // copy data from data to out
                std::memcpy(out_ptr + i * inner_size, data_ptr + offset, inner_size * sizeof(dT));
            }
        }, nstripes);
    }

private:
    int batch_dims;
};

Ptr<GatherNDLayer> GatherNDLayer::create(const LayerParams& params)
{
    return Ptr<GatherNDLayer>(new GatherNDLayerImpl(params));
}

}} // namespace cv::dnn
