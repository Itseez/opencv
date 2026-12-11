// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"

#include "net_impl.hpp"
#include "graph_partition.hpp"

#include <limits>

#ifdef HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN

#ifdef HAVE_ONNXRUNTIME
struct OrtNamesCache
{
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::unordered_map<std::string, int> input_name_to_index;
    std::unordered_map<std::string, int> output_name_to_index;

    explicit OrtNamesCache(Ort::Session& session)
    {
        Ort::AllocatorWithDefaultOptions allocator;

        const size_t ninputs = session.GetInputCount();
        input_names.reserve(ninputs);
        for (size_t i = 0; i < ninputs; ++i)
        {
            Ort::AllocatedStringPtr in = session.GetInputNameAllocated(i, allocator);
            std::string n = in ? std::string(in.get()) : std::string();
            input_name_to_index[n] = (int)i;
            input_names.push_back(std::move(n));
        }

        const size_t noutputs = session.GetOutputCount();
        output_names.reserve(noutputs);
        for (size_t i = 0; i < noutputs; ++i)
        {
            Ort::AllocatedStringPtr out = session.GetOutputNameAllocated(i, allocator);
            std::string n = out ? std::string(out.get()) : std::string();
            output_name_to_index[n] = (int)i;
            output_names.push_back(std::move(n));
        }
    }
};
#endif

#ifdef HAVE_ONNXRUNTIME
void Net::Impl::applyStagedOrtInputs()
{
    if (!ort_session || ort_staged_inputs.empty())
        return;

    if (!ort_names_cache)
        ort_names_cache = std::make_shared<OrtNamesCache>(*ort_session);

    OrtNamesCache& names = *ort_names_cache;
    const size_t ninputs = names.input_names.size();
    if (ninputs == 0)
        CV_Error(Error::StsError, "DNN/ORT: ORT session has no inputs");

    if (!netInputLayer)
    {
        netInputLayer = Ptr<DataLayer>(new DataLayer());
        netInputLayer->name = "ort_data_layer";
        netInputLayer->type = "Data";
    }
    if (netInputLayer->blobs.size() != ninputs)
        netInputLayer->blobs.resize(ninputs);

    for (size_t k = 0; k < ort_staged_inputs.size(); ++k)
    {
        const std::string& inpname = ort_staged_inputs[k].first;
        const Mat& inputMat = ort_staged_inputs[k].second;
        if (inputMat.empty())
            CV_Error(Error::StsBadArg, "DNN/ORT: Input blob is empty");

        size_t inputIdx = 0;
        if (inpname.empty())
        {
            if (ninputs != 1)
                CV_Error(Error::StsBadArg, "DNN/ORT: input name must be specified for models with multiple inputs");
            inputIdx = 0;
        }
        else
        {
            auto it = names.input_name_to_index.find(inpname);
            if (it == names.input_name_to_index.end())
                CV_Error_(Error::StsObjectNotFound, ("DNN/ORT: input '%s' is not found", inpname.c_str()));
            inputIdx = (size_t)it->second;
        }
        inputMat.copyTo(netInputLayer->blobs[inputIdx]);
    }
    ort_staged_inputs.clear();
}

static int cvTypeFromONNXElemType(const ONNXTensorElementDataType t)
{
    switch (t)
    {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:   return CV_32F;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:   return CV_8U;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:    return CV_8S;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:  return CV_16U;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:   return CV_16S;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:   return CV_32S;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:   return CV_64S;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:    return CV_8U;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:  return CV_64F;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return CV_16F;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:return CV_16BF;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:  return CV_32U;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:  return CV_64U;
    default:
        return -1;
    }
}

static Ort::Value createOrtTensorFromMat(Ort::Session& session,
                                        size_t inputIdx,
                                        const Ort::MemoryInfo& memory_info,
                                        Mat& inputBlob,
                                        std::vector<int64_t>& inputDims,
                                        ONNXTensorElementDataType& in_elem_type)
{
    Ort::TypeInfo in_type_info = session.GetInputTypeInfo(inputIdx);
    Ort::ConstTensorTypeAndShapeInfo in_tensor_info = in_type_info.GetTensorTypeAndShapeInfo();
    in_elem_type = in_tensor_info.GetElementType();

    const int cvInType = cvTypeFromONNXElemType(in_elem_type);
    if (cvInType < 0)
        CV_Error_(Error::StsNotImplemented, ("DNN/ORT: unsupported ORT input element type: %d", (int)in_elem_type));

    if (inputBlob.type() != cvInType)
        inputBlob.convertTo(inputBlob, cvInType);

    if (!inputBlob.isContinuous())
        inputBlob = inputBlob.clone();

    inputDims.clear();
    inputDims.reserve((size_t)inputBlob.dims);
    for (int i = 0; i < inputBlob.dims; i++)
        inputDims.push_back((int64_t)inputBlob.size[i]);

    const size_t nbytes = (size_t)inputBlob.total() * inputBlob.elemSize();
    OrtValue* input_tensor_raw = nullptr;
    Ort::ThrowOnError(Ort::GetApi().CreateTensorWithDataAsOrtValue(
        memory_info,
        inputBlob.data,
        nbytes,
        inputDims.data(),
        inputDims.size(),
        in_elem_type,
        &input_tensor_raw));
    return Ort::Value(input_tensor_raw);
}

std::vector<Mat> Net::Impl::runOrtSession(std::vector<Mat> inputBlobs, const std::vector<int>& outIdxs)
{
    CV_Assert(this->ort_session);
    Ort::Session& session = *this->ort_session;

    if (!this->ort_names_cache)
        this->ort_names_cache = std::make_shared<OrtNamesCache>(session);

    OrtNamesCache& names = *this->ort_names_cache;
    if (names.input_names.empty())
        CV_Error(Error::StsError, "DNN/ORT: ORT session has no inputs");
    if (names.output_names.empty())
        CV_Error(Error::StsError, "DNN/ORT: ORT session has no outputs");

    const size_t ninputs = names.input_names.size();
    if (inputBlobs.size() != ninputs)
        CV_Error_(Error::StsBadArg, ("DNN/ORT: expected %zu inputs, but got %zu", ninputs, inputBlobs.size()));

    std::vector<const char*> in_names;
    in_names.reserve(ninputs);
    for (size_t i = 0; i < ninputs; ++i)
        in_names.push_back(names.input_names[i].c_str());

    std::vector<const char*> out_names;
    if (outIdxs.empty())
    {
        out_names.reserve(names.output_names.size());
        for (const std::string& n : names.output_names)
            out_names.push_back(n.c_str());
    }
    else
    {
        out_names.reserve(outIdxs.size());
        for (int idx : outIdxs)
        {
            CV_CheckGE(idx, 0, "DNN/ORT: output index must be non-negative");
            CV_CheckLT((size_t)idx, names.output_names.size(), "DNN/ORT: output index is out of range");
            out_names.push_back(names.output_names[(size_t)idx].c_str());
        }
    }

    static const Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    std::vector<Ort::Value> input_tensors;
    input_tensors.reserve(ninputs);
    for (size_t i = 0; i < ninputs; ++i)
    {
        if (inputBlobs[i].empty())
            CV_Error_(Error::StsError, ("DNN/ORT: input '%s' is empty", names.input_names[i].c_str()));

        std::vector<int64_t> inputDims;
        ONNXTensorElementDataType in_elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        input_tensors.push_back(createOrtTensorFromMat(session, i, memory_info, inputBlobs[i], inputDims, in_elem_type));
    }

    std::vector<Ort::Value> output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        in_names.data(), input_tensors.data(), input_tensors.size(),
        out_names.data(), out_names.size());
    if (profilingMode != DNN_PROFILE_NONE) ort_profile_runs++;

    CV_CheckEQ(output_tensors.size(), out_names.size(), "DNN/ORT: ORT returned unexpected number of outputs");

    std::vector<Mat> results;
    results.reserve(output_tensors.size());

    for (Ort::Value& outv : output_tensors)
    {
        Ort::TensorTypeAndShapeInfo shape_info = outv.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> out_shape = shape_info.GetShape();

        std::vector<int> out_dims;
        out_dims.reserve(out_shape.size());
        for (int64_t d : out_shape)
        {
            if (d < 0)
                CV_Error(Error::StsError, "DNN/ORT: dynamic output shapes are not supported at runtime");
            if (d > (int64_t)std::numeric_limits<int>::max())
                CV_Error(Error::StsError, "DNN/ORT: output shape dimension is too large");
            out_dims.push_back((int)d);
        }

        const ONNXTensorElementDataType out_elem_type = shape_info.GetElementType();
        const int cvOutType = cvTypeFromONNXElemType(out_elem_type);
        if (cvOutType < 0)
            CV_Error_(Error::StsNotImplemented, ("DNN/ORT: unsupported ORT output element type: %d", (int)out_elem_type));

        uint8_t* out_bytes = outv.GetTensorMutableData<uint8_t>();
        Mat view(out_dims, cvOutType, out_bytes);
        results.push_back(view.clone());  // detach from ORT-owned memory
    }

    return results;
}
#endif

std::string modelFormatToString(ModelFormat modelFormat)
{
    return
        modelFormat == DNN_MODEL_ONNX ? "ONNX" :
        modelFormat == DNN_MODEL_TFLITE ? "TFLite" : "Unknown/Generic";
}

std::string argKindToString(ArgKind kind)
{
    return
        kind == DNN_ARG_CONST ? "Const" :
        kind == DNN_ARG_INPUT ? "Input" :
        kind == DNN_ARG_OUTPUT ? "Output" :
        kind == DNN_ARG_TEMP ? "Temp" :
        kind == DNN_ARG_PATTERN ? "Pattern" : "???";
}

ArgData::ArgData()
{
    kind = DNN_ARG_EMPTY;
    type = -1;
}

class GraphImpl : public Graph
{
public:
    GraphImpl(Net::Impl* netimpl, const std::string& name,
              const std::vector<Arg>& inputs)
    {
        netimpl_ = netimpl;
        name_ = name;
        inputs_ = inputs;
    }

    virtual ~GraphImpl()
    {
    }

    virtual std::string name() const override { return name_; }
    virtual bool empty() const override { return prog_.empty(); }
    virtual void clear() override
    {
        prog_.clear();
    }

    /*Ptr<Graph> clone(Net* newnet) const
    {
        Graph g = std::make_shared<GraphData>((newnet ? *newnet : *net_), name_, inputs_, ispattern_);
        g->outputs_ = outputs_;
        g->backend_ = backend_;
        // don't copy optigraph_. It has to be re-created
        for (auto n : prog_) {
            g->prog_.push_back(n->clone(g->net_));
        }
        return g;
    }*/

    virtual const std::vector<Arg>& append(Ptr<LayerInfo>& op,
                const std::vector<std::string>& outnames) override
    {
        CV_Assert(op);
        int i, noutputs = (int)outnames.size();
        //CV_Assert(op->minNumOutputs() <= noutputs && noutputs <= op->maxNumOutputs());

        op->outputs.resize(noutputs);
        for (i = 0; i < noutputs; i++) {
            Arg outarg = netimpl_->getArg(outnames[i]);
            ArgKind kind = netimpl_->argKind(outarg);
            CV_Assert(kind == DNN_ARG_TEMP || kind == DNN_ARG_OUTPUT);
            op->outputs[i] = outarg;
        }

        prog_.push_back(op);
        return op->outputs;
    }

    virtual Arg append(Ptr<LayerInfo>& op,
               const std::string& outname) override
    {
        std::vector<std::string> outnames = {outname};
        const std::vector<Arg>& outputs = append(op, outnames);
        CV_Assert(outputs.size() == 1);
        return outputs[0];
    }

    virtual std::ostream& dump(std::ostream& strm, int indent, bool comma) override
    {
        CV_Assert(netimpl_);
        size_t ninputs = inputs_.size(), noutputs = outputs_.size();
        int delta_indent = netimpl_->dump_indent;
        int subindent = indent + delta_indent;
        int argindent = subindent + delta_indent;
        strm << "{\n";
        prindent(strm, subindent);
        strm << "name: ";
        if (name_.empty())
            strm << "<noname>\n";
        else
            strm << '\"' << name_ << "\"\n";
        prindent(strm, subindent);
        strm << "inputs: [\n";
        for (size_t i = 0; i < ninputs; i++) {
            netimpl_->dumpArg(strm, inputs_[i], argindent, i+1 < ninputs, true);
        }
        prindent(strm, subindent);
        strm << "],\n";
        prindent(strm, subindent);
        strm << "outputs: [\n";
        for (size_t i = 0; i < noutputs; i++) {
            netimpl_->dumpArg(strm, outputs_[i], argindent, i+1 < noutputs, true);
        }
        prindent(strm, subindent);
        strm << "],\n";
        prindent(strm, subindent);
        strm << "layers: [\n";
        size_t nlayers = prog_.size();
        for (size_t i = 0; i < nlayers; i++) {
            prindent(strm, argindent);
            strm << "// op #" << i << "\n";
            const Ptr<LayerInfo>& op = prog_[i];
            op->dump(strm, argindent, i+1 < nlayers);
        }
        prindent(strm, subindent);
        strm << "]\n";
        prindent(strm, indent);
        strm << '}';
        if (comma)
            strm << ',';
        strm << '\n';
        return strm;
    }

    //virtual Net* net() const override { return net_; }
    virtual const std::vector<Arg>& inputs() const override { return inputs_; }
    virtual const std::vector<Arg>& outputs() const override { return outputs_; }

    virtual void setOutputs(const std::vector<Arg>& outputs) override {
        CV_Assert(netimpl_);
        netimpl_->checkArgs(outputs);
        outputs_ = outputs;
    }
    virtual const std::vector<Ptr<LayerInfo> >& prog() const override { return prog_; }
    virtual int opBackend(int opidx) const override
    {
        return (opidx >= 0 && opidx < (int)execBackend_.size()) ? execBackend_[opidx]
                                                                : DNN_BACKEND_OPENCV;
    }
    virtual void setProg(const std::vector<Ptr<LayerInfo> >& newprog) override
    {
        prog_ = newprog;
        exec_.clear();
        execBackend_.clear();
        hostShapeOp_.clear();
        inH2D_.clear();
        outD2H_.clear();
    }

    Net::Impl* netimpl_;
    std::string name_;
    std::vector<Arg> inputs_;
    std::vector<Arg> outputs_;
    std::vector<Ptr<LayerInfo> > prog_;
    std::vector<Ptr<Layer> > exec_;
    std::vector<int> execBackend_;
    std::vector<uchar> hostShapeOp_;  // op computes shape values on the host inside a CUDA graph
    std::vector<std::vector<uchar> > inH2D_;
    std::vector<std::vector<uchar> > outD2H_;
};

Ptr<Graph> Graph::create(void* netimpl, const std::string& name,
                         const std::vector<Arg>& inputs)
{
    return Ptr<Graph>(new GraphImpl(reinterpret_cast<Net::Impl*>(netimpl), name, inputs));
}

Graph::~Graph() {}

bool Net::Impl::isConstArg(Arg arg) const
{
    return argKind(arg) == DNN_ARG_CONST;
}

const ArgData& Net::Impl::argData(Arg arg) const
{
    CV_Assert((size_t)arg.idx < args.size());
    return args[arg.idx];
}

const std::string& Net::Impl::argName(Arg arg) const
{
    return argData(arg).name;
}

ArgKind Net::Impl::argKind(Arg arg) const
{
    return argData(arg).kind;
}

Mat& Net::Impl::argTensor(Arg arg) const
{
    const ArgData& adata = argData(arg);
    if (adata.kind == DNN_ARG_TEMP) {
        CV_Assert(__tensors__.at(arg.idx).empty());
        int bufidx = bufidxs.at(arg.idx);
        CV_Assert(bufidx >= 0);
        return const_cast<Mat&>(buffers.at(bufidx));
    }
    return const_cast<Mat&>(__tensors__.at(arg.idx));
}

Arg Net::Impl::getArg(const std::string& name)
{
    auto it = argnames.find(name);
    if (it != argnames.end()) {
        return Arg((int)it->second);
    }
    return newArg(name, DNN_ARG_TEMP);
}

bool Net::Impl::haveArg(const std::string& name) const
{
    return argnames.find(name) != argnames.end();
}

Arg Net::Impl::newConstArg(const std::string& name, const Mat& m)
{
    if (name.empty()) {
        CV_Assert(m.empty());
        return Arg();
    }
    Arg arg = newArg(name, DNN_ARG_CONST, true);
    __tensors__[arg.idx] = m;
    ArgData& adata = args[arg.idx];
    adata.type = m.type();
    adata.shape = m.shape();
    return arg;
}

void Net::Impl::aliasArg(const std::string& name, Arg arg)
{
    CV_Assert(!name.empty() && arg.idx > 0);
    CV_Assert(argnames.find(name) == argnames.end());
    argnames.insert(std::make_pair(name, (int64_t)arg.idx));
}

Arg Net::Impl::newArg(const std::string& name, ArgKind kind, bool allowEmptyName)
{
    CV_Assert(allowEmptyName || !name.empty());
    int idx = (int)args.size();

    if (!name.empty()) {
        CV_Assert(argnames.find(name) == argnames.end());
        argnames.insert(std::make_pair(name, (int64_t)idx));
    }

    ArgData adata;
    adata.name = name;
    adata.kind = kind;
    args.push_back(adata);
    __tensors__.push_back(Mat());
    bufidxs.push_back(-1);

    return Arg(idx);
}

int Net::Impl::findDim(const std::string& dimname, bool insert)
{
    if (!dimname.empty()) {
        auto it = dimnames.find(dimname);
        if (it != dimnames.end()) {
            return (int)it->second;
        }
    }
    if (!insert) {
        CV_Error_(Error::StsObjectNotFound, ("symbolic dimension '%s' is not found",
                                             dimname.empty() ? "<some unique name>" : dimname.c_str()));
    }
    int value = -(int)dimnames_vec.size() - 1;
    std::string inserted_dimname = dimname.empty() ? format("N!%d", -value) : dimname;
    dimnames.insert(std::make_pair(inserted_dimname, (int64_t)value));
    dimnames_vec.push_back(inserted_dimname);
    return value;
}

Ptr<Graph> Net::Impl::newGraph(const std::string& name_, const std::vector<Arg>& inpargs, bool ismain)
{
    if (ismain)
        globGraphIdx = 0;
    std::string name = name_;
    if (name_.empty())
        name = ismain ? std::string("main") : format("subgraph_%d", globGraphIdx);
    globGraphIdx++;
    Ptr<Graph> graph = Graph::create(this, name, inpargs);
    if (ismain)
        mainGraph = graph;
    return graph;
}

// No half kernels yet, so half constants are widened just as setGraphInput() widens inputs.
void Net::Impl::widenHalfConstants()
{
    if (enableFP16)
        return;
    size_t nargs = args.size();
    __tensors__.resize(nargs);
    for (size_t i = 1; i < nargs; i++) {
        ArgData& adata = args[i];
        if (adata.kind != DNN_ARG_CONST ||
            (adata.type != CV_16F && adata.type != CV_16BF))
            continue;
        Mat& t = __tensors__[i];
        if (!t.empty()) {
            Mat widened;
            widened.fit(t.shape(), accuracy);
            t.convertTo(widened, accuracy);
            t = widened;
        }
        adata.type = accuracy;
    }
}

void Net::Impl::prepareForInference()
{
#ifdef HAVE_ONNXRUNTIME
    if (this->ort_session)
    {
        prepared = true;
        return;
    }
#endif

    if (!prepared) {
        widenHalfConstants();
        fuseQDQ();
        constFold();
        constArgs();
        fuseChains();
        totalLayers = updateGraphOfs(mainGraph, 0, true);
        prepared = true;
    }
}

static const char* backendName(int backendId)
{
    return backendId == DNN_BACKEND_CUDA ? "CUDA" : backendId == DNN_BACKEND_OPENCV ? "CPU" : "accelerator";
}

#ifdef HAVE_CUDA
// A dynamic op stays on CUDA only if getMemoryShapes() reads its value inputs through
// argTensor(), i.e. the host copies forwardGraph() downloads before the op runs.
static bool isHostSizedDynamicOp(const std::string& type)
{
    static const std::set<std::string> ops = {
        "Reshape2", "Expand2", "Squeeze", "Unsqueeze", "Slice2", "ConstantOfShape", "Tile2"
    };
    return ops.count(type) != 0;
}

static void unmarkHostOp(const std::vector<Ptr<LayerInfo> >& prog, std::vector<uchar>& hostShapeOp,
                         std::vector<uchar>& hostArg, size_t k)
{
    hostShapeOp[k] = 0;
    for (const Arg& out : prog[k]->outputs)
        if (!out.empty())
            hostArg[out.idx] = 0;
}

// Shape and the small ops on its values run on the host, so the dynamic ops they size never wait for the device.
static void markHostShapeOps(const Net::Impl& net, const std::vector<Ptr<LayerInfo> >& prog,
                             std::vector<uchar>& hostShapeOp)
{
    static const std::set<std::string> hostShapeOpTypes = {
        "Shape", "Gather2", "Concat2", "Unsqueeze", "Squeeze", "Slice2", "Cast2", "NaryEltwise", "Not", "Reshape2"
    };
    const size_t nops = prog.size();
    std::vector<uchar> hostArg(net.args.size(), 0);
    std::vector<int> producer(net.args.size(), -1);
    for (size_t i = 0; i < nops; i++) {
        const Ptr<LayerInfo>& op = prog[i];
        if (!op)
            continue;
        for (const Arg& out : op->outputs)
            if (!out.empty())
                producer[out.idx] = (int)i;
        if (!hostShapeOpTypes.count(op->type))
            continue;
        bool anyHost = false, allHost = true;
        for (const Arg& inp : op->inputs) {
            if (inp.empty() || net.isConstArg(inp))
                continue;
            anyHost |= hostArg[inp.idx] != 0;
            allHost &= hostArg[inp.idx] != 0;
        }
        if (op->type != "Shape" && !(anyHost && allHost))
            continue;
        hostShapeOp[i] = 1;
        for (const Arg& out : op->outputs)
            if (!out.empty())
                hostArg[out.idx] = 1;
    }
    // a host value read as device data would need an upload every forward, so that chain stays on CUDA
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = nops; i-- > 0;) {
            const Ptr<LayerInfo>& op = prog[i];
            if (!op)
                continue;
            const size_t ninp = op->inputs.size();
            if (hostShapeOp[i]) {
                // a host op fed by an unmarked producer would have to download from the device
                for (const Arg& inp : op->inputs) {
                    if (op->type != "Shape" && !inp.empty() && !net.isConstArg(inp) && !hostArg[inp.idx]) {
                        unmarkHostOp(prog, hostShapeOp, hostArg, i);
                        changed = true;
                        break;
                    }
                }
                continue;
            }
            const bool sizedOnHost = op->dynamicOutputShapes() && isHostSizedDynamicOp(op->type);
            for (size_t j = 0; j < ninp; j++) {
                Arg inp = op->inputs[j];
                if (inp.empty() || !hostArg[inp.idx] || (sizedOnHost && (j > 0 || ninp == 1)))
                    continue;
                unmarkHostOp(prog, hostShapeOp, hostArg, (size_t)producer[inp.idx]);
                changed = true;
            }
        }
    }
}

// Why @p op cannot run on CUDA, or an empty string if the CUDA table accepts it.
static std::string cudaPlacementBlocker(const Net::Impl& net, const Ptr<LayerInfo>& op)
{
    if (net.isAccelBlocked(op.get()))
        return "it failed on CUDA in an earlier forward";
    if (op->subgraphs())
        return "control-flow bodies stay on CPU";
    if (op->dynamicOutputShapes() && !isHostSizedDynamicOp(op->type))
        return "it has dynamic output shapes";
    if (!LayerFactory::isExecSupported(op->type, DNN_BACKEND_CUDA))
        return "there is no CUDA exec for it";
    if (!LayerFactory::isExecSupported(op->type, DNN_BACKEND_CUDA, net.onnx_opset))
        return cv::format("its CUDA exec does not support opset %d", net.onnx_opset);
    return std::string();
}
#endif

void Net::Impl::planOpPlacement(const Ptr<Graph>& graph, bool useCUDA,
                                std::vector<int>& placement, std::vector<Ptr<Layer> >& accelExecs)
{
    GraphImpl* g = static_cast<GraphImpl*>(graph.get());
    const std::vector<Ptr<LayerInfo> >& prog = g->prog_;
    const size_t nops = prog.size();
    placement.assign(nops, DNN_BACKEND_OPENCV);
    accelExecs.assign(nops, Ptr<Layer>());

    if (partitionPlanned) {
        // Ops added after planning (TransformLayout) are host-side layout conversions.
        for (size_t i = 0; i < nops; i++) {
            const Ptr<LayerInfo>& op = prog[i];
            auto it = op ? plannedBackend.find(op.get()) : plannedBackend.end();
            if (it == plannedBackend.end() || it->second == DNN_BACKEND_OPENCV)
                continue;
            if (it->second == PLACED_ON_HOST) {
                g->hostShapeOp_[i] = 1;
                continue;
            }
#ifdef HAVE_CUDA
            if (it->second == DNN_BACKEND_CUDA && cudaInfo)
                accelExecs[i] = LayerFactory::createExec(op->type, DNN_BACKEND_CUDA, op, &cudaInfo->context);
#endif
            if (accelExecs[i])
                placement[i] = it->second;
            else
                CV_LOG_WARNING(NULL, cv::format("DNN/NewEngine: op '%s' (%s) was planned for %s but its exec "
                                                "could not be created again; running it on CPU",
                                                op->name.c_str(), op->type.c_str(), backendName(it->second)));
        }
        return;
    }

#ifdef HAVE_CUDA
    if (useCUDA && cudaInfo) {
        markHostShapeOps(*this, prog, g->hostShapeOp_);
        for (size_t i = 0; i < nops; i++) {
            const Ptr<LayerInfo>& op = prog[i];
            if (!op || g->hostShapeOp_[i])
                continue;
            std::string reason = cudaPlacementBlocker(*this, op);
            if (reason.empty()) {
                accelExecs[i] = LayerFactory::createExec(op->type, DNN_BACKEND_CUDA, op, &cudaInfo->context);
                if (!accelExecs[i])
                    reason = "its CUDA exec declined this configuration";
            }
            if (!reason.empty()) {
                CV_LOG_INFO(NULL, cv::format("DNN/NewEngine: op '%s' (%s) stays on CPU: %s",
                                             op->name.c_str(), op->type.c_str(), reason.c_str()));
                continue;
            }
            placement[i] = DNN_BACKEND_CUDA;
        }

        const std::vector<int> supported = placement;
        demoteShortRuns(prog, g->hostShapeOp_, placement, minAccelSubgraphSize);
        bool anyAccel = false;
        for (size_t i = 0; i < nops; i++) {
            if (placement[i] != supported[i]) {
                accelExecs[i].release();
                CV_LOG_INFO(NULL, cv::format("DNN/NewEngine: op '%s' (%s) moved to CPU: its CUDA run is shorter "
                                             "than OPENCV_DNN_MIN_SUBGRAPH_SIZE=%zu ops",
                                             prog[i]->name.c_str(), prog[i]->type.c_str(), minAccelSubgraphSize));
            }
            anyAccel |= placement[i] != DNN_BACKEND_OPENCV;
        }
        if (!anyAccel)
            g->hostShapeOp_.assign(nops, 0);  // nothing is on the device, so no op needs a host fast path
    }
#else
    CV_UNUSED(useCUDA);
#endif

    for (size_t i = 0; i < nops; i++) {
        if (prog[i])
            plannedBackend[prog[i].get()] = g->hostShapeOp_[i] ? (int)PLACED_ON_HOST : placement[i];
    }
}

bool Net::Impl::isPlannedForAccelerator(const LayerInfo* op) const
{
    auto it = plannedBackend.find(op);
    return it != plannedBackend.end() && it->second != DNN_BACKEND_OPENCV && it->second != PLACED_ON_HOST;
}

static void logPartition(const std::string& graphName, const std::vector<Ptr<LayerInfo> >& prog,
                         const std::vector<GraphSegment>& segments,
                         const std::vector<ArgTransition>& transitions, const Net::Impl& net)
{
    std::ostringstream strm;
    strm << "DNN/NewEngine: graph '" << graphName << "' runs as " << segments.size() << " segment(s):";
    for (const GraphSegment& s : segments)
        strm << " " << backendName(s.backend) << " #" << s.first << "-#" << s.last << " (" << s.nops << " ops)";
    strm << "; " << transitions.size() << " transition(s)";
    const size_t maxShown = 32;
    for (size_t k = 0; k < transitions.size() && k < maxShown; k++) {
        const ArgTransition& t = transitions[k];
        strm << (k == 0 ? ": '" : ", '") << net.argName(t.arg) << "' " << backendName(t.from)
             << "->" << backendName(t.to);
        if (t.consumer >= 0)
            strm << " before '" << prog[t.consumer]->name << "'";
        else
            strm << " as graph output";
    }
    if (transitions.size() > maxShown)
        strm << ", ...";
    CV_LOG_INFO(NULL, strm.str());
}

void Net::Impl::finalizeGraph(const Ptr<Graph>& graph, bool useCUDA)
{
    GraphImpl* g = static_cast<GraphImpl*>(graph.get());
    const std::vector<Ptr<LayerInfo> >& prog = g->prog_;
    size_t i, nops = prog.size();
    g->exec_.assign(nops, Ptr<Layer>());
    g->execBackend_.assign(nops, DNN_BACKEND_OPENCV);
    g->hostShapeOp_.assign(nops, 0);

    // Each op runs on the accelerator if its table accepts it, else on CPU; forwardGraph() moves a
    // tensor between host and device when its dirty flags say the other side holds the fresh copy.
    std::vector<int> placement;
    std::vector<Ptr<Layer> > accelExecs;
    planOpPlacement(graph, useCUDA, placement, accelExecs);

    for (i = 0; i < nops; i++) {
        const Ptr<LayerInfo>& op = prog[i];
        if (!op)
            continue;

        // recurse into subgraphs (If/Loop bodies) first
        const std::vector<Ptr<Graph> >* subs = op->subgraphs();
        if (subs) {
            for (const Ptr<Graph>& sub : *subs)
                finalizeGraph(sub, useCUDA);
        }

        Ptr<Layer> exec = accelExecs[i];
        int backend = DNN_BACKEND_OPENCV;
        if (exec) {
            exec->preferableTarget = preferableTarget;
            backend = placement[i];
        }
        if (!exec) {
            exec = LayerFactory::createExec(op->type, DNN_BACKEND_OPENCV, op, nullptr);
            if (!exec)
                exec = op.dynamicCast<Layer>();
            backend = DNN_BACKEND_OPENCV;
        }
        CV_Assert(exec);
        if (useCUDA && backend == DNN_BACKEND_OPENCV)
            exec->preferableTarget = DNN_TARGET_CPU;
        // Re-finalize can hand back the same object, so reset state for the new backend.
        exec->packedWeightEpoch = 0;
        exec->finalizedOnce = false;
        exec->lastInpShapes.clear();
        exec->lastInpTypes.clear();
        g->exec_[i] = exec;
        g->execBackend_[i] = backend;
        CV_LOG_INFO(NULL, cv::format("DNN/NewEngine: finalize op #%zu '%s' (%s) -> %s",
                    i, op->name.c_str(), op->type.c_str(), backendName(backend)));
    }

    // the second pass sees the final program, TransformLayout ops included
    if (useCUDA && partitionPlanned) {
        std::vector<uchar> constArg(args.size(), 0);
        for (size_t a = 0; a < args.size(); a++)
            constArg[a] = args[a].kind == DNN_ARG_CONST;
        std::vector<GraphSegment> segments;
        std::vector<ArgTransition> transitions;
        buildSegments(prog, g->hostShapeOp_, g->execBackend_, g->outputs_, constArg, segments, transitions);
        logPartition(graph->name(), prog, segments, transitions, *this);
    }
}

void Net::Impl::saveFusedSnapshot()
{
    fusedSnapshot.clear();
    for (const Ptr<Graph>& g : allgraphs) {
        FusedGraphSnapshot snap;
        snap.graph = g;
        const std::vector<Ptr<LayerInfo> >& prog = g->prog();
        snap.prog = prog;
        snap.inputs.reserve(prog.size());
        snap.outputs.reserve(prog.size());
        for (const Ptr<LayerInfo>& op : prog) {
            snap.inputs.push_back(op ? op->inputs : std::vector<Arg>());
            snap.outputs.push_back(op ? op->outputs : std::vector<Arg>());
        }
        fusedSnapshot.push_back(std::move(snap));
    }
}

void Net::Impl::restoreFusedSnapshot()
{
    // Roll the graph back to its post-fusion state: undo the layer-input rewiring
    // and remove the TransformLayout ops inserted by a previous useBlockLayout().
    for (const FusedGraphSnapshot& snap : fusedSnapshot) {
        for (size_t i = 0; i < snap.prog.size(); i++) {
            const Ptr<LayerInfo>& op = snap.prog[i];
            if (!op)
                continue;
            op->inputs = snap.inputs[i];
            op->outputs = snap.outputs[i];
        }
        snap.graph->setProg(snap.prog);
    }
    totalLayers = updateGraphOfs(mainGraph, 0, true);
}

void Net::Impl::finalize()
{
#ifdef HAVE_ONNXRUNTIME
    if (ort_session)
        return;  // ONNX Runtime manages its own execution session
#endif
    if (!mainGraph)
        return;
    if (!prepared)
        prepareForInference();
    if (finalized)
        return;

    // Snapshot the fused graph once so finalize() can re-run cleanly on a
    // backend/target change (block layout + buffer assignment are destructive).
    if (!fusedSnapshotValid) {
        saveFusedSnapshot();
        fusedSnapshotValid = true;
    } else {
        restoreFusedSnapshot();
    }

    bool useCUDA = false;
#ifdef HAVE_CUDA
    cudaArgBuffers.clear();
    cudaArgHostDirty.clear();
    cudaArgDeviceDirty.clear();
    cudaTempBuffers.clear();
    cudaPooledArg.clear();
    cudaWholeGraph = cudaAnyOp = false;
    cudaGraphReset();  // the recorded graph wrote into the buffers released here
    if (preferableBackend == DNN_BACKEND_CUDA && haveCUDA()) {
        useCUDA = true;
        if (!cudaInfo) {
            cuda4dnn::csl::CSLContext context;
            context.stream = cuda4dnn::csl::Stream(true);
            context.cublas_handle = cuda4dnn::csl::cublas::Handle(context.stream, useTF32);
            context.cudnn_handle = cuda4dnn::csl::cudnn::Handle(context.stream, useTF32);
            cudaInfo = std::make_unique<CudaInfo_t>(std::move(context));
        }
    }
#endif

    CV_LOG_INFO(NULL, cv::format("DNN/NewEngine: finalize() backend=%d target=%d useCUDA=%d over %zu graph(s)",
                preferableBackend, preferableTarget, (int)useCUDA, allgraphs.size()));

    // an accelerated run shorter than this goes back to CPU, since its transfers would cost more than it saves
    minAccelSubgraphSize = utils::getConfigurationParameterSizeT("OPENCV_DNN_MIN_SUBGRAPH_SIZE", 3);
    plannedBackend.clear();
    partitionPlanned = false;
    for (const Ptr<Graph>& g : allgraphs)
        finalizeGraph(g, useCUDA);
    partitionPlanned = true;
    useBlockLayout();
    // TransformLayout nodes only exist from here on; fuse residual Adds into
    // them, and leave every layer already fused before the snapshot alone.
    fuseTransformLayoutChains();
    assignBuffers();
    totalLayers = updateGraphOfs(mainGraph, 0, true);

    for (const Ptr<Graph>& g : allgraphs)
        finalizeGraph(g, useCUDA);
#ifdef HAVE_CUDA
    if (useCUDA)
        planCudaBuffers();
#endif

    finalized = true;
}

#ifdef HAVE_CUDA
// Temps that only CUDA ops touch share device buffers by lifetime, as their host buffers do; a temp the
// host also touches keeps its own, so its dirty flags never describe storage another tensor took over.
void Net::Impl::planCudaBuffers()
{
    enum { ON_HOST = 1, ON_DEVICE = 2 };
    std::vector<uchar> touched(args.size(), 0);
    cudaWholeGraph = cudaAnyOp = false;
    for (const Ptr<Graph>& graph : allgraphs) {
        const GraphImpl* g = static_cast<const GraphImpl*>(graph.get());
        const std::vector<Ptr<LayerInfo> >& prog = g->prog_;
        if (graph != mainGraph) {
            // the parent graph writes a subgraph's inputs and reads its outputs on the host
            for (const Arg& a : graph->inputs())
                if (!a.empty())
                    touched[a.idx] |= ON_HOST;
            for (const Arg& a : graph->outputs())
                if (!a.empty())
                    touched[a.idx] |= ON_HOST;
        }
        bool anyCUDA = false, anyCPU = false;
        for (size_t i = 0; i < prog.size(); i++) {
            const Ptr<LayerInfo>& op = prog[i];
            if (!op)
                continue;
            const bool hostOp = i < g->hostShapeOp_.size() && g->hostShapeOp_[i];
            const bool onDevice = !hostOp && i < g->execBackend_.size() &&
                                  g->execBackend_[i] == DNN_BACKEND_CUDA;
            anyCUDA |= onDevice;
            anyCPU |= !onDevice && !hostOp;
            // the same reads forwardGraph() does: a host Shape op needs only the header, and a dynamic
            // CUDA op downloads its sizing inputs as well as uploading them
            const bool sizedOnHost = onDevice && op->dynamicOutputShapes();
            const size_t ninp = op->inputs.size();
            for (size_t j = 0; j < ninp; j++) {
                const Arg& inp = op->inputs[j];
                if (inp.empty() || (hostOp && op->type == "Shape"))
                    continue;
                if (!onDevice || (sizedOnHost && (j > 0 || ninp == 1)))
                    touched[inp.idx] |= ON_HOST;
                if (onDevice)
                    touched[inp.idx] |= ON_DEVICE;
            }
            for (const Arg& out : op->outputs)
                if (!out.empty())
                    touched[out.idx] |= onDevice ? ON_DEVICE : ON_HOST;
        }
        if (graph == mainGraph)
            cudaWholeGraph = anyCUDA && !anyCPU;
        cudaAnyOp |= anyCUDA;
    }
    cudaPooledArg.assign(args.size(), 0);
    for (size_t a = 0; a < args.size(); a++)
        cudaPooledArg[a] = touched[a] == ON_DEVICE && args[a].kind == DNN_ARG_TEMP;
}

// True when @p e reports a failed device or host allocation rather than a problem of the op itself.
static bool isOutOfMemory(const cv::Exception& e, cudaError_t lastError)
{
    if (lastError == cudaErrorMemoryAllocation || e.code == Error::StsNoMem)
        return true;
    // cudaGetErrorString(), cuBLAS and cuDNN (8: ALLOC_FAILED, 9: ..._ALLOCATION_FAILED) texts
    static const char* const markers[] = {
        "out of memory", "ALLOC_FAILED", "ALLOCATION_FAILED", "cannot allocate a device tensor"
    };
    for (const char* m : markers)
        if (e.err.find(m) != std::string::npos)
            return true;
    return false;
}
#endif

bool Net::Impl::isAccelBlocked(const LayerInfo* op) const
{
    auto it = accelFailures.find(op);
    return it != accelFailures.end() && it->second.state != ACCEL_RETRYING;
}

bool Net::Impl::retryAfterAccelFailure(const cv::Exception& e)
{
    const LayerInfo* op = accelRunningOp;
    accelRunningOp = nullptr;
    if (!op || isAccelBlocked(op))
        return false;
#ifdef HAVE_CUDA
    // Running out of memory says the graph does not fit, not that this op cannot run on the device;
    // moving ops to CPU one at a time would rerun the forward for every op that asks for memory next.
    if (isOutOfMemory(e, cudaGetLastError())) {
        CV_LOG_ERROR(NULL, cv::format("DNN/NewEngine: out of memory while running op '%s' (%s) on the "
                                      "accelerator; it is not moved to CPU", op->name.c_str(), op->type.c_str()));
        return false;
    }
    // A kernel fault leaves the CUDA context unusable for good; only a failure that the context
    // survives (an unsupported case, a JIT compile error) can move to CPU.
    if (!cudaInfo || cudaStreamSynchronize(cudaInfo->context.stream.get()) != cudaSuccess) {
        CV_LOG_ERROR(NULL, cv::format("DNN/NewEngine: op '%s' (%s) failed and the CUDA context is no "
                                      "longer usable", op->name.c_str(), op->type.c_str()));
        return false;
    }
#endif
    const bool again = accelFailures.count(op) != 0;  // it was back for a second try, with other input shapes
    accelFailures[op] = AccelFailure{again ? ACCEL_FAILED_FOR_GOOD : ACCEL_FAILED, forwardInputShapes};
    CV_LOG_WARNING(NULL, cv::format("DNN/NewEngine: op '%s' (%s) failed on the accelerator (%s); it runs on "
                                    "CPU %s", op->name.c_str(), op->type.c_str(), e.err.c_str(),
                                    again ? "from now on" : "until the input shapes change"));
    finalized = false;
    return true;
}

// An op that failed with other input shapes than these goes back to the accelerator for one more try.
void Net::Impl::retryFailedAccelOps()
{
    for (auto& f : accelFailures) {
        if (f.second.state == ACCEL_FAILED && f.second.inputShapes != forwardInputShapes) {
            f.second.state = ACCEL_RETRYING;
            finalized = false;
        }
    }
}

void Net::Impl::allocateLayerOutputs(
                          const Ptr<LayerInfo>& layer,
                          const std::vector<int>& inpTypes,
                          const std::vector<MatShape>& inpShapes,
                          std::vector<int>& outTypes,
                          std::vector<MatShape>& outShapes,
                          std::vector<std::pair<uchar*, size_t> >& outOrigData,
                          std::vector<Mat>& outputs,
                          std::vector<int>& tempTypes,
                          std::vector<MatShape>& tempShapes,
                          std::vector<Mat>& temps,
                          std::vector<Mat>& globalTemps,
                          bool useBufferPool)
{
    // In theory, when
    // 1) useBufferPool==true,
    // 2) the buffers in the pool are already big enough (e.g. when we already run inference a few times to let them grow)
    // 3) getMemoryShapes() and getTypes() are implemented efficiently without any memory allocations
    // the method allocateLayerOutputs() should not allocate any memory either.
    //
    // Well, currently it still may do so, because Mat::fit() may create e.g. 4D tensor on top of 1D buffer and then
    // MatSize and MatStep will require dynamic memory allocation (those are very small buffers though).
    // But we plan to make MatSize and MatStep lighter so that they don't use dynamic memory.
    size_t noutputs = layer->outputs.size();
    outShapes.clear();
    outTypes.clear();
    tempShapes.clear();
    tempTypes.clear();
    layer->getMemoryShapes(inpShapes, (int)noutputs, outShapes, tempShapes);
    layer->getTypes(inpTypes, (int)noutputs, (int)tempShapes.size(), outTypes, tempTypes);
    CV_Assert(tempShapes.size() == tempTypes.size());
    CV_Assert(outShapes.size() == outTypes.size());
    CV_Assert(outShapes.size() == noutputs);

    for (int i = 0; i < (int)tempShapes.size(); i++)
        CV_CheckGT(total(tempShapes[i]), (size_t)0, "");
    outputs.assign(noutputs, Mat());
    outOrigData.resize(noutputs);
    for (size_t i = 0; i < noutputs; i++) {
        Arg out = layer->outputs[i];
        if (useBufferPool) {
            Mat& out_t = argTensor(out);
            out_t.fit(outShapes[i], outTypes[i]);
            outputs[i] = out_t;
        } else {
            outputs[i].fit(outShapes[i], outTypes[i]);
        }
        outOrigData[i].first = outputs[i].u ? outputs[i].u->data : nullptr;
        outOrigData[i].second = outputs[i].u ? outputs[i].u->size : 0;
    }
    // [TODO] probably there should be a smarter algorithm that e.g. sorts
    // temp buffers by size in decreasing order and assigns global temps accordingly
    // in order to minimize the total size of temp buffers
    size_t ntemps = tempShapes.size();
    temps.resize(ntemps);
    globalTemps.resize(std::max(ntemps, globalTemps.size()));
    for (size_t i = 0; i < ntemps; i++) {
        globalTemps[i].fit(tempShapes[i], tempTypes[i]);
        temps[i] = globalTemps[i];
    }
}

void Net::Impl::forwardMainGraph(InputArrayOfArrays inputs, OutputArrayOfArrays outputs)
{
#ifdef HAVE_ONNXRUNTIME
    if (useOrtEngine && mainGraph && modelFormat == DNN_MODEL_ONNX && !modelFileName.empty())
        finalizeOrt();
    if (this->ort_session)
    {
        if (!netInputLayer || netInputLayer->blobs.empty())
            CV_Error(Error::StsError, "DNN/ORT: No input data found");

        std::vector<Mat> ortOuts = runOrtSession(netInputLayer->blobs, std::vector<int>());

        std::vector<Mat>* outMats = nullptr;
        std::vector<UMat>* outUMats = nullptr;
        _InputArray::KindFlag outKind = outputs.kind();
        if (outKind == _InputArray::STD_VECTOR_MAT)
        {
            outMats = &outputs.getMatVecRef();
            *outMats = ortOuts;
        }
        else if (outKind == _InputArray::STD_VECTOR_UMAT)
        {
            outUMats = &outputs.getUMatVecRef();
            outUMats->resize(ortOuts.size());
            for (size_t i = 0; i < ortOuts.size(); ++i)
                ortOuts[i].copyTo(outUMats->at(i));
        }
        else if (outKind == _InputArray::MAT || outKind == _InputArray::UMAT)
        {
            CV_CheckEQ((int)ortOuts.size(), 1, "DNN/ORT: single Mat/UMat output requires exactly one ORT output");
            ortOuts[0].copyTo(outputs);
        }
        else
        {
            CV_Error(Error::StsBadArg, "DNN/ORT: outputs must be Mat, UMat, a vector of Mat's or a vector of UMat's");
        }
        return;
    }

#endif
    if (!mainGraph) {
        CV_Error(Error::StsNullPtr, "the model was not loaded");
    }
    const std::vector<Arg>& gr_inputs = mainGraph->inputs();
    const bool explicitInputs = !inputs.empty() && inputs.total() == gr_inputs.size();
    forwardInputShapes.resize(gr_inputs.size());
    for (size_t i = 0; i < gr_inputs.size(); i++)
        forwardInputShapes[i] = explicitInputs ? inputs.getMat((int)i).shape() : argTensor(gr_inputs[i]).shape();
    retryFailedAccelOps();
    finalize();  // select per-op executors for the chosen backend/target (idempotent)
    // ************ uncomment one of the lines below for debugging **********
    //tracingMode = DNN_TRACE_OP;
    //tracingMode = DNN_TRACE_ALL;
    // [TODO] initialize profile, tracer, symbolic shapes etc.
    size_t nsymdims = dimnames_vec.size();
    // An accelerated op that fails is moved to CPU and the forward runs again on the new partition.
    for (;;) {
        dimvalues.assign(nsymdims, -1);
        layersTimings.assign(totalLayers + 1, 0.);
        try {
            forwardGraph(mainGraph, inputs, outputs, true);
            break;
        } catch (const cv::Exception& e) {
            if (!retryAfterAccelFailure(e))
                throw;
        }
        finalize();
    }
    // an op that got another try and did not fail again was let down by the earlier input, not by its exec
    for (auto it = accelFailures.begin(); it != accelFailures.end();)
        it = it->second.state == ACCEL_RETRYING ? accelFailures.erase(it) : std::next(it);

    // Feed present.* outputs back as past_key_values.* inputs for the next step (causal-lm-with-past).
    if (useKVCache && kvCacheManager.hasRoutes)
        kvCacheManager.applyRoutes();
}

// 'src' is a private buffer, so hand it over instead of copying it, unless the caller
// supplied a buffer of the same size and type to be filled in place.
static void handOverOrCopy(const Mat& src, Mat& dst)
{
    if (!dst.empty() && dst.size == src.size && dst.type() == src.type())
        src.copyTo(dst);
    else
        dst = src;
}

// Assign a single result to an output array, including a (pre-allocated) vector
// of Mat/UMat, which _OutputArray::assign(Mat) does not handle.
static void assignSingleOutput(OutputArrayOfArrays outputBlobs, const Mat& result)
{
    _InputArray::KindFlag k = outputBlobs.kind();
    if (k == _InputArray::STD_VECTOR_MAT) {
        std::vector<Mat>& v = outputBlobs.getMatVecRef();
        v.resize(1);
        handOverOrCopy(result, v[0]);
    } else if (k == _InputArray::STD_VECTOR_UMAT) {
        std::vector<UMat>& v = outputBlobs.getUMatVecRef();
        v.resize(1);
        result.copyTo(v[0]);
    } else {
        outputBlobs.assign(result);
    }
}

void Net::Impl::forwardWithSingleOutput(const std::string& outname, OutputArrayOfArrays outputBlobs)
{
#ifdef HAVE_ONNXRUNTIME
    if (useOrtEngine && mainGraph && modelFormat == DNN_MODEL_ONNX && !modelFileName.empty())
        finalizeOrt();
    if (this->ort_session)
    {
        if (!netInputLayer || netInputLayer->blobs.empty())
            CV_Error(Error::StsError, "DNN/ORT: No input data found");

        if (!this->ort_names_cache)
            this->ort_names_cache = std::make_shared<OrtNamesCache>(*this->ort_session);

        int outIdx = 0;
        if (!outname.empty())
        {
            OrtNamesCache& names = *this->ort_names_cache;
            auto it = names.output_name_to_index.find(outname);
            if (it == names.output_name_to_index.end())
                CV_Error_(Error::StsObjectNotFound, ("DNN/ORT: output '%s' is not found", outname.c_str()));
            outIdx = it->second;
        }

        std::vector<int> outIdxs(1, outIdx);
        std::vector<Mat> outs = runOrtSession(netInputLayer->blobs, outIdxs);
        CV_Assert(outs.size() == 1);
        assignSingleOutput(outputBlobs, outs[0]);
        return;
    }
#endif
    {
        if (!mainGraph) {
            CV_Error(Error::StsNullPtr, "the model was not loaded");
        }
        if (!outname.empty()) {
            auto it = argnames.find(outname);
            if (it == argnames.end()) {
                size_t excl = outname.rfind('!');
                if (excl != std::string::npos) {
                    it = argnames.find(outname.substr(excl + 1));
                }
            }
            if (it == argnames.end())
                CV_Error_(Error::StsObjectNotFound,
                          ("DNN: tensor '%s' is not found in the graph", outname.c_str()));

            Arg targetArg((int)it->second);

            const std::vector<Arg>& gr_outputs = mainGraph->outputs();
            bool isGraphOutput = false;
            for (const Arg& o : gr_outputs)
                if (o.idx == targetArg.idx) { isGraphOutput = true; break; }
            std::vector<Arg> neededPins;
            if (!isGraphOutput && targetArg.idx > 0 && args.at(targetArg.idx).kind == DNN_ARG_TEMP)
                neededPins.push_back(targetArg);
            pinInteriorArgs(neededPins);

            std::vector<Mat> inps, outs;
            forwardMainGraph(inps, outs);

            for (size_t i = 0; i < gr_outputs.size(); i++) {
                if (gr_outputs[i].idx == targetArg.idx) {
                    assignSingleOutput(outputBlobs, outs[i]);
                    return;
                }
            }

#ifdef HAVE_CUDA
            cudaDownloadArg(targetArg, argTensor(targetArg));
#endif
            const ArgData& adata = args.at(targetArg.idx);
            Mat result;
            if (adata.kind == DNN_ARG_TEMP) {
                int bufidx = bufidxs.at(targetArg.idx);
                CV_Assert(bufidx >= 0 && bufidx < (int)buffers.size());
                result = buffers[bufidx];
            } else {
                result = __tensors__.at(targetArg.idx);
            }
            if (result.shape().layout == DATA_LAYOUT_BLOCK) {
                Mat converted;
                transformLayout(result, converted, originalLayout, originalLayout, defaultC0);
                assignSingleOutput(outputBlobs, converted);
            } else {
                assignSingleOutput(outputBlobs, result.clone());
            }
            return;
        }
    }

    std::vector<Mat> inps, outs;
    forwardMainGraph(inps, outs);
    CV_Assert(!outs.empty());
    assignSingleOutput(outputBlobs, outs[0]);
}

void Net::Impl::forwardWithMultipleOutputs(OutputArrayOfArrays outblobs, const std::vector<std::string>& outnames)
{
#ifdef HAVE_ONNXRUNTIME
    if (useOrtEngine && mainGraph && modelFormat == DNN_MODEL_ONNX && !modelFileName.empty())
        finalizeOrt();
    if (this->ort_session)
    {
        if (!netInputLayer || netInputLayer->blobs.empty())
            CV_Error(Error::StsError, "DNN/ORT: No input data found");

        if (!this->ort_names_cache)
            this->ort_names_cache = std::make_shared<OrtNamesCache>(*this->ort_session);

        OrtNamesCache& names = *this->ort_names_cache;
        const int totalOutputs = (int)names.output_names.size();
        if (totalOutputs <= 0)
            CV_Error(Error::StsError, "DNN/ORT: ORT session has no outputs");

        std::vector<int> outIdxs;
        if (outnames.empty())
        {
            outIdxs.resize((size_t)totalOutputs);
            for (int i = 0; i < totalOutputs; ++i)
                outIdxs[(size_t)i] = i;
        }
        else
        {
            outIdxs.reserve(outnames.size());
            for (const std::string& n : outnames)
            {
                auto it = names.output_name_to_index.find(n);
                if (it == names.output_name_to_index.end())
                    CV_Error_(Error::StsObjectNotFound, ("DNN/ORT: output '%s' is not found", n.c_str()));
                outIdxs.push_back(it->second);
            }
        }

        std::vector<Mat> outs = runOrtSession(netInputLayer->blobs, outIdxs);

        std::vector<Mat>* outMats = nullptr;
        std::vector<UMat>* outUMats = nullptr;
        _InputArray::KindFlag outKind = outblobs.kind();
        if (outKind == _InputArray::STD_VECTOR_MAT) {
            outMats = &outblobs.getMatVecRef();
            outMats->resize(outs.size());
        } else if (outKind == _InputArray::STD_VECTOR_UMAT) {
            outUMats = &outblobs.getUMatVecRef();
            outUMats->resize(outs.size());
        } else if (outKind == _InputArray::MAT || outKind == _InputArray::UMAT) {
            CV_CheckEQ((int)outs.size(), 1, "DNN/ORT: Mat/UMat output requires exactly one output");
        } else {
            CV_Error(Error::StsBadArg, "outputs must be Mat, UMat, a vector of Mat's or a vector of UMat's");
        }

        for (size_t i = 0; i < outs.size(); ++i) {
            Mat src = outs[i];
            if (outMats) {
                handOverOrCopy(src, outMats->at(i));
            } else if (outUMats) {
                src.copyTo(outUMats->at(i));
            } else {
                src.copyTo(outblobs);
            }
        }
        return;
    }
#endif

    if (!mainGraph) {
        CV_Error(Error::StsNullPtr, "the model was not loaded");
    }
    const std::vector<Arg>& outargs = mainGraph->outputs();
    std::vector<int> outidxs;
    int i, j, noutputs = (int)outargs.size();
    if (outnames.empty() || (noutputs == 1 && outnames.size() == 1 && outnames[0].empty())) {
        for (i = 0; i < noutputs; i++)
            outidxs.push_back(i);
    } else {
        for (i = 0; i < (int)outnames.size(); i++) {
            const std::string& outname = outnames[i];
            for (j = 0; j < noutputs; j++) {
                const ArgData& adata = args.at(outargs[j].idx);
                if (adata.name == outname) {
                    outidxs.push_back((int)j);
                    break;
                }
            }
            if (j == noutputs) {
                CV_Error_(Error::StsObjectNotFound, ("the required output '%s' is not found", outname.c_str()));
            }
        }
    }
    std::vector<Mat> inps={}, outs;
    forwardMainGraph(inps, outs);
    CV_Assert(outs.size() == noutputs);
    int nout = (int)outidxs.size();
    std::vector<Mat>* outMats = nullptr;
    std::vector<UMat>* outUMats = nullptr;
    _InputArray::KindFlag outKind = outblobs.kind();
    if (outKind == _InputArray::STD_VECTOR_MAT) {
        outMats = &outblobs.getMatVecRef();
        outMats->resize(nout);
    } else if (outKind == _InputArray::STD_VECTOR_UMAT) {
        outUMats = &outblobs.getUMatVecRef();
        outUMats->resize(nout);
    } else if (outKind == _InputArray::MAT || outKind == _InputArray::UMAT) {
        CV_Assert(nout == 1);
    } else {
        CV_Error(Error::StsBadArg, "outputs must be Mat, UMat, a vector of Mat's or a vector of UMat's");
    }
    // forwardGraph() already made private copies of the graph outputs; an output
    // requested twice still gets a separate copy.
    std::vector<char> handedOver(noutputs, 0);
    for (i = 0; i < nout; i++) {
        int j = outidxs[i];
        Mat src = outs[j];
        if (outMats) {
            if (handedOver[j])
                src.copyTo(outMats->at(i));
            else
                handOverOrCopy(src, outMats->at(i));
            handedOver[j] = 1;
        } else if (outUMats) {
            src.copyTo(outUMats->at(i));
        } else {
            src.copyTo(outblobs);
        }
    }
}

void Net::Impl::pinInteriorArgs(const std::vector<Arg>& neededPins)
{
    // Re-plan buffers only when the set of pinned interior tensors actually changes.
    std::vector<int> want, have;
    for (const Arg& a : neededPins) want.push_back(a.idx);
    for (const Arg& a : pinnedArgs) have.push_back(a.idx);
    std::sort(want.begin(), want.end());
    std::sort(have.begin(), have.end());
    if (want != have) {
        pinnedArgs = neededPins;
        assignBuffers();
#ifdef HAVE_CUDA
        cudaGraphReset();  // buffers were re-planned under the recorded graph
#endif
    }
}

void Net::Impl::forwardWithMultipleOutputsPerLayer(std::vector<std::vector<Mat> >& outputBlobs,
                                                   const std::vector<std::string>& outBlobNames)
{
    if (!mainGraph)
        CV_Error(Error::StsNullPtr, "the model was not loaded");

    const std::vector<Ptr<LayerInfo> >& prog = mainGraph->prog();
    const std::vector<Arg>& gr_outputs = mainGraph->outputs();

    // Resolve each requested name to all outputs of the op that produces it,
    // so a multi-output op yields every one of its outputs.
    size_t nnames = outBlobNames.size();
    std::vector<std::vector<Arg> > groups(nnames);
    std::vector<Arg> neededPins;
    for (size_t i = 0; i < nnames; i++) {
        const std::string& nm = outBlobNames[i];
        auto it = argnames.find(nm);
        if (it == argnames.end()) {
            size_t excl = nm.rfind('!');
            if (excl != std::string::npos)
                it = argnames.find(nm.substr(excl + 1));
        }
        if (it == argnames.end())
            CV_Error_(Error::StsObjectNotFound,
                      ("DNN: tensor '%s' is not found in the graph", nm.c_str()));
        int targetIdx = (int)it->second;

        const std::vector<Arg>* producedBy = nullptr;
        for (const Ptr<LayerInfo>& op : prog) {
            for (const Arg& o : op->outputs) {
                if (o.idx == targetIdx) { producedBy = &op->outputs; break; }
            }
            if (producedBy) break;
        }
        groups[i] = producedBy ? *producedBy : std::vector<Arg>(1, Arg(targetIdx));

        for (const Arg& a : groups[i]) {
            if (a.idx <= 0 || args.at(a.idx).kind != DNN_ARG_TEMP)
                continue;
            bool isOutput = false;
            for (const Arg& o : gr_outputs)
                if (o.idx == a.idx) { isOutput = true; break; }
            if (!isOutput)
                neededPins.push_back(a);
        }
    }

    pinInteriorArgs(neededPins);

    std::vector<Mat> inps, outs;
    forwardMainGraph(inps, outs);

    outputBlobs.resize(nnames);
    for (size_t i = 0; i < nnames; i++) {
        outputBlobs[i].resize(groups[i].size());
        for (size_t j = 0; j < groups[i].size(); j++) {
            int idx = groups[i][j].idx;
            Mat result;
            bool got = false;
            for (size_t k = 0; k < gr_outputs.size(); k++) {
                if (gr_outputs[k].idx == idx) { result = outs[k]; got = true; break; }
            }
            if (!got) {
#ifdef HAVE_CUDA
                cudaDownloadArg(Arg(idx), argTensor(Arg(idx)));
#endif
                const ArgData& adata = args.at(idx);
                if (adata.kind == DNN_ARG_TEMP) {
                    int bufidx = bufidxs.at(idx);
                    CV_Assert(bufidx >= 0 && bufidx < (int)buffers.size());
                    result = buffers[bufidx];
                } else {
                    result = __tensors__.at(idx);
                }
            }
            if (result.shape().layout == DATA_LAYOUT_BLOCK) {
                Mat converted;
                transformLayout(result, converted, originalLayout, originalLayout, defaultC0);
                outputBlobs[i][j] = converted;
            } else {
                outputBlobs[i][j] = result.clone();
            }
        }
    }
}

/*void Net::Impl::checkAndUpdateDim(const Ptr<Graph>& g, const Ptr<Layer>& layer, Arg inp, int j, int value)
{
    const ArgData& adata = args[inp.idx];
    int64_t value0 = adata.size.size[j];
    if (value0 >= 0) {
        if (value0 != value) {
            CV_Error_(Error::StsBadArg, ("graph '%s': node '%s': %d-th dimension of argument '%s' is wrong: %lld given, %lld expected",
                                        g->name().data(), node ? node->name().data() : "none (graph input)", j, adata.name.c_str(), value, value0));
        }
    } else {
        int64_t idx = -value0-1;
        CV_Assert(0 <= idx && idx < (int64_t)dimvalues.size());
        value0 = dimvalues[idx];
        if (value0 < 0) {
            dimvalues[idx] = value;
        } else if (value0 != value) {
            CV_Error_(Error::StsBadArg,
            ("graph '%s': node '%s': %d-th dimension '%s' of argument '%s' is wrong: %lld given, but '%s' is already set to %lld",
                    g->name().data(), node ? node->name().data() : "none (graph input)",
                    j, dimnames_[idx].c_str(), adata.name.c_str(),
                    value, dimnames_[idx].c_str(), value0));
        }
    }
}*/

void Net::Impl::traceArg(std::ostream& strm_, const char* prefix, size_t i, Arg arg, bool dumpdata)
{
    const int PPRINT_CONTEXT = 3;
    const int PPRINT_CONST_THRESHOLD = 16;
    const int PPRINT_ALL_THRESHOLD = 100;
#ifdef HAVE_CUDA
    cudaDownloadArg(arg, argTensor(arg));
#endif
    const Mat& m = argTensor(arg);
    const ArgData& adata = args.at(arg.idx);
    bool constArg = adata.kind == DNN_ARG_CONST;
    // [TODO] replace with type compatibility check
    // CV_Assert(m.type() == adata.type);
    strm_ << prefix << " " << i << ". Name: " << (arg.idx > 0 ? adata.name.c_str() : "<empty>") << "\n";
    if (arg.idx == 0)
        return;
    strm_ << "  Buf: " << bufidxs.at(arg.idx) << "\n";
    strm_ << "  Type: " << typeToString(adata.type) << " \n";
    MatShape shape = m.shape();
    strm_ << "  Shape: " << shape;
    if (constArg && m.total() <= PPRINT_CONST_THRESHOLD) {
        strm_ << " /* ";
        pprint(strm_, m, 0, PPRINT_CONTEXT, PPRINT_CONST_THRESHOLD, '{');
        strm_ << " */";
    }
    strm_ << "\n  Layout: " << layoutToString(shape.layout) << "\n";
    if (dumpdata && !constArg) {
        Mat temp;
        if (m.size.layout == DATA_LAYOUT_BLOCK) {
            transformLayout(m, temp, originalLayout, originalLayout, m.size.C);
        } else {
            temp = m;
        }
        pprint(strm_, temp, 0, PPRINT_CONTEXT, PPRINT_ALL_THRESHOLD, '[');
        strm_ << "\n";
    }
}

void Net::Impl::setMainGraphInput(InputArray m, const std::string& inpname)
{
#ifdef HAVE_ONNXRUNTIME
    if (useOrtEngine && ortNeedsReinit && mainGraph && modelFormat == DNN_MODEL_ONNX && !modelFileName.empty())
    {
        Mat inputMat = m.getMat();
        if (inputMat.empty())
            CV_Error(Error::StsBadArg, "DNN/ORT: Input blob is empty");

        bool updated = false;
        for (size_t i = 0; i < ort_staged_inputs.size(); ++i)
        {
            if (ort_staged_inputs[i].first == inpname)
            {
                inputMat.copyTo(ort_staged_inputs[i].second);
                updated = true;
                break;
            }
        }
        if (!updated)
            ort_staged_inputs.push_back(std::make_pair(inpname, inputMat.clone()));
        return;
    }

    if (this->ort_session)
    {
        if (!this->ort_names_cache)
            this->ort_names_cache = std::make_shared<OrtNamesCache>(*this->ort_session);

        OrtNamesCache& names = *this->ort_names_cache;
        const size_t ninputs = names.input_names.size();
        if (ninputs == 0)
            CV_Error(Error::StsError, "DNN/ORT: ORT session has no inputs");

        if (!netInputLayer) {
            netInputLayer = Ptr<DataLayer>(new DataLayer());
            netInputLayer->name = "ort_data_layer";
            netInputLayer->type = "Data";
        }

        Mat inputMat = m.getMat();
        if (inputMat.empty())
            CV_Error(Error::StsBadArg, "DNN/ORT: Input blob is empty");

        if (netInputLayer->blobs.size() != ninputs)
            netInputLayer->blobs.resize(ninputs);

        size_t inputIdx = 0;
        if (inpname.empty())
        {
            if (ninputs != 1)
                CV_Error(Error::StsBadArg, "DNN/ORT: input name must be specified for models with multiple inputs");
            inputIdx = 0;
        }
        else
        {
            auto it = names.input_name_to_index.find(inpname);
            if (it == names.input_name_to_index.end())
                CV_Error_(Error::StsObjectNotFound, ("DNN/ORT: input '%s' is not found", inpname.c_str()));
            inputIdx = (size_t)it->second;
        }

        inputMat.copyTo(netInputLayer->blobs[inputIdx]);
        return;
    }
#endif

    CV_Assert(mainGraph);
    const std::vector<Arg>& gr_inputs = mainGraph->inputs();
    size_t i, ninputs = gr_inputs.size();
    if (inpname.empty()) {
        CV_Assert(ninputs == 1 && "empty name can only be used to set input if there is just one input");
        i = 0;
    } else {
        for (i = 0; i < ninputs; i++) {
            const ArgData& adata = args.at(gr_inputs[i].idx);
            CV_Assert(adata.kind == DNN_ARG_INPUT);
            if (adata.name == inpname)
                break;
        }
        if ((i == ninputs) && (!isdigit(inpname[0]) || !sscanf(inpname.c_str(), "%zu", &i))) {
            CV_Error_(Error::StsObjectNotFound, ("input '%s' is not found", inpname.c_str()));
        }
    }
    setGraphInput(mainGraph, i, m.getMat());
}

void Net::Impl::setGraphInput(Ptr<Graph>& graph, size_t idx, const Mat& m)
{
    int mtype = m.type();
    MatShape mshape = m.shape();
    const std::vector<Arg>& gr_inputs = graph->inputs();
    if (idx >= gr_inputs.size())
    {
        return;
    }
    Arg inp = gr_inputs[idx];
    const ArgData& adata = args.at(inp.idx);
    if (graph == mainGraph && idx < pinnedInputShapes.size() &&
        !pinnedInputShapes[idx].empty() && mshape != pinnedInputShapes[idx])
    {
        CV_Error_(Error::StsBadArg, ("input '%s' has shape %s, but setInputShape() pinned it to %s",
                                     adata.name.c_str(), mshape.str().c_str(),
                                     pinnedInputShapes[idx].str().c_str()));
    }
    /*
     [TODO] add more detailed shape check
     if (adata.shape.dims != mshape.dims) {
     CV_Error_(Error::StsBadArg, ("wrong dimensionality of argument '%s': %d given, %d expected",
     adata.name.c_str(), tsize.ndims, adata.size.ndims));
     }

     for (int k = 0; k < mshape.dims; k++) {
        checkAndUpdateDim(graph, Node(), inp, k, tsize.size[k]);
     }
    */

    if (adata.kind == DNN_ARG_INPUT) {
        int adata_type = adata.type;
        if ((adata_type == CV_16F || adata_type == CV_16BF) && !enableFP16)
            adata_type = CV_32F;

        // setInput converts to the declared type, so any numeric source type is acceptable.
        const bool aNumeric = CV_IS_INT_TYPE(adata_type) || CV_IS_FLOAT_TYPE(adata_type);
        const bool mNumeric = CV_IS_INT_TYPE(mtype) || CV_IS_FLOAT_TYPE(mtype);
        if (adata_type != mtype && !(aNumeric && mNumeric) &&
            !(adata.type == CV_16BF && mtype == CV_16U) && !(adata.type == CV_16F && mtype == CV_16U) &&
            !m.empty())
        {
            CV_Error_(Error::StsBadArg, ("incompatible type of input tensor #%zu '%s': %s given, %s expected",
                                         idx, adata.name.c_str(), typeToString(mtype).c_str(),
                                         typeToString(adata.type).c_str()));
        }
        Mat& inp_t = argTensor(inp);
        // The op loop detects signature changes per layer; no global flag needed.
        inp_t.fit(mshape, adata_type);

        if (adata.type == CV_16BF && mtype == CV_16U)
        {
            Mat tmp(mshape, CV_16BF, (void*)m.data);
            tmp.convertTo(inp_t, adata_type);
        }
        else if (adata.type == CV_16F && mtype == CV_16U)
        {
            Mat tmp(mshape, CV_16F, (void*)m.data);
            tmp.convertTo(inp_t, adata_type);
        }
        else
        {
            m.convertTo(inp_t, adata_type);
        }
    } else if (adata.kind == DNN_ARG_TEMP) {
        int bufidx = bufidxs.at(inp.idx);
        Mat& buf = buffers.at(bufidx);
        buf.fit(mshape, mtype); // minimize reallocations
        m.copyTo(buf);
    } else {
        CV_Error_(Error::StsBadArg, ("graph %s: argument '%s' must be 'INPUT' or 'TEMP', not '%s'",
                                     graph->name().data(), adata.name.c_str(),
                                     argKindToString(adata.kind).c_str()));
    }
}

#ifdef HAVE_CUDA
// View a rank-0 scalar as a 1-element 1D header over the same data; higher-rank Mats pass through.
static inline Mat asAtLeast1D(const Mat& m)
{
    if (m.shape().dims != 0)
        return m;
    int one = 1;
    return Mat(1, &one, m.type(), const_cast<uchar*>(m.data));
}

// Device element type for a host tensor: float tensors are stored as half under the FP16 target,
// everything else mirrors the host type. fit() reuses the existing allocation when large enough,
// so buffers persist across forwards.
int Net::Impl::cudaDeviceType(const Mat& hostMat) const
{
    if (preferableTarget == DNN_TARGET_CUDA_FP16 && CV_MAT_DEPTH(hostMat.type()) == CV_32F)
        return CV_MAKETYPE(CV_16F, CV_MAT_CN(hostMat.type()));
    return hostMat.type();
}

UMat& Net::Impl::cudaDeviceBuffer(Arg arg)
{
    if (arg.idx >= 0 && (size_t)arg.idx < cudaPooledArg.size() && cudaPooledArg[arg.idx]) {
        int bufidx = bufidxs.at(arg.idx);
        CV_Assert(bufidx >= 0);
        if (cudaTempBuffers.size() != buffers.size())
            cudaTempBuffers.resize(buffers.size());
        return cudaTempBuffers[bufidx];
    }
    return cudaArgBuffers[arg.idx];
}

UMat& Net::Impl::getCudaArgBuffer(Arg arg, const Mat& hostMat)
{
    if ((int)cudaArgBuffers.size() != (int)args.size()) {
        cudaArgBuffers.assign(args.size(), UMat());
        cudaArgHostDirty.assign(args.size(), 1);
        cudaArgDeviceDirty.assign(args.size(), 0);
        cudaTempBuffers.clear();
    }
    // cuda4dnn tensors require at least one dimension; represent a rank-0 scalar
    // tensor as a 1-element 1D tensor so element-wise ops still see the single value.
    MatShape shape = hostMat.shape();
    if (shape.dims == 0)
        shape = MatShape({1});
    UMat& g = cudaDeviceBuffer(arg);
    g.allocator = cuda::getCudaAllocator();
    g.fit(shape, cudaDeviceType(hostMat));
    if (g.u && g.u->currAllocator != g.allocator)
        CV_Error(Error::GpuApiCallError, "DNN/CUDA: cannot allocate a device tensor");
    return g;
}

void Net::Impl::cudaSetHostDirty(Arg arg)
{
    int idx = arg.idx;
    if (idx >= 0 && idx < (int)cudaArgHostDirty.size()) {
        cudaArgHostDirty[idx] = 1;
        cudaArgDeviceDirty[idx] = 0;
    }
}

void Net::Impl::cudaUploadArg(Arg arg, const Mat& hostMat)
{
    int idx = arg.idx;
    Mat src = asAtLeast1D(hostMat);
    UMat& g = getCudaArgBuffer(arg, src);
    if (cudaArgHostDirty[idx]) {
        Mat converted;
        if (g.type() != src.type())
            src.convertTo(converted, CV_MAT_DEPTH(g.type()));
        const Mat& staged = converted.empty() ? src : converted;
        CV_Assert(staged.isContinuous() && g.isContinuous());
        CV_Assert(staged.total() == g.total() && staged.elemSize() == g.elemSize());
        std::size_t nbytes = staged.total() * staged.elemSize();
        if (nbytes > 0) {
            uchar* dst = static_cast<uchar*>(g.u->handle) + g.offset;
            CUDA4DNN_CHECK_CUDA(cudaMemcpyAsync(dst, staged.data, nbytes, cudaMemcpyHostToDevice,
                                                cudaInfo->context.stream.get()));
        }
        cudaArgHostDirty[idx] = 0;
        cudaArgDeviceDirty[idx] = 0;
    }
}

void Net::Impl::cudaDownloadArg(Arg arg, Mat& hostMat)
{
    int idx = arg.idx;
    if (idx < 0 || idx >= (int)cudaArgDeviceDirty.size())
        return;
    if (cudaArgDeviceDirty[idx]) {
        const UMat& g = cudaDeviceBuffer(arg);
        Mat dst = asAtLeast1D(hostMat);   // fill the scalar's storage through a 1D header
        cudaInfo->context.stream.synchronize();
        if (g.type() == dst.type()) {
            dst.fitSameSize(g, g.type());
            g.copyTo(dst);
        } else {
            // device stores half: copy down, then convert up to the host FP32 tensor.
            Mat tmp;
            g.copyTo(tmp);
            tmp.convertTo(dst, dst.type());
        }
        cudaArgDeviceDirty[idx] = 0;
        cudaArgHostDirty[idx] = 0;
    }
}

void Net::Impl::cudaGraphReset()
{
    if (cudaGraphExec)
        cudaGraphExecDestroy(cudaGraphExec);
    cudaGraphExec = nullptr;
    cudaGraphInputShapes.clear();
}

static void forwardOpCUDA(Net::Impl* netimpl, GraphImpl* gimpl, size_t opidx,
                          const std::vector<Arg>& inputs, const std::vector<Arg>& outputs,
                          std::vector<Mat>& inpMats, std::vector<Mat>& outMats)
{
    Ptr<Layer> exec = gimpl->exec_[opidx];
    CV_Assert(exec && netimpl->cudaInfo);
    for (size_t i = 0; i < outputs.size(); i++) {
        if (outMats[i].total() == 0) {
            for (size_t k = 0; k < outputs.size(); k++)
                netimpl->cudaSetHostDirty(outputs[k]);
            return;
        }
    }
    std::vector<UMat> inpG(inputs.size()), outG(outputs.size());
    static const double halfMax = 65504.;  // largest finite half
    for (size_t i = 0; i < inputs.size(); i++) {
        if (inpMats[i].empty())
            continue;
        // FP16 uploads float as half: a finite value above its range would become inf, so the op moves to CPU (inf padding is kept as is)
        const size_t idx = (size_t)inputs[i].idx;
        const bool hostDirty = idx >= netimpl->cudaArgHostDirty.size() || netimpl->cudaArgHostDirty[idx];
        if (netimpl->preferableTarget == DNN_TARGET_CUDA_FP16 && inpMats[i].depth() == CV_32F &&
            hostDirty && cv::norm(inpMats[i], NORM_INF) > halfMax && cv::checkRange(inpMats[i]))
            CV_Error(Error::StsOutOfRange, "DNN/CUDA: a host input exceeds the FP16 range");
        netimpl->cudaUploadArg(inputs[i], inpMats[i]);   // H2D only if host-authoritative
        inpG[i] = netimpl->cudaDeviceBuffer(inputs[i]);
    }
    for (size_t i = 0; i < outputs.size(); i++) {
        outG[i] = netimpl->getCudaArgBuffer(outputs[i], outMats[i]);
        int oidx = outputs[i].idx;                       // op writes the device buffer
        netimpl->cudaArgDeviceDirty[oidx] = 1;
        netimpl->cudaArgHostDirty[oidx] = 0;
    }
    exec->forwardCUDA(inpG, outG, &netimpl->cudaInfo->workspace);
}
#endif

// Slice a Scan input at index `idx` along `axis`, removing that axis (contiguous result).
static Mat sliceScanAxis(const Mat& m, int axis, int idx)
{
    std::vector<Range> r(m.dims, Range::all());
    r[axis] = Range(idx, idx + 1);
    Mat sub = m(r).clone();
    std::vector<int> ns;
    for (int d = 0; d < m.dims; d++)
        if (d != axis) ns.push_back(m.size[d]);
    // A rank-1 scan input slices to a true scalar, not to [1].
    if (ns.empty())
        return sub.reshape(0, 0, nullptr);
    return sub.reshape(0, (int)ns.size(), &ns[0]);
}

// Stack per-iteration Scan outputs into one tensor with a new axis at `axis`.
static Mat stackScanAxis(const std::vector<Mat>& perIter, int axis, bool reverse)
{
    if (perIter.empty()) return Mat();
    const Mat& first = perIter[0];
    const int e = first.dims, T = (int)perIter.size();
    if (axis < 0) axis += e + 1;
    CV_Assert(axis >= 0 && axis <= e);

    std::vector<int> os, ss;
    for (int d = 0; d < e; d++) {
        if (d == axis) { os.push_back(T); ss.push_back(1); }
        os.push_back(first.size[d]);
        ss.push_back(first.size[d]);
    }
    if (axis == e) { os.push_back(T); ss.push_back(1); }

    Mat stacked;
    stacked.create((int)os.size(), &os[0], first.type());
    for (int k = 0; k < T; k++) {
        int idx = reverse ? (T - 1 - k) : k;
        std::vector<Range> r(os.size(), Range::all());
        r[axis] = Range(k, k + 1);
        Mat dst = stacked(r);
        Mat src = perIter[idx].reshape(0, (int)ss.size(), &ss[0]);
        src.copyTo(dst);
    }
    return stacked;
}

void Net::Impl::forwardGraph(Ptr<Graph>& graph, InputArrayOfArrays inputs_,
                             OutputArrayOfArrays outputs_, bool isMainGraph)
{
    auto graphofs_it = graphofs.find(graph->name());
    if (graphofs_it == graphofs.end()) {
        CV_Error_(Error::StsObjectNotFound, ("graph '%s' does not belong to the model", graph->name().c_str()));
    }
    std::ostream& strm_ = dump_strm ? *dump_strm : std::cout;
    GraphImpl* gimpl = static_cast<GraphImpl*>(graph.get());
    const std::vector<Ptr<LayerInfo> >& prog = graph->prog();
    size_t i, nops = prog.size();
    const std::vector<Arg>& gr_inputs = graph->inputs();
    const std::vector<Arg>& gr_outputs = graph->outputs();
    size_t n_gr_inputs = gr_inputs.size(), n_gr_outputs = gr_outputs.size();
    std::vector<Mat> inpMats, outMats, tempMats;
    std::vector<int> inpTypes, outTypes, tempTypes;
    std::vector<std::pair<uchar*, size_t> > outOrigData;
    std::vector<MatShape> inpShapes, outShapes, tempShapes;
    double tickfreq = getTickFrequency();
    int64_t timestamp = 0;

    size_t graph_ofs = (size_t)graphofs_it->second;
    CV_Assert(graph_ofs + nops <= totalLayers);
    if (!inputs_.empty()) {
        if (inputs_.total() != n_gr_inputs) {
            CV_Error_(Error::StsBadArg, ("wrong number of inputs in graph '%s': %zu given, %zu expected",
                                         graph->name().data(), inputs_.total(), n_gr_inputs));
        }
        for (i = 0; i < n_gr_inputs; i++) {
            Mat m = inputs_.getMat((int)i);
            setGraphInput(graph, i, m);
        }
    }
#ifdef HAVE_CUDA
    // Graph inputs are host-authoritative and may be updated between forward() calls
    // (setInput writes them outside this function, so the loop above is skipped when
    // forward() is called with no explicit inputs). Mark their device copies stale each
    // forward so the current input is re-uploaded; otherwise a second forward with a
    // changed input would read the previous forward's stale device data.
    if (cudaInfo) {
        for (i = 0; i < n_gr_inputs; i++)
            cudaSetHostDirty(gr_inputs[i]);
    }
#endif

    // A main graph running fully on CUDA with static shapes is recorded as one CUDA Graph on its
    // second forward with the same input shapes, then replayed: one launch instead of one per kernel.
    bool replay = false;
#ifdef HAVE_CUDA
    bool record = false;
    // ends a recording that an exception interrupted, so the stream stays usable
    struct EndCaptureOnError {
        cudaStream_t stream = nullptr;
        ~EndCaptureOnError() {
            cudaGraph_t interrupted = nullptr;
            if (stream && cudaStreamEndCapture(stream, &interrupted) == cudaSuccess && interrupted)
                cudaGraphDestroy(interrupted);
        }
    } captureGuard;
    if (isMainGraph && cudaWholeGraph && tracingMode == DNN_TRACE_NONE && profilingMode == DNN_PROFILE_NONE) {
        std::vector<MatShape> inputShapes(n_gr_inputs);
        for (i = 0; i < n_gr_inputs; i++)
            inputShapes[i] = argTensor(gr_inputs[i]).shape();
        if (inputShapes != cudaGraphInputShapes) {
            cudaGraphReset();
            cudaGraphInputShapes = inputShapes;
        } else {
            replay = cudaGraphExec != nullptr;
            // a dynamic op reads values on the host mid-forward, which a recording cannot hold
            record = !replay && std::none_of(prog.begin(), prog.end(), [](const Ptr<LayerInfo>& op) {
                return op && op->dynamicOutputShapes();
            });
        }
        if (replay || record) {
            // the graph holds device work only, so the inputs are uploaded before it
            for (i = 0; i < n_gr_inputs; i++)
                cudaUploadArg(gr_inputs[i], argTensor(gr_inputs[i]));
        }
        if (record) {
            CUDA4DNN_CHECK_CUDA(cudaStreamBeginCapture(cudaInfo->context.stream.get(), cudaStreamCaptureModeThreadLocal));
            captureGuard.stream = cudaInfo->context.stream.get();
        }
    }
#endif

    for (size_t opidx = 0; !replay && opidx < nops; opidx++) {
        const Ptr<LayerInfo>& op = prog.at(opidx);
        if (!op) // in theory we shouldn't have any 'nops' at this stage, but just in case we skip them.
            continue;
        Ptr<Layer> layer = (opidx < gimpl->exec_.size()) ? gimpl->exec_[opidx] : Ptr<Layer>();
        if (!layer)
            layer = op.dynamicCast<Layer>();
        CV_Assert(layer);
        int opBackend = (opidx < gimpl->execBackend_.size()) ? gimpl->execBackend_[opidx]
                                                             : DNN_BACKEND_OPENCV;
        CV_UNUSED(opBackend);  // only consumed by the HAVE_CUDA dispatch below
        const std::vector<Arg>& inputs = op->inputs;
        const std::vector<Arg>& outputs = op->outputs;
        size_t ninputs = inputs.size(), noutputs = outputs.size();

        inpMats.resize(ninputs);
        inpTypes.resize(ninputs);
        inpShapes.resize(ninputs);
        outMats.clear();
        outOrigData.clear();

        // a dynamic op on CUDA is sized from its value inputs, read on the host: all but the
        // first, or the only one of a single-input op such as ConstantOfShape
        const bool dynamicOnCuda = opBackend == DNN_BACKEND_CUDA && op->dynamicOutputShapes();

        for (i = 0; i < ninputs; i++) {
            Arg inp = inputs[i];
#ifdef HAVE_CUDA
            // CPU op: bring any device-resident input back to host before reading its
            // shape/data. This must happen before allocateLayerOutputs(), which may fit()
            // an in-place op's output onto this very buffer and rewrite its header.
            // A host Shape op reads only the header, which the host shadow already carries.
            const bool headerOnly = opidx < gimpl->hostShapeOp_.size() && gimpl->hostShapeOp_[opidx] &&
                                    op->type == "Shape";
            if (!headerOnly && (opBackend != DNN_BACKEND_CUDA || (dynamicOnCuda && (i > 0 || ninputs == 1))))
                cudaDownloadArg(inp, argTensor(inp));
#endif
            const Mat& m = argTensor(inp);
            inpMats[i] = m;
            inpTypes[i] = m.type();
            inpShapes[i] = m.shape();
        }

        if (tracingMode != DNN_TRACE_NONE) {
            strm_ << "-----------\n";
            strm_ << "'" << graph->name() << "' [" << opidx << "/" << nops << "]. " << op->type << " node: " << op->name << "\n";
            for (i = 0; i < ninputs; i++) {
                Arg inp = inputs[i];
                traceArg(strm_, "Input", i, inp, false);
            }
        }
        // with its value inputs on the host, a dynamic op on CUDA is allocated like a static one
        bool dynamicOutShapes = op->dynamicOutputShapes() && !dynamicOnCuda;
        if (!dynamicOutShapes) {
            allocateLayerOutputs(op, inpTypes, inpShapes, outTypes, outShapes, outOrigData, outMats,
                                 tempTypes, tempShapes, tempMats, scratchBufs, true);
        } else {
            outMats.resize(noutputs);
            for (i = 0; i < noutputs; i++) {
                Arg out = outputs[i];
                outMats[i] = argTensor(out);
            }
            tempMats = scratchBufs;
        }

        timestamp = getTickCount();

        std::vector<Ptr<Graph> >* subgraphs = op->subgraphs();
        if (!subgraphs) {
#ifdef HAVE_CUDA
            // shape inference above is the same on every backend; only the exec's own work below
            // is a reason to move the op to CPU
            accelRunningOp = opBackend == DNN_BACKEND_CUDA ? op.get() : nullptr;
#endif
            // Blobs live on 'op', packed buffers on the executor 'layer'.
            if (layer->packedWeightEpoch != op->weightEpoch) {
                layer->prepackWeights();
                layer->packedWeightEpoch = op->weightEpoch;
                // New weights: re-finalize too, for layers that pack inside finalize().
                layer->finalizedOnce = false;
            }
            // Re-finalize only when this layer's own input signature changed.
            if (!layer->finalizedOnce || layer->lastInpShapes != inpShapes || layer->lastInpTypes != inpTypes) {
                layer->finalize((InputArrayOfArrays)inpMats, (OutputArrayOfArrays)outMats);
                layer->lastInpShapes = inpShapes;
                layer->lastInpTypes = inpTypes;
                layer->finalizedOnce = true;
            }
#ifdef HAVE_CUDA
            if (opBackend == DNN_BACKEND_CUDA) {
                forwardOpCUDA(this, gimpl, opidx, inputs, outputs, inpMats, outMats);
            } else
#endif
            {
                // Device-resident inputs were already synced to host in the capture loop above.
                layer->forward(inpMats, outMats, tempMats);
#ifdef HAVE_CUDA
                // CPU produced fresh host data; invalidate any stale device copy of its outputs.
                for (size_t k = 0; k < noutputs; k++)
                    cudaSetHostDirty(outputs[k]);
#endif
            }
        }
        else {
            Ptr<IfLayer> iflayer = layer.dynamicCast<IfLayer>();
            Ptr<LoopLayer> loopLayer = layer.dynamicCast<LoopLayer>();
            Ptr<ScanLayer> scanLayer = layer.dynamicCast<ScanLayer>();
            if (iflayer) {
                int branch = iflayer->branch(inpMats[0]);
                Ptr<Graph> subgraph = subgraphs->at(branch);
                std::vector<Mat> branchInputs;
                if (inpMats.size() > 1)
                    branchInputs.assign(inpMats.begin() + 1, inpMats.end());
                forwardGraph(subgraph, branchInputs, outMats, false);
            }
            else if (loopLayer) {
                CV_Assert(subgraphs->size() == 1);
                Ptr<Graph> body = subgraphs->at(0);

                int n_in = (int)inpMats.size();
                int n_state = n_in - 2;
                int n_accum = (int)body->outputs().size() - n_state - 1;
                CV_Assert(n_in >= 2 && n_state >= 0 && n_accum >= 0);

                Mat mIter, mCond, tmp;
                mIter.create(1, 1, CV_64S);
                if (inpMats[1].empty())
                {
                    mCond.create(1, 1, CV_8U);
                    mCond.at<uchar>(0) = 1;
                }
                else
                {
                    mCond = inpMats[1];
                }
                int64 iter = 0;
                int64 max_iter = inpMats[0].empty() ? -1 :
                                 (inpMats[0].convertTo(tmp, CV_64S), *tmp.ptr<int64>());
                bool active = loopLayer->cond(mCond);

                std::vector<Mat> state(inpMats.begin() + 2, inpMats.end());
                std::vector<std::vector<Mat> > history(n_accum);
                std::vector<Mat> inputs(n_in), outputs;

                while (active && (max_iter < 0 || iter < max_iter)) {
                    mIter.at<int64>(0) = iter++;
                    inputs[0] = mIter;
                    inputs[1] = mCond;
                    std::copy(state.begin(), state.end(), inputs.begin() + 2);

                    forwardGraph(body, inputs, outputs, false);

                    mCond = outputs[0];
                    active = loopLayer->cond(mCond);

                    // Deep-copy: body buffers (and their UMats via Mat::fit reuse) are recycled across iterations.
                    for (int i = 0; i < n_state; i++)
                        state[i] = outputs[1 + i].clone();
                    for (int i = 0; i < n_accum; i++)
                        history[i].push_back(outputs[1 + n_state + i].clone());
                }

                outMats.assign(state.begin(), state.end());
                outMats.resize(n_state + n_accum);

                for (int i = 0; i < n_accum; ++i) {
                    const std::vector<Mat>& perIter = history[i];
                    if (perIter.empty()) {
                        outMats[n_state + i] = Mat();
                        continue;
                    }

                    const Mat& first = perIter[0];
                    MatShape elemShape = first.shape();
                    int ndims = elemShape.dims;
                    CV_Assert(ndims >= 0);

                    MatShape outShape(ndims + 1);
                    outShape[0] = (int)perIter.size();
                    for (int d = 0; d < ndims; ++d)
                        outShape[d + 1] = elemShape[d];

                    Mat stacked;
                    stacked.create(outShape, first.type());

                    for (size_t k = 0; k < perIter.size(); ++k)
                    {
                        const Mat& src = perIter[k];
                        CV_Assert(src.type() == first.type());
                        CV_Assert(src.total() == first.total());

                        Mat dst = stacked.reshape(0, (int)perIter.size())
                                         .row((int)k)
                                         .reshape(first.channels(), elemShape.dims, &elemShape[0]);
                        src.copyTo(dst);
                    }
                    outMats[n_state + i] = stacked;
                }
            }
            else if (scanLayer) {
                CV_Assert(subgraphs->size() == 1);
                Ptr<Graph> body = subgraphs->at(0);

                const int M = scanLayer->numScanInputs();
                const int bodyNIn = (int)body->inputs().size();
                const int S = bodyNIn - M;              // loop-carried state count
                const int K = (int)body->outputs().size() - S;  // scan output count
                CV_Assert(M > 0 && S >= 0 && K >= 0);

                // Reject opset-8 (batch dim + sequence_lens); those semantics are not implemented.
                CV_CheckEQ((int)inpMats.size(), S + M,
                           "Scan: opset-8 form (batch dim + sequence_lens) is not supported; re-export with opset>=9");

                const std::vector<int>& iax = scanLayer->scanInputAxes();
                const std::vector<int>& oax = scanLayer->scanOutputAxes();
                const std::vector<int>& idir = scanLayer->scanInputDirections();
                const std::vector<int>& odir = scanLayer->scanOutputDirections();
                const std::vector<int>& orank = scanLayer->scanOutputRanks();

                std::vector<Mat> scanIn(M);
                std::vector<int> inAxis(M);
                std::vector<char> inRev(M);
                int T = -1;
                for (int j = 0; j < M; j++) {
                    scanIn[j] = inpMats[S + j];
                    int ax = iax.empty() ? 0 : iax[j];
                    if (ax < 0) ax += scanIn[j].dims;
                    inAxis[j] = ax;
                    inRev[j] = (char)(!idir.empty() && idir[j] != 0);
                    int len = scanIn[j].size[ax];
                    if (T < 0) T = len; else CV_Assert(T == len);
                }
                CV_Assert(T >= 0);

                std::vector<Mat> state(S);
                for (int i = 0; i < S; i++) state[i] = inpMats[i];

                std::vector<std::vector<Mat> > history(K);
                std::vector<Mat> inputs(bodyNIn), outputs;

                for (int t = 0; t < T; t++) {
                    for (int i = 0; i < S; i++) inputs[i] = state[i];
                    for (int j = 0; j < M; j++) {
                        int idx = inRev[j] ? (T - 1 - t) : t;
                        inputs[S + j] = sliceScanAxis(scanIn[j], inAxis[j], idx);
                    }
                    forwardGraph(body, inputs, outputs, false);
                    // Deep-copy: body buffers are recycled across iterations.
                    // TODO: alias state in/out buffers like Loop to drop this copy.
                    for (int i = 0; i < S; i++) state[i] = outputs[i].clone();
                    for (int k = 0; k < K; k++) history[k].push_back(outputs[S + k].clone());
                }

                outMats.assign(state.begin(), state.end());
                outMats.resize(S + K);
                for (int k = 0; k < K; k++) {
                    int ax = oax.empty() ? 0 : oax[k];
                    bool rev = !odir.empty() && odir[k] != 0;
                    // 0-D scalar output is stored as [1]; drop it so T scalars stack to [T], not [T,1].
                    // reshape() on an already-0-D Mat would promote it back to 1x1, so skip those.
                    if (k < (int)orank.size() && orank[k] == 0) {
                        for (Mat& e : history[k])
                            if (e.dims != 0)
                                e = e.reshape(0, 0, nullptr);
                    }
                    outMats[S + k] = stackScanAxis(history[k], ax, rev);
                }
            }
            else {
                CV_Error_(Error::StsNotImplemented,
                          ("unknown layer type '%s' with subgraphs", op->type.c_str()));
            }
        }
#ifdef HAVE_CUDA
        if (subgraphs) {
            // control-flow ops run on the host, so a CUDA consumer must upload their outputs again
            for (size_t k = 0; k < noutputs; k++)
                cudaSetHostDirty(outputs[k]);
        }
        accelRunningOp = nullptr;
#endif
        CV_Assert(outMats.size() == noutputs);

        for (i = 0; i < noutputs; i++) {
            Arg out = outputs[i];
            ArgData& adata = args[out.idx];
            const Mat& m = outMats[i];
            //checkRange(m, false);
            adata.type = m.type();
            adata.shape = m.shape();
            if (adata.kind == DNN_ARG_TEMP) {
                int bufidx = bufidxs.at(out.idx);
                Mat& buf = buffers.at(bufidx);

                if (!dynamicOutShapes) {
                    // a sanity check: make sure that the data was not reallocated during Layer::forward()
                    // if the layer claims it does not produce dynamic-shape outputs.
                    CV_Assert_N(buf.u == m.u,
                                buf.shape() == m.shape(),
                                buf.type() == m.type(),
                                (!m.u || m.u->data == outOrigData[i].first),
                                (!m.u || m.u->size == outOrigData[i].second));
                } else if (!buf.u || (m.u && m.u->size > buf.u->size)) {
                    buf = m;
                } else {
                    // this branch means that the layer still calls
                    // 'create()' rather than 'fit()'; that needs to be fixed, but
                    // we provide workaround here at the expense of extra copy.
                    buf.fit(m.shape(), m.type());
                    m.copyTo(buf);
                }
            } else {
                if (!dynamicOutShapes) {
                    // the same sanity check for non-temp (graph output/state) tensors: the layer must
                    // write into the preallocated tensor of the inferred shape/type. A mismatch here
                    // means some op inside Layer::forward() reallocated it (e.g. a broadcast produced
                    // an unexpected shape) and the result would silently detach from the graph.
                    if (m.shape() != outShapes[i] || m.type() != outTypes[i] ||
                        (m.u && (m.u->data != outOrigData[i].first || m.u->size != outOrigData[i].second)))
                    {
                        std::ostringstream oss;
                        oss << "layer '" << layer->name << "' (" << layer->type << "): output #" << i
                            << " changed during forward(): inferred shape " << outShapes[i]
                            << " / type " << typeToString(outTypes[i])
                            << ", actual " << m.shape() << " / " << typeToString(m.type())
                            << (m.u && m.u->data != outOrigData[i].first
                                ? "; the tensor was reallocated (the layer must write in place)" : "");
                        CV_Error(Error::StsInternal, oss.str());
                    }
                }
                __tensors__.at(out.idx) = m;
            }
        }

        size_t ntemps = tempMats.size();
        scratchBufs.resize(std::max(ntemps, scratchBufs.size()));
        for (size_t i = 0; i < ntemps; i++) {
            size_t newtotal_i = tempMats[i].total()*tempMats[i].elemSize();
            size_t total_i = scratchBufs[i].total()*scratchBufs[i].elemSize();
            if (newtotal_i > total_i) {
                scratchBufs[i] = tempMats[i];
            }
        }

        timestamp = getTickCount() - timestamp;
        layersTimings[opidx + graph_ofs + 1] += timestamp;

        if (tracingMode != DNN_TRACE_NONE) {
            strm_ << "TIME (\"" << layer->name << "\", \"" << layer->type << "\"): " <<
                format("%.2fms", (double)timestamp*1000./tickfreq) << "\n";
            for (i = 0; i < noutputs; i++) {
                Arg out = outputs[i];
                traceArg(strm_, "Output", i, out, tracingMode == DNN_TRACE_ALL);
            }
        }
    }

#ifdef HAVE_CUDA
    if (record) {
        cudaGraph_t recorded = nullptr;
        captureGuard.stream = nullptr;
        CUDA4DNN_CHECK_CUDA(cudaStreamEndCapture(cudaInfo->context.stream.get(), &recorded));
#if CUDART_VERSION >= 12000
        const cudaError_t status = cudaGraphInstantiate(&cudaGraphExec, recorded, 0);
#else
        const cudaError_t status = cudaGraphInstantiate(&cudaGraphExec, recorded, nullptr, nullptr, 0);
#endif
        cudaGraphDestroy(recorded);
        CUDA4DNN_CHECK_CUDA(status);
    }
    if (replay || record) {
        // recording runs nothing, so the graph is launched for this forward too
        CUDA4DNN_CHECK_CUDA(cudaGraphLaunch(cudaGraphExec, cudaInfo->context.stream.get()));
        for (const Ptr<LayerInfo>& op : prog) {
            if (!op)
                continue;
            for (const Arg& out : op->outputs) {
                cudaArgDeviceDirty[out.idx] = 1;
                cudaArgHostDirty[out.idx] = 0;
            }
        }
    }
    if (isMainGraph && cudaAnyOp) {
        // the outputs are read next anyway, so this sync only moves the wait earlier
        cudaInfo->context.stream.synchronize();
        if (*cudaInfo->errorFlag) {
            *cudaInfo->errorFlag = 0;
            CV_Error(Error::StsOutOfRange, "DNN/CUDA: Gather: some of indices are outside of range");
        }
    }
#endif

    std::vector<Mat>& outputsVec = outputs_.getMatVecRef();
    outputsVec.resize(n_gr_outputs);
    for (i = 0; i < n_gr_outputs; i++) {
        Arg out = gr_outputs[i];
#ifdef HAVE_CUDA
        // A graph output produced on the device must be brought back to host before it is read.
        if (out.idx >= 0) {
            Mat& t = argTensor(out);
            cudaDownloadArg(out, t);
        }
#endif
        const Mat& outm = argTensor(out);
        if (isMainGraph) {
            if (outm.size.layout == DATA_LAYOUT_BLOCK) {
                transformLayout(outm, outputsVec[i], originalLayout, originalLayout, outm.size.C);
            } else {
                outputsVec[i].fit(outm.shape(), outm.type());
                outm.copyTo(outputsVec[i]);
            }
            // Narrow to the declared output dtype when an op computed in a wider type.
            // Half included: the graph runs widened for lack of half kernels, but callers type
            // their buffers off the model's declared output.
            int declaredOutType = i < mainGraphOutTypes.size() ? mainGraphOutTypes[i] : -1;
            if (declaredOutType >= 0 && !outputsVec[i].empty() &&
                outputsVec[i].depth() != CV_MAT_DEPTH(declaredOutType))
            {
                Mat tmp;
                outputsVec[i].convertTo(tmp, CV_MAT_DEPTH(declaredOutType));
                outputsVec[i] = tmp;
            }
        } else {
            outputsVec[i] = outm;
        }
    }
}


void Net::Impl::updateUseCounts(const Ptr<Graph>& graph, std::vector<int>& usecounts) const
{
    if (!graph)
        return;
    const std::vector<Arg>& gr_outputs = graph->outputs();
    for (const Arg& output: gr_outputs) {
        CV_Assert(output.idx < (int)usecounts.size());
        usecounts[output.idx]++;
    }
    const std::vector<Ptr<LayerInfo> >& prog = graph->prog();
    for (const Ptr<LayerInfo>& layer: prog) {
        const std::vector<Arg>& inputs = layer->inputs;
        for (const Arg& input: inputs) {
            CV_Assert(input.idx < (int)usecounts.size());
            usecounts[input.idx]++;
        }
        const std::vector<Ptr<Graph> >* subgraphs = layer->subgraphs();
        if (subgraphs) {
            for (const Ptr<Graph>& subgraph: *subgraphs) {
                updateUseCounts(subgraph, usecounts);
            }
        }
    }
}

void Net::Impl::useCounts(std::vector<int>& usecounts) const
{
    size_t nargs = args.size();
    usecounts.assign(nargs, 0);
    usecounts[0] = 1; // empty Arg() is always useful
    updateUseCounts(mainGraph, usecounts);
    // pinned interior tensors must not have their buffers reused (forward-to-layer)
    for (const Arg& a : pinnedArgs) {
        if (a.idx > 0 && a.idx < (int)usecounts.size())
            usecounts[a.idx]++;
    }
}

int Net::Impl::updateGraphOfs(const Ptr<Graph>& graph, int currofs, bool ismain)
{
    CV_Assert(currofs >= 0);
    if (ismain) {
        graphofs.clear();
        allgraphs.clear();
        layerNameToId.clear();
    }
    const std::vector<Ptr<LayerInfo> >& prog = graph->prog();
    size_t i, nops = prog.size();
    int subgraph_ofs = currofs + (int)nops;
    std::string name = graph->name();
    graphofs.insert(std::make_pair(name, currofs));
    allgraphs.push_back(graph);
    for (i = 0; i < nops; i++) {
        const Ptr<LayerInfo>& layer = prog[i];
        layerNameToId.insert(std::make_pair(layer->name, currofs + (int)i));
        const std::vector<Ptr<Graph> >* subgraphs = layer->subgraphs();
        if (subgraphs) {
            for (const Ptr<Graph>& subgraph : *subgraphs) {
                subgraph_ofs = updateGraphOfs(subgraph, subgraph_ofs, false);
            }
        }
    }
    return subgraph_ofs;
}

bool Net::Impl::tryInferShapes(const std::vector<MatShape>& suggestedInpShapes,
                               const std::vector<MatType>& suggestedInpTypes,
                               LayerShapes& result,
                               std::vector<MatShape>& shapeCache,
                               std::vector<MatType>& typeCache) const
{
    result.in.clear();
    result.out.clear();
    result.inTypes.clear();
    result.outTypes.clear();

    CV_Assert(mainGraph);
    size_t nargs = args.size();
    shapeCache.assign(nargs, MatShape());
    typeCache.assign(nargs, -1);

    const std::vector<Arg>& inputs = mainGraph->inputs();
    const std::vector<Arg>& outputs = mainGraph->outputs();

    size_t ninputs = inputs.size();
    size_t noutputs = outputs.size();

    size_t nsuggestedShapes = suggestedInpShapes.size();
    size_t nsuggestedTypes = suggestedInpTypes.size();
    CV_Assert(nsuggestedShapes == 0 || nsuggestedShapes == ninputs ||

              // workaround, but this is not quite correct usage of the function
              (nsuggestedShapes == 1 && suggestedInpShapes[0].empty())
              );
    CV_Assert(nsuggestedTypes <= 1 || nsuggestedTypes == ninputs);
    bool dynamicInputShapes = false;

    result.in.resize(ninputs);
    result.inTypes.resize(ninputs);

    for (size_t i = 0; i < ninputs; i++) {
        Arg inp = inputs[i];
        const ArgData& adata = args.at(inp.idx);
        CV_Assert(adata.kind == DNN_ARG_INPUT);

        int type;
        MatShape shape;
        const Mat& tensor = argTensor(inp);
        if (!tensor.empty()) {
            type = tensor.type();
            shape = tensor.shape();
        } else {
            type = adata.type;
            shape = adata.shape;
        }

        if (nsuggestedTypes) {
            int suggestedType = suggestedInpTypes[i < nsuggestedTypes ? i : 0];
            if (suggestedType == -1)
                suggestedType = type;
            if (adata.type == type ||
                ((adata.type == CV_32F || adata.type == CV_16F || adata.type == CV_16BF) &&
                 (suggestedType == CV_32F || suggestedType == CV_16F || suggestedType == CV_16BF)))
                ;
            else {
                CV_Error_(Error::StsBadArg, ("mismatched type for model input '%s': %s provided, %s expected",
                                             adata.name.c_str(), typeToString(suggestedType).c_str(),
                                             typeToString(adata.type).c_str()));
            }
            type = suggestedType;
        }

        if (nsuggestedShapes) {
            MatShape suggestedShape = suggestedInpShapes[i < nsuggestedShapes ? i : 0];
            if (suggestedShape.empty()) {
                suggestedShape = shape;
            }
            // [TODO] shut up it for now;
            // too many ONNX conformance tests
            // depend on this "liberal" behaviour
            //
            // CV_Assert(suggestedShape.dims == adata.shape.dims);
            shape = suggestedShape;
        }

        typeCache[inp.idx] = type;
        shapeCache[inp.idx] = shape;

        if (shape.hasSymbols()) {
            CV_LOG_WARNING(NULL, format("the shape of model input '%s' includes symbols. Shape inference is impossible without prior calls to setInput()",
                adata.name.c_str()));
            dynamicInputShapes = true;
            shape = MatShape();
        }

        result.inTypes[i] = type;
        result.in[i] = shape;
    }

    bool inferenced = false;
    if (!dynamicInputShapes)
        inferenced = tryInferGraphShapes(mainGraph, shapeCache, typeCache);
    bool missingOutputs = false;

    result.outTypes.resize(noutputs, -1);
    result.out.resize(noutputs);

    for (size_t i = 0; i < noutputs; i++) {
        Arg out = outputs[i];
        const ArgData adata = args.at(out.idx);
        int type = typeCache.at(out.idx);
        MatShape shape = shapeCache.at(out.idx);
        if (type < 0) {
            if (!inferenced)
                type = adata.type;
            if (type < 0) {
                CV_LOG_WARNING(NULL, format("type for output '%s' was not inferred",                        adata.name.c_str()));
                missingOutputs = true;
            }
        }

        result.outTypes[i] = type;
        result.out[i] = shape;
    }

    return inferenced && !missingOutputs;
}

// [TODO]
// The current 'pure' shape inference is quite fragile, it does not handle any dynamic cases
// or even some seemingly dynamic cases.
// It would be nice maybe to some optional speculative forward() with some dummy inputs when
// straight-forward shape inference mechanism failed.
bool Net::Impl::tryInferGraphShapes(const Ptr<Graph>& graph,
                                    std::vector<MatShape>& shapeCache,
                                    std::vector<MatType>& typeCache) const
{
    if (!graph)
        return true;

    const std::vector<Ptr<LayerInfo> >& prog = graph->prog();

    std::vector<MatShape> inpShapes, outShapes, tempShapes;
    std::vector<int> inpTypes, outTypes, tempTypes;

    for (const Ptr<LayerInfo>& layer: prog) {
        if (!layer)
            continue;

        const std::vector<Ptr<Graph> >* subgraphs = layer->subgraphs();
        if (subgraphs) {
            CV_LOG_WARNING(NULL, format("shape inference for the model with subgraphs (node %s (%s)) is not supported yet", layer->name.c_str(), layer->type.c_str()));
        }

        if (layer->dynamicOutputShapes()) {
            CV_LOG_WARNING(NULL, format("DNN/InferShape: Layer '%s' (%s) output shapes cannot be inferenced without running forward()", layer->name.c_str(), layer->type.c_str()));
            return false;
        }

        const std::vector<Arg>& inputs = layer->inputs;
        const std::vector<Arg>& outputs = layer->outputs;

        int ninputs = (int)inputs.size();
        int noutputs = (int)outputs.size();

        inpShapes.resize(ninputs);
        inpTypes.resize(ninputs);
        outShapes.clear();
        outTypes.clear();
        tempShapes.clear();
        tempTypes.clear();

        for (int i = 0; i < ninputs; i++) {
            Arg inp = inputs[i];
            const ArgData& adata = args.at(inp.idx);
            MatShape shape;
            int type;

            if (adata.kind == DNN_ARG_CONST || adata.kind == DNN_ARG_EMPTY) {
                shape = adata.shape;
                type = adata.type < 0 ? Mat().type() : adata.type;

                // unnecessary, but nice to have for consistency
                shapeCache[inp.idx] = shape;
                typeCache[inp.idx] = type;
            } else {
                shape = shapeCache[inp.idx];
                type = typeCache[inp.idx];
                if (type < 0) {
                    CV_Error_(Error::StsInternal, ("input '%s' of operation '%s' (%s) does not have a proper type",
                                                   adata.name.c_str(), layer->name.c_str(), layer->type.c_str()));
                }
            }
            inpShapes[i] = shape;
            inpTypes[i] = type;
        }

        layer->getMemoryShapes(inpShapes, noutputs, outShapes, tempShapes);
        CV_Assert((int)outShapes.size() == noutputs);
        layer->getTypes(inpTypes, noutputs, (int)tempShapes.size(), outTypes, tempTypes);
        CV_Assert((int)outTypes.size() == noutputs);

        for (int i = 0; i < (int)tempShapes.size(); i++)
            CV_CheckGT(total(tempShapes[i]), (size_t)0, "");

        for (int i = 0; i < noutputs; i++) {
            Arg out = outputs[i];
            if (out.idx == 0)
                continue;
            shapeCache[out.idx] = outShapes[i];
            typeCache[out.idx] = outTypes[i];
        }
    }

    return true;
}

void Net::Impl::checkArgs(const std::vector<Arg>& args_) const
{
    for (const Arg& a: args_) {
        checkArg(a);
    }
}

void Net::Impl::checkArg(Arg a) const
{
    CV_Assert(a.idx >= 0);
    CV_Assert(a.idx < (int)args.size());
}

std::ostream& Net::Impl::dumpDim(std::ostream& strm, int value) const
{
    if (value >= 0) {
        strm << value;
    } else {
        size_t idx = -value;
        if (idx < dimnames_vec.size())
            strm << dimnames_vec[idx];
        else
            strm << "sym(" << idx << ")";
    }
    return strm;
}

std::ostream& Net::Impl::dumpTypeShape(std::ostream& strm, int type, const MatShape& shape) const
{
    if (shape.empty()) {
        strm << "<empty>";
    } else {
        strm << typeToString(type);
        if (shape.dims > 0 && shape.layout != DATA_LAYOUT_UNKNOWN) {
            strm << " " << layoutToString(shape.layout);
        }
        strm << " [";
        for (int i = 0; i < shape.dims; i++) {
            strm << (i > 0 ? " x " : "");
            dumpDim(strm, shape[i]);
        }
        strm << "]";
    }
    return strm;
}

std::ostream& Net::Impl::dumpArg(std::ostream& strm, Arg arg, int indent,
                                 bool comma, bool dump_details) const
{
    checkArg(arg);
    const ArgData& adata = args.at(arg.idx);
    prindent(strm, indent);
    if (arg.empty()) {
        strm << "<empty>" << (comma ? "," : "");
    } else {
        strm << '\"' << adata.name << (comma ? "\"," : "\"");
        if (dump_details && arg.idx > 0) {
            strm << " // ";
            strm << (adata.kind == DNN_ARG_INPUT ? "<Input>" :
                     adata.kind == DNN_ARG_OUTPUT ? "<Output>" :
                     adata.kind == DNN_ARG_CONST ? "<Const>" :
                     adata.kind == DNN_ARG_TEMP ? "<Temp>" :
                     "<Uknown kind>");
            if (adata.type >= 0) {
                strm << " ";
                dumpTypeShape(strm, adata.type, adata.shape);
            }
            if (adata.kind == DNN_ARG_TEMP && ((size_t)arg.idx < bufidxs.size()))
                strm << " (buf #" << bufidxs[arg.idx] << ")";
        }
    }
    strm << "\n";
    return strm;
}

std::ostream& Net::Impl::dump(std::ostream& strm)
{
    int indent = dump_indent;
    strm << "{\n";
    prindent(strm, indent);
    strm << "model_format: \"" << modelFormatToString(modelFormat) << "\",\n";
    prindent(strm, indent);
    strm << "layout: \"" << layoutToString(originalLayout) << "\",\n";
    if (mainGraph) {
        prindent(strm, indent);
        strm << "main_graph: ";
        mainGraph->dump(strm, indent, false);
    }
    strm << "}\n";
    return strm;
}

CV__DNN_INLINE_NS_END
}}  // namespace cv::dnn
