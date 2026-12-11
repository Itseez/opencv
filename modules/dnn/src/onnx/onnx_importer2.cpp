// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "../net_impl.hpp"

#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/layer_reg.private.hpp>
#include <opencv2/core/utils/filesystem.hpp>
#include <opencv2/core/utils/fp_control_utils.hpp>
#include <opencv2/core/utils/logger.defines.hpp>
#undef CV_LOG_STRIP_LEVEL
#define CV_LOG_STRIP_LEVEL CV_LOG_LEVEL_VERBOSE + 1
#include <opencv2/core/utils/logger.hpp>

#include <opencv2/core/utils/configuration.private.hpp>

#ifdef HAVE_PROTOBUF

#include <algorithm>
#include <array>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <cstring>
#include <unordered_map>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsuggest-override"
#endif
#include "opencv-onnx.pb.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "onnx_graph_simplifier.hpp"
#include "../layers/layers_common.hpp"
#endif

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN

extern bool DNN_DIAGNOSTICS_RUN;

#ifdef HAVE_PROTOBUF

template <typename T>
static T getScalarFromMat(Mat m)
{
    CV_Assert(m.total() == 1);
    return m.at<T>(0);
}


static std::string dataType2str(int dt)
{
    const char* str =
    dt == opencv_onnx::TensorProto_DataType_UNDEFINED ? "UNDEFINED" :
    dt == opencv_onnx::TensorProto_DataType_STRING ? "STRING" :
    dt == opencv_onnx::TensorProto_DataType_UINT8 ? "UINT8" :
    dt == opencv_onnx::TensorProto_DataType_INT8 ? "INT8" :
    dt == opencv_onnx::TensorProto_DataType_UINT16 ? "UINT16" :
    dt == opencv_onnx::TensorProto_DataType_INT16 ? "INT16" :
    dt == opencv_onnx::TensorProto_DataType_UINT32 ? "UINT32" :
    dt == opencv_onnx::TensorProto_DataType_INT32 ? "INT32" :
    dt == opencv_onnx::TensorProto_DataType_UINT64 ? "UINT64" :
    dt == opencv_onnx::TensorProto_DataType_INT64 ? "INT64" :
    dt == opencv_onnx::TensorProto_DataType_FLOAT ? "FLOAT" :
    dt == opencv_onnx::TensorProto_DataType_FLOAT16 ? "FLOAT16" :
    dt == opencv_onnx::TensorProto_DataType_BFLOAT16 ? "BFLOAT16" :
    dt == opencv_onnx::TensorProto_DataType_BOOL ? "BOOL" :
    dt == opencv_onnx::TensorProto_DataType_COMPLEX64 ? "COMPLEX64" :
    dt == opencv_onnx::TensorProto_DataType_COMPLEX128 ? "COMPLEX128" : nullptr;
    if (!str)
        return format("<unknown_type #%d>", (int)dt);
    return std::string(str);
}

static Mat getMatFromTensor2(const opencv_onnx::TensorProto& tensor_proto,
                             const std::string base_path="", ExternalDataCache* cache=nullptr)
{
    Mat m = getMatFromTensor(tensor_proto, false, base_path, cache);
    m.size.dims = m.dims = (int)tensor_proto.dims_size();
    return m;
}

class ONNXImporter2
{
public:
    ONNXImporter2();

    Net parseFile(const char *onnxFile, bool mapExternalData = true);
    Net parseBuffer(const void* buffer, size_t sizeBuffer);

protected:
    FPDenormalsIgnoreHintScope fp_denormals_ignore_scope;
    opencv_onnx::ModelProto model_proto;

    Net parseModel();
    Ptr<Graph> parseGraph(opencv_onnx::GraphProto* graph_proto, bool mainGraph,
                          const std::string& scope = std::string());
    void parseNode(const opencv_onnx::NodeProto& node_proto);
    bool parseValueInfo(const opencv_onnx::ValueInfoProto& valueInfoProto, ArgData& data);
    int findGraphTensorOnnxType(const std::string& name) const;
    void rememberProducedOnnxType(const opencv_onnx::NodeProto& node_proto, int onnx_type);
    Mat parseTensor(const opencv_onnx::TensorProto& tensorProto);
    void rememberMissingOp(const std::string& opname);

    // Subgraph body-local names are renamed to "<scope_prefix><name>" so
    // they cannot shadow the enclosing scope.
    struct RenameUndo {
        std::string key;
        bool had_prev;
        std::string prev_value;
    };
    std::string remap(const std::string& name) const;
    void pushSubgraphRenames(const opencv_onnx::GraphProto& graph_proto,
                             std::vector<RenameUndo>& undos);
    void sanitizeMainGraphNames(const opencv_onnx::GraphProto& graph_proto);
    void recordSubgraphRename(const std::string& raw_name,
                              const std::string& prefix,
                              std::vector<RenameUndo>& undos);
    void sanitizeName(const std::string& raw_name);
    void popRenames(const std::vector<RenameUndo>& undos);

    LayerParams getLayerParams(const opencv_onnx::NodeProto& node_proto);

    void addLayer(LayerParams& layerParams,
                  const opencv_onnx::NodeProto& node_proto,
                  int max_inputs = std::numeric_limits<int>::max());
    // Append a layer to the current program from explicit input/output arg names.
    void addComputedLayer(const std::string& type, LayerParams& lp,
                          const std::vector<std::string>& inNames,
                          const std::vector<std::string>& outNames);
    // Inline a single-in/single-out sub-graph into the current program; returns the output arg name.
    std::string inlineSubgraph(const opencv_onnx::GraphProto& g,
                               const std::string& srcArg, const std::string& prefix);
    void setParamsDtype(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);

    Arg resolveConstThroughIdentity(Arg arg);

    // Register an initializer, reusing the Arg of an earlier constant with the same ONNX dtype and value.
    Arg addConstArg(const std::string& name, const Mat& t, int onnx_type);
    // Node merging: outputs of the first node with a given signature.
    struct FirstNodeOutputs {
        std::vector<Arg> args;
        std::vector<std::string> names;
    };
    bool aliasOutputs(const opencv_onnx::NodeProto& node_proto, const FirstNodeOutputs& prev);

    void raiseError() {
        have_errors = true;
    }

    Net net;
    Net::Impl* netimpl;
    std::string onnxFilename;
    std::string onnxBasePath;
    ExternalDataCache externalData;
    Ptr<Graph> curr_graph;
    opencv_onnx::GraphProto* curr_graph_proto;
    // resolveConstThroughIdentity producer map, cached per graph (curr_graph_proto swaps per subgraph).
    const opencv_onnx::GraphProto* const_producers_graph = nullptr;
    std::unordered_map<std::string, const opencv_onnx::NodeProto*> const_producers;
    std::vector<Ptr<LayerInfo> > curr_prog;
    std::vector<Arg> node_inputs, node_outputs;
    // Raw ONNX dtype per produced tensor, keyed by remapped name: exports often omit
    // value_info for intermediates, and FP8 formats sharing one depth need it.
    std::unordered_map<std::string, int> produced_onnx_type;
    // Constant sharing and node merging run on the main graph only; subgraph bodies are left as they are.
    opencv_onnx::GraphProto* main_graph_proto = nullptr;
    // ONNX dtype is kept next to the Arg: INT4 and INT8 (or FP8 variants) decode to the same Mat type.
    struct ConstEntry {
        int onnx_type;
        Arg arg;
    };
    std::unordered_map<size_t, std::vector<ConstEntry> > consts_by_value;
    std::unordered_map<std::string, FirstNodeOutputs> seen_nodes;

    std::string framework_name;
    std::set<std::string> missing_ops;

    // Used when Onnx does not contain node names.
    // In this case each node is assigned a name 'onnx_node!<current global_node_idx value>'
    int global_node_idx;
    std::unordered_map<std::string, std::string> rename_map;
    int subgraph_scope_counter;
    bool have_errors;

    typedef void (ONNXImporter2::*ONNXImporterNodeParser)(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    typedef std::map<std::string, ONNXImporterNodeParser> DispatchMap;
    typedef std::map<std::string, DispatchMap> DomainDispatchMap;

    DomainDispatchMap domain_dispatch_map;
    std::string getLayerTypeDomain(const opencv_onnx::NodeProto& node_proto);
    const DispatchMap& getDispatchMap(const opencv_onnx::NodeProto& node_proto);
    void buildDispatchMap_ONNX_AI();
    void buildDispatchMap_ONNX_AI_PREVIEW();
    void buildDispatchMap_COM_MICROSOFT();

    // Domain: 'ai.onnx' (default)
    // URL: https://github.com/onnx/onnx/blob/master/docs/Operators.md
    void parseAbs                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseArgMinMax            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseAveragePool          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBatchNormalization   (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCast                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCast2                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBitCast              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCastLike             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseClip                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCompress             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCol2Im               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConcat               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLoop                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseScan                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseIf                   (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConstant             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConstantOfShape      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConv                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConvTranspose        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCumSum               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCumProd              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDepthSpaceOps        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDetectionOutput      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parsePriorBox             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseEinsum               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseElementWise          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseElu                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseExpand               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseFlatten              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGather               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGatherElements       (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGemm                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGlobalPool           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGRU                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRNN                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGelu                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseImageScaler          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseInstanceNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLayerNorm            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLeakyRelu            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLpNormalization      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLpPool               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLRN                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLSTM                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMatMul               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMatMulNBits          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGatherBlockQuantized (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMaxPool              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMaxUnpool            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseNeg                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parsePad                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parsePRelu                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRange                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseReduce               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseNonZero              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseImageDecoder         (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRelu                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTrilu                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseIsNaN                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseIsInf                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseOneHot               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDFT                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDet                  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseEyeLike              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseReverseSequence      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBlackmanWindow       (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseHannWindow           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseHammingWindow        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMelWeightMatrix      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCenterCropPad        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGridSample           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDeformConv           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseNegativeLogLikelihoodLoss(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSoftmaxCrossEntropyLoss  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseAffineGrid           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseResize               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSize                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseUnique               (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseResize2              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseReshape              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseScatter              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseShape                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDropout              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSimpleLayers         (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSlice                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSoftMax              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSplit                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSqueeze              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTanh                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTile                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTranspose            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseUnsqueeze            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseUpsample             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseNonMaxSuppression    (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTopK2                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBitShift             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseTensorScatter        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBitwise              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseBitwiseNot           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRMSNormalization     (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRotaryEmbedding      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRandomNormalLike     (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRoiAlign             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSplitToSequence      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSequenceAt           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSequenceEmpty        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSequenceInsert       (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConcatFromSequence   (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);

    // Sequence ops are lowered to tensor ops here; no sequence value exists at runtime.
    // A split sequence keeps its parts (static split) or the bounds of each part along 'axis'.
    struct SplitSequence {
        Arg data, starts, ends;
        std::vector<Arg> parts;
        int axis = 0;
        bool squeeze = false;
    };
    std::unordered_map<int, SplitSequence> split_sequences;  // by Arg index of the sequence
    // A list (SequenceEmpty, SequenceInsert, Loop-carried) is a tensor concatenated as it grows;
    // {graph scope, raw value name} -> {axis, new_axis} of the ConcatFromSequence that reads it.
    std::map<std::pair<std::string, std::string>, std::pair<int, int> > sequence_lists;
    std::string curr_graph_scope;  // "" for the main graph, see subgraphScope()
    void findSequenceLists(const opencv_onnx::GraphProto& graph_proto, const std::string& scope);
    void markSequenceList(const opencv_onnx::GraphProto& graph_proto, const std::string& scope,
                          std::string name, std::pair<int, int> concat);
    void unsupportedSequenceUse(const opencv_onnx::NodeProto& node_proto, const std::string& reason);
    void addLoweredLayer(const std::string& type, LayerParams lp,
                         const std::vector<Arg>& inputs, const std::vector<Arg>& outputs);

    // Domain: com.microsoft
    // URL: https://github.com/microsoft/onnxruntime/blob/master/docs/ContribOperators.md
    void parseAttention            (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseAttentionOnnxAi      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMultiHeadAttention   (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseGroupQueryAttention  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseRotaryEmbeddingMS    (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSimplifiedLayerNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSkipSimplifiedLayerNorm(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCausalConvWithState  (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseLinearAttention      (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseFlexAttention        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseSDPA                 (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDequantizeLinear     (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQuantizeLinear       (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseDynamicQuantizeLinear(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseConvInteger          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseMatMulInteger        (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseCustomLayer          (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQConv                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQMatMul              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQGemm                (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQEltwise             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQLeakyRelu           (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQSigmoid             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQAvgPool             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQConcat              (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);
    void parseQSoftmax             (LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto);

    Arg addDequantize(const std::string& name, const std::vector<Arg>& inputs,
                      const opencv_onnx::NodeProto& node_proto, int axis = -1);
    void addQuantize(const std::string& name, const Arg& data,
                     const std::vector<Arg>& scale_zp, const std::vector<Arg>& outputs,
                     const opencv_onnx::NodeProto& node_proto, int output_onnx_dtype = -1);

    Arg addElemAdd(const std::string& name, const opencv_onnx::NodeProto& node_proto,
                   Arg a, Arg b);
    void addMultiHeadAttentionBias(const std::string& bn, const opencv_onnx::NodeProto& node_proto,
                                   Arg bias, Arg& q, Arg& k, Arg& v);
    Arg addKeyPaddingMaskBias(const std::string& bn, const opencv_onnx::NodeProto& node_proto,
                              Arg key_padding_mask, Arg like, float mask_filter_value);

    std::map<std::string, int> onnx_opset_map;  // map from OperatorSetIdProto
    void parseOperatorSet();

    const std::string str_domain_ai_onnx = "ai.onnx";
    const std::string str_domain_ai_onnx_preview = "ai.onnx.preview";
    const std::string str_domain_com_microsoft = "com.microsoft";

    bool useLegacyNames;
    bool getParamUseLegacyNames()
    {
        //bool param = utils::getConfigurationParameterBool("OPENCV_DNN_ONNX_USE_LEGACY_NAMES", false);
        //return param;
        return true;
    }
    std::string extractNodeName(const opencv_onnx::NodeProto& node_proto);
};

ONNXImporter2::ONNXImporter2() :
    useLegacyNames(getParamUseLegacyNames())
{
    netimpl = net.getImpl();
}

// The caller asks for mapping; OPENCV_DNN_ONNX_MMAP_EXTERNAL_DATA=0 forces it off for every
// model, the way OPENCV_FORCE_DNN_ENGINE overrides the engine argument. Read once.
static bool resolveExternalDataMapping(bool requested)
{
    static const bool allowed =
        utils::getConfigurationParameterBool("OPENCV_DNN_ONNX_MMAP_EXTERNAL_DATA", true);
    return allowed && requested;
}

Net ONNXImporter2::parseFile(const char *onnxFilename_, bool mapExternalData)
{
    CV_Assert(onnxFilename_);
    onnxFilename = onnxFilename_;
    externalData.mappingEnabled = resolveExternalDataMapping(mapExternalData);

    onnxBasePath = utils::fs::getParent(onnxFilename_);

    CV_LOG_DEBUG(NULL, "DNN/ONNX: processing ONNX model from file: " << onnxFilename);

    std::fstream input(onnxFilename, std::ios::in | std::ios::binary);
    if (!input)
    {
        CV_Error(Error::StsBadArg, format("Can't read ONNX file: %s", onnxFilename_));
    }

    if (!model_proto.ParseFromIstream(&input))
    {
        CV_Error(Error::StsUnsupportedFormat, format("Failed to parse ONNX model: %s", onnxFilename_));
    }

    return parseModel();
}

Net ONNXImporter2::parseBuffer(const void* buffer, size_t sizeBuffer)
{
    onnxFilename = std::string();
    CV_LOG_DEBUG(NULL, "DNN/ONNX: processing in-memory ONNX model (" << sizeBuffer << " bytes)");

    struct _Buf: public std::streambuf
    {
        _Buf(const void* buffer, size_t sizeBuffer)
        {
            char* p = (char*)buffer;
            setg(p, p, p + sizeBuffer);
        }
    };

    _Buf buf(buffer, sizeBuffer);
    std::istream input(&buf);

    if (!model_proto.ParseFromIstream(&input))
        CV_Error(Error::StsUnsupportedFormat, "Failed to parse onnx model from in-memory byte array.");

    return parseModel();
}


inline void replaceLayerParam(LayerParams& layerParams, const String& oldKey, const String& newKey)
{
    if (layerParams.has(oldKey)) {
        layerParams.set(newKey, layerParams.get(oldKey));
        layerParams.erase(oldKey);
    }
}

/*static void runLayer(LayerParams& params, const std::vector<Mat>& inputs,
              std::vector<Mat>& outputs)
{
    Ptr<Layer> layer = LayerFactory::createLayerInstance(params.type, params);
    CV_Assert((bool)layer);

    std::vector<MatShape> inpShapes(inputs.size());
    std::vector<MatType> inpTypes(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        inpShapes[i] = shape(inputs[i]);
        inpTypes[i] = inputs[i].type();
    }

    std::vector<MatShape> outShapes, internalShapes;
    std::vector<MatType> outTypes, internalTypes;
    layer->getMemoryShapes(inpShapes, 0, outShapes, internalShapes);
    layer->getTypes(inpTypes, outShapes.size(), internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> internals(internalShapes.size());
    outputs.resize(outShapes.size());
    for (size_t i = 0; i < outShapes.size(); ++i)
        outputs[i].create(outShapes[i], outTypes[i]);
    for (size_t i = 0; i < internalShapes.size(); ++i)
        internals[i].create(internalShapes[i], internalTypes[i]);

    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);
}*/

/*std::map<std::string, Mat> ONNXImporter2::getGraphTensors(
                                        const opencv_onnx::GraphProto& graph_proto)
{
    std::map<std::string, Mat> layers_weights;

    for (int i = 0; i < graph_proto.initializer_size(); i++)
    {
        const opencv_onnx::TensorProto& tensor_proto = graph_proto.initializer(i);
        dumpTensorProto(i, tensor_proto, "initializer");
        Mat mat = getMatFromTensor2(tensor_proto);
        releaseONNXTensor(const_cast<opencv_onnx::TensorProto&>(tensor_proto));  // drop already loaded data

        if (DNN_DIAGNOSTICS_RUN && mat.empty())
            continue;

        layers_weights.insert(std::make_pair(tensor_proto.name(), mat));
        constBlobsExtraInfo.insert(std::make_pair(tensor_proto.name(), TensorInfo(tensor_proto.dims_size())));
    }
    return layers_weights;
}*/

static DictValue parse(const ::google::protobuf::RepeatedField< ::google::protobuf::int64>& src) {
    std::vector<int32_t> dst(src.size());
    convertInt64ToInt32(src, dst, src.size());
    return DictValue::arrayInt(&dst[0], src.size());
}

static DictValue parseStr(const ::google::protobuf::RepeatedPtrField< ::std::string>& src) {
    return DictValue::arrayString(src.begin(), static_cast<int>(src.size()));
}

LayerParams ONNXImporter2::getLayerParams(const opencv_onnx::NodeProto& node_proto)
{
    LayerParams lp;
    for(int i = 0; i < node_proto.attribute_size(); i++)
    {
        opencv_onnx::AttributeProto attribute_proto = node_proto.attribute(i);
        std::string attribute_name = attribute_proto.name();

        try
        {
            if(attribute_name == "kernel_shape")
            {
                CV_Assert(attribute_proto.ints_size() == 1 || attribute_proto.ints_size() == 2 || attribute_proto.ints_size() == 3);
                lp.set("kernel_size", parse(attribute_proto.ints()));
            }
            else if(attribute_name == "strides")
            {
                if (node_proto.op_type() == "Col2Im")
                {
                    CV_CheckGE(attribute_proto.ints_size(), 2, "Col2Im: strides must have at least 2 entries");
                }
                else
                {
                    CV_Assert(attribute_proto.ints_size() == 1 || attribute_proto.ints_size() == 2 || attribute_proto.ints_size() == 3);
                }
                lp.set("stride", parse(attribute_proto.ints()));
            }
            else if(attribute_name == "pads")
            {
                if (node_proto.op_type() == "Pad")
                {
                    // Padding layer.
                    // Paddings are in order begin0, begin1, .. beginN, end0, end1, ..., endN.
                    // We need to shuffle it to begin0, end0, begin1, end1, ...
                    CV_Assert(attribute_proto.ints_size() % 2 == 0);
                    const int dims = attribute_proto.ints_size() / 2;
                    std::vector<int32_t> paddings;
                    paddings.reserve(attribute_proto.ints_size());
                    for (int i = 0; i < dims; ++i)
                    {
                        paddings.push_back(attribute_proto.ints(i));
                        paddings.push_back(attribute_proto.ints(dims + i));
                    }
                    lp.set("paddings", DictValue::arrayInt(&paddings[0], paddings.size()));
                }
                else if (node_proto.op_type() == "Col2Im")
                {
                    CV_Assert(attribute_proto.ints_size() % 2 == 0);
                    CV_CheckGE(attribute_proto.ints_size(), 4, "Col2Im: pads must have at least 4 entries (2 per spatial axis)");
                    lp.set("pad", parse(attribute_proto.ints()));
                }
                else
                {
                    // Convolution or pooling.
                    CV_Assert(attribute_proto.ints_size() == 2 || attribute_proto.ints_size() == 4 || attribute_proto.ints_size() == 6);
                    lp.set("pad", parse(attribute_proto.ints()));
                }
            }
            else if(attribute_name == "auto_pad")
            {
                // pad_mode cannot express SAME_UPPER vs SAME_LOWER; getAutoPadding() prefers auto_pad.
                lp.set("auto_pad", attribute_proto.s());
                if (attribute_proto.s() == "SAME_UPPER" || attribute_proto.s() == "SAME_LOWER") {
                    lp.set("pad_mode",  "SAME");
                }
                else if (attribute_proto.s() == "VALID") {
                    lp.set("pad_mode", "VALID");
                }
            }
            else if(attribute_name == "dilations")
            {
                if (node_proto.op_type() == "Col2Im")
                {
                    CV_CheckGE(attribute_proto.ints_size(), 2, "Col2Im: dilations must have at least 2 entries");
                }
                else
                {
                    CV_Assert(attribute_proto.ints_size() == 1 || attribute_proto.ints_size() == 2 || attribute_proto.ints_size() == 3);
                }
                lp.set("dilation", parse(attribute_proto.ints()));
            }
            else if(attribute_name == "activations" &&
                    (node_proto.op_type() == "LSTM" || node_proto.op_type() == "GRU" ||
                     node_proto.op_type() == "RNN"))
            {
                lp.set(attribute_name, parseStr(attribute_proto.strings()));
            }
            else if (attribute_proto.has_i())
            {
                ::google::protobuf::int64 src = attribute_proto.i();
                if (src < std::numeric_limits<int32_t>::min() || src > std::numeric_limits<int32_t>::max())
                    CV_Error(Error::StsOutOfRange, "Input is out of OpenCV 32S range");
                else
                    lp.set(attribute_name, saturate_cast<int32_t>(src));
            }
            else if (attribute_proto.has_f())
            {
                lp.set(attribute_name, attribute_proto.f());
                if (node_proto.op_type() == "Constant")
                    lp.set("value_float", attribute_proto.f());
            }
            else if (attribute_proto.has_s())
            {
                lp.set(attribute_name, attribute_proto.s());
                if (node_proto.op_type() == "Constant")
                    lp.set("value_string", attribute_proto.s());
            }
            else if (attribute_proto.floats_size() > 0)
            {
                lp.set(attribute_name, DictValue::arrayReal(
                    attribute_proto.floats().data(), attribute_proto.floats_size()));
                if (node_proto.op_type() == "Constant")
                    lp.set("value_floats", DictValue::arrayReal(
                        attribute_proto.floats().data(), attribute_proto.floats_size()));
            }
            else if (attribute_proto.ints_size() > 0)
            {
                lp.set(attribute_name, parse(attribute_proto.ints()));
                if (node_proto.op_type() == "Constant")
                    lp.set("value_ints", parse(attribute_proto.ints()));
            }
            else if (attribute_proto.has_t())
            {
                const opencv_onnx::TensorProto& tensor = attribute_proto.t();
                Mat blob = parseTensor(tensor);
                lp.blobs.push_back(blob);
                lp.set("original_dims_of_mat", tensor.dims_size());
            }
            else if (attribute_proto.has_g())
            {
                // CV_Error(Error::StsNotImplemented, format("DNN/ONNX/Attribute[%s]: 'Graph' is not supported", attribute_name.c_str()));
                continue;

            }
            else if (attribute_proto.graphs_size() > 0)
            {
                CV_Error(Error::StsNotImplemented,
                        format("DNN/ONNX/Attribute[%s]: 'Graphs' (%d) in attributes is not supported",
                                attribute_name.c_str(), attribute_proto.graphs_size())
                );
            }
            else if (attribute_proto.strings_size() > 0)
            {
                std::string msg = format("DNN/ONNX/Attribute[%s]: 'Strings' (%d) are not supported",
                        attribute_name.c_str(), attribute_proto.strings_size());
                CV_LOG_ERROR(NULL, msg);
                for (int i = 0; i < attribute_proto.strings_size(); i++)
                {
                    CV_LOG_ERROR(NULL, "    Attribute[" << attribute_name << "].string(" << i << ") = '" << attribute_proto.strings(i) << "'");
                }
                CV_Error(Error::StsNotImplemented, msg);
            }
            else if (attribute_proto.tensors_size() > 0)
            {
                CV_Error(Error::StsNotImplemented,
                        format("DNN/ONNX/Attribute[%s]: 'Tensors' (%d) in attributes are not supported",
                                attribute_name.c_str(), attribute_proto.tensors_size())
                );
            }
            else
            {
                CV_Error(Error::StsNotImplemented, format("DNN/ONNX/Attribute[%s]: unsupported attribute format", attribute_name.c_str()));
            }
        }
        catch (const cv::Exception& e)
        {
            CV_UNUSED(e);
            if (DNN_DIAGNOSTICS_RUN)
            {
                CV_LOG_ERROR(NULL, "DNN/ONNX: Potential problem with processing attributes for node " << node_proto.name() << " Attribute " << attribute_name.c_str()
                );
                continue;
            }
            throw;
        }
    }
    return lp;
}

void ONNXImporter2::parseOperatorSet()
{
    int ir_version = model_proto.has_ir_version() ? static_cast<int>(model_proto.ir_version()) : -1;
    if (ir_version < 3)
        return;

    int opset_size = model_proto.opset_import_size();
    if (opset_size <= 0)
    {
        CV_LOG_INFO(NULL, "DNN/ONNX: missing opset information")
        return;
    }

    for (int i = 0; i < opset_size; ++i)
    {
        const ::opencv_onnx::OperatorSetIdProto& opset_entry = model_proto.opset_import(i);
        const std::string& domain = opset_entry.has_domain() ? opset_entry.domain() : std::string();
        int version = opset_entry.has_version() ? opset_entry.version() : -1;
        const std::string domain_key = domain.empty() ? str_domain_ai_onnx : domain;

        if (onnx_opset_map.find(domain_key) == onnx_opset_map.end())
            onnx_opset_map[domain_key] = version;
        else
            onnx_opset_map[domain_key] = std::max(
                onnx_opset_map[domain_key], version);

        if (
            domain_key != str_domain_ai_onnx &&
            domain_key != str_domain_com_microsoft)
        {
            CV_LOG_INFO(NULL, "DNN/ONNX: found opset[" << i << "]: domain='" << domain_key << "' version=" << version);
        }
    }
    buildDispatchMap_ONNX_AI();
    buildDispatchMap_ONNX_AI_PREVIEW();
    buildDispatchMap_COM_MICROSOFT();

}

/*static bool ifInt8Output(const String& layerType)
{
    // Contains all node types whose output should be int8 when it get int8 input.
    // ai.onnx opset 15
    static std::vector<String> input8output8List = {
            "QuantizeLinear",
            "QLinearAdd",
            "QLinearMul",
            "QLinearAveragePool",
            "QLinearGlobalAveragePool",
            "QLinearLeakyRelu",
            "QLinearSigmoid",
            "QLinearConcat",
            "QGemm",
            "QLinearSoftmax",
            "QLinearConv",
            "QLinearMatMul",
            "MaxPool",
            "ReduceMax",
            "ReduceMin",
            "Split",
            "Clip",
            "Abs",
            "Transpose",
            "Squeeze",
            "Flatten",
            "Unsqueeze",
            "Expand",
            "Reshape",
            "Pad",
            "Gather",
            "Concat",
            "Resize",
            "SpaceToDepth",
            "DepthToSpace",
            "Pow",
            "Add",
            "Sub",
            "Mul",
            "Div"
    };
    auto layerIt = std::find(input8output8List.begin(), input8output8List.end(), layerType);
    return layerIt != input8output8List.end();
}*/

Net ONNXImporter2::parseModel()
{
    global_node_idx = 0;
    subgraph_scope_counter = 0;
    rename_map.clear();
    have_errors = false;
    CV_Assert(model_proto.has_graph());
    opencv_onnx::GraphProto* graph_proto = model_proto.mutable_graph();

    std::string framework_version;
    if (model_proto.has_producer_name())
        framework_name = model_proto.producer_name();
    if (model_proto.has_producer_version())
        framework_version = model_proto.producer_version();

    CV_LOG_INFO(NULL, "DNN/ONNX: loading ONNX"
            << (model_proto.has_ir_version() ? format(" v%d", (int)model_proto.ir_version()) : cv::String())
            << " model produced by '" << framework_name << "'"
            << (framework_version.empty() ? cv::String() : format(":%s", framework_version.c_str()))
            << ". Number of nodes = " << graph_proto->node_size()
            << ", initializers = " << graph_proto->initializer_size()
            << ", inputs = " << graph_proto->input_size()
            << ", outputs = " << graph_proto->output_size()
            );

    parseOperatorSet();
    findSequenceLists(*graph_proto, std::string());
    Ptr<Graph> mainGraph = parseGraph(graph_proto, true);
    netimpl->mainGraph = mainGraph;
    // Capture declared output dtypes before prepareForInference() replaces them with computed ones.
    if (mainGraph)
    {
        const std::vector<Arg>& outs = mainGraph->outputs();
        netimpl->mainGraphOutTypes.resize(outs.size());
        for (size_t i = 0; i < outs.size(); i++)
            netimpl->mainGraphOutTypes[i] = netimpl->args.at(outs[i].idx).type;
    }
    netimpl->modelFormat = DNN_MODEL_ONNX;
    netimpl->originalLayout = DATA_LAYOUT_NCHW;
    // netimpl->onnx_opset = onnx_opset;

    if (have_errors) {
        std::stringstream sstrm;
        sstrm << "DNN/ONNX: the model ";
        if (!onnxFilename.empty())
            sstrm << "'"  << onnxFilename << "' ";
        sstrm << "cannot be loaded by the DNN engine.";
        if (!missing_ops.empty()) {
            sstrm << " Unsupported operations:\n";
            auto it = missing_ops.begin();
            size_t i, nmissing = missing_ops.size();
            for (i = 0; i < nmissing; i++, ++it) {
                sstrm << "\t" << *it << (i+1 < nmissing ? ",\n" : "\n");
            }
        }
        CV_LOG_WARNING(NULL, sstrm.str());
        Net failed;
        failed.getImpl()->importFailure = sstrm.str();
        return failed;
    }
    netimpl->prepareForInference();
    // ************ uncomment for debugging **********
    //net.dumpToStream(std::cout);
    return net;
}

bool ONNXImporter2::parseValueInfo(const opencv_onnx::ValueInfoProto& valueInfoProto, ArgData& data)
{
    CV_Assert(valueInfoProto.has_name());
    // Subgraph body value-infos may omit type/shape; leave unset, inferred at runtime.
    if (!valueInfoProto.has_type())
        return true;
    const opencv_onnx::TypeProto& typeProto = valueInfoProto.type();
    if (!typeProto.has_tensor_type())
        return true;
    const opencv_onnx::TypeProto::Tensor& tensor = typeProto.tensor_type();

    if (tensor.has_elem_type()) {
        auto elem_type = tensor.elem_type();
        data.type = dataType2cv(elem_type);
        if (data.type < 0) {
            CV_Error(Error::StsNotImplemented, format("unsupported datatype '%s'", dataType2str(elem_type).c_str()));
        }
    }

    if (!tensor.has_shape())
        return true;
    const opencv_onnx::TensorShapeProto& tensorShape = tensor.shape();
    int dim_size = tensorShape.dim_size();
    CV_CheckGE(dim_size, 0, "");
    MatShape shape(dim_size);
    for (int j = 0; j < dim_size; ++j)
    {
        const opencv_onnx::TensorShapeProto_Dimension& dimension = tensorShape.dim(j);
        int64_t val_j;
        if (dimension.has_dim_value()) {
            val_j = dimension.dim_value();
        } else if (dimension.has_dim_param()) {
            const std::string& param_j = dimension.dim_param();
            val_j = net.findDim(param_j, true);
        } else {
            // ONNX allows dimensions without dim_value and dim_param.
            // Treat them as unnamed symbolic dimensions.
            val_j = net.findDim("", true);
        }
        //CV_Assert(0 <= val_j && val_j <= INT_MAX);
        shape[j] = (int)val_j;
    }
    data.shape = shape;
    return true;
}

Mat ONNXImporter2::parseTensor(const opencv_onnx::TensorProto& tensor_proto)
{
    return getMatFromTensor2(tensor_proto, onnxBasePath, &externalData);
}

std::string ONNXImporter2::remap(const std::string& name) const
{
    if (name.empty())
        return name;
    auto it = rename_map.find(name);
    return it == rename_map.end() ? name : it->second;
}

void ONNXImporter2::recordSubgraphRename(const std::string& raw_name,
                                        const std::string& prefix,
                                        std::vector<RenameUndo>& undos)
{
    if (raw_name.empty())
        return;
    RenameUndo u;
    u.key = raw_name;
    auto it = rename_map.find(raw_name);
    u.had_prev = (it != rename_map.end());
    if (u.had_prev)
        u.prev_value = it->second;
    undos.push_back(std::move(u));
    rename_map[raw_name] = prefix + raw_name;
}

void ONNXImporter2::sanitizeName(const std::string& raw_name)
{
    if (raw_name.empty() || raw_name.find('#') == std::string::npos)
        return;
    if (rename_map.find(raw_name) != rename_map.end())
        return;
    std::string sanitized = raw_name;
    std::replace(sanitized.begin(), sanitized.end(), '#', '_');
    rename_map[raw_name] = std::move(sanitized);
}

void ONNXImporter2::pushSubgraphRenames(const opencv_onnx::GraphProto& g,
                                       std::vector<RenameUndo>& undos)
{
    const std::string& gname = g.name();
    const std::string prefix = (gname.empty() ? std::string("body") : gname)
                               + std::to_string(subgraph_scope_counter++) + "#";

    const int n_init = g.initializer_size();
    const int n_in = g.input_size();
    const int n_out = g.output_size();
    const int n_nodes = g.node_size();
    undos.reserve(undos.size() + n_init + n_in + n_out + n_nodes);

    for (int i = 0; i < n_init; ++i)
        recordSubgraphRename(g.initializer(i).name(), prefix, undos);
    for (int i = 0; i < n_in; ++i)
        recordSubgraphRename(g.input(i).name(), prefix, undos);
    for (int i = 0; i < n_out; ++i)
        recordSubgraphRename(g.output(i).name(), prefix, undos);
    for (int i = 0; i < n_nodes; ++i) {
        const opencv_onnx::NodeProto& n = g.node(i);
        for (int j = 0; j < n.output_size(); ++j)
            recordSubgraphRename(n.output(j), prefix, undos);
    }
}

void ONNXImporter2::sanitizeMainGraphNames(const opencv_onnx::GraphProto& g)
{
    for (int i = 0; i < g.initializer_size(); ++i)
        sanitizeName(g.initializer(i).name());
    for (int i = 0; i < g.input_size(); ++i)
        sanitizeName(g.input(i).name());
    for (int i = 0; i < g.output_size(); ++i)
        sanitizeName(g.output(i).name());
    for (int i = 0; i < g.node_size(); ++i) {
        const opencv_onnx::NodeProto& n = g.node(i);
        for (int j = 0; j < n.output_size(); ++j)
            sanitizeName(n.output(j));
    }
}

void ONNXImporter2::popRenames(const std::vector<RenameUndo>& undos)
{
    for (auto it = undos.rbegin(); it != undos.rend(); ++it) {
        if (it->had_prev)
            rename_map[it->key] = it->prev_value;
        else
            rename_map.erase(it->key);
    }
}

// Initializer names must be unique, but some exports repeat them (Qwen3-VL's vision encoder from
// Optimum). onnxruntime warns and keeps the last definition. Remove the earlier ones from the graph
// before anything reads it: the simplifier and findGraphTensorOnnxType() look initializers up by
// name and would otherwise see the first definition while the net used the last.
static void dropRepeatedInitializers(opencv_onnx::GraphProto& g)
{
    const int n = g.initializer_size();
    std::map<std::string, int> last;
    for (int i = 0; i < n; i++)
        last[g.initializer(i).name()] = i;
    if ((int)last.size() == n)
        return;
    auto* inits = g.mutable_initializer();
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (last[g.initializer(i).name()] != i) {
            CV_LOG_WARNING(NULL, "DNN/ONNX: initializer '" << g.initializer(i).name()
                           << "' is defined more than once, the last definition is used");
            continue;
        }
        if (kept != i)
            inits->SwapElements(kept, i);  // slots before 'kept' are final, so order is kept
        kept++;
    }
    inits->DeleteSubrange(kept, n - kept);
}

Ptr<Graph> ONNXImporter2::parseGraph(opencv_onnx::GraphProto* graph_proto, bool mainGraph_,
                                     const std::string& scope)
{
    CV_LOG_DEBUG(NULL, "DNN/ONNX: parsing graph '" << graph_proto->name() << "' of " << graph_proto->node_size() << " nodes");
    dropRepeatedInitializers(*graph_proto);
    simplifySubgraphs(*graph_proto, onnxBasePath);
    int n_nodes = graph_proto->node_size();
    CV_LOG_DEBUG(NULL, "DNN/ONNX: simplified the graph to " << n_nodes << " nodes");

    std::vector<RenameUndo> local_renames;
    if (mainGraph_)
        sanitizeMainGraphNames(*graph_proto);
    else
        pushSubgraphRenames(*graph_proto, local_renames);

    opencv_onnx::GraphProto* saved_graph_proto = curr_graph_proto;
    Ptr<Graph> saved_graph = curr_graph;
    std::vector<Ptr<LayerInfo> > saved_prog;
    const std::string saved_graph_scope = curr_graph_scope;

    curr_graph_proto = graph_proto;
    curr_graph_scope = scope;
    if (mainGraph_)
        main_graph_proto = graph_proto;
    std::vector<Arg> inputs, outputs;

    // parse constant tensors
    int n_consts = graph_proto->initializer_size();
    // graph outputs keep their own Arg, same rule as in aliasOutputs()
    std::set<std::string> graph_output_names;
    if (mainGraph_)
        for (int i = 0; i < graph_proto->output_size(); i++)
            graph_output_names.insert(remap(graph_proto->output(i).name()));
    for (int i = 0; i < n_consts; i++) {
        opencv_onnx::TensorProto* const_i = graph_proto->mutable_initializer(i);
        Mat t = parseTensor(*const_i);
        std::string name = remap(const_i->name());
        if (mainGraph_ && !graph_output_names.count(name))
            addConstArg(name, t, const_i->data_type());
        else
            netimpl->newConstArg(name, t);
        releaseONNXTensor(*const_i);
    }

    // Sequence values are lowered to tensors inside the model, so they cannot cross its boundary.
    if (mainGraph_) {
        for (const auto* io : {&graph_proto->input(), &graph_proto->output()})
            for (const opencv_onnx::ValueInfoProto& vi : *io)
                if (vi.has_type() && vi.type().has_sequence_type())
                    rememberMissingOp("sequence as a model input or output ('" + vi.name() + "')");
    }

    // parse graph inputs
    int n_inputs = graph_proto->input_size();
    for (int i = 0; i < n_inputs; i++) {
        const opencv_onnx::ValueInfoProto& input_i = graph_proto->input(i);
        std::string input_name = remap(input_i.name());
        // ONNX permits an initializer with the same name to shadow an input,
        // promoting it to a constant. In that case the input entry is ignored.
        if (net.haveArg(input_name))
            continue;
        Arg arg = netimpl->newArg(input_name, mainGraph_ ? DNN_ARG_INPUT : DNN_ARG_TEMP);
        if (!parseValueInfo(input_i, netimpl->args.at(arg.idx))) {
            raiseError();
            popRenames(local_renames);
            return Ptr<Graph>();
        }
        inputs.push_back(arg);
    }

    // parse graph outputs
    int n_outputs = graph_proto->output_size();
    for (int i = 0; i < n_outputs; i++) {
        const opencv_onnx::ValueInfoProto& output_i = graph_proto->output(i);
        std::string output_name = remap(output_i.name());
        Arg arg;
        if (!output_name.empty() && net.haveArg(output_name)) {
            arg = net.getArg(output_name);
            if (mainGraph_) {
                ArgData& adata = netimpl->args.at(arg.idx);
                if (adata.kind == DNN_ARG_TEMP)
                    adata.kind = DNN_ARG_OUTPUT;
            }
        } else {
            arg = netimpl->newArg(output_name, mainGraph_ ? DNN_ARG_OUTPUT : DNN_ARG_TEMP);
        }
        if (!parseValueInfo(output_i, netimpl->args.at(arg.idx))) {
           raiseError();
           popRenames(local_renames);
           return Ptr<Graph>();
        }
        outputs.push_back(arg);
    }

    curr_graph = netimpl->newGraph(graph_proto->name(), inputs, mainGraph_);
    curr_graph->setOutputs(outputs);

    std::swap(saved_prog, curr_prog);

    for (int i = 0; i < n_nodes && !have_errors; i++) {
        parseNode(graph_proto->node(i));
    }

    curr_graph->setProg(curr_prog);
    curr_prog = saved_prog;

    // Shape inference fills ArgData::shape at forward time, after every fusion pass has run.
    for (int src = 0; src < 3; src++) {
        const int n = src == 0 ? graph_proto->value_info_size()
                    : src == 1 ? graph_proto->input_size() : graph_proto->output_size();
        for (int i = 0; i < n; i++) {
            const opencv_onnx::ValueInfoProto& vi = src == 0 ? graph_proto->value_info(i)
                                                  : src == 1 ? graph_proto->input(i)
                                                             : graph_proto->output(i);
            if (!vi.has_name() || !vi.has_type() || !vi.type().has_tensor_type())
                continue;
            const opencv_onnx::TypeProto::Tensor& t = vi.type().tensor_type();
            if (!t.has_shape())
                continue;
            const std::string name = remap(vi.name());
            if (!netimpl->haveArg(name))
                continue;
            const opencv_onnx::TensorShapeProto& ts = t.shape();
            MatShape shape(ts.dim_size());
            for (int j = 0; j < ts.dim_size(); j++) {
                const opencv_onnx::TensorShapeProto_Dimension& d = ts.dim(j);
                // findDim interns by name, so two symbolic dims match only if same symbol.
                const std::string dp = d.has_dim_param() ? d.dim_param() : std::string();
                shape[j] = d.has_dim_value() ? (int)d.dim_value() : netimpl->findDim(dp, true);
            }
            netimpl->declaredShapes[netimpl->getArg(name).idx] = shape;
        }
    }

    Ptr<Graph> just_constructed = curr_graph;
    curr_graph_proto = saved_graph_proto;
    curr_graph = saved_graph;
    curr_graph_scope = saved_graph_scope;

    popRenames(local_renames);
    return just_constructed;
}

std::string ONNXImporter2::getLayerTypeDomain(const opencv_onnx::NodeProto& node_proto)
{
    if (!node_proto.has_domain())
        return str_domain_ai_onnx;
    const std::string& domain = node_proto.domain();
    if (domain.empty())
        return str_domain_ai_onnx;
    return domain;
}

const ONNXImporter2::DispatchMap& ONNXImporter2::getDispatchMap(const opencv_onnx::NodeProto& node_proto)
{
    static DispatchMap empty_map;
    const std::string& layer_type_domain = getLayerTypeDomain(node_proto);
    auto it = domain_dispatch_map.find(layer_type_domain);
    if (it == domain_dispatch_map.end())
    {
        return empty_map;
    }

    return it->second;
}

std::string ONNXImporter2::extractNodeName(const opencv_onnx::NodeProto& node_proto)
{
    // We need to rework DNN outputs API, this is a workaround for #21698
    if (node_proto.has_name() && !node_proto.name().empty())
    {
        if (useLegacyNames)
            return node_proto.name();
        return format("onnx_node!%s", node_proto.name().c_str());
    }
    return format("onnx_node!%d", global_node_idx++);
}

void ONNXImporter2::rememberMissingOp(const std::string& opname)
{
    missing_ops.insert(opname);
    raiseError();
}

// Constants up to this size are shared by value; larger ones are weights, which are
// almost never repeated, and hashing them would only slow down loading.
static const size_t MAX_SHARED_CONST_BYTES = 1 << 20;

// Collisions are harmless: addConstArg() compares ONNX dtype, type, shape and bytes before sharing.
static size_t hashConst(const Mat& m)
{
    std::string_view bytes((const char*)m.ptr(), m.total()*m.elemSize());
    return std::hash<std::string_view>()(bytes) ^ (size_t)m.type();
}

static bool sameConst(const Mat& a, const Mat& b)
{
    return a.type() == b.type() && a.shape() == b.shape() &&
           std::memcmp(a.ptr(), b.ptr(), a.total()*a.elemSize()) == 0;
}

Arg ONNXImporter2::addConstArg(const std::string& name, const Mat& t, int onnx_type)
{
    if (name.empty() || t.empty() || !t.isContinuous() ||
        t.total()*t.elemSize() > MAX_SHARED_CONST_BYTES)
        return netimpl->newConstArg(name, t);
    std::vector<ConstEntry>& same = consts_by_value[hashConst(t)];
    for (const ConstEntry& e : same) {
        if (e.onnx_type == onnx_type && sameConst(netimpl->argTensor(e.arg), t)) {
            netimpl->aliasArg(name, e.arg);
            return e.arg;
        }
    }
    Arg a = netimpl->newConstArg(name, t);
    same.push_back({onnx_type, a});
    return a;
}

// Merge a node into an earlier identical one only if it is a pure standard-domain op with no subgraphs.
static bool canMergeWithIdenticalNode(const opencv_onnx::NodeProto& node_proto)
{
    const std::string& domain = node_proto.domain();
    if (!domain.empty() && domain != "ai.onnx")
        return false;
    // Random ops differ per call. Q/DQ stay one per consumer: QDQ exports emit them that way
    // and the QDQ pass matches each one with the op it quantizes.
    static const std::set<std::string> never_merged_ops = {
        "RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike",
        "Multinomial", "Bernoulli",
        "QuantizeLinear", "DequantizeLinear"
    };
    if (never_merged_ops.count(node_proto.op_type()))
        return false;
    for (const auto& attr : node_proto.attribute()) {
        if (attr.has_g() || attr.graphs_size() > 0)
            return false;
        if (attr.has_t() && attr.t().ByteSizeLong() > MAX_SHARED_CONST_BYTES)
            return false;
    }
    return true;
}

// Op type, resolved input args (constants are already shared by value) and attributes
// sorted by name; the node name is left out on purpose.
static std::string makeNodeKey(const opencv_onnx::NodeProto& node_proto, const std::vector<Arg>& inputs)
{
    std::string key = node_proto.op_type() + "|";
    for (Arg a : inputs)
        key += std::to_string(a.idx) + ",";
    std::vector<const opencv_onnx::AttributeProto*> attrs;
    for (const auto& attr : node_proto.attribute())
        attrs.push_back(&attr);
    std::sort(attrs.begin(), attrs.end(),
              [](const opencv_onnx::AttributeProto* a, const opencv_onnx::AttributeProto* b)
              { return a->name() < b->name(); });
    for (const auto* attr : attrs)
        key += "|" + attr->SerializeAsString();
    return key;
}

bool ONNXImporter2::aliasOutputs(const opencv_onnx::NodeProto& node_proto, const FirstNodeOutputs& prev)
{
    int n_outputs = node_proto.output_size();
    if ((int)prev.args.size() != n_outputs)
        return false;
    for (int i = 0; i < n_outputs; i++) {
        if (node_proto.output(i).empty())
            continue;
        // a name that already owns an Arg (e.g. a graph output) can't be redirected
        if (net.haveArg(remap(node_proto.output(i))) || prev.args[i].idx <= 0)
            return false;
    }
    for (int i = 0; i < n_outputs; i++) {
        if (node_proto.output(i).empty())
            continue;
        std::string name = remap(node_proto.output(i));
        netimpl->aliasArg(name, prev.args[i]);
        // consumers may ask for the raw ONNX dtype of this name (Cast, QuantizeLinear)
        auto it = produced_onnx_type.find(prev.names[i]);
        if (it != produced_onnx_type.end()) {
            int onnx_type = it->second;
            produced_onnx_type[name] = onnx_type;
        }
    }
    return true;
}

void ONNXImporter2::parseNode(const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.output_size() >= 1);
    std::string node_name = extractNodeName(node_proto);
    const std::string& layer_type = node_proto.op_type();
    std::string layer_type_domain = getLayerTypeDomain(node_proto);
    const auto& dispatch = getDispatchMap(node_proto);

    /*CV_LOG_INFO(NULL, "DNN/ONNX: processing node '" << node_name << "' ("
                << layer_type << ") with " << node_proto.input_size() << " inputs and "
                << node_proto.output_size() << " outputs from domain '"
                << layer_type_domain << "'");*/

    // Unknown domain: still try parseCustomLayer; addLayer() handles the miss.
    if (dispatch.empty())
    {
        CV_LOG_DEBUG(NULL, "DNN/ONNX: no built-in dispatch map for domain='"
                     << layer_type_domain << "', trying custom layer for '"
                     << layer_type << "'");
    }

    node_inputs.clear();
    node_outputs.clear();

    int n_inputs = node_proto.input_size();
    for (int i = 0; i < n_inputs; i++) {
        std::string arg_name = remap(node_proto.input(i));
        if (!net.haveArg(arg_name)) {
            CV_LOG_ERROR(NULL, "DNN/ONNX: unknown input '" << arg_name << "' of node '" << node_name << "'");
            raiseError();
        }
        Arg arg = net.getArg(arg_name);
        node_inputs.push_back(arg);
    }

    // Node merging: a node with the same op, attributes and inputs as an earlier one computes
    // the same values, so its outputs become names for that node's outputs.
    std::string node_key;
    // Only ops with a built-in parser: anything else goes to parseCustomLayer(), i.e. to a
    // user-registered layer that may keep state.
    if (!have_errors && curr_graph_proto == main_graph_proto &&
        dispatch.count(layer_type) && canMergeWithIdenticalNode(node_proto)) {
        node_key = makeNodeKey(node_proto, node_inputs);
        auto it = seen_nodes.find(node_key);
        if (it != seen_nodes.end() && aliasOutputs(node_proto, it->second))
            return;
    }

    int n_outputs = node_proto.output_size();
    for (int i = 0; i < n_outputs; i++) {
        std::string arg_name = remap(node_proto.output(i));
        Arg arg = net.getArg(arg_name);
        node_outputs.push_back(arg);
    }

    LayerParams layerParams;
    try
    {
        layerParams = getLayerParams(node_proto);

        layerParams.name = node_name;
        layerParams.type = layer_type;

        DispatchMap::const_iterator iter = dispatch.find(layer_type);
        if (iter != dispatch.end())
        {
            if (!have_errors)
                CALL_MEMBER_FN(*this, iter->second)(layerParams, node_proto);
        } else if (!have_errors) {
            //try customly parsing the layer without explicit dispatch map
            parseCustomLayer(layerParams, node_proto);
        } else {
            rememberMissingOp(layer_type);
        }

        // Look the outputs up by name again rather than reusing node_outputs: some parsers
        // redirect an output name to another arg instead of adding a layer for it.
        if (!node_key.empty() && !have_errors) {
            FirstNodeOutputs entry;
            for (int i = 0; i < n_outputs; i++) {
                const std::string& raw_name = node_proto.output(i);
                std::string name = remap(raw_name);
                entry.names.push_back(name);
                entry.args.push_back(!raw_name.empty() && net.haveArg(name) ? net.getArg(name) : Arg());
            }
            seen_nodes.emplace(node_key, std::move(entry));
        }
    }
    catch (const cv::Exception& e)
    {
        // An unknown op that throws before addLayer() is never recorded there, and
        // the "cannot be loaded" warning would then name no operation at all.
        if (dispatch.find(layer_type) == dispatch.end() && !LayerFactory::isLayerRegistered(layer_type))
            rememberMissingOp(layer_type);
        else
            raiseError();
        CV_LOG_INFO(NULL, "DNN/ONNX: error '" << e.what() << "' occurred when processing node '" << node_name
                    << "' (" << layer_type << ") with "
                    << node_proto.input_size() << " inputs and "
                    << node_proto.output_size() << " outputs from domain '"
                    << layer_type_domain << "'");
        for (int i = 0; i < n_inputs; i++)
        {
            CV_LOG_INFO(NULL, "    Input[" << i << "] = '" << node_proto.input(i) << "'");
        }
        for (int i = 0; i < n_outputs; i++)
        {
            CV_LOG_INFO(NULL, "    Output[" << i << "] = '" << node_proto.output(i) << "'");
        }
    }
}

void ONNXImporter2::addLayer(LayerParams& layerParams,
                             const opencv_onnx::NodeProto& node_proto,
                             int max_inputs)
{
    Ptr<Layer> layer = LayerFactory::createLayerInstance(layerParams.type, layerParams);
    if (!layer) {
        rememberMissingOp(layerParams.type);
        return;
    }
    size_t actual_inputs = std::min((size_t)max_inputs, node_inputs.size());
    layer->inputs = node_inputs;
    layer->inputs.resize(actual_inputs);
    layer->outputs = node_outputs;
    layer->netimpl = netimpl;
    CV_Assert(netimpl->dump_indent == 3);
    curr_prog.push_back(layer);
}

void ONNXImporter2::parseNeg(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Power";
    layerParams.set("scale", -1);
    addLayer(layerParams, node_proto);
}

// Lookup unknown ONNX ops in the user-side LayerFactory; non-default
// domains are prefixed (e.g. "my.namespace.MyOp"), matching the old engine.
void ONNXImporter2::parseCustomLayer(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const std::string& name = layerParams.name;
    std::string& layer_type = layerParams.type;
    const std::string& layer_type_domain = node_proto.has_domain() ? node_proto.domain() : std::string();

    if (!LayerFactory::isLayerRegistered(layer_type))
    {
        CV_LOG_INFO(NULL, "DNN/ONNX: unknown node type '" << layer_type
                << "' (domain '" << layer_type_domain << "', node '" << name
                << "'). Register a handler via CV_DNN_REGISTER_LAYER_CLASS() or LayerFactory::registerLayer().");
    }

    parseSimpleLayers(layerParams, node_proto);
}

void ONNXImporter2::parseArgMinMax(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const std::string& layer_type = node_proto.op_type();
    layerParams.type = "Arg";
    layerParams.set("op", layer_type == "ArgMax" ? "max" : "min");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseMaxUnpool(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "MaxUnpool";

    DictValue kernel_shape = layerParams.get("kernel_size");
    CV_Assert(kernel_shape.size() == 2);
    layerParams.set("pool_k_w", kernel_shape.get<int>(1));
    layerParams.set("pool_k_h", kernel_shape.get<int>(0));

    int pool_pad_w = 0, pool_pad_h = 0;
    if (layerParams.has("pad"))
    {
        DictValue pads = layerParams.get("pad");
        CV_CheckEQ(pads.size(), 4, "DNN/ONNX: MaxUnpool expects 4 pads values for 2D input");
        pool_pad_h = pads.get<int>(0);
        pool_pad_w = pads.get<int>(1);
        CV_CheckEQ(pads.get<int>(2), pool_pad_h, "DNN/ONNX: MaxUnpool supports only symmetric pads");
        CV_CheckEQ(pads.get<int>(3), pool_pad_w, "DNN/ONNX: MaxUnpool supports only symmetric pads");
    }
    layerParams.set("pool_pad_w", pool_pad_w);
    layerParams.set("pool_pad_h", pool_pad_h);


    int pool_stride_w = 1, pool_stride_h = 1;
    if (layerParams.has("stride"))
    {
        DictValue strides = layerParams.get("stride");
        CV_CheckEQ(strides.size(), 2, "");
        pool_stride_w = strides.get<int>(1);
        pool_stride_h = strides.get<int>(0);
    }
    layerParams.set("pool_stride_w", pool_stride_w);
    layerParams.set("pool_stride_h", pool_stride_h);

    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseMaxPool(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckLE(node_outputs.size(), 2u, "MaxPool may have at most 2 outputs (values + indices)");
    layerParams.type = "MaxPool";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseAveragePool(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "AveragePool";
    if (!layerParams.has("count_include_pad")) {
        layerParams.set("count_include_pad", framework_name == "pytorch");
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseGlobalPool(LayerParams &layerParams, const opencv_onnx::NodeProto &node_proto_)
{
    opencv_onnx::NodeProto node_proto = node_proto_;
    const std::string& layer_type = node_proto.op_type();
    const std::string output_name = node_proto.output(0);

    CV_Assert(node_proto.input_size() == 1);
    layerParams.type = "Pooling";
    String pool;
    if (layer_type == "GlobalMaxPool")
        pool = "MAX";
    else if (layer_type == "GlobalAveragePool")
        pool = "AVE";
    else
        CV_Error(Error::StsNotImplemented, "Unsupported Pooling type of " + layer_type + " operation.");

    CV_Assert(!layerParams.has("axes"));
    layerParams.set("global_pooling", true);
    layerParams.set("pool", pool);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseLpPool(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "LpPool";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseReduce(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Reduce2";
    const auto& op_type = node_proto.op_type();
    String reduce_type;
    if (op_type == "ReduceMax")
        reduce_type = "MAX";
    else if (op_type == "ReduceMean")
        reduce_type = "MEAN";
    else if (op_type == "ReduceMin")
        reduce_type = "MIN";
    else if (op_type == "ReduceProd")
        reduce_type = "PROD";
    else if (op_type == "ReduceSum")
        reduce_type = "SUM";
    else if (op_type == "ReduceL1")
        reduce_type = "L1";
    else if (op_type == "ReduceL2")
        reduce_type = "L2";
    else if (op_type == "ReduceLogSum")
        reduce_type = "LOG_SUM";
    else if (op_type == "ReduceLogSumExp")
        reduce_type = "LOG_SUM_EXP";
    else if (op_type == "ReduceSumSquare")
        reduce_type = "SUM_SQUARE";
    else
        CV_Error(Error::StsNotImplemented, "DNN/ONNX: " + op_type + " is not supported.");
    layerParams.set("reduce", reduce_type);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSlice(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 1 || (3 <= ninputs && ninputs <= 5));
    layerParams.type = "Slice2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSplit(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckGE(node_proto.input_size(), 1, "");
    CV_CheckLE(node_proto.input_size(), 2, "");
    layerParams.type = "Split2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseConstant(LayerParams& layerParams, const opencv_onnx::NodeProto&)
{
    CV_Assert(node_inputs.empty());
    CV_Assert(node_outputs.size() == 1);

    Mat m;
    if (!layerParams.blobs.empty())
    {
        CV_Assert(layerParams.blobs.size() == 1);
        m = layerParams.blobs[0];
    }
    else
    {
        if (layerParams.has("value_float"))
        {
            float v = layerParams.get<float>("value_float");
            int sizes[] = { 1 };
            m.create(1, sizes, CV_32F);
            m.at<float>(0) = v;
        }
        else if (layerParams.has("value_int"))
        {
            // ONNX value_int and value_ints are int64
            int64 v = layerParams.get<int64>("value_int");
            int sizes[] = { 1 };
            m.create(1, sizes, CV_64S);
            m.at<int64>(0) = v;
        }
        else if (layerParams.has("value_floats"))
        {
            const DictValue& arr = layerParams.get("value_floats");
            int n = (int)arr.size();
            int sizes[] = { n };
            m.create(1, sizes, CV_32F);
            for (int i = 0; i < n; ++i) m.at<float>(i) = (float)arr.getRealValue(i);
        }
        else if (layerParams.has("value_ints"))
        {
            const DictValue& arr = layerParams.get("value_ints");
            int n = (int)arr.size();
            int sizes[] = { n };
            m.create(1, sizes, CV_64S);
            for (int i = 0; i < n; ++i) m.at<int64>(i) = arr.get<int64>(i);
        }
        else
        {
            CV_Error(Error::StsBadArg, "DNN/ONNX: Constant node has no supported attributes");
        }
    }

    Arg out = node_outputs[0];
    ArgData& data = netimpl->args.at(out.idx);
    data.kind = DNN_ARG_CONST;
    data.type = m.type();
    data.shape = m.shape();
    netimpl->__tensors__.at(out.idx) = m;
}

// BUG: https://github.com/opencv/opencv/issues/26308
void ONNXImporter2::parseLSTM(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto_)
{
    opencv_onnx::NodeProto lstm_proto = node_proto_;
    layerParams.type = "LSTM2";

    layerParams.set("is_onnx", true);
    layerParams.set("reverse", layerParams.get<String>("direction", "") == "reverse");
    layerParams.set("bidirectional", layerParams.get<String>("direction", "") == "bidirectional");



    bool need_yc = lstm_proto.output_size() > 2 && !lstm_proto.output(2).empty();
    bool need_yh = lstm_proto.output_size() > 1 && !lstm_proto.output(1).empty();
    bool need_y  = lstm_proto.output_size() > 0 && !lstm_proto.output(0).empty();

    const std::string y_name = need_y ? lstm_proto.output(0) : "";
    const std::string yh_name = need_yh ? lstm_proto.output(1) : "";
    const std::string yc_name = need_yc ? lstm_proto.output(2) : "";

    layerParams.set("produce_cell_output", need_yc);
    layerParams.set("produce_output_yh", need_yh);
    layerParams.set("produce_sequence_y", need_y);


    // The 8th input (P, peephole weights) is optional; an absent ONNX input is
    // encoded as an empty name. Only enable peephole when it is actually present.
    if (lstm_proto.input_size() == 8 && !lstm_proto.input(7).empty())
        layerParams.set("use_peephole", true);

    // W/R (and B/P if present) are usually const: let the layer transform them once.
    bool const_weights = lstm_proto.input_size() >= 3 &&
                         net.isConstArg(node_inputs[1]) && net.isConstArg(node_inputs[2]);
    if (const_weights && lstm_proto.input_size() > 3 && !lstm_proto.input(3).empty())
        const_weights = net.isConstArg(node_inputs[3]);
    if (const_weights && lstm_proto.input_size() > 7 && !lstm_proto.input(7).empty())
        const_weights = net.isConstArg(node_inputs[7]);
    layerParams.set("const_weights", const_weights);

    addLayer(layerParams, lstm_proto);
}

void ONNXImporter2::parseGRU(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "GRU";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseRNN(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "RNN2";
    // An empty output name means absent; a lone slot could be Y or Y_h.
    layerParams.set("produce_y", node_proto.output_size() > 0 && !node_proto.output(0).empty());
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseImageScaler(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const float scale = layerParams.has("scale") ? layerParams.get<float>("scale") : 1.0f;
    layerParams.erase("scale");

    if (layerParams.has("bias"))
    {
        layerParams.type = "Scale";
        layerParams.blobs.push_back(
                Mat(Size(1,  layerParams.get("bias").size()), CV_32FC1, scale));

        layerParams.set("bias_term", true);
        Mat bias(1, layerParams.get("bias").size(), CV_32FC1);
        for (int j = 0; j < bias.total(); j++) {
            bias.at<float>(0, j) = layerParams.get("bias").getRealValue(j);
        }
        layerParams.blobs.push_back(bias);
        layerParams.erase("bias");
    }
    else {
        layerParams.set("scale", scale);
        layerParams.type = "Power";
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseClip(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Clip";
    float min_value = -FLT_MAX, max_value = FLT_MAX;
    int input_size = node_proto.input_size();
    CV_Check(input_size, 1 <= input_size && input_size <= 3, "");

    if (input_size >= 2 && !node_proto.input(1).empty())
    {
        if (net.isConstArg(node_inputs[1]))
        {
            Mat m = net.argTensor(node_inputs[1]);
            m.convertTo(m, CV_32F);
            CV_Assert(m.total() == 1);
            min_value = m.at<float>(0);
            layerParams.set("min", min_value);
        }
    }

    if (input_size == 3 && !node_proto.input(2).empty())
    {
        if (net.isConstArg(node_inputs[2]))
        {
            Mat m = net.argTensor(node_inputs[2]);
            m.convertTo(m, CV_32F);
            CV_Assert(m.total() == 1);
            max_value = m.at<float>(0);
            layerParams.set("max", max_value);
        }
    }

    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseLeakyRelu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ReLU";
    layerParams.set("negative_slope", layerParams.get<float>("alpha", 0.01));
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseRelu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ReLU";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseElu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ELU";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseTanh(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "TanH";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseAbs(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "AbsVal";
    addLayer(layerParams, node_proto);
}

// True when the fused per-channel PReLU layer is the right reading of a slope.
// ONNX right-aligns it, so only a lone non-unit dim on axis 1 qualifies.
// One that does not broadcast at its aligned axis is an MXNet-style flat slope.
static bool isPerChannelSlope(const MatShape& s, const MatShape& x)
{
    int nonUnit = -1;
    for (int i = 0; i < s.dims; i++)
    {
        if (s[i] == 1)
            continue;
        if (nonUnit >= 0)
            return false;
        nonUnit = i;
    }
    if (nonUnit < 0 || x.dims < 2)
        return true;
    int axis = x.dims - s.dims + nonUnit;
    if (axis == 1)
        return true;
    bool broadcasts = axis >= 0 && axis < x.dims && x[axis] == s[nonUnit];
    return !broadcasts && s[nonUnit] == x[1];
}

void ONNXImporter2::parsePRelu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_inputs.size() == 2);
    if (net.isConstArg(node_inputs[1]))
    {
        Mat slope = net.argTensor(node_inputs[1]);
        const MatShape& xshape = netimpl->args.at(node_inputs[0].idx).shape;
        if (isPerChannelSlope(shape(slope), xshape))
        {
            layerParams.type = "PReLU";
            layerParams.blobs.push_back(slope);
            addLayer(layerParams, node_proto, 1);
            return;
        }
    }
    layerParams.type = "NaryEltwise";
    layerParams.set("operation", "prelu");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseLpNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "NormalizeBBox";
    layerParams.set("eps", 0.f);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseLRN(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    replaceLayerParam(layerParams, "size", "local_size");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseInstanceNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto) {
    int num_inputs = node_proto.input_size();
    CV_CheckEQ(num_inputs, 3, "DNN/ONNXImporter2 - InstanceNorm: three inputs are required");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBatchNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "BatchNorm2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseGemm(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Gemm";
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 3);

    if (net.isConstArg(node_inputs[1]) && (n_inputs == 2 || net.isConstArg(node_inputs[2]))) {
        Mat B = net.argTensor(node_inputs[1]);
        layerParams.blobs.push_back(B);
        layerParams.set("constB", true);  // weight folded into blobs[0] (enables CUDA InnerProduct)
        if (n_inputs > 2) {
            Mat bias = net.argTensor(node_inputs[2]);
            layerParams.blobs.push_back(bias);
            layerParams.set("have_bias", true);
            layerParams.set("constC", true);
        }
        n_inputs = 1;
    }

    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseMatMul(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto) {
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 3);

    if (net.isConstArg(node_inputs[1]) && (n_inputs == 2 || net.isConstArg(node_inputs[2]))) {
        Mat B = net.argTensor(node_inputs[1]);
        layerParams.blobs.push_back(B);
        if (n_inputs > 2) {
            Mat bias = net.argTensor(node_inputs[2]);
            layerParams.blobs.push_back(bias);
        }
        n_inputs = 1;
    }
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseMatMulNBits(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto) {
    int n_inputs = node_proto.input_size();
    CV_Check(n_inputs, 3 <= n_inputs && n_inputs <= 6,
             "DNN/MatMulNBits: expected (A, B, scales[, zero_points, g_idx, bias])");
    CV_CheckTrue(net.isConstArg(node_inputs[1]) && net.isConstArg(node_inputs[2]),
                 "DNN/MatMulNBits: packed weights and scales must be constants");
    // g_idx would reorder K, which the blocked kernels cannot express.
    CV_CheckFalse(n_inputs > 4 && !node_inputs[4].empty(),
                  "DNN/MatMulNBits: g_idx is not supported");
    CV_CheckFalse(n_inputs > 5 && !node_inputs[5].empty(),
                  "DNN/MatMulNBits: bias is not supported");

    layerParams.blobs.push_back(net.argTensor(node_inputs[1]));
    Mat scales;
    net.argTensor(node_inputs[2]).convertTo(scales, CV_32F);
    layerParams.blobs.push_back(scales);
    if (n_inputs >= 4 && !node_inputs[3].empty()) {
        CV_CheckTrue(net.isConstArg(node_inputs[3]),
                     "DNN/MatMulNBits: zero_points must be a constant");
        layerParams.blobs.push_back(net.argTensor(node_inputs[3]));
    }
    addLayer(layerParams, node_proto, 1);
}

void ONNXImporter2::parseGatherBlockQuantized(LayerParams& layerParams,
                                              const opencv_onnx::NodeProto& node_proto)
{
    const int n_inputs = node_proto.input_size();
    CV_Check(n_inputs, n_inputs == 3 || n_inputs == 4,
             "GatherBlockQuantized: expected (data, indices, scales[, zero_points])");
    CV_CheckTrue(net.isConstArg(node_inputs[0]) && net.isConstArg(node_inputs[2]),
                 "GatherBlockQuantized: the quantized table and its scales must be constants");
    // int4/uint4 tables load one value per byte; the layer reads packed uint8 only.
    CV_CheckEQ(findGraphTensorOnnxType(node_proto.input(0)),
               (int)opencv_onnx::TensorProto_DataType_UINT8,
               "GatherBlockQuantized: only uint8 data is supported");
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseConv(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 3);
    layerParams.type = "Conv2";
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseConvTranspose(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 3);
    layerParams.type = "ConvTranspose2";

    if (layerParams.has("output_shape"))
    {
        const DictValue& outShape = layerParams.get("output_shape");

        // strides is optional, so the spatial rank comes from the weights instead.
        const ArgData& wdata = netimpl->args.at(node_inputs[1].idx);
        const bool haveWShape = wdata.shape.size() >= 3;
        const int nspatial = haveWShape ? (int)wdata.shape.size() - 2 : outShape.size();
        CV_CheckGE(outShape.size(), nspatial, "ConvTranspose: output_shape is too short");

        if (!layerParams.has("kernel_size") && haveWShape)
        {
            std::vector<int> kshape(nspatial);
            for (int i = 0; i < nspatial; ++i)
                kshape[i] = wdata.shape[2 + i];
            layerParams.set("kernel_size", DictValue::arrayInt(kshape.data(), nspatial));
        }

        if (layerParams.has("pad_mode"))
        {
            String padMode = toUpperCase(layerParams.get<String>("pad_mode"));
            if (padMode != "SAME" && padMode != "VALID")
                CV_Error(Error::StsError, "Unsupported padding mode " + padMode);
        }

        // ONNX says output_shape is spatial-only, but some exporters prepend N and C.
        std::vector<int> out_spatial(nspatial);
        for (int i = 0; i < nspatial; i++)
            out_spatial[i] = outShape.get<int>(outShape.size() - nspatial + i);
        layerParams.set("output_shape_spatial", DictValue::arrayInt(out_spatial.data(), nspatial));
    }
    else if (layerParams.has("output_padding"))
    {
        replaceLayerParam(layerParams, "output_padding", "adj");
    }
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseTranspose(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() == 1);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSqueeze(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Squeeze";
    CV_Assert(node_proto.input_size() <= 2);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseFlatten(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() == 1);
    layerParams.set("onnx", true);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseUnsqueeze(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert((node_proto.input_size() == 1 && layerParams.has("axes")) ||
              node_proto.input_size() == 2);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseExpand(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Expand2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseReshape(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    bool have_shape_attr = layerParams.has("shape");
    CV_Assert((node_proto.input_size() == 2 && !have_shape_attr) ||
              (node_proto.input_size() == 1 && have_shape_attr));
    layerParams.type = "Reshape2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parsePad(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Pad2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseShape(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() == 1);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseCast2(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Cast2";
    rememberProducedOnnxType(node_proto, layerParams.get<int>("to", -1));
    addLayer(layerParams, node_proto);
}

// First output only - the FP8-producing ops (Cast/CastLike/QuantizeLinear) have just one.
void ONNXImporter2::rememberProducedOnnxType(const opencv_onnx::NodeProto& node_proto, int onnx_type)
{
    if (onnx_type > 0 && node_proto.output_size() > 0 && !node_proto.output(0).empty())
        produced_onnx_type[remap(node_proto.output(0))] = onnx_type;
}

// Returns a graph tensor's ONNX data_type by name, or -1 if unknown.
int ONNXImporter2::findGraphTensorOnnxType(const std::string& name) const
{
    if (!curr_graph_proto)
        return -1;
    const opencv_onnx::GraphProto& g = *curr_graph_proto;
    for (int i = 0; i < g.input_size(); i++)
        if (g.input(i).name() == name && g.input(i).has_type() && g.input(i).type().has_tensor_type())
            return g.input(i).type().tensor_type().elem_type();
    for (int i = 0; i < g.value_info_size(); i++)
        if (g.value_info(i).name() == name && g.value_info(i).has_type() && g.value_info(i).type().has_tensor_type())
            return g.value_info(i).type().tensor_type().elem_type();
    for (int i = 0; i < g.output_size(); i++)
        if (g.output(i).name() == name && g.output(i).has_type() && g.output(i).type().has_tensor_type())
            return g.output(i).type().tensor_type().elem_type();
    for (int i = 0; i < g.initializer_size(); i++)
        if (g.initializer(i).name() == name)
            return g.initializer(i).data_type();
    auto it = produced_onnx_type.find(remap(name));
    return it != produced_onnx_type.end() ? it->second : -1;
}

void ONNXImporter2::parseCastLike(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 2, "CastLike requires two inputs");
    layerParams.type = "Cast2";
    if (!layerParams.has("to"))
    {
        int elemType = findGraphTensorOnnxType(node_proto.input(1));
        if (elemType > 0)
            layerParams.set("to", elemType);
    }
    rememberProducedOnnxType(node_proto, layerParams.get<int>("to", -1));
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBitCast(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckTrue(layerParams.has("to"), "ONNXImporter2/parseBitCast: 'to' attribute is required");
    int cvtype = dataType2cv(layerParams.get<int>("to"));
    CV_CheckGE(cvtype, 0, "ONNXImporter2/parseBitCast: unsupported target datatype");
    layerParams.set("outputType", cvtype);
    layerParams.type = "BitCast";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseConstantOfShape(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ConstantOfShape";
    // ONNX spec: the 'value' attribute is optional; when it is absent the fill value
    // defaults to a one-element float32 tensor containing 0. The generic attribute
    // parser only populates blobs when 'value' is present, so supply the default here.
    if (layerParams.blobs.empty())
        layerParams.blobs.push_back(Mat(1, 1, CV_32F, Scalar(0)));
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseGather(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Gather2";
    CV_CheckEQ(node_proto.input_size(), 2, "");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseGatherElements(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 2, "GatherElements: two inputs are required");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseConcat(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.output_size(), 1, "");
    layerParams.type = "Concat2";
    addLayer(layerParams, node_proto);
}

// Value names are local to a graph, so a subgraph is identified by the node that owns it.
static std::string subgraphScope(const std::string& parent, const opencv_onnx::NodeProto& node,
                                 const std::string& attr_name)
{
    return parent + "/" + (node.output_size() > 0 ? node.output(0) : node.name()) + "." + attr_name;
}

void ONNXImporter2::parseLoop(LayerParams& layerParams,
                              const opencv_onnx::NodeProto& node_proto)
{
    // ONNX Loop: inputs = [M, cond, v0, v1, ...]; attribute "body" is a GraphProto.
    CV_Assert(node_proto.input_size() >= 2);
    layerParams.type = "Loop";

    // Create Loop layer node in the current graph.
    addLayer(layerParams, node_proto);

    std::vector<Ptr<Graph> > subgraphs(1);
    for (int i = 0; i < node_proto.attribute_size(); ++i)
    {
        const auto& attr = node_proto.attribute(i);
        if (attr.name() == "body")
        {
            opencv_onnx::GraphProto body = attr.g();
            Ptr<Graph> graph = parseGraph(&body, false, subgraphScope(curr_graph_scope, node_proto, attr.name()));
            subgraphs[0] = graph;
        }
    }

    CV_Assert(!subgraphs[0].empty());

    Ptr<LayerInfo>& loopLayer = curr_prog.back();
    *loopLayer->subgraphs() = subgraphs;
}

void ONNXImporter2::parseScan(LayerParams& layerParams,
                              const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(layerParams.has("num_scan_inputs"));
    layerParams.type = "Scan";

    std::vector<Arg> saved_inputs = node_inputs, saved_outputs = node_outputs;
    std::vector<Ptr<Graph> > subgraphs(1);
    for (int i = 0; i < node_proto.attribute_size(); ++i)
    {
        const auto& attr = node_proto.attribute(i);
        if (attr.name() == "body")
        {
            opencv_onnx::GraphProto body = attr.g();
            subgraphs[0] = parseGraph(&body, false, subgraphScope(curr_graph_scope, node_proto, attr.name()));
        }
    }
    CV_Assert(!subgraphs[0].empty());
    node_inputs = saved_inputs;
    node_outputs = saved_outputs;

    const int num_scan_inputs = layerParams.get<int>("num_scan_inputs");
    const int n_state = (int)subgraphs[0]->inputs().size() - num_scan_inputs;
    const int n_scan_out = (int)subgraphs[0]->outputs().size() - n_state;
    if (n_state >= 0 && n_scan_out > 0)
    {
        std::vector<int> scan_output_ranks(n_scan_out);
        for (int k = 0; k < n_scan_out; ++k)
        {
            const Arg& a = subgraphs[0]->outputs()[n_state + k];
            scan_output_ranks[k] = netimpl->args.at(a.idx).shape.dims;
        }
        layerParams.set("scan_output_ranks", DictValue::arrayInt(scan_output_ranks.data(), n_scan_out));
    }

    addLayer(layerParams, node_proto);
    Ptr<LayerInfo>& scanLayer = curr_prog.back();
    *scanLayer->subgraphs() = subgraphs;
}

void ONNXImporter2::parseIf(LayerParams& layerParams,
                            const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() >= 1);
    layerParams.type = "If";

    addLayer(layerParams, node_proto);

    std::vector<Ptr<Graph> > thenelse(2);
    for (int i = 0; i < node_proto.attribute_size(); ++i)
    {
        const auto& attr = node_proto.attribute(i);
        if (attr.name() == "then_branch" || attr.name() == "else_branch") {
            opencv_onnx::GraphProto branch = attr.g();
            Ptr<Graph> graph = parseGraph(&branch, false, subgraphScope(curr_graph_scope, node_proto, attr.name()));
            thenelse[(int)(attr.name() == "else_branch")] = graph;
        }
    }

    CV_Assert_N(!thenelse[0].empty(), !thenelse[1].empty());

    Ptr<LayerInfo>& ifLayer = curr_prog.back();
    *ifLayer->subgraphs() = thenelse;
}

static const opencv_onnx::NodeProto* findProducer(const opencv_onnx::GraphProto& graph_proto, const std::string& name)
{
    for (const auto& node : graph_proto.node())
        for (const auto& out : node.output())
            if (out == name)
                return &node;
    return nullptr;
}

static const opencv_onnx::GraphProto* findSubgraph(const opencv_onnx::NodeProto& node_proto, const std::string& attr_name)
{
    for (const auto& attr : node_proto.attribute())
        if (attr.name() == attr_name && attr.has_g())
            return &attr.g();
    return nullptr;
}

static int intAttr(const opencv_onnx::NodeProto& node_proto, const std::string& attr_name, int default_value)
{
    for (const auto& attr : node_proto.attribute())
        if (attr.name() == attr_name && attr.has_i())
            return (int)attr.i();
    return default_value;
}

// Nodes reading 'name' in this graph, and whether any subgraph reads it as well.
static void findUses(const opencv_onnx::GraphProto& graph_proto, const std::string& name,
                     std::vector<const opencv_onnx::NodeProto*>& uses, bool& used_in_subgraph, bool nested = false)
{
    for (const auto& node : graph_proto.node()) {
        if (std::find(node.input().begin(), node.input().end(), name) != node.input().end()) {
            if (nested)
                used_in_subgraph = true;
            else
                uses.push_back(&node);
        }
        for (const auto& attr : node.attribute()) {
            if (attr.has_g())
                findUses(attr.g(), name, uses, used_in_subgraph, true);
            for (const auto& g : attr.graphs())
                findUses(g, name, uses, used_in_subgraph, true);
        }
    }
}

// Static shape from value_info, -1 for an unknown dimension.
static bool findValueInfoShape(const opencv_onnx::GraphProto& graph_proto, const std::string& name,
                               std::vector<int64_t>& shape)
{
    for (const auto& vi : graph_proto.value_info()) {
        if (vi.name() != name || !vi.type().has_tensor_type() || !vi.type().tensor_type().has_shape())
            continue;
        shape.clear();
        for (const auto& d : vi.type().tensor_type().shape().dim())
            shape.push_back(d.has_dim_value() ? d.dim_value() : -1);
        return true;
    }
    return false;
}

static Mat int64Tensor(std::initializer_list<int64_t> values, bool scalar = false)
{
    int n = (int)values.size();
    CV_Assert(!scalar || n == 1);
    Mat m(scalar ? 0 : 1, &n, CV_64S);
    std::copy(values.begin(), values.end(), m.ptr<int64_t>());
    return m;
}

void ONNXImporter2::findSequenceLists(const opencv_onnx::GraphProto& graph_proto, const std::string& scope)
{
    for (const auto& node : graph_proto.node()) {
        for (const auto& attr : node.attribute()) {
            if (attr.has_g())
                findSequenceLists(attr.g(), subgraphScope(scope, node, attr.name()));
            for (int i = 0; i < attr.graphs_size(); i++)
                findSequenceLists(attr.graphs(i), subgraphScope(scope, node, attr.name() + format("[%d]", i)));
        }
        if (node.op_type() == "ConcatFromSequence" && node.input_size() == 1)
            markSequenceList(graph_proto, scope, node.input(0),
                             {intAttr(node, "axis", INT_MIN), intAttr(node, "new_axis", 0)});
    }
}

// Walks back from a ConcatFromSequence and gives each list value on the way the axis it is concatenated on.
void ONNXImporter2::markSequenceList(const opencv_onnx::GraphProto& graph_proto, const std::string& scope,
                                     std::string name, std::pair<int, int> concat)
{
    while (!name.empty()) {
        auto it = sequence_lists.emplace(std::make_pair(scope, name), concat).first;
        if (it->second != concat) {
            it->second.first = INT_MIN;  // read on two different axes
            return;
        }
        const opencv_onnx::NodeProto* node = findProducer(graph_proto, name);
        if (!node)
            return;
        if (node->op_type() == "SequenceInsert") {
            name = node->input(0);
        } else if (node->op_type() == "Loop") {
            // a carried list: the body output builds it from the initial value
            int k = (int)(std::find(node->output().begin(), node->output().end(), name) - node->output().begin());
            const opencv_onnx::GraphProto* body = findSubgraph(*node, "body");
            if (!body || k >= node->input_size() - 2 || k + 1 >= body->output_size())
                return;
            markSequenceList(*body, subgraphScope(scope, *node, "body"), body->output(k + 1).name(), concat);
            name = node->input(k + 2);
        } else {
            return;
        }
    }
}

void ONNXImporter2::unsupportedSequenceUse(const opencv_onnx::NodeProto& node_proto, const std::string& reason)
{
    rememberMissingOp(node_proto.op_type() + " (" + reason + ")");
}

void ONNXImporter2::addLoweredLayer(const std::string& type, LayerParams lp,
                                    const std::vector<Arg>& inputs, const std::vector<Arg>& outputs)
{
    lp.type = type;
    if (lp.name.empty())
        lp.name = netimpl->argName(outputs[0]);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(type, lp);
    if (!layer) {
        rememberMissingOp(type);
        return;
    }
    layer->inputs = inputs;
    layer->outputs = outputs;
    layer->netimpl = netimpl;
    curr_prog.push_back(layer);
}

// No layer of its own: Split2 when every part is read at a constant index and the number of parts
// is known, otherwise the bounds of each part, which SequenceAt turns into a Slice2.
void ONNXImporter2::parseSplitToSequence(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const std::string& seq_name = node_proto.output(0);
    const std::string base = remap(seq_name);
    const bool have_split = node_proto.input_size() > 1 && !node_proto.input(1).empty();
    SplitSequence seq;
    seq.data = node_inputs[0];
    seq.axis = layerParams.get<int>("axis", 0);

    // a runtime split of unknown rank is taken as 1-D; CumSum fails at run time if it is not
    int split_rank = 1, nparts = -1;
    Arg split = have_split ? node_inputs[1] : Arg();
    if (have_split && net.isConstArg(split)) {
        Mat t = net.argTensor(split);
        split_rank = t.dims;
        nparts = (int)t.total();
    } else if (have_split) {
        std::vector<int64_t> shape;
        if (findValueInfoShape(*curr_graph_proto, node_proto.input(1), shape)) {
            split_rank = (int)shape.size();
            nparts = split_rank == 1 ? (int)shape[0] : -1;
        }
    }
    CV_CheckLE(split_rank, 1, "SplitToSequence: 'split' must be a scalar or a 1-D tensor");

    std::vector<const opencv_onnx::NodeProto*> uses;
    bool used_in_subgraph = false;
    findUses(*curr_graph_proto, seq_name, uses, used_in_subgraph);
    bool is_static = have_split && split_rank == 1 && nparts > 0 && !used_in_subgraph && !uses.empty();
    for (const auto* use : uses) {
        if (!is_static)
            break;
        const std::string idx_name = use->input_size() > 1 ? use->input(1) : std::string();
        const opencv_onnx::NodeProto* idx_producer = findProducer(*curr_graph_proto, idx_name);
        is_static = use->op_type() == "SequenceAt" && use->input(0) == seq_name &&
            ((net.haveArg(remap(idx_name)) && net.isConstArg(net.getArg(remap(idx_name)))) ||
             (idx_producer && idx_producer->op_type() == "Constant"));
    }

    if (is_static) {
        // write a part straight into the first SequenceAt that reads it, to save a copy
        seq.parts.resize(nparts);
        for (const auto* use : uses) {
            const std::string idx_name = remap(use->input(1)), out_name = remap(use->output(0));
            if (net.haveArg(out_name))
                continue;
            Mat idx;
            if (net.haveArg(idx_name))
                idx = net.argTensor(net.getArg(idx_name));
            else if (const opencv_onnx::NodeProto* p = findProducer(*curr_graph_proto, use->input(1)))
                for (const auto& attr : p->attribute())  // a Constant that comes later in the graph
                    if (attr.name() == "value")
                        idx = parseTensor(attr.t());
            if (idx.total() != 1)
                continue;
            int64_t k = tensorToScalar<int64_t>(idx);
            k = k < 0 ? k + nparts : k;
            if (0 <= k && k < nparts && seq.parts[k].idx <= 0)
                seq.parts[k] = net.getArg(out_name);
        }
        for (int k = 0; k < nparts; k++)
            if (seq.parts[k].idx <= 0)
                seq.parts[k] = netimpl->newArg(base + format("/part%d", k), DNN_ARG_TEMP);
        LayerParams lp;
        lp.set("axis", seq.axis);
        addLoweredLayer("Split2", lp, {seq.data, split}, seq.parts);
    } else if (have_split && split_rank == 1) {
        // part k is [starts[k], ends[k]) along the axis
        seq.starts = netimpl->newArg(base + "/starts", DNN_ARG_TEMP);
        seq.ends = netimpl->newArg(base + "/ends", DNN_ARG_TEMP);
        LayerParams lp;
        lp.set("axis", 0);
        addLoweredLayer("CumSum", lp, {split}, {seq.ends});
        lp.set("exclusive", 1);
        addLoweredLayer("CumSum", lp, {split}, {seq.starts});
    } else {
        // parts of 'split' elements (1 if absent), the last one may be shorter
        Arg step;
        if (!have_split) {
            step = netimpl->newConstArg(base + "/step", int64Tensor({1}, true));
            seq.squeeze = layerParams.get<int>("keepdims", 1) == 0;
        } else {
            step = netimpl->newArg(base + "/step", DNN_ARG_TEMP);
            LayerParams lp;
            lp.set("to", (int)opencv_onnx::TensorProto_DataType_INT64);
            addLoweredLayer("Cast2", lp, {split}, {step});
        }
        Arg zero = netimpl->newConstArg(base + "/zero", int64Tensor({0}, true));
        Arg dim = netimpl->newArg(base + "/dim", DNN_ARG_TEMP);
        Arg next = netimpl->newArg(base + "/next", DNN_ARG_TEMP);
        seq.starts = netimpl->newArg(base + "/starts", DNN_ARG_TEMP);
        seq.ends = netimpl->newArg(base + "/ends", DNN_ARG_TEMP);
        LayerParams shape_lp, add_lp, min_lp, range_lp;
        shape_lp.set("start", seq.axis);
        shape_lp.set("end", seq.axis == -1 ? INT_MAX : seq.axis + 1);
        add_lp.set("operation", "add");
        min_lp.set("operation", "min");
        addLoweredLayer("Shape", shape_lp, {seq.data}, {dim});
        addLoweredLayer("Range", range_lp, {zero, dim, step}, {seq.starts});
        addLoweredLayer("NaryEltwise", add_lp, {seq.starts, step}, {next});
        addLoweredLayer("NaryEltwise", min_lp, {next, dim}, {seq.ends});
    }
    split_sequences[node_outputs[0].idx] = seq;
}

void ONNXImporter2::parseSequenceAt(LayerParams&, const opencv_onnx::NodeProto& node_proto)
{
    auto it = split_sequences.find(node_inputs[0].idx);
    if (it == split_sequences.end())
        return unsupportedSequenceUse(node_proto, "only sequences made by SplitToSequence can be read");
    const SplitSequence& seq = it->second;
    Arg index = node_inputs[1], out = node_outputs[0];
    const std::string base = remap(node_proto.output(0));

    if (!seq.parts.empty()) {
        if (!net.isConstArg(index))
            return unsupportedSequenceUse(node_proto, "runtime index into a split read elsewhere at constant indices");
        const int nparts = (int)seq.parts.size();
        int64_t k = tensorToScalar<int64_t>(net.argTensor(index));
        CV_CheckTrue(-nparts <= k && k < nparts, "SequenceAt: index is out of range");
        Arg part = seq.parts[k < 0 ? k + nparts : k];
        if (part.idx != out.idx)
            addLoweredLayer("Identity", LayerParams(), {part}, {out});
        return;
    }

    // out = data[starts[index] : ends[index]] along the axis
    Arg index1 = netimpl->newArg(base + "/index", DNN_ARG_TEMP);
    Arg start = netimpl->newArg(base + "/start", DNN_ARG_TEMP);
    Arg end = netimpl->newArg(base + "/end", DNN_ARG_TEMP);
    Arg axes = netimpl->newConstArg(base + "/axes", int64Tensor({seq.axis}));
    Arg sliced = seq.squeeze ? netimpl->newArg(base + "/part", DNN_ARG_TEMP) : out;
    LayerParams lp;
    addLoweredLayer("Reshape2", lp, {index, netimpl->newConstArg(base + "/shape", int64Tensor({1}))}, {index1});
    lp.set("axis", 0);
    addLoweredLayer("Gather2", lp, {seq.starts, index1}, {start});
    addLoweredLayer("Gather2", lp, {seq.ends, index1}, {end});
    addLoweredLayer("Slice2", LayerParams(), {seq.data, start, end, axes}, {sliced});
    if (seq.squeeze)
        addLoweredLayer("Squeeze", LayerParams(), {sliced, axes}, {out});
}

// An empty list is an empty 1-D tensor; Concat2 skips it once a real element is appended.
void ONNXImporter2::parseSequenceEmpty(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int type = dataType2cv(layerParams.get<int>("dtype", opencv_onnx::TensorProto_DataType_FLOAT));
    CV_Assert(type >= 0);
    layerParams.blobs.assign(1, Mat(std::vector<int>{0}, type));
    parseConstant(layerParams, node_proto);
}

// Appending to a list concatenates right away, on the axis of the ConcatFromSequence that reads it.
// A list grown over n Loop iterations is copied n times, O(n^2) elements in total; fine for short loops.
void ONNXImporter2::parseSequenceInsert(LayerParams&, const opencv_onnx::NodeProto& node_proto)
{
    if (node_proto.input_size() > 2 && !node_proto.input(2).empty())
        return unsupportedSequenceUse(node_proto, "insert at a position");
    auto out_it = sequence_lists.find(std::make_pair(curr_graph_scope, node_proto.output(0)));
    auto in_it = sequence_lists.find(std::make_pair(curr_graph_scope, node_proto.input(0)));
    if (out_it == sequence_lists.end() || out_it->second.first == INT_MIN ||
        in_it == sequence_lists.end() || in_it->second != out_it->second ||
        split_sequences.count(node_inputs[0].idx))
        return unsupportedSequenceUse(node_proto, "the list must end in one ConcatFromSequence");
    const int axis = out_it->second.first;
    Arg elem = node_inputs[1];
    if (out_it->second.second) {
        Arg unsqueezed = netimpl->newArg(remap(node_proto.output(0)) + "/elem", DNN_ARG_TEMP);
        Arg axes = netimpl->newConstArg(remap(node_proto.output(0)) + "/axes", int64Tensor({axis}));
        addLoweredLayer("Unsqueeze", LayerParams(), {elem, axes}, {unsqueezed});
        elem = unsqueezed;
    }
    LayerParams lp;
    lp.set("axis", axis);
    addLoweredLayer("Concat2", lp, {node_inputs[0], elem}, {node_outputs[0]});
}

// The list is already the concatenated tensor.
void ONNXImporter2::parseConcatFromSequence(LayerParams&, const opencv_onnx::NodeProto& node_proto)
{
    auto it = sequence_lists.find(std::make_pair(curr_graph_scope, node_proto.input(0)));
    std::pair<int, int> concat(intAttr(node_proto, "axis", INT_MIN), intAttr(node_proto, "new_axis", 0));
    if (it == sequence_lists.end() || it->second != concat || concat.first == INT_MIN ||
        split_sequences.count(node_inputs[0].idx))
        return unsupportedSequenceUse(node_proto, "only lists built by SequenceInsert can be concatenated");
    addLoweredLayer("Identity", LayerParams(), {node_inputs[0]}, {node_outputs[0]});
}

// https://github.com/onnx/onnx/blob/master/docs/Operators.md#Resize
// simplifySubgraphs has no Identity/const-fold rewrite and constFold() runs only at inference, so an
// Identity-fed const is still DNN_ARG_TEMP at parse; walk it back to the const (unchanged if none).
Arg ONNXImporter2::resolveConstThroughIdentity(Arg arg)
{
    const opencv_onnx::GraphProto* graph = curr_graph_proto;
    if (!graph)
        return arg;
    const int n_nodes = graph->node_size();
    if (graph != const_producers_graph)
    {
        const_producers.clear();
        for (int i = 0; i < n_nodes; ++i)
        {
            const auto& nd = graph->node(i);
            for (int o = 0; o < nd.output_size(); ++o)
                const_producers.emplace(nd.output(o), &nd);
        }
        const_producers_graph = graph;
    }
    std::string name = netimpl->argName(arg);
    for (int hop = 0; hop < n_nodes; ++hop)  // hop bound also guards against a cyclic Identity chain
    {
        if (netimpl->haveArg(name) && netimpl->isConstArg(netimpl->getArg(name)))
            return netimpl->getArg(name);
        auto it = const_producers.find(name);
        if (it == const_producers.end() || it->second->op_type() != "Identity" || it->second->input_size() < 1)
            break;
        name = it->second->input(0);
    }
    return arg;
}

void ONNXImporter2::parseResize2(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    // Resize always carries the data input plus scales or sizes, so the smallest
    // valid node has 2 inputs (opset-10 [X, scales]); opset-11+ adds roi/sizes.
    // scalesInputId below assumes that, so reject a short input list before indexing.
    CV_CheckGE(ninputs, 2, "DNN/ONNX: Resize requires at least 2 inputs");
    layerParams.type = "Resize2";
    String interp_mode = layerParams.get<String>("coordinate_transformation_mode", "half_pixel");

    bool halfPixel = interp_mode == "tf_half_pixel_for_nn" || interp_mode == "half_pixel" || interp_mode == "pytorch_half_pixel" || interp_mode == "half_pixel_symmetric";

    layerParams.set("align_corners", interp_mode == "align_corners");
    layerParams.set("half_pixel_centers", halfPixel);
    if (layerParams.get<String>("mode") == "linear")
    {
        layerParams.set("mode", halfPixel ? "opencv_linear" : "bilinear");
    }

    if (layerParams.get<String>("mode") == "linear" && framework_name == "pytorch")
        layerParams.set("mode", "opencv_linear");

    // opset-10: input = [X, scales]
    // opset-11: input = [X, roi, scales] or [x, roi, scales, sizes]
    // opset-13: may have empty input, [X, "", "", sizes] or [x, "", scales]
    int scalesInputId = ninputs == 2 ? 1 : 2;
    Arg scalesArg = node_inputs[scalesInputId];
    Mat scales;
    if(scalesArg.idx > 0 && netimpl->isConstArg(scalesArg))
        scales = netimpl->argTensor(scalesArg);

    if (interp_mode == "tf_crop_and_resize")
    {
        CV_Assert(ninputs >= 3);
        Arg roiArg    = node_inputs[1];
        bool hasSizes = (ninputs >= 4);
        Arg sizesArg  = hasSizes ? node_inputs[3] : Arg();

        bool staticRoi   = netimpl->isConstArg(roiArg);
        bool staticSizes = hasSizes && netimpl->isConstArg(sizesArg);

        if (staticRoi && (!hasSizes || staticSizes))
        {
            Mat roiMat = netimpl->argTensor(roiArg), roiF;
            CV_CheckEQ(roiMat.total(), (size_t)4,
                      "ONNX/Resize: ROI must have 4 values [y1,x1,y2,x2]");
            roiMat.convertTo(roiF, CV_32F);
            layerParams.set("y1", roiF.at<float>(0));
            layerParams.set("x1", roiF.at<float>(1));
            layerParams.set("y2", roiF.at<float>(2));
            layerParams.set("x2", roiF.at<float>(3));

            if (hasSizes && staticSizes)
            {
                Mat szMat = netimpl->argTensor(sizesArg), sz;
                CV_CheckEQ(szMat.total(), (size_t)4,
                          "ONNX/Resize: sizes must have 4 values [N,C,H,W]");
                szMat.convertTo(sz, CV_32S);
                layerParams.set("height", sz.at<int>(2));
                layerParams.set("width",  sz.at<int>(3));
            }
            layerParams.set("dynamic_roi", false);
        }
        else layerParams.set("dynamic_roi", true);
    }

    if (scales.total() == 4)
    {
        CV_CheckEQ(scales.total(), (size_t)4, "HCHW layout is expected");
        CV_CheckEQ(scales.type(), CV_32F, "Scales should have 32F type");
        layerParams.set("zoom_factor_y", scales.at<float>(2));
        layerParams.set("zoom_factor_x", scales.at<float>(3));
        ninputs = 1;
    }
    else if (ninputs >= 4)  // opset-11 [x, roi, scales, sizes] or opset-13: input = [X, "", "", sizes]
    {
        Arg sizesArg = node_inputs[3];
        if (!netimpl->isConstArg(sizesArg))
        {
            // sizes may reach a const through Identity node(s); adopt only rank-3 (NCW),
            // otherwise unsupported today, so no rank-4 NCHW path can regress.
            Arg resolved = resolveConstThroughIdentity(sizesArg);
            if (netimpl->isConstArg(resolved) && netimpl->argTensor(resolved).total() == 3)
                sizesArg = resolved;
        }
        if (netimpl->isConstArg(sizesArg))
        {
            Mat shapes_ = netimpl->argTensor(sizesArg), shapes;
            size_t nsz = shapes_.total();
            CV_Check(nsz, nsz == 4 || nsz == 3, "ONNX/Resize: sizes must be NCHW (4) or NCW (3)");
            shapes_.convertTo(shapes, CV_32S);
            if (nsz == 4)
            {
                layerParams.set("width", shapes.at<int>(3));
                layerParams.set("height", shapes.at<int>(2));
            }
            else  // rank-3 NCW: 1-D resize of the W axis (Resize2 folds a unit H axis)
            {
                layerParams.set("width", shapes.at<int>(2));
                layerParams.set("height", 1);
            }
            ninputs = 1;
        }
    }

    for (int i_attr = 0; i_attr < node_proto.attribute_size(); ++i_attr)
    {
        const auto& a = node_proto.attribute(i_attr);
        if (a.name() == "nearest_mode" && a.has_s())
            layerParams.set("nearest_mode", String(a.s()));
        else if (a.name() == "exclude_outside" && a.has_i())
            layerParams.set("exclude_outside", static_cast<int>(a.i()) != 0);
        else if (a.name() == "cubic_coeff_a" && a.has_f())
            layerParams.set("cubic_coeff_a", static_cast<float>(a.f()));
        else if (a.name() == "extrapolation_value" && a.has_f())
            layerParams.set("extrapolation_value", static_cast<float>(a.f()));
    }

    replaceLayerParam(layerParams, "mode", "interpolation");
    addLayer(layerParams, node_proto, ninputs);
}

void ONNXImporter2::parseCenterCropPad(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs >= 2);
    layerParams.type = "CenterCropPad";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseUnique(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Unique";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSize(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Size";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseTensorScatter(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Check(node_proto.input_size(), node_proto.input_size() == 2 || node_proto.input_size() == 3,
             "TensorScatter: 2 or 3 inputs are required.");
    layerParams.type = "TensorScatter";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBitShift(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    // ONNX spec: direction is required string attr: "LEFT" or "RIGHT"
    // https://onnx.ai/onnx/operators/onnx__BitShift.html
    layerParams.type = "BitShift";
    String dir = layerParams.get<String>("direction", "");

    CV_Assert(dir == "LEFT" || dir == "RIGHT");
    CV_Assert(!dir.empty());

    if (!dir.empty())
    {
        if (dir == "LEFT" || dir == "left")
            layerParams.set("direction", 0);
        else if (dir == "RIGHT" || dir == "right")
            layerParams.set("direction", 1);
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBitwise(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const std::string& op_type = node_proto.op_type();
    layerParams.type = "NaryEltwise";
    if (op_type == "BitwiseAnd")
        layerParams.set("operation", String("bitwise_and"));
    else if (op_type == "BitwiseOr")
        layerParams.set("operation", String("bitwise_or"));
    else if (op_type == "BitwiseXor")
        layerParams.set("operation", String("bitwise_xor"));
    else
        CV_Error(Error::StsNotImplemented, String("Unsupported bitwise op: ") + op_type);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBitwiseNot(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Not";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseTrilu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    layerParams.type = "Trilu";
    addLayer(layerParams, node_proto, ninputs);

}

void ONNXImporter2::parseIsNaN(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "IsNaN";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseIsInf(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "IsInf";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseOneHot(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "OneHot";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDet(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Det";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseEyeLike(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "EyeLike";
    if (layerParams.has("dtype"))
    {
        int onnxDtype = layerParams.get<int>("dtype");
        layerParams.set("dtype", dataType2cv((opencv_onnx::TensorProto_DataType)onnxDtype));
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseReverseSequence(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ReverseSequence";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseBlackmanWindow(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "BlackmanWindow";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseHannWindow(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "HannWindow";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseHammingWindow(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "HammingWindow";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseMelWeightMatrix(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 5, "MelWeightMatrix: five inputs are required");
    layerParams.type = "MelWeightMatrix";
    // T3 has no type with a code above BFLOAT16 (those are the float8 and 4-bit types). Bool and
    // complex codes map to OpenCV types that the layer rejects.
    int onnxType = layerParams.get<int>("output_datatype", opencv_onnx::TensorProto_DataType_FLOAT);
    CV_CheckLE(onnxType, (int)opencv_onnx::TensorProto_DataType_BFLOAT16, "MelWeightMatrix: unsupported output_datatype");
    layerParams.set("output_datatype", dataType2cv(onnxType));
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDFT(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "DFT";
    int onnx_opset = onnx_opset_map.count(str_domain_ai_onnx) ? onnx_opset_map.at(str_domain_ai_onnx) : 17;
    if (onnx_opset >= 20 && !layerParams.has("axis"))
        layerParams.set("axis", -2);
    addLayer(layerParams, node_proto);
}
void ONNXImporter2::parseGridSample(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "GridSample";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDeformConv(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_CheckGE(n_inputs, 3, "DeformConv: X, W and offset are required");
    CV_CheckLE(n_inputs, 5, "DeformConv: at most 5 inputs (X, W, offset, B, mask)");
    layerParams.type = "DeformConv";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseAffineGrid(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "AffineGrid";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseNonMaxSuppression(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "NonMaxSuppression";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseNegativeLogLikelihoodLoss(LayerParams& layerParams,
                                                   const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "NegativeLogLikelihoodLoss";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSoftmaxCrossEntropyLoss(LayerParams& layerParams,
                                                 const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "SoftmaxCrossEntropyLoss";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseUpsample(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    //fused from Resize Subgraph
    if (layerParams.has("coordinate_transformation_mode"))
    {
        String interp_mode = layerParams.get<String>("coordinate_transformation_mode");
        CV_Assert(interp_mode != "tf_crop_and_resize");

        bool halfPixel = interp_mode == "tf_half_pixel_for_nn" || interp_mode == "half_pixel" || interp_mode == "pytorch_half_pixel";

        layerParams.set("align_corners", interp_mode == "align_corners");
        layerParams.set("half_pixel_centers", halfPixel);
        if (layerParams.get<String>("mode") == "linear")
        {
            layerParams.set("mode", halfPixel ? "opencv_linear" : "bilinear");
        }
    }
    if (layerParams.get<String>("mode") == "linear" && framework_name == "pytorch")
        layerParams.set("mode", "opencv_linear");

    layerParams.type = "Resize";
    if (layerParams.has("scales"))
    {
        // Pytorch layer
        DictValue scales = layerParams.get("scales");
        CV_Assert(scales.size() == 4);
        layerParams.set("zoom_factor_y", scales.getIntValue(2));
        layerParams.set("zoom_factor_x", scales.getIntValue(3));
    }
    else if (layerParams.has("height_scale") && layerParams.has("width_scale"))
    {
        // Caffe2 layer
        replaceLayerParam(layerParams, "height_scale", "zoom_factor_y");
        replaceLayerParam(layerParams, "width_scale", "zoom_factor_x");
    }
    else
    {
        CV_Assert(n_inputs >= 2);
        // scales as input
        if (net.isConstArg(node_inputs[1])) {
            Mat scales;
            net.argTensor(node_inputs[1]).convertTo(scales, CV_32F);
            CV_Assert(scales.total() == 4);
            layerParams.set("zoom_factor_y", scales.at<float>(2));
            layerParams.set("zoom_factor_x", scales.at<float>(3));
            n_inputs = 1;
        }
    }
    replaceLayerParam(layerParams, "mode", "interpolation");
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseNonZero(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "NonZero";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseCompress(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Compress";
    CV_CheckEQ(node_proto.input_size(), 2, "Compress: two inputs are required");
    CV_CheckEQ(node_proto.output_size(), 1, "Compress: one output is required");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseCol2Im(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "Col2Im";
    CV_CheckEQ(node_proto.input_size(), 3, "Col2Im: three inputs are required");
    CV_CheckEQ(node_proto.output_size(), 1, "Col2Im: one output is required");
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseImageDecoder(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "ImageDecoder";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSoftMax(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    const std::string& layer_type = node_proto.op_type();
    int axis;
    if (onnx_opset_map.find(str_domain_ai_onnx) == onnx_opset_map.end()) {
        CV_Error(Error::StsParseError, "ONNX/" + layer_type + ": opset for ai.onnx domain is not found");
    }
    const int opset_onnx_ai = onnx_opset_map[str_domain_ai_onnx];

    // Softmax, LogSoftmax and Hardmax reduce along axis alone from opset 13. In earlier opsets the
    // spec coerces the input to 2D and reduces over the flattened dims [axis, rank), and
    // the default axis is 1 rather than -1.  A node fused from an Exp/ReduceSum/Div
    // subgraph states its own meaning through the attribute added by the simplifier.
    bool coerced = (opset_onnx_ai != 0 && opset_onnx_ai < 13);
    if (layerParams.has("coerced_2d"))
        coerced = layerParams.get<bool>("coerced_2d");
    if (coerced) {
        axis = layerParams.get<int>("axis", 1);
    } else {
        axis = layerParams.get<int>("axis", -1);
    }
    layerParams.set<int>("axis", axis);
    layerParams.set("coerced_2d", coerced);
    if (layer_type == "Hardmax")
        layerParams.type = "Hardmax";
    else {
        layerParams.type = "Softmax";
        layerParams.set("log_softmax", layer_type == "LogSoftmax");
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDetectionOutput(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 3, "");
    if (layerParams.has("code_type"))
    {
        int ct = layerParams.get<int>("code_type");
        layerParams.set("code_type", ct == 2 ? "CENTER_SIZE" : "CORNER");
    }
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parsePriorBox(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "PriorBox";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseCumSum(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 2);
    layerParams.type = "CumSum";
    if (net.isConstArg(node_inputs[1]))
    {
        Mat axisTensor;
        net.argTensor(node_inputs[1]).convertTo(axisTensor, CV_32S);
        CV_Assert(axisTensor.total() == 1);
        int axis = axisTensor.at<int>(0);
        layerParams.set("axis", axis);
        ninputs = 1;
    }
    addLayer(layerParams, node_proto, ninputs);
}

void ONNXImporter2::parseCumProd(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 2);
    layerParams.type = "CumProd";
    if (net.isConstArg(node_inputs[1]))
    {
        Mat axisTensor;
        net.argTensor(node_inputs[1]).convertTo(axisTensor, CV_32S);
        CV_Assert(axisTensor.total() == 1);
        layerParams.set("axis", axisTensor.at<int>(0));
        ninputs = 1;
    }
    addLayer(layerParams, node_proto, ninputs);
}

// "Equal" "Greater" "Less" "Pow" "Add" "Sub" "Mul" "Div" "Sum" "Min" "Max" "GreaterOrEqual" "LessOrEqual" "And" "Or" "Xor"
void ONNXImporter2::parseElementWise(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto_)
{
    opencv_onnx::NodeProto node_proto = node_proto_;
    String op_type = toLowerCase(node_proto.op_type());

    layerParams.type = "NaryEltwise";
    layerParams.set("operation", toLowerCase(node_proto.op_type()));
    if (node_proto.op_type() == "Mod") {
        if (layerParams.get<int>("fmod", 0)) {
            layerParams.set("operation", "fmod");
        };
    }
    // add element-wise layer
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDepthSpaceOps(LayerParams &layerParams, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckTrue(layerParams.has("blocksize"), "blocksize is required but not found");
    addLayer(layerParams, node_proto);
}

// Currently we only support range with all constant inputs
void ONNXImporter2::parseRange(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() == 3); // 0 - start, 1 - limit, 2 - delta
    layerParams.type = "Range";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseScatter(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 3, "Scatter: three inputs are required.");
    layerParams.type = "Scatter";
    if (node_proto.op_type() == "ScatterND")
        layerParams.type = "ScatterND";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseTile(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    // for Tile>1, only the case of 'repeats' being constant is supported.
    // 'repeats' is treated as a parameter instead of an input to determine shape in pre-run.
    layerParams.type = "Tile2";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseLayerNorm(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 3);
    if (net.isConstArg(node_inputs[1]) && (n_inputs == 2 || net.isConstArg(node_inputs[2]))) {
        Mat scale = net.argTensor(node_inputs[1]);
        layerParams.blobs.push_back(scale);
        if (n_inputs > 2) {
            Mat bias = net.argTensor(node_inputs[2]);
            layerParams.blobs.push_back(bias);
        }
        n_inputs = 1;
    }
    layerParams.type = "LayerNormalization2";
    addLayer(layerParams, node_proto, n_inputs);
}

// Gelu(approximate='tanh') is 0.5*x*(1+tanh(sqrt(2/pi)*(x + 0.044715*x^3))), a different
// function from the exact (erf-based) Gelu it is an approximation of. It has a layer of its
// own, so route the attribute there instead of computing the exact form.
void ONNXImporter2::parseGelu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    if (layerParams.get<String>("approximate", "none") == "tanh")
        layerParams.type = "GeluApproximation";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseSimpleLayers(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    addLayer(layerParams, node_proto);
}

// Passthrough Dropout (eval mode) with an optional 2nd "mask" output. BlankLayer handles the
// 1-output case; the 2-output case needs a deterministic all-true mask, so route it to DropoutMask.
void ONNXImporter2::parseDropout(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    if (node_proto.output_size() > 1)
        layerParams.type = "DropoutMask";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseEinsum(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    // Check if of equation is valid
    std::string equation = layerParams.get<std::string>("equation");
    CV_CheckFalse(equation.empty(), "Equation is empty");

    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseTopK2(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "TopK2";
    if (node_proto.input_size() >= 2 && net.isConstArg(node_inputs[1]))
    {
        Mat kMat = net.argTensor(node_inputs[1]);
        CV_Assert(kMat.type() == CV_32S || kMat.type() == CV_64S);
        int k = kMat.type() == CV_32S ? getScalarFromMat<int>(kMat):(int)getScalarFromMat<int64_t>(kMat);
        layerParams.set("k", k);
        addLayer(layerParams, node_proto, 1);
    }
    else //Dynamic K
    {
        addLayer(layerParams, node_proto);
    }
}

void ONNXImporter2::parseDequantizeLinear(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseQuantizeLinear(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    // Raw dtype disambiguates E5M2 vs E5M2FNUZ, which both collapse to CV_16F.
    int dt = layerParams.get<int>("output_dtype", -1);
    if (dt < 0 && node_proto.input_size() >= 3)
        dt = findGraphTensorOnnxType(node_proto.input(2));
    if (dt >= 0)
        layerParams.set<int>("output_onnx_dtype", dt);

    int attrDt = layerParams.get<int>("output_dtype", -1);
    if (attrDt >= 0)
    {
        layerParams.set<int>("output_dtype", dataType2cv((opencv_onnx::TensorProto_DataType)attrDt));
    }
    rememberProducedOnnxType(node_proto, dt);
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseDynamicQuantizeLinear(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    addLayer(layerParams, node_proto);
}

// ONNX ConvInteger (opset 10) is the int32-output mode of Conv2Int8; zero points stay inputs
void ONNXImporter2::parseConvInteger(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 4);
    layerParams.type = "Conv2Int8";
    layerParams.set("int32_output", true);
    addLayer(layerParams, node_proto, n_inputs);
}

// ONNX MatMulInteger (opset 10) is MatMulInt8 in int32-output mode; B and zero points stay inputs
void ONNXImporter2::parseMatMulInteger(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int n_inputs = node_proto.input_size();
    CV_Assert(2 <= n_inputs && n_inputs <= 4);
    layerParams.type = "MatMulInt8";
    layerParams.set("int32_output", true);
    addLayer(layerParams, node_proto, n_inputs);
}

void ONNXImporter2::parseRMSNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "RMSNormalization";
    addLayer(layerParams, node_proto);
}

// com.microsoft SimplifiedLayerNormalization is RMS normalization (no re-centering), same
// (axis, epsilon) attrs as ai.onnx RMSNormalization, so route it to that layer.
void ONNXImporter2::parseSimplifiedLayerNormalization(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 2, "SimplifiedLayerNormalization: expected (x, scale) inputs");
    CV_Check(node_proto.output_size(),
             node_proto.output_size() == 1 ||
             (node_proto.output_size() == 2 && node_proto.output(1).empty()),
             "SimplifiedLayerNormalization: inv_std_var (2nd output) is not supported");
    layerParams.type = "RMSNormalization";
    addLayer(layerParams, node_proto);
}

void ONNXImporter2::parseRandomNormalLike(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "RandomNormalLike";
    addLayer(layerParams, node_proto);
}

// All Q* parsers decompose quantized ops into: DequantizeLinear → float op → QuantizeLinear.
// The fused Int8 layers don't work with the new graph engine (issue #26310).

Arg ONNXImporter2::addDequantize(const std::string& name, const std::vector<Arg>& inputs,
                                 const opencv_onnx::NodeProto& node_proto, int axis)
{
    LayerParams lp;
    lp.name = name;
    lp.type = "DequantizeLinear";
    if (axis >= 0)
        lp.set("axis", axis);
    Arg out = net.getArg(name);
    node_inputs = inputs;
    node_outputs = {out};
    addLayer(lp, node_proto);
    return out;
}

void ONNXImporter2::addQuantize(const std::string& name, const Arg& data,
                                const std::vector<Arg>& scale_zp,
                                const std::vector<Arg>& outputs,
                                const opencv_onnx::NodeProto& node_proto,
                                int output_onnx_dtype)
{
    LayerParams lp;
    lp.name = name;
    lp.type = "QuantizeLinear";
    if (output_onnx_dtype >= 0)
        lp.set<int>("output_onnx_dtype", output_onnx_dtype);
    node_inputs = {data};
    node_inputs.insert(node_inputs.end(), scale_zp.begin(), scale_zp.end());
    node_outputs = outputs;
    addLayer(lp, node_proto);
}

static void copyAttrs(const LayerParams& src, LayerParams& dst)
{
    for (auto it = src.begin(); it != src.end(); ++it)
    {
        const std::string& key = it->first;
        if (key != "name" && key != "type")
            dst.set(key, it->second);
    }
}

void ONNXImporter2::parseQConv(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 8 || ninputs == 9);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_x, dq_w;
    dq_x = addDequantize(bn + "/dequant_x", {inp[0], inp[1], inp[2]}, node_proto);
    dq_w = addDequantize(bn + "/dequant_w", {inp[3], inp[4], inp[5]}, node_proto, 0);

    Arg bias_arg;
    bool has_bias = (ninputs == 9);
    if (has_bias)
    {
        if (net.isConstArg(inp[1]) && net.isConstArg(inp[4]) && net.isConstArg(inp[8]))
        {
            Mat x_scale_mat = net.argTensor(inp[1]);
            Mat w_scale_mat = net.argTensor(inp[4]);
            Mat bias_int32 = net.argTensor(inp[8]);

            Mat bias_float;
            bias_int32.convertTo(bias_float, CV_32F);
            CV_CheckGE(x_scale_mat.total(), (size_t)1, "DNN/ONNX/QLinearConv: x_scale is empty");
            float x_sc = x_scale_mat.at<float>(0);
            if (w_scale_mat.total() == 1)
                bias_float *= x_sc * w_scale_mat.at<float>(0);
            else
            {
                CV_CheckEQ(w_scale_mat.total(), bias_float.total(),
                           "DNN/ONNX/QLinearConv: per-channel w_scale length must match the bias length");
                for (int i = 0; i < (int)w_scale_mat.total(); i++)
                    bias_float.at<float>(i) *= x_sc * w_scale_mat.at<float>(i);
            }

            bias_arg = netimpl->newConstArg(bn + "/bias_float", bias_float);
        }
        else
        {
            bias_arg = addDequantize(bn + "/dequant_bias", {inp[8], inp[1]}, node_proto);
        }
    }

    LayerParams convLp;
    convLp.name = bn + "/conv";
    convLp.type = "Conv2";
    copyAttrs(layerParams, convLp);
    Arg conv_out = net.getArg(convLp.name);
    node_inputs = has_bias ? std::vector<Arg>{dq_x, dq_w, bias_arg} : std::vector<Arg>{dq_x, dq_w};
    node_outputs = {conv_out};
    addLayer(convLp, node_proto);

    addQuantize(bn + "/quant_y", conv_out, {inp[6], inp[7]}, out, node_proto);
}

void ONNXImporter2::parseQMatMul(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_Assert(node_proto.input_size() == 8);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_a, dq_b;
    dq_a = addDequantize(bn + "/dequant_a", {inp[0], inp[1], inp[2]}, node_proto);
    dq_b = addDequantize(bn + "/dequant_b", {inp[3], inp[4], inp[5]}, node_proto);

    LayerParams mmLp;
    mmLp.name = bn + "/matmul";
    mmLp.type = "MatMul";
    Arg mm_out = net.getArg(mmLp.name);
    node_inputs = {dq_a, dq_b};
    node_outputs = {mm_out};
    addLayer(mmLp, node_proto);

    addQuantize(bn + "/quant_y", mm_out, {inp[6], inp[7]}, out, node_proto,
                findGraphTensorOnnxType(node_proto.input(7)));
}

void ONNXImporter2::parseQGemm(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 8 || ninputs == 9);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_a, dq_b;
    dq_a = addDequantize(bn + "/dequant_a", {inp[0], inp[1], inp[2]}, node_proto);
    dq_b = addDequantize(bn + "/dequant_b", {inp[3], inp[4], inp[5]}, node_proto, 0);

    LayerParams gemmLp;
    gemmLp.name = bn + "/gemm";
    gemmLp.type = "Gemm";
    copyAttrs(layerParams, gemmLp);
    Arg gemm_out = net.getArg(gemmLp.name);
    node_inputs = (!node_proto.input(6).empty()) ? std::vector<Arg>{dq_a, dq_b, inp[6]}
                                                 : std::vector<Arg>{dq_a, dq_b};
    node_outputs = {gemm_out};
    addLayer(gemmLp, node_proto);

    std::vector<Arg> q_sc_zp = {inp[7]};
    if (ninputs == 9)
        q_sc_zp.push_back(inp[8]);
    addQuantize(bn + "/quant_y", gemm_out, q_sc_zp, out, node_proto);
}

void ONNXImporter2::parseQEltwise(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 7 || ninputs == 8);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_a, dq_b;
    dq_a = addDequantize(bn + "/dequant_a", {inp[0], inp[1], inp[2]}, node_proto);
    dq_b = addDequantize(bn + "/dequant_b", {inp[3], inp[4], inp[5]}, node_proto);

    LayerParams eltLp;
    eltLp.name = bn + "/eltwise";
    eltLp.type = "NaryEltwise";
    eltLp.set("operation", (node_proto.op_type() == "QLinearAdd") ? "add" : "mul");
    Arg elt_out = net.getArg(eltLp.name);
    node_inputs = {dq_a, dq_b};
    node_outputs = {elt_out};
    addLayer(eltLp, node_proto);

    std::vector<Arg> q_sc_zp = {inp[6]};
    if (ninputs == 8)
        q_sc_zp.push_back(inp[7]);
    addQuantize(bn + "/quant_y", elt_out, q_sc_zp, out, node_proto);
}

void ONNXImporter2::parseQLeakyRelu(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 4 || ninputs == 5);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_x;
    dq_x = addDequantize(bn + "/dequant_x", {inp[0], inp[1], inp[2]}, node_proto);

    LayerParams reluLp;
    reluLp.name = bn + "/leaky_relu";
    reluLp.type = "ReLU";
    reluLp.set("negative_slope", layerParams.get<float>("alpha", 0.01f));
    Arg relu_out = net.getArg(reluLp.name);
    node_inputs = {dq_x};
    node_outputs = {relu_out};
    addLayer(reluLp, node_proto);

    std::vector<Arg> q_sc_zp = {inp[3]};
    if (ninputs == 5)
        q_sc_zp.push_back(inp[4]);
    addQuantize(bn + "/quant_y", relu_out, q_sc_zp, out, node_proto);
}

void ONNXImporter2::parseQSigmoid(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 4 || ninputs == 5);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_x;
    dq_x = addDequantize(bn + "/dequant_x", {inp[0], inp[1], inp[2]}, node_proto);

    LayerParams sigLp;
    sigLp.name = bn + "/sigmoid";
    sigLp.type = "Sigmoid";
    Arg sig_out = net.getArg(sigLp.name);
    node_inputs = {dq_x};
    node_outputs = {sig_out};
    addLayer(sigLp, node_proto);

    std::vector<Arg> q_sc_zp = {inp[3]};
    if (ninputs == 5)
        q_sc_zp.push_back(inp[4]);
    addQuantize(bn + "/quant_y", sig_out, q_sc_zp, out, node_proto);
}

void ONNXImporter2::parseQAvgPool(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs == 4 || ninputs == 5);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_x;
    dq_x = addDequantize(bn + "/dequant_x", {inp[0], inp[1], inp[2]}, node_proto);

    LayerParams poolLp;
    poolLp.name = bn + "/avg_pool";
    poolLp.type = "Pooling";
    poolLp.set("pool", "ave");
    poolLp.set("global_pooling", node_proto.op_type() == "QLinearGlobalAveragePool");
    copyAttrs(layerParams, poolLp);
    Arg pool_out = net.getArg(poolLp.name);
    node_inputs = {dq_x};
    node_outputs = {pool_out};
    addLayer(poolLp, node_proto);

    std::vector<Arg> q_sc_zp = {inp[3]};
    if (ninputs == 5)
        q_sc_zp.push_back(inp[4]);
    addQuantize(bn + "/quant_y", pool_out, q_sc_zp, out, node_proto);
}

void ONNXImporter2::parseQConcat(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    int ninputs = node_proto.input_size();
    CV_Assert(ninputs >= 5 && (ninputs - 2) % 3 == 0);

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    std::vector<Arg> dq_outs;
    int n = (ninputs - 2) / 3;
    for (int i = 0; i < n; i++)
    {
        int b = 2 + i * 3;
        Arg dq = addDequantize(bn + "/dequant_" + std::to_string(i),
                               {inp[b], inp[b + 1], inp[b + 2]}, node_proto);
        dq_outs.push_back(dq);
    }

    LayerParams concatLp;
    concatLp.name = bn + "/concat";
    concatLp.type = "Concat";
    concatLp.set("axis", layerParams.get<int>("axis", 1));
    Arg concat_out = net.getArg(concatLp.name);
    node_inputs = dq_outs;
    node_outputs = {concat_out};
    addLayer(concatLp, node_proto);

    addQuantize(bn + "/quant_y", concat_out, {inp[0], inp[1]}, out, node_proto);
}

void ONNXImporter2::parseQSoftmax(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    CV_CheckEQ(node_proto.input_size(), 5, "DNN/ONNX: QLinearSoftmax requires 5 inputs");

    std::string bn = layerParams.name;
    std::vector<Arg> inp = node_inputs;
    std::vector<Arg> out = node_outputs;

    Arg dq_x;
    dq_x = addDequantize(bn + "/dequant_x", {inp[0], inp[1], inp[2]}, node_proto);

    LayerParams smLp;
    smLp.name = bn + "/softmax";
    smLp.type = "Softmax";
    if (layerParams.has("axis"))
        smLp.set("axis", layerParams.get<int>("axis"));
    if (layerParams.has("opset"))
    {
        int opset = layerParams.get<int>("opset");
        smLp.set("opset", opset);
        if (opset < 13)
            smLp.set("coerced_2d", true);
    }
    Arg sm_out = net.getArg(smLp.name);
    node_inputs = {dq_x};
    node_outputs = {sm_out};
    addLayer(smLp, node_proto);

    addQuantize(bn + "/quant_y", sm_out, {inp[3], inp[4]}, out, node_proto);
}

void ONNXImporter2::parseRotaryEmbedding(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    int i, n_inputs = node_proto.input_size();

    for (i = 1; i < n_inputs; i++) {
        if (!net.isConstArg(node_inputs[i]))
            break;
    }

    if (i == n_inputs) {
        for (i = 1; i < n_inputs; i++) {
            Mat blob = net.argTensor(node_inputs[i]);
            params.blobs.push_back(blob);
        }
        n_inputs = 1;
    }

    addLayer(params, node_proto, n_inputs);
}

void ONNXImporter2::parseAttention(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    int n_inputs = node_proto.input_size();
    CV_CheckGE(n_inputs, 2, "ONNXImporter2/parseAttention: at least 2 inputs (input, weights) are required");
    for (int k = 4; k < n_inputs; k++) {
        CV_CheckTrue(node_proto.input(k).empty(),
                     "ONNXImporter2/parseAttention: inputs beyond mask_index are not supported");
    }
    CV_CheckTrue(params.has("num_heads"), "ONNXImporter2/parseAttention: num_heads is required but missing");
    CV_CheckTrue(params.has("qkv_hidden_sizes"), "ONNXImporter2/parseAttention: qkv_hidden_sizes is required but missing");

    auto param_qkv_hidden_sizes = params.get("qkv_hidden_sizes");
    CV_CheckEQ(param_qkv_hidden_sizes.size(), 3, "ONNXImporter2/parseAttention: qkv_hidden_sizes is must and only have three elements");

    const bool has_bias = n_inputs >= 3 && !node_proto.input(2).empty();
    const bool has_mask = n_inputs >= 4 && !node_proto.input(3).empty();
    const bool const_weight = net.isConstArg(node_inputs[1]);
    const bool const_bias = !has_bias || net.isConstArg(node_inputs[2]);

    // mask_index is an int32 0/1 key padding mask, not an additive bias: lower it the same way
    // parseMultiHeadAttention does. addKeyPaddingMaskBias() calls addLayer(), which overwrites
    // node_inputs/node_outputs, so save and restore them around it.
    if (has_mask) {
        const std::vector<Arg> orig_node_inputs = node_inputs, orig_node_outputs = node_outputs;
        const float mask_filter_value = params.get<float>("mask_filter_value", -10000.f);
        Arg mask = addKeyPaddingMaskBias(params.name, node_proto, orig_node_inputs[3],
                                         orig_node_inputs[0], mask_filter_value);
        node_inputs = orig_node_inputs;
        node_outputs = orig_node_outputs;
        node_inputs[3] = mask;
    }

    if (const_weight && const_bias) {
        Mat W = net.argTensor(node_inputs[1]);
        CV_CheckEQ(W.dims, 2, "ONNXImporter2/parseAttention: weights must be 2D");
        Mat B = has_bias ? net.argTensor(node_inputs[2])
                         : Mat(std::vector<int>{W.size[1]}, W.type(), Scalar::all(0));
        params.blobs.push_back(W);
        params.blobs.push_back(B);
        if (has_mask) {
            node_inputs = {node_inputs[0], node_inputs[3]};
            n_inputs = 2;
        } else {
            node_inputs = {node_inputs[0]};
            n_inputs = 1;
        }
    } else {
        CV_CheckTrue(has_bias, "ONNXImporter2/parseAttention: dynamic weights require an explicit bias input");
        n_inputs = has_mask ? 4 : 3;
    }

    addLayer(params, node_proto, n_inputs);
}

void ONNXImporter2::parseAttentionOnnxAi(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    int i, n_inputs = node_proto.input_size();

    for (i = 1; i < n_inputs; i++) {
        if (!net.isConstArg(node_inputs[i]))
            break;
    }

    if (i == n_inputs) {
        for (i = 1; i < n_inputs; i++) {
            Mat blob = net.argTensor(node_inputs[i]);
            params.blobs.push_back(blob);
        }
        n_inputs = 1;
    }
    params.type = "AttentionOnnxAi";

    addLayer(params, node_proto, n_inputs);
}

void ONNXImporter2::parseSDPA(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckEQ(node_proto.input_size(), 3, "ONNXImporter2/parseSDPA: SDPA expects 3 inputs (Q, K^T, V)");
    addLayer(params, node_proto, 3);
}

// True if node input i exists and is not an omitted optional ("").
static bool hasInput(const opencv_onnx::NodeProto& node, int i) {
    return i < node.input_size() && !node.input(i).empty();
}

static bool hasOutput(const opencv_onnx::NodeProto& node, int i) {
    return i < node.output_size() && !node.output(i).empty();
}

Arg ONNXImporter2::addElemAdd(const std::string& name, const opencv_onnx::NodeProto& node_proto,
                              Arg a, Arg b) {
    LayerParams lp;
    lp.name = name;
    lp.type = "NaryEltwise";
    lp.set("operation", "add");
    Arg out = net.getArg(name);
    node_inputs = {a, b};
    node_outputs = {out};
    addLayer(lp, node_proto, 2);
    return out;
}

// bias = [q(H), k(H), v(rest)]; H = query's hidden size, read at runtime (Shape layer) since
// Q/K/V are usually in-graph projections, not graph inputs with a known shape at import time.
void ONNXImporter2::addMultiHeadAttentionBias(const std::string& bn,
                                              const opencv_onnx::NodeProto& node_proto,
                                              Arg bias, Arg& q, Arg& k, Arg& v) {
    const MatShape& qs = netimpl->args.at(q.idx).shape;
    const int H = qs.dims >= 1 ? qs[qs.dims - 1] : -1;
    if (H > 0 && net.isConstArg(bias)) {
        // Static split: no Shape/Slice2 at runtime, so the net stays shape-inferable past
        // this node (a runtime Slice2 would make tryInferGraphShapes give up here on, costing
        // getLayerShapes()/getFLOPS() every layer downstream - see the fallback below).
        const Mat b = net.argTensor(bias);
        const int L = (int)b.total();
        CV_CheckGT(L, 2 * H, "MultiHeadAttention: bias is shorter than 2*hidden_size");
        const int beg[3] = {0, H, 2 * H}, len[3] = {H, H, L - 2 * H};
        Arg* dst[3] = {&q, &k, &v};
        const char* tag[3] = {"q", "k", "v"};
        const Mat b1d = b.reshape(1, std::vector<int>{L});
        for (int i = 0; i < 3; i++) {
            const Mat part = Mat(b1d, std::vector<Range>{Range(beg[i], beg[i] + len[i])}).clone();
            Arg c = netimpl->newConstArg(bn + "/" + tag[i] + "_bias", part);
            *dst[i] = addElemAdd(bn + "/" + tag[i] + "_bias_add", node_proto, *dst[i], c);
        }
        return;
    }

    // Fallback: H unknown at import (Q is an in-graph projection) or bias isn't constant, so
    // it's read at runtime instead; the runtime Slice2 bounds below make the net shape-dynamic
    // from here on (see the static path above).
    LayerParams shapeLp;
    shapeLp.name = bn + "/q_hidden";
    shapeLp.type = "Shape";
    shapeLp.set("start", -1);
    Arg h = net.getArg(shapeLp.name);
    node_inputs = {q};
    node_outputs = {h};
    addLayer(shapeLp, node_proto, 1);

    Arg h2 = addElemAdd(bn + "/q_hidden_x2", node_proto, h, h);
    Arg zero = netimpl->newConstArg(bn + "/bias_begin", Mat(std::vector<int>{1}, CV_64S, Scalar(0)));
    Arg end = netimpl->newConstArg(bn + "/bias_end", Mat(std::vector<int>{1}, CV_64S, Scalar(INT_MAX)));

    const Arg bounds[3][2] = {{zero, h}, {h, h2}, {h2, end}};
    Arg* dst[3] = {&q, &k, &v};
    const char* tag[3] = {"q", "k", "v"};
    for (int i = 0; i < 3; i++) {
        LayerParams sliceLp;
        sliceLp.name = bn + "/" + tag[i] + "_bias";
        sliceLp.type = "Slice2";
        Arg b = net.getArg(sliceLp.name);
        node_inputs = {bias, bounds[i][0], bounds[i][1]};
        node_outputs = {b};
        addLayer(sliceLp, node_proto, 3);
        *dst[i] = addElemAdd(bn + "/" + tag[i] + "_bias_add", node_proto, *dst[i], b);
    }
}

// key_padding_mask (0 = pad, 1 = keep), (batch, kv_seq) form only, lowered to an additive
// (batch, 1, 1, kv_seq) attn_mask so its batch axis is not read as the query axis.
Arg ONNXImporter2::addKeyPaddingMaskBias(const std::string& bn,
                                         const opencv_onnx::NodeProto& node_proto,
                                         Arg key_padding_mask, Arg like, float mask_filter_value) {
    // Rank is only known here for shaped graph inputs. The 1D forms (batch_size) /
    // (3*batch_size+2) hold key lengths, not 0/1 flags; unsqueezed to (B,1,1) they become a
    // per-row additive constant that softmax is invariant to, so masking would silently do
    // nothing instead of failing - reject a rank-unknown mask at runtime instead of guessing.
    const MatShape& mShape = netimpl->args.at(key_padding_mask.idx).shape;
    if (mShape.dims >= 0) {
        CV_CheckEQ(mShape.dims, 2,
                   "MultiHeadAttention: only a (batch_size, kv_sequence_length) key_padding_mask "
                   "is supported");
    } else {
        // Reshape2 with a constant {0, 0} spec throws at runtime on a rank-1 input (MatShape::
        // reshape: "0 refers to an axis the source does not have") and passes a 2D mask through
        // unchanged, without needing the rank at import time.
        LayerParams rankLp;
        rankLp.name = bn + "/key_padding_mask_2d";
        rankLp.type = "Reshape2";
        const int spec[2] = {0, 0};
        rankLp.set("shape", DictValue::arrayInt(spec, 2));
        Arg mask_2d = net.getArg(rankLp.name);
        node_inputs = {key_padding_mask};
        node_outputs = {mask_2d};
        addLayer(rankLp, node_proto, 1);
        key_padding_mask = mask_2d;
    }

    // Two-input Cast2 (CastLike): the output follows `like`'s (query's) runtime type, so the
    // mask stays CV_16F under fp16 inference instead of being hardcoded to CV_32F.
    LayerParams castLp;
    castLp.name = bn + "/key_padding_mask_cast";
    castLp.type = "Cast2";
    Arg mask_cast = net.getArg(castLp.name);
    node_inputs = {key_padding_mask, like};
    node_outputs = {mask_cast};
    addLayer(castLp, node_proto, 2);

    // mask*(-mfv) + mfv: 1 -> 0, 0 -> mask_filter_value.
    LayerParams powLp;
    powLp.name = bn + "/key_padding_mask_additive";
    powLp.type = "Power";
    powLp.set("power", 1.f);
    powLp.set("scale", -mask_filter_value);
    powLp.set("shift", mask_filter_value);
    Arg mask_additive = net.getArg(powLp.name);
    node_inputs = {mask_cast};
    node_outputs = {mask_additive};
    addLayer(powLp, node_proto, 1);

    LayerParams unsqLp;
    unsqLp.name = bn + "/key_padding_mask_4d";
    unsqLp.type = "Unsqueeze";
    std::vector<int> axes{1, 2};
    unsqLp.set("axes", DictValue::arrayInt(axes.data(), axes.size()));
    Arg mask_4d = net.getArg(unsqLp.name);
    node_inputs = {mask_additive};
    node_outputs = {mask_4d};
    addLayer(unsqLp, node_proto, 1);

    return mask_4d;
}

// Operator spec: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MultiHeadAttention
// Supported opsets: com.microsoft 1. Inputs 0..7 (query..past_value); key_padding_mask only
// in (batch_size, kv_sequence_length) form. Lowers to AttentionOnnxAi.
void ONNXImporter2::parseMultiHeadAttention(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckTrue(params.has("num_heads"), "MultiHeadAttention: num_heads is required");
    CV_CheckTrue(hasInput(node_proto, 1) && hasInput(node_proto, 2),
                 "MultiHeadAttention: separate key and value are required");
    for (int i = 8; i < node_proto.input_size(); i++)  // past_sequence_length / cache_indirection
        CV_CheckFalse(hasInput(node_proto, i),
            "MultiHeadAttention: only query/key/value/bias/key_padding_mask/attention_bias/"
            "past_key/past_value are supported");

    // inputs: query, key, value, bias, key_padding_mask, attention_bias, past_key, past_value, ...
    const bool has_past_k = hasInput(node_proto, 6), has_past_v = hasInput(node_proto, 7);
    CV_CheckTrue(has_past_k == has_past_v,
                 "MultiHeadAttention: past_key and past_value must be provided as a pair");

    // The helpers below call addLayer() themselves, which overwrites node_inputs/node_outputs;
    // save and restore them for AttentionOnnxAi's own addLayer() call at the end.
    const std::vector<Arg> orig_node_inputs = node_inputs, orig_node_outputs = node_outputs;
    const std::string bn = params.name;
    Arg q = orig_node_inputs[0], k = orig_node_inputs[1], v = orig_node_inputs[2];

    // bias is part of the input projection, not the attention math, so it's split and added
    // into Q/K/V before they reach AttentionOnnxAi.
    if (hasInput(node_proto, 3))
        addMultiHeadAttentionBias(bn, node_proto, orig_node_inputs[3], q, k, v);

    Arg mask;
    bool has_mask = false;
    if (hasInput(node_proto, 4)) {
        const float mask_filter_value = params.get<float>("mask_filter_value", -10000.f);
        mask = addKeyPaddingMaskBias(bn, node_proto, orig_node_inputs[4], q, mask_filter_value);
        has_mask = true;
    }
    if (hasInput(node_proto, 5)) {
        // attention_bias is already additive; combine it with the key_padding_mask bias when
        // both are present instead of dropping one on the floor.
        mask = has_mask ? addElemAdd(bn + "/mask_add", node_proto, mask, orig_node_inputs[5])
                        : orig_node_inputs[5];
        has_mask = true;
    }

    std::vector<Arg> ins{q, k, v};
    if (has_mask) ins.push_back(mask);  // attn_mask
    if (has_past_k) {
        // The past length is read back off past_key's shape. A fixed seq dim means a shared-buffer
        // cache whose real length lives in past_sequence_length, so the unwritten tail would be
        // taken as history.
        const MatShape& pk = netimpl->args.at(orig_node_inputs[6].idx).shape;
        if (pk.dims >= 2)
            CV_CheckLE(pk[pk.dims - 2], 0,
                "MultiHeadAttention: past_key has a fixed sequence length (shared-buffer / static "
                "cache export); only dynamic-cache exports are supported");
        ins.push_back(orig_node_inputs[6]); ins.push_back(orig_node_inputs[7]);
    }
    node_inputs = ins;
    node_outputs = orig_node_outputs;

    params.type = "AttentionOnnxAi";
    params.set("q_num_heads", params.get<int>("num_heads"));   // MHA is not grouped
    params.set("kv_num_heads", params.get<int>("num_heads"));
    params.set("has_attn_mask", has_mask ? 1 : 0);
    params.set("has_past", has_past_k ? 1 : 0);
    if (params.get<int>("unidirectional", 0))
        params.set("is_causal", true);

    addLayer(params, node_proto, (int)node_inputs.size());
}

// Operator spec: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GroupQueryAttention
// Supported opsets: com.microsoft 1. Supported inputs: 0..8 and 10, attention_bias.
// Lowers to AttentionOnnxAi, told here about seqlens_k, rotary, the window and a shared buffer.
void ONNXImporter2::parseGroupQueryAttention(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckTrue(params.has("num_heads") && params.has("kv_num_heads"),
                 "GroupQueryAttention: num_heads and kv_num_heads are required");
    CV_CheckTrue(hasInput(node_proto, 1) && hasInput(node_proto, 2),
                 "GroupQueryAttention: packed QKV is not supported, key and value must be separate");

    // inputs: query, key, value, past_key, past_value, seqlens_k, total_sequence_length,
    //         cos_cache, sin_cache, ...
    const bool has_past_k = hasInput(node_proto, 3), has_past_v = hasInput(node_proto, 4);
    CV_CheckTrue(has_past_k == has_past_v,
                 "GroupQueryAttention: past_key and past_value must be provided as a pair");
    CV_CheckTrue(hasInput(node_proto, 5), "GroupQueryAttention: seqlens_k is required");

    const bool do_rotary = params.get<int>("do_rotary", 0) != 0;
    if (do_rotary)
        CV_CheckTrue(hasInput(node_proto, 7) && hasInput(node_proto, 8),
                     "GroupQueryAttention: do_rotary=1 requires cos_cache and sin_cache");
    // attention_bias (10) is additive and becomes the layer's attn_mask.
    const bool has_bias = hasInput(node_proto, 10);
    CV_CheckFalse(hasInput(node_proto, 9), "GroupQueryAttention: position_ids is not supported");
    for (int i = 11; i < node_proto.input_size(); i++)  // head_sink / kv scales / qk norm
        CV_CheckFalse(hasInput(node_proto, i),
            "GroupQueryAttention: inputs after attention_bias are not supported");

    // A preallocated buffer is rewritten in place, so present_key keeps past_key's length;
    // a growing cache declares a longer one. A static past alone does not separate them --
    // a fully static export can still grow.
    bool shared_buffer = false;
    if (has_past_k && node_outputs.size() > 1) {
        const MatShape& pastShape = netimpl->args.at(node_inputs[3].idx).shape;
        const MatShape& presentShape = netimpl->args.at(node_outputs[1].idx).shape;
        if (pastShape.dims >= 2 && presentShape.dims >= 2) {
            const int pastLen = pastShape[pastShape.dims - 2];
            const int presentLen = presentShape[presentShape.dims - 2];
            // Only an explicitly longer present proves growth: onnxruntime treats a static
            // past with a dynamic present as in-place reuse. Not '== pastLen'.
            shared_buffer = (pastLen > 0 && !(presentLen > pastLen));
        }
    }

    // total_sequence_length (6) is redundant with seqlens_k and dropped.
    std::vector<Arg> ins{node_inputs[0], node_inputs[1], node_inputs[2]};
    if (has_bias) ins.push_back(node_inputs[10]);
    if (has_past_k) { ins.push_back(node_inputs[3]); ins.push_back(node_inputs[4]); }
    ins.push_back(node_inputs[5]);
    if (do_rotary) { ins.push_back(node_inputs[7]); ins.push_back(node_inputs[8]); }
    node_inputs = ins;

    params.type = "AttentionOnnxAi";
    params.set("q_num_heads", params.get<int>("num_heads"));
    params.set("kv_num_heads", params.get<int>("kv_num_heads"));
    params.set("is_causal", true);
    params.set("has_attn_mask", has_bias ? 1 : 0);
    params.set("has_past", has_past_k ? 1 : 0);
    params.set("has_seqlens_k", 1);
    params.set("has_rotary_cache", do_rotary ? 1 : 0);
    if (shared_buffer)
        params.set("shared_kv_buffer", 1);
    // GQA's scale=0 means 1/sqrt(head_size); AttentionOnnxAi would take the 0 literally.
    if (params.has("scale") && params.get<float>("scale") == 0.f)
        params.erase("scale");

    addLayer(params, node_proto, (int)node_inputs.size());
}

// Operator spec: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RotaryEmbedding
// Inputs are (input, position_ids, cos_cache, sin_cache); the layer takes ONNX-23's order with
// position_ids last. onnxruntime ignores 'scale', and so does the layer.
void ONNXImporter2::parseRotaryEmbeddingMS(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckEQ(node_proto.input_size(), 4, "com.microsoft RotaryEmbedding: expected 4 inputs");
    for (int i = 0; i < 4; i++)
        CV_CheckTrue(hasInput(node_proto, i),
                     "com.microsoft RotaryEmbedding: input, position_ids, cos_cache and sin_cache are required");
    CV_CheckEQ(params.get<int>("is_packed_batching", 0), 0,
               "com.microsoft RotaryEmbedding: is_packed_batching is not supported");

    node_inputs = {node_inputs[0], node_inputs[2], node_inputs[3], node_inputs[1]};
    addLayer(params, node_proto, 4);
}

// SkipSimplifiedLayerNormalization = RMSNorm(input + skip [+ bias]) * gamma, decomposed here.
// outputs: output, mean?, inv_std_var?, input_skip_bias_sum?
void ONNXImporter2::parseSkipSimplifiedLayerNorm(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    CV_CheckTrue(hasInput(node_proto, 1) && hasInput(node_proto, 2),
                 "SkipSimplifiedLayerNormalization: skip and gamma are required");
    CV_CheckFalse(hasOutput(node_proto, 1) || hasOutput(node_proto, 2),
                  "SkipSimplifiedLayerNormalization: mean / inv_std_var outputs are not supported");

    const std::vector<Arg> ins = node_inputs, outs = node_outputs;
    const bool has_bias = hasInput(node_proto, 3);
    // input_skip_bias_sum is the next block's residual, so produce it when asked for.
    const bool want_sum = hasOutput(node_proto, 3) && outs.size() > 3;

    LayerParams add;
    add.name = params.name + "/skip_add";
    add.type = "NaryEltwise";
    add.set("operation", "add");
    Arg sum = (want_sum && !has_bias) ? outs[3] : net.getArg(add.name + "/out");
    node_inputs = {ins[0], ins[1]};
    node_outputs = {sum};
    addLayer(add, node_proto, 2);

    if (has_bias) {
        LayerParams addb;
        addb.name = params.name + "/bias_add";
        addb.type = "NaryEltwise";
        addb.set("operation", "add");
        Arg biased = want_sum ? outs[3] : net.getArg(addb.name + "/out");
        node_inputs = {sum, ins[3]};
        node_outputs = {biased};
        addLayer(addb, node_proto, 2);
        sum = biased;
    }

    params.type = "RMSNormalization";
    node_inputs = {sum, ins[2]};
    node_outputs = {outs[0]};
    addLayer(params, node_proto, 2);
}

void ONNXImporter2::parseCausalConvWithState(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    params.type = "CausalConvWithState";
    addLayer(params, node_proto);
}

void ONNXImporter2::parseLinearAttention(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    params.type = "LinearAttention";
    addLayer(params, node_proto);
}

void ONNXImporter2::parseFlexAttention(LayerParams& params, const opencv_onnx::NodeProto& node_proto) {
    const opencv_onnx::GraphProto* scoreMod = nullptr;
    const opencv_onnx::GraphProto* probMod = nullptr;
    for (int i = 0; i < node_proto.attribute_size(); i++) {
        const opencv_onnx::AttributeProto& a = node_proto.attribute(i);
        // Only the spec-default softmax precision is implemented.
        if (a.name() == "softmax_precision")
            CV_Error(Error::StsNotImplemented, "ONNXImporter2/parseFlexAttention: explicit softmax_precision is not supported");
        if (!a.has_g()) continue;
        if (a.name() == "score_mod") scoreMod = &a.g();
        else if (a.name() == "prob_mod") probMod = &a.g();
    }

    // No sub-graphs: a single fused FlexAttention layer computes Q,K,V -> Y.
    if (!scoreMod && !probMod) {
        params.type = "FlexAttention";
        addLayer(params, node_proto, 3);
        return;
    }

    // score_mod / prob_mod are pure data-flow, so decompose into stages and inline the
    // sub-graph nodes as ordinary graph nodes (no runtime sub-graph execution):
    //   qk -> [score_mod] -> Softmax -> [prob_mod] -> av
    const std::string nm = node_proto.name().empty() ? node_proto.output(0) : node_proto.name();
    const std::string qArg = node_proto.input(0);
    const std::string kArg = node_proto.input(1);
    const std::string vArg = node_proto.input(2);
    const std::string yArg = node_proto.output(0);
    const std::string scoresArg = nm + "/scores";
    const std::string probsArg  = nm + "/probs";

    LayerParams qkp;
    qkp.name = nm + "/qk";
    if (params.has("scale")) qkp.set("scale", params.get<float>("scale"));
    qkp.set("stage", "qk");
    addComputedLayer("FlexAttention", qkp, {qArg, kArg}, {scoresArg});

    std::string afterScore = scoreMod ? inlineSubgraph(*scoreMod, scoresArg, nm + "/smod#") : scoresArg;

    LayerParams smp;
    smp.name = nm + "/softmax";
    smp.set("axis", -1);
    addComputedLayer("Softmax", smp, {afterScore}, {probsArg});

    std::string afterProb = probMod ? inlineSubgraph(*probMod, probsArg, nm + "/pmod#") : probsArg;

    LayerParams avp;
    avp.name = nm + "/av";
    avp.set("stage", "av");
    addComputedLayer("FlexAttention", avp, {afterProb, vArg}, {yArg});
}

void ONNXImporter2::addComputedLayer(const std::string& type, LayerParams& lp,
                                     const std::vector<std::string>& inNames,
                                     const std::vector<std::string>& outNames)
{
    std::vector<Arg> inputs, outputs;
    for (const std::string& n : inNames) {
        if (!net.haveArg(n)) {
            CV_LOG_ERROR(NULL, "DNN/ONNX: unknown input '" << n << "' of computed layer '" << lp.name << "'");
            raiseError();
            return;
        }
        inputs.push_back(net.getArg(n));
    }
    for (const std::string& n : outNames)
        outputs.push_back(net.getArg(n));
    addLoweredLayer(type, lp, inputs, outputs);
}

std::string ONNXImporter2::inlineSubgraph(const opencv_onnx::GraphProto& g,
                                          const std::string& srcArg, const std::string& prefix)
{
    CV_CheckEQ(g.input_size(), 1, "ONNXImporter2/FlexAttention: sub-graph must have exactly one input");
    CV_CheckEQ(g.output_size(), 1, "ONNXImporter2/FlexAttention: sub-graph must have exactly one output");

    std::vector<RenameUndo> undos;
    // sub-graph input tensor resolves to the arg feeding this modifier
    {
        RenameUndo u;
        u.key = g.input(0).name();
        auto it = rename_map.find(u.key);
        u.had_prev = (it != rename_map.end());
        if (u.had_prev) u.prev_value = it->second;
        undos.push_back(u);
        rename_map[u.key] = srcArg;
    }
    // prefix every value the sub-graph defines to keep the parent namespace collision-free
    for (int i = 0; i < g.initializer_size(); i++)
        recordSubgraphRename(g.initializer(i).name(), prefix, undos);
    for (int i = 0; i < g.node_size(); i++)
        for (int j = 0; j < g.node(i).output_size(); j++)
            recordSubgraphRename(g.node(i).output(j), prefix, undos);

    for (int i = 0; i < g.initializer_size(); i++)
        netimpl->newConstArg(remap(g.initializer(i).name()), parseTensor(g.initializer(i)));
    for (int i = 0; i < g.node_size(); i++)
        parseNode(g.node(i));

    std::string out = remap(g.output(0).name());
    popRenames(undos);
    return out;
}

void ONNXImporter2::parseRoiAlign(LayerParams& layerParams, const opencv_onnx::NodeProto& node_proto)
{
    layerParams.type = "RoiAlign";
    if (!layerParams.has("coordinate_transformation_mode")) {
        int onnx_opset = onnx_opset_map.count(str_domain_ai_onnx) ? onnx_opset_map.at(str_domain_ai_onnx) : 16;
        layerParams.set("coordinate_transformation_mode", onnx_opset < 16 ? "output_half_pixel" : "half_pixel");
    }
    addLayer(layerParams, node_proto, 3);
}

// Domain: ai.onnx (default)
// URL: https://github.com/onnx/onnx/blob/master/docs/Operators.md
void ONNXImporter2::buildDispatchMap_ONNX_AI()
{
    DispatchMap dispatch;

    dispatch["ArgMax"] = dispatch["ArgMin"] = &ONNXImporter2::parseArgMinMax;
    dispatch["MaxUnpool"] = &ONNXImporter2::parseMaxUnpool;
    dispatch["MaxPool"] = &ONNXImporter2::parseMaxPool;
    dispatch["AveragePool"] = &ONNXImporter2::parseAveragePool;
    dispatch["GlobalAveragePool"] = dispatch["GlobalMaxPool"] = &ONNXImporter2::parseGlobalPool;
    dispatch["LpPool"] = &ONNXImporter2::parseLpPool;
    dispatch["ReduceMax"] = dispatch["ReduceMin"] = dispatch["ReduceMean"] = dispatch["ReduceSum"] =
            dispatch["ReduceSumSquare"] = dispatch["ReduceProd"] = dispatch["ReduceL1"] =
            dispatch["ReduceL2"] = dispatch["ReduceLogSum"] = dispatch["ReduceLogSumExp"] = &ONNXImporter2::parseReduce;
    dispatch["Slice"] = &ONNXImporter2::parseSlice;
    dispatch["Split"] = &ONNXImporter2::parseSplit;
    dispatch["Neg"] = &ONNXImporter2::parseNeg;
    dispatch["Constant"] = &ONNXImporter2::parseConstant;
    dispatch["LSTM"] = &ONNXImporter2::parseLSTM;
    dispatch["GRU"] = &ONNXImporter2::parseGRU;
    dispatch["RNN"] = &ONNXImporter2::parseRNN;
    dispatch["ImageScaler"] = &ONNXImporter2::parseImageScaler;
    dispatch["Clip"] = &ONNXImporter2::parseClip;
    dispatch["LeakyRelu"] = &ONNXImporter2::parseLeakyRelu;
    dispatch["Relu"] = &ONNXImporter2::parseRelu;
    dispatch["Elu"] = &ONNXImporter2::parseElu;
    dispatch["Tanh"] = &ONNXImporter2::parseTanh;
    dispatch["Abs"] = &ONNXImporter2::parseAbs;
    dispatch["PRelu"] = &ONNXImporter2::parsePRelu;
    dispatch["NonZero"] = &ONNXImporter2::parseNonZero;
    dispatch["ImageDecoder"] = &ONNXImporter2::parseImageDecoder;
    dispatch["LpNormalization"] = &ONNXImporter2::parseLpNormalization;
    dispatch["LRN"] = &ONNXImporter2::parseLRN;
    dispatch["InstanceNormalization"] = &ONNXImporter2::parseInstanceNormalization;
    dispatch["BatchNormalization"] = &ONNXImporter2::parseBatchNormalization;
    dispatch["Gemm"] = &ONNXImporter2::parseGemm;
    dispatch["MatMul"] = &ONNXImporter2::parseMatMul;
    dispatch["Conv"] = &ONNXImporter2::parseConv;
    dispatch["ConvTranspose"] = &ONNXImporter2::parseConvTranspose;
    dispatch["Transpose"] = &ONNXImporter2::parseTranspose;
    dispatch["Squeeze"] = &ONNXImporter2::parseSqueeze;
    dispatch["Flatten"] = &ONNXImporter2::parseFlatten;
    dispatch["Unsqueeze"] = &ONNXImporter2::parseUnsqueeze;
    dispatch["Expand"] = &ONNXImporter2::parseExpand;
    dispatch["Reshape"] = &ONNXImporter2::parseReshape;
    dispatch["Pad"] = &ONNXImporter2::parsePad;
    dispatch["Shape"] = &ONNXImporter2::parseShape;
    dispatch["Cast"] = &ONNXImporter2::parseCast2;
    dispatch["CastLike"] = &ONNXImporter2::parseCastLike;
    dispatch["ConstantFill"] = dispatch["ConstantOfShape"] = &ONNXImporter2::parseConstantOfShape;
    dispatch["Gather"] = &ONNXImporter2::parseGather;
    dispatch["GatherElements"] = &ONNXImporter2::parseGatherElements;
    dispatch["Concat"] = &ONNXImporter2::parseConcat;
    dispatch["Loop"] = &ONNXImporter2::parseLoop;
    dispatch["SplitToSequence"] = &ONNXImporter2::parseSplitToSequence;
    dispatch["SequenceAt"] = &ONNXImporter2::parseSequenceAt;
    dispatch["SequenceEmpty"] = &ONNXImporter2::parseSequenceEmpty;
    dispatch["SequenceInsert"] = &ONNXImporter2::parseSequenceInsert;
    dispatch["ConcatFromSequence"] = &ONNXImporter2::parseConcatFromSequence;
    dispatch["Scan"] = &ONNXImporter2::parseScan;
    dispatch["If"] = &ONNXImporter2::parseIf;
    dispatch["Resize"] = &ONNXImporter2::parseResize2;
    dispatch["Size"] = &ONNXImporter2::parseSize;
    dispatch["Compress"] = &ONNXImporter2::parseCompress;
    dispatch["Col2Im"] = &ONNXImporter2::parseCol2Im;
    dispatch["Unique"] = &ONNXImporter2::parseUnique;
    dispatch["Trilu"] = &ONNXImporter2::parseTrilu;
    dispatch["IsNaN"] = &ONNXImporter2::parseIsNaN;
    dispatch["IsInf"] = &ONNXImporter2::parseIsInf;
    dispatch["CenterCropPad"] = &ONNXImporter2::parseCenterCropPad;
    dispatch["OneHot"] = &ONNXImporter2::parseOneHot;
    dispatch["DFT"] = &ONNXImporter2::parseDFT;
    dispatch["Det"] = &ONNXImporter2::parseDet;
    dispatch["BitCast"] = &ONNXImporter2::parseBitCast;
    dispatch["EyeLike"] = &ONNXImporter2::parseEyeLike;
    dispatch["ReverseSequence"] = &ONNXImporter2::parseReverseSequence;
    dispatch["BlackmanWindow"] = &ONNXImporter2::parseBlackmanWindow;
    dispatch["HannWindow"] = &ONNXImporter2::parseHannWindow;
    dispatch["HammingWindow"] = &ONNXImporter2::parseHammingWindow;
    dispatch["MelWeightMatrix"] = &ONNXImporter2::parseMelWeightMatrix;
    dispatch["GridSample"] = &ONNXImporter2::parseGridSample;
    dispatch["DeformConv"] = &ONNXImporter2::parseDeformConv;
    dispatch["AffineGrid"] = &ONNXImporter2::parseAffineGrid;
    dispatch["RoiAlign"] = &ONNXImporter2::parseRoiAlign;
    dispatch["Upsample"] = &ONNXImporter2::parseUpsample;
    dispatch["BitShift"] = &ONNXImporter2::parseBitShift;
    dispatch["TensorScatter"] = &ONNXImporter2::parseTensorScatter;
    dispatch["BitwiseAnd"] = &ONNXImporter2::parseBitwise;
    dispatch["BitwiseOr"] = &ONNXImporter2::parseBitwise;
    dispatch["BitwiseXor"] = &ONNXImporter2::parseBitwise;
    dispatch["BitwiseNot"] = &ONNXImporter2::parseBitwiseNot;
    dispatch["NonMaxSuppression"] = &ONNXImporter2::parseNonMaxSuppression;
    dispatch["Hardmax"] = &ONNXImporter2::parseSoftMax;
    dispatch["SoftMax"] = dispatch["Softmax"] = dispatch["LogSoftmax"] = &ONNXImporter2::parseSoftMax;
    dispatch["DetectionOutput"] = &ONNXImporter2::parseDetectionOutput;
    dispatch["PriorBox"] = &ONNXImporter2::parsePriorBox;
    dispatch["CumSum"] = &ONNXImporter2::parseCumSum;
    dispatch["CumProd"] = &ONNXImporter2::parseCumProd;
    dispatch["SpaceToDepth"] = dispatch["DepthToSpace"] = &ONNXImporter2::parseDepthSpaceOps;
    dispatch["ScatterElements"] = dispatch["Scatter"] = dispatch["ScatterND"] = &ONNXImporter2::parseScatter;
    dispatch["Tile"] = &ONNXImporter2::parseTile;
    dispatch["LayerNormalization"] = &ONNXImporter2::parseLayerNorm;
    dispatch["GroupNormalization"] = &ONNXImporter2::parseInstanceNormalization;
    dispatch["RMSNormalization"] = dispatch["SimplifiedLayerNormalization"] = &ONNXImporter2::parseRMSNormalization;
    dispatch["RotaryEmbedding"] = &ONNXImporter2::parseRotaryEmbedding;
    dispatch["NegativeLogLikelihoodLoss"] = &ONNXImporter2::parseNegativeLogLikelihoodLoss;
    dispatch["SoftmaxCrossEntropyLoss"]   = &ONNXImporter2::parseSoftmaxCrossEntropyLoss;
    dispatch["SDPA"] = &ONNXImporter2::parseSDPA;

    dispatch["Equal"] = dispatch["Greater"] = dispatch["Less"] = dispatch["Pow"] = dispatch["Add"] =
            dispatch["Sub"] = dispatch["Mul"] = dispatch["Div"] = dispatch["GreaterOrEqual"] =
            dispatch["LessOrEqual"] = dispatch["Mod"] = dispatch["And"] = dispatch["Or"] = dispatch["Xor"] = &ONNXImporter2::parseElementWise;

    dispatch["Sum"] = dispatch["Min"] = dispatch["Max"] = dispatch["Mean"] = &ONNXImporter2::parseElementWise;
    dispatch["Where"] = &ONNXImporter2::parseElementWise;
    dispatch["Range"] = &ONNXImporter2::parseRange;
    dispatch["Einsum"] = &ONNXImporter2::parseEinsum;
    dispatch["TopK"] = &ONNXImporter2::parseTopK2;
    dispatch["RandomNormalLike"] = &ONNXImporter2::parseRandomNormalLike;

    std::vector<std::string> simpleLayers {
        "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Ceil", "Celu", "Cos",
        "Cosh", "Erf", "Exp", "Floor", "HardSigmoid", "HardSwish",
        "Identity", "Log", "Not", "Round", "Reciprocal", "Selu", "Sign", "Sigmoid", "Sin", "Sinh",
        "Softplus", "Softsign", "Shrink", "Sqrt", "Tan", "ThresholdedRelu", "GeluApproximation"
    };
    for (const auto& name : simpleLayers)
    {
        dispatch[name] = &ONNXImporter2::parseSimpleLayers;
    }
    dispatch["Gelu"] = &ONNXImporter2::parseGelu;
    dispatch["Dropout"] = &ONNXImporter2::parseDropout;

    // BUG: https://github.com/opencv/opencv/issues/26310
    // ai.onnx: opset 10+
    dispatch["DequantizeLinear"] = &ONNXImporter2::parseDequantizeLinear;
    dispatch["QuantizeLinear"] = &ONNXImporter2::parseQuantizeLinear;
    dispatch["DynamicQuantizeLinear"] = &ONNXImporter2::parseDynamicQuantizeLinear;
    dispatch["ConvInteger"] = &ONNXImporter2::parseConvInteger;
    dispatch["MatMulInteger"] = &ONNXImporter2::parseMatMulInteger;
    dispatch["QLinearConv"] = &ONNXImporter2::parseQConv;
    dispatch["QLinearMatMul"] = &ONNXImporter2::parseQMatMul;

    // com.microsft: This operator is added for compatibility via onnx graph simplifier.
    //               Opset domain cannot be modified from onnx_graph_simplifier.cpp so this
    //               operator cannot be parsed if only added in buildDispatchMap_COM_MICROSOFT
    dispatch["Attention"] = &ONNXImporter2::parseAttentionOnnxAi;
    dispatch["CausalConvWithState"] = &ONNXImporter2::parseCausalConvWithState;
    dispatch["SimplifiedLayerNormalization"] = &ONNXImporter2::parseSimplifiedLayerNormalization;
    dispatch["LinearAttention"] = &ONNXImporter2::parseLinearAttention;
    dispatch["SkipSimplifiedLayerNormalization"] = &ONNXImporter2::parseSkipSimplifiedLayerNorm;

    domain_dispatch_map[str_domain_ai_onnx] = dispatch;
}

// Domain: ai.onnx.preview
void ONNXImporter2::buildDispatchMap_ONNX_AI_PREVIEW()
{
    DispatchMap dispatch;
    dispatch["FlexAttention"] = &ONNXImporter2::parseFlexAttention;
    domain_dispatch_map[str_domain_ai_onnx_preview] = dispatch;
}

// Domain: com.microsoft
// URL: https://github.com/microsoft/onnxruntime/blob/master/docs/ContribOperators.md
void ONNXImporter2::buildDispatchMap_COM_MICROSOFT()
{
    DispatchMap dispatch;

    dispatch["QLinearAdd"] = dispatch["QLinearMul"] = &ONNXImporter2::parseQEltwise;
    dispatch["QLinearAveragePool"] = dispatch["QLinearGlobalAveragePool"] = &ONNXImporter2::parseQAvgPool;
    dispatch["QLinearLeakyRelu"] = &ONNXImporter2::parseQLeakyRelu;
    dispatch["QLinearSigmoid"] = &ONNXImporter2::parseQSigmoid;
    dispatch["QLinearConcat"] = &ONNXImporter2::parseQConcat;
    dispatch["QLinearConv"] = &ONNXImporter2::parseQConv;
    dispatch["QLinearMatMul"] = &ONNXImporter2::parseQMatMul;
    dispatch["QGemm"] = &ONNXImporter2::parseQGemm;
    dispatch["QLinearSoftmax"] = &ONNXImporter2::parseQSoftmax;
    dispatch["Attention"] = &ONNXImporter2::parseAttention;
    dispatch["MultiHeadAttention"] = &ONNXImporter2::parseMultiHeadAttention;
    dispatch["GroupQueryAttention"] = &ONNXImporter2::parseGroupQueryAttention;
    dispatch["SimplifiedLayerNormalization"] = &ONNXImporter2::parseSimplifiedLayerNormalization;
    dispatch["SkipSimplifiedLayerNormalization"] = &ONNXImporter2::parseSkipSimplifiedLayerNorm;
    dispatch["MatMulNBits"] = &ONNXImporter2::parseMatMulNBits;
    dispatch["GatherBlockQuantized"] = &ONNXImporter2::parseGatherBlockQuantized;
    dispatch["RotaryEmbedding"] = &ONNXImporter2::parseRotaryEmbeddingMS;

    domain_dispatch_map[str_domain_com_microsoft] = dispatch;
}


Net readNetFromONNX2(const String& onnxFile, bool mapExternalData)
{
    ONNXImporter2 importer;
    Net net = importer.parseFile(onnxFile.c_str(), mapExternalData);
    if (net.getMainGraph()) {
        net.getImpl()->modelFileName = onnxFile;
        //net.setTracingMode(DNN_TRACE_ALL);
    }
    return net;
}

#ifdef HAVE_ONNXRUNTIME
Net readNetFromONNX2_ORT(const String& onnxFile)
{
    Net net;
    auto impl = net.getImpl();
    impl->modelFileName = onnxFile;
    impl->modelFormat = DNN_MODEL_ONNX;
    impl->useOrtEngine = true;
    impl->ortNeedsReinit = true;

    // Create an empty main graph placeholder so that callers can detect
    // that a model has been loaded (e.g. !net.empty()).
    impl->newGraph("ort_deferred", {}, true);

    CV_LOG_INFO(NULL, "DNN/ONNX/ORT: model registered for deferred ORT session: " << onnxFile);
    return net;
}
#endif  // HAVE_ONNXRUNTIME

Net readNetFromONNX2(const char* buffer, size_t size)
{
    ONNXImporter2 importer;
    return importer.parseBuffer(buffer, size);
}

Net readNetFromONNX2(const std::vector<uchar>& buffer)
{
    ONNXImporter2 importer;
    return importer.parseBuffer(buffer.data(), buffer.size());
}

#else  // HAVE_PROTOBUF

#define DNN_PROTOBUF_UNSUPPORTED() CV_Error(Error::StsError, "DNN/ONNX: Build OpenCV with Protobuf to import ONNX models")

Net readNetFromONNX2(const String&, bool) {
    DNN_PROTOBUF_UNSUPPORTED();
}

Net readNetFromONNX2(const char*, size_t) {
    DNN_PROTOBUF_UNSUPPORTED();
}

Net readNetFromONNX2(const std::vector<uchar>&) {
    DNN_PROTOBUF_UNSUPPORTED();
}

#endif  // HAVE_PROTOBUF

CV__DNN_INLINE_NS_END
}} // namespace
