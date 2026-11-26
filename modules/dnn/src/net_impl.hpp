// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_DNN_SRC_NET_IMPL_HPP__
#define __OPENCV_DNN_SRC_NET_IMPL_HPP__

#include "op_inf_engine.hpp"
#include "ie_ngraph.hpp"
#include "op_vkcom.hpp"
#include "op_cuda.hpp"
#include "op_webnn.hpp"
#include "op_timvx.hpp"
#include "op_cann.hpp"

#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn/layer_reg.private.hpp>

#include <opencv2/core/utils/fp_control_utils.hpp>

#include <opencv2/core/utils/logger.hpp>

#include "layer_internals.hpp"  // LayerPin LayerData DataLayer

#include "legacy_backend.hpp"  // wrapMat BlobManager OpenCLBackendWrapper

#include "kv_cache_manager.hpp"

#include <unordered_map>

#ifdef HAVE_ONNXRUNTIME
namespace Ort {
    class Env;
    class Session;
    class SessionOptions;
}
#endif

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN

using std::make_pair;
using std::string;

typedef std::unordered_map<std::string, int64_t> NamesHash;

#ifdef HAVE_ONNXRUNTIME
struct OrtNamesCache;

#ifdef _WIN32
typedef std::wstring OrtPathString;
#else
typedef std::string OrtPathString;
#endif
OrtPathString toOrtPath(const std::string& utf8Path);
#endif

/** @brief Single entry in a @ref PerfProfile.
 *
 * In DNN_PROFILE_DETAILED mode, @p label is "layer_name (type)" and @p count is 1.
 * In DNN_PROFILE_SUMMARY mode, @p label is the layer type and @p count is the
 * number of layers of that type that contributed to @p timeMs.
 */
struct PerfProfileEntry
{
    PerfProfileEntry() : timeMs(0.0), count(0) {}
    String label;
    double timeMs;
    int count;
};

/** @brief Self-describing snapshot of profiling data from one inference.
 *
 * Carries the @ref ProfilingMode it was captured in so it can be saved, kept across
 * runs (e.g. best-of-N by total time), and printed later via @ref Net::printPerfProfile
 * without needing access to the originating @ref Net.
 */
struct PerfProfile
{
    PerfProfile() : mode(DNN_PROFILE_NONE) {}
    ProfilingMode mode;
    std::vector<PerfProfileEntry> entries;
};

// NB: Implementation is divided between of multiple .cpp files
struct Net::Impl : public detail::NetImplBase
{
    typedef std::map<int, LayerShapes> LayersShapesMap;
    typedef std::map<int, LayerData> MapIdToLayerData;

    virtual ~Impl();
    Impl();
    Impl(const Impl&) = delete;

    // Inheritance support
    Ptr<Net::Impl> basePtr_;

    Ptr<DataLayer> netInputLayer;
    std::vector<LayerPin> blobsToKeep;
    MapIdToLayerData layers;
    std::map<String, int> layerNameToId;
    std::map<std::string, int> outputNameToId;  // use registerOutput() to populate outputs
    BlobManager blobManager;
    int preferableBackend;
    int preferableTarget;
    bool hasDynamicShapes;
    // Map host data to backend specific wrapper.
    std::map<void*, Ptr<BackendWrapper>> backendWrappers;

    int lastLayerId;

    bool netWasAllocated;
    bool netWasQuantized;
    bool fusion;
    bool isAsync;  // FIXIT: drop
    bool useWinograd;
    bool useTF32;
    bool useKVCache = false;

    std::vector<int64> layersTimings;

    std::string modelFileName;
    // Why an importer gave up on the model; empty for every net that loaded.
    std::string importFailure;
    ModelFormat modelFormat;
    DataLayout originalLayout;
    int onnx_opset = -1;  // ai.onnx opset of the loaded model; -1 for other formats

    NamesHash argnames;
    NamesHash dimnames;
    NamesHash graphofs;
    size_t totalLayers;
    std::vector<std::string> dimnames_vec;
    std::vector<ArgData> args;

    // Dimensions the model declares, keyed by arg index; ArgData::shape is filled only at
    // forward time. A symbolic dimension is its interned id, equal only to the same symbol.
    std::map<int, MatShape> declaredShapes;
    std::vector<Mat> __tensors__;
    std::vector<int> bufidxs;
    std::vector<Mat> buffers;
    std::vector<Mat> scratchBufs;
    // interior tensors kept alive for forward-to-layer
    // See https://github.com/opencv/opencv/issues/26349
    std::vector<Arg> pinnedArgs;
    std::vector<Ptr<Graph> > allgraphs;
    KVCacheManager kvCacheManager;

    Ptr<Graph> mainGraph;
    std::vector<int> mainGraphOutTypes;
    int globGraphIdx;

    int accuracy;
    // if you change DEFAULT_C0/defaultC0, don't forget to update
    // implementation of convolution, convTranspose,
    // maxpool, avgpool, resize, pad ... where defaultC0 is accessed and used.
    enum { DEFAULT_C0 = 8 };
    int defaultC0;
    bool enableFP16, haveFP16;
    bool prepared; // need to rerun graph transformations/optimizations
    bool finalized = false; // executors have been selected for the current backend/target
    std::vector<MatShape> pinnedInputShapes;

    // Post-fusion (pre block-layout) snapshot so finalize() can re-run from a clean
    // state on a backend/target change; useBlockLayout() is destructive and must
    // run after backend assignment (see deviceOp handling in graph_block_layout.cpp).
    struct FusedGraphSnapshot {
        Ptr<Graph> graph;
        std::vector<Ptr<LayerInfo> > prog;
        std::vector<std::vector<Arg> > inputs;
        std::vector<std::vector<Arg> > outputs;
    };
    bool fusedSnapshotValid = false;
    std::vector<FusedGraphSnapshot> fusedSnapshot;

    // Backend partition. The first finalizeGraph() pass of finalize() decides where each op runs;
    // useBlockLayout() lays tensors out for that choice, so the second pass reuses it.
    enum { PLACED_ON_HOST = -1 };  // a shape op computed on the host inside an accelerated graph
    std::unordered_map<const LayerInfo*, int> plannedBackend;
    bool partitionPlanned = false;
    size_t minAccelSubgraphSize = 1;
    // An accelerated op that failed at runtime runs on CPU. A bad input can be the cause, so other input
    // shapes give it one more try on the accelerator; failing again keeps it on CPU for good.
    enum AccelFailState { ACCEL_FAILED, ACCEL_RETRYING, ACCEL_FAILED_FOR_GOOD };
    struct AccelFailure { AccelFailState state; std::vector<MatShape> inputShapes; };
    std::map<const LayerInfo*, AccelFailure> accelFailures;
    std::vector<MatShape> forwardInputShapes;  // the main graph's input shapes in the current forward
    const LayerInfo* accelRunningOp = nullptr;  // the accelerated op being run; still set if it threw
    void planOpPlacement(const Ptr<Graph>& graph, bool useCUDA,
                         std::vector<int>& placement, std::vector<Ptr<Layer> >& accelExecs);
    bool isPlannedForAccelerator(const LayerInfo* op) const;
    bool isAccelBlocked(const LayerInfo* op) const;
    bool retryAfterAccelFailure(const cv::Exception& e);
    void retryFailedAccelOps();

    TracingMode tracingMode;
    ProfilingMode profilingMode;
    std::vector<int64_t> dimvalues;
    std::ostream* dump_strm;
    int dump_indent;

    virtual bool empty() const;
    virtual void setPreferableBackend(Net& net, int backendId);
    virtual void setPreferableTarget(int targetId);

    // FIXIT use inheritance
    virtual Ptr<BackendWrapper> wrap(Mat& host);

    virtual void clear();


    virtual void validateBackendAndTarget();

    void setUpNet(const std::vector<LayerPin>& blobsToKeep_ = std::vector<LayerPin>());


    virtual Ptr<Layer> createLayerInstance(const LayerData& ld) const
    {
        return LayerFactory::createLayerInstance(ld.type, const_cast<LayerParams&>(ld.params));
    }
    Ptr<Layer> getLayerInstance(LayerData& ld) const
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(type, "type", ld.type.c_str());

        if (ld.layerInstance)
            return ld.layerInstance;

        ld.layerInstance = createLayerInstance(ld);
        if (!ld.layerInstance && basePtr_)
        {
            ld.layerInstance = basePtr_->createLayerInstance(ld);
            CV_LOG_IF_DEBUG(NULL, ld.layerInstance, "Created layer \"" + ld.name + "\" of type \"" + ld.type + "\" from upstream layers registry");
        }
        if (!ld.layerInstance)
        {
            CV_Error(Error::StsError, "Can't create layer \"" + ld.name + "\" of type \"" + ld.type + "\"");
        }

        return ld.layerInstance;
    }

    Ptr<Layer> getLayer(int layerId) const;
    Ptr<Layer> getLayer(const LayerId& layerId) const;

    int getLayerId(const String& layerName) const;

    int getLayerId(int id) const;

    int getLayerId(DictValue& layerDesc) const;

    String getLayerName(int id) const;

    LayerData& getLayerData(int id) const;

    LayerData& getLayerData(const String& layerName) const;

    LayerData& getLayerData(const DictValue& layerDesc) const;

    static void addLayerInput(LayerData& ld, int inNum, LayerPin from);

    int resolvePinOutputName(LayerData& ld, const String& outName) const;

    LayerPin getPinByAlias(const String& layerName) const;

    std::vector<LayerPin> getLayerOutPins(const String& layerName) const;

    // FIXIT remove dtype
    int addLayer(const String& name, const String& type, const int& dtype, LayerParams& params);

    int addLayerToPrev(const String& name, const String& type, const int& dtype, LayerParams& params);


    void connect(int outLayerId, int outNum, int inLayerId, int inNum);

    int registerOutput(const std::string& outputName, int layerId, int outputPort);

    // FIXIT drop "unconnected" API
    std::vector<int> getUnconnectedOutLayers() const;
    std::vector<String> getUnconnectedOutLayersNames() /*const*/;


    void setInputsNames(const std::vector<String>& inputBlobNames);
    void setInputShape(const String& inputName, const MatShape& shape);
    virtual void setInput(InputArray blob, const String& name, double scalefactor, const Scalar& mean);
    Mat getParam(int layer, int numParam) const;
    void setParam(int layer, int numParam, const Mat& blob);
    void setParam(const std::string& outputTensorName, int numParam, const Mat& blob);
    std::vector<Ptr<Layer>> getLayerInputs(int layerId) const;
    std::vector<String> getLayerNames() const;


    // TODO drop?
    void getLayerTypes(std::vector<String>& layersTypes) const;
    int getLayersCount(const String& layerType) const;


    virtual void initBackend(const std::vector<LayerPin>& blobsToKeep_);

#ifdef HAVE_WEBNN
    void addWebnnOutputs(LayerData& ld);
    void initWebnnBackend(const std::vector<LayerPin>& blobsToKeep_);
#endif

#ifdef HAVE_VULKAN
    Ptr<vkcom::Context> context;
    void initVkComBackend();
#endif

#ifdef HAVE_TIMVX
    // Create timVxInfo for reserve tvGraphList.
    TimVXInfo timVxInfo = TimVXInfo();
    void tvUpdateConfictMap(int graphIndex, LayerData& ld, std::vector<std::vector<int> >& graphConflictMap);
    void tvConvertToOutputNode(const LayerData& ld, Ptr<TimVXBackendWrapper>& targetWrap);
    void initTimVXBackend();
#endif

#ifdef HAVE_CUDA
    struct CudaInfo_t
    {
        CudaInfo_t(cuda4dnn::csl::CSLContext ctxt)
            : context(std::move(ctxt))
        {
            // zero-copy: kernels write it directly, the host reads it after the forward's sync
            CUDA4DNN_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&errorFlag), sizeof(int), cudaHostAllocMapped));
            *errorFlag = 0;
            CUDA4DNN_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&context.error_flag), errorFlag, 0));
        }
        ~CudaInfo_t() { cudaFreeHost(errorFlag); }
        CudaInfo_t(const CudaInfo_t&) = delete;
        CudaInfo_t& operator=(const CudaInfo_t&) = delete;
        cuda4dnn::csl::CSLContext context;
        cuda4dnn::csl::Workspace workspace;
        int* errorFlag = nullptr;
    };

    std::unique_ptr<CudaInfo_t> cudaInfo;

    void initCUDABackend();

    // New graph engine: per-Arg device-resident tensors owned directly by the net (no backend
    // wrappers). Sized lazily via UMat::fit() and reused across forwards. Dirty flags track
    // which copy (host cv::Mat vs device UMat) is authoritative so transfers happen only at
    // CPU<->CUDA boundaries; intermediates stay device-resident across consecutive CUDA ops.
    std::vector<UMat> cudaArgBuffers;
    std::vector<uchar> cudaArgHostDirty;    // 1: host copy is authoritative -> needs H2D before device read
    std::vector<uchar> cudaArgDeviceDirty;  // 1: device copy is authoritative -> needs D2H before host read
    std::vector<UMat> cudaTempBuffers;
    // 1: a temp that only CUDA ops touch; it shares cudaTempBuffers by lifetime, like host temps share 'buffers'
    std::vector<uchar> cudaPooledArg;
    bool cudaWholeGraph = false;  // every op of the main graph runs on CUDA, so a forward can be recorded
    bool cudaAnyOp = false;       // some op runs on CUDA
    void planCudaBuffers();
    // the main graph's forward recorded as one CUDA Graph, and the input shapes it was recorded for
    cudaGraphExec_t cudaGraphExec = nullptr;
    std::vector<MatShape> cudaGraphInputShapes;
    void cudaGraphReset();

    // Device element type for a host tensor (half for float tensors under the FP16 target).
    int cudaDeviceType(const Mat& hostMat) const;
    // Returns the device buffer for @p arg, fit() to the host Mat's shape and device type.
    UMat& getCudaArgBuffer(Arg arg, const Mat& hostMat);
    UMat& cudaDeviceBuffer(Arg arg);
    void cudaSetHostDirty(Arg arg);       // mark host authoritative (e.g. after a CPU op wrote it)
    void cudaUploadArg(Arg arg, const Mat& hostMat);   // H2D if host dirty
    void cudaDownloadArg(Arg arg, Mat& hostMat);       // D2H if device dirty
#endif

    #ifdef HAVE_ONNXRUNTIME
    void finalizeOrt();
    void refreshOrtMainGraphOutputs();
    void applyStagedOrtInputs();
    void collectOrtProfileData() const;
    std::vector<std::pair<std::string, Mat>> ort_staged_inputs;
    std::shared_ptr<Ort::Env> ort_env;
    std::shared_ptr<Ort::Session> ort_session;
    std::shared_ptr<OrtNamesCache> ort_names_cache;
    bool useOrtEngine = false;   // true only when user explicitly selected ENGINE_ORT
    bool ortNeedsReinit = false;  // session needs (re)creation on next finalizeNet
    std::string ort_profile_path_prefix;          // prefix passed to EnableProfiling
    mutable bool ort_profile_collected = false;   // EndProfiling was already called once
    mutable int  ort_profile_runs = 0;            // number of session.Run calls since profiling started
    mutable std::vector<std::tuple<String, String, double>> ort_profile_data;  // (name, type, ms_per_run)
#endif

    void allocateLayer(int lid, const LayersShapesMap& layersShapes);

    // TODO add getter
    void enableFusion(bool fusion_);

    virtual void fuseLayers(const std::vector<LayerPin>& blobsToKeep_);
    void enableWinograd(bool useWinograd_);
    void enableTF32(bool useTF32_);

    void allocateLayers(const std::vector<LayerPin>& blobsToKeep_);

    virtual void forwardLayer(LayerData& ld);

    void forwardToLayer(LayerData& ld, bool clearFlags = true);

    Mat forward(const String& outputName);
    AsyncArray forwardAsync(const String& outputName);
    void forward(OutputArrayOfArrays outputBlobs, const String& outputName);
    void forward(OutputArrayOfArrays outputBlobs,
            const std::vector<String>& outBlobNames);
    void forward(std::vector<std::vector<Mat>>& outputBlobs,
            const std::vector<String>& outBlobNames);


    void getLayerShapesRecursively(int id, LayersShapesMap& inOutShapes);

    void getLayersShapes(
            const ShapesVec& netInputShapes,
            const TypesVec& netInputTypes,
            std::vector<int>& layersIds,
            std::vector<ShapesVec>& inLayersShapes,
            std::vector<ShapesVec>& outLayersShapes) /*const*/;

    void getLayersShapes(const ShapesVec& netInputShapes,
            const TypesVec& netInputTypes,
            LayersShapesMap& inOutShapes);

    void getLayerShapes(const ShapesVec& netInputShapes,
            const TypesVec& netInputTypes,
            const int layerId,
            LayerShapes& shapes);

    void updateLayersShapes();

    int64 getFLOPS(const std::vector<MatShape>& netInputShapes,
                   const std::vector<MatType>& netInputTypes) /*const*/;
    int64 getFLOPS(
            const int layerId,
            const std::vector<MatShape>& netInputShapes,
            const std::vector<MatType>& netInputTypes) /*const*/;
    int64 getFLOPSGraph(const Ptr<Graph>& graph,
                        const std::vector<MatShape>& shapeCache,
                        const std::vector<MatType>& typeCache) const;

    void getMemoryConsumption(
            const int layerId,
            const std::vector<MatShape>& netInputShapes,
            const std::vector<MatType>& netInputTypes,
            size_t& weights, size_t& blobs) /*const*/;
    void getMemoryConsumption(
            const std::vector<MatShape>& netInputShapes,
            const std::vector<MatType>& netInputTypes,
            size_t& weights, size_t& blobs) /*const*/;
    void getMemoryConsumption(
            const std::vector<MatShape>& netInputShapes,
            const std::vector<MatType>& netInputTypes,
            std::vector<int>& layerIds, std::vector<size_t>& weights,
            std::vector<size_t>& blobs) /*const*/;
    int64 getPerfProfile(std::vector<double>& timings) const;
    void collectLayerInfo(std::vector<String>& names, std::vector<String>& types) const;
    PerfProfile getPerfProfile() const;
    void getPerfProfile(std::vector<std::string>& names, std::vector<std::string>& timems, std::vector<std::string>& counts) const;
    void printPerfProfile() const;

    // TODO drop
    LayerPin getLatestLayerPin(const std::vector<LayerPin>& pins) const;

    Mat getBlob(const LayerPin& pin) const;

    Mat getBlob(String outputName) const;

    virtual AsyncArray getBlobAsync(const LayerPin& pin);

    AsyncArray getBlobAsync(String outputName);

    string dump(bool forceAllocation = false) const;
    string dumpToPbtxt(bool forceAllocation = false) const;

    void dumpNetworkToFile() const;

    ///////////////////////////// the new engine ////////////////////////////

    // Create a new graph/subgraph, mode 2: we construct the graph manually.
    // First, we create empty graph with certain input Args (they may or may not have names).
    // once the graph is constructed, we set the graph outputs using Graph::setOutputs().
    // When it's the first created graph, it automatically becomes the main model graph.
    Ptr<Graph> newGraph(const std::string& name,
                        const std::vector<Arg>& inputs,
                        bool isMainGraph);

    const ArgData& argData(Arg arg) const;
    const std::string& argName(Arg arg) const;
    ArgKind argKind(Arg arg) const;

    // if the name is empty, always creates a new argument;
    // if it's not empty, returns argument with the specific name if it already exists,
    // otherwise creates new argument with the specified name
    Arg getArg(const std::string& name);
    bool haveArg(const std::string& name) const;

    Arg newConstArg(const std::string& name, const Mat& m);
    Arg newConstScalarArg(const std::string& name, int type, const void* value);
    void aliasArg(const std::string& name, Arg arg); // adds a name for an existing Arg, e.g. a shared constant
    Arg newArg(const std::string& name, ArgKind kind, bool allowEmptyName=false);
    bool isConstArg(Arg arg) const;
    Mat& argTensor(Arg arg) const;
    int argType(Arg arg) const;
    void checkArg(Arg arg) const;
    void checkArgs(const std::vector<Arg>& args) const;

    int findDim(const std::string& name, bool insert=false);

    void prepareForInference();
    void finalize();
    // Selects executors for a single graph (recursing into subgraphs).
    void finalizeGraph(const Ptr<Graph>& graph, bool useCUDA);
    // Save/restore the fused graph so finalize() is re-entrant across backend changes.
    void saveFusedSnapshot();
    void restoreFusedSnapshot();

    // pre-allocates memory for output tensors.
    // if useBufferPool==true, the method uses 'buffers'
    // for outputs (according to bufidxs)
    // instead of allocating fresh outputs
    void allocateLayerOutputs(const Ptr<LayerInfo>& layer,
                              const std::vector<int>& inpTypes,
                              const std::vector<MatShape>& inpShapes,
                              std::vector<int>& outTypes,
                              std::vector<MatShape>& outShapes,
                              std::vector<std::pair<uchar*, size_t> >& outOrigData,
                              std::vector<Mat>& outputs, // [TODO] replace with something else to cover other backends
                              std::vector<int>& tempTypes,
                              std::vector<MatShape>& tempShapes,
                              std::vector<Mat>& temps, // [TODO] ditto
                              std::vector<Mat>& globalTemps,
                              bool useBufferPool
                              );

    // set input of the model before running it
    void setMainGraphInput(InputArray blob, const std::string& name);
    // set input in some graph, the main one or a subgraph
    void setGraphInput(Ptr<Graph>& graph, size_t idx, const Mat& m);
    // run graph or subgraph.
    void forwardGraph(Ptr<Graph>& graph, InputArrayOfArrays inputs, OutputArrayOfArrays outputs, bool isMainGraph);
    // run the whole model
    void forwardMainGraph(InputArrayOfArrays inputs, OutputArrayOfArrays outputs);
#ifdef HAVE_ONNXRUNTIME
    // Run inference through ONNX Runtime session (if configured).
    // If outIdxs is empty, returns all ORT outputs in ORT-defined order.
    std::vector<Mat> runOrtSession(std::vector<Mat> inputBlobs, const std::vector<int>& outIdxs);
#endif
    // run the whole model, convenience wrapper
    void forwardWithSingleOutput(const std::string& outname, OutputArrayOfArrays outputBlobs);
    // run the whole model, convenience wrapper
    void forwardWithMultipleOutputs(OutputArrayOfArrays outputBlobs,
                                    const std::vector<std::string>& outBlobNames);
    // forward-to-layer: each name yields all outputs of the producing op
    void forwardWithMultipleOutputsPerLayer(std::vector<std::vector<Mat> >& outputBlobs,
                                            const std::vector<std::string>& outBlobNames);
    // try infer shapes; if some layers produce tensors with dynamic shapes, shape inference is impossible
    bool tryInferShapes(const std::vector<MatShape>& suggestedInpShapes,
                        const std::vector<MatType>& suggestedInpTypes,
                        LayerShapes& shapes,
                        std::vector<MatShape>& shapeCache,
                        std::vector<MatType>& typeCache) const;
    bool tryInferGraphShapes(const Ptr<Graph>& graph,
                             std::vector<MatShape>& shapeCache,
                             std::vector<MatType>& typeCache) const;

    // helper function for useCounts()
    void updateUseCounts(const Ptr<Graph>& graph, std::vector<int>& usecounts) const;
    // computes how many times each argument is used, i.e. on output usecounts.size() == args.size()
    void useCounts(std::vector<int>& usecounts) const;

    int updateGraphOfs(const Ptr<Graph>& graph, int currofs, bool ismain);

    // deals with numeric and symblic shape values.
    void checkAndUpdateDim(const Ptr<Graph>& graph, const Layer* layer, Arg inp, int j, int64_t value);

    // dump information about certain input or output argument of an operation
    void traceArg(std::ostream& strm_, const char* prefix, size_t i, Arg arg, bool dumpdata);
    std::ostream& dumpArg(std::ostream& strm, Arg arg, int indent,
                          bool comma, bool dump_details) const;
    std::ostream& dumpDim(std::ostream& strm, int value) const;
    std::ostream& dumpTypeShape(std::ostream& strm, int type, const MatShape& shape) const;
    std::ostream& dump(std::ostream& strm);

    ///////////////// various graph transformations ///////////////////////

    // infers all types
    void inferTypes();
    // infers all shapes
    void inferShapes(bool symbolic);
    // sets certain buffer index for each intermediate argument (Arg)
    void assignBuffers();
    void pinInteriorArgs(const std::vector<Arg>& neededPins);
    // collapse Reshape+InstanceNorm+Reshape+Mul+Add into InstanceNorm or GroupNormalization
    void fuseInstanceNormAffine();
    void fuseChains();
    // fuseChains()'s chain pass limited to TransformLayout sinks; run
    // after useBlockLayout(), which is what creates those nodes
    void fuseTransformLayoutChains();
    // collapse decomposed RMS normalization into one RMSNormalization layer
    void fuseRMSNorm();
    // replace Slices that together partition one axis with a single Split
    void fuseSliceToSplit();
    // fuse ViT-style multi-head attention subgraphs
    void fuseAttention();
    // rewrite MatMul(A, const_B [, const_bias]) into Gemm so projection-style
    // matmuls reach the MLAS pre-packed sgemm path
    void fuseMatMulConstBToGemm();
    // fuse Gemm layers that share the same input into one wider Gemm
    void fuseSharedInputGemm();
    // collapse redundant Reshape/Transpose chains
    void fuseReshapeTranspose();
    // fold a scalar Mul/Div on an input into the consuming layer's own parameters
    void fuseInputScalars();
    // absorb a last-two-dims Transpose into the consuming MatMul
    void fuseTransposeMatMul();
    // replace constant sub-expressions with their results

    // widen FP16/BF16 constants to execution precision while the engine lacks half kernels
    void widenHalfConstants();
    void fuseQDQ();
    void constFold();
    // make some operations (activation, batch norm, convolution) unary if
    // all their arguments except for the 1st one are constant.
    void constArgs();
    // insert transformLayout operations where necessary;
    // use block layout for convolution, pooling and some other operations where it matters
    void useBlockLayout();
    // fuse BN into following Conv2 weights
    void fuseBN();

};  // Net::Impl

inline Net::Impl* getNetImpl(const LayerInfo* op)
{
    return reinterpret_cast<Net::Impl*>(op->netimpl);
}

Net readNetFromONNX2(const String&, bool mapExternalData);
Net readNetFromONNX2(const char*, size_t);
Net readNetFromONNX2(const std::vector<uchar>&);
#ifdef HAVE_ONNXRUNTIME
Net readNetFromONNX2_ORT(const String& onnxFile);
#endif

CV__DNN_INLINE_NS_END

// residual (optional): added to the result in the same pass; see transform_layout_layer.cpp
void transformLayout(const Mat& inp, Mat& out,
                     DataLayout outlayout, DataLayout defaultLayout, int C0,
                     const Mat& residual = Mat());

}}  // namespace cv::dnn
#endif  // __OPENCV_DNN_SRC_NET_IMPL_HPP__
