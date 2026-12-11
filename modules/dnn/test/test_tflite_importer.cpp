// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

/*
Test for TFLite models loading
*/

#include "test_precomp.hpp"
#include "npy_blob.hpp"

#include <opencv2/dnn/layer.details.hpp>  // CV_DNN_REGISTER_LAYER_CLASS
#include <opencv2/dnn/utils/debug_utils.hpp>
#include <opencv2/dnn/shape_utils.hpp>

#ifdef OPENCV_TEST_DNN_TFLITE

#include "schema_generated.h"

namespace opencv_test { namespace {

using namespace cv;
using namespace cv::dnn;

class Test_TFLite : public DNNTestLayer {
public:
    void testModel(Net& net, const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Size& inpSize, double l1 = 0, double lInf = 0);
    void testLayer(const std::string& modelName, double l1 = 0, double lInf = 0);
};

void testInputShapes(const Net& net, const std::vector<Mat>& inps) {
    std::vector<MatShape> inLayerShapes;
    std::vector<MatShape> outLayerShapes;
    net.getLayerShapes(MatShape(), 0, inLayerShapes, outLayerShapes);
    ASSERT_EQ(inLayerShapes.size(), inps.size());

    for (int i = 0; i < inps.size(); ++i) {
        ASSERT_EQ(inLayerShapes[i], shape(inps[i]));
    }
}

void Test_TFLite::testModel(Net& net, const std::string& modelName, const Mat& input, double l1, double lInf)
{
    l1 = l1 ? l1 : default_l1;
    lInf = lInf ? lInf : default_lInf;

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    testInputShapes(net, {input});
    net.setInput(input);

    std::vector<String> outNames = net.getUnconnectedOutLayersNames();

    std::vector<Mat> outs;
    net.forward(outs, outNames);

    ASSERT_EQ(outs.size(), outNames.size());
    for (int i = 0; i < outNames.size(); ++i) {
        std::replace(outNames[i].begin(), outNames[i].end(), ':', '_');
        Mat ref = blobFromNPY(findDataFile(format("dnn/tflite/%s_out_%s.npy", modelName.c_str(), outNames[i].c_str())));
        // A workaround solution for the following cases due to inconsistent shape definitions.
        // The details please see: https://github.com/opencv/opencv/pull/25297#issuecomment-2039081369
        if (modelName == "face_landmark" || modelName == "selfie_segmentation") {
            ref = ref.reshape(1, 1);
            outs[i] = outs[i].reshape(1, 1);
        }
        normAssert(ref, outs[i], outNames[i].c_str(), l1, lInf);
    }
}

void Test_TFLite::testModel(const std::string& modelName, const Mat& input, double l1, double lInf)
{
    Net net = readNet(findDataFile("dnn/tflite/" + modelName + ".tflite", false));
    testModel(net, modelName, input, l1, lInf);
}

void Test_TFLite::testModel(const std::string& modelName, const Size& inpSize, double l1, double lInf)
{
    Mat input = imread(findDataFile("cv/shared/lena.png"));
    input = blobFromImage(input, 1.0 / 255, inpSize, 0, true);
    testModel(modelName, input, l1, lInf);
}

void Test_TFLite::testLayer(const std::string& modelName, double l1, double lInf)
{
    Mat inp = blobFromNPY(findDataFile("dnn/tflite/" + modelName + "_inp.npy"));
    Net net = readNet(findDataFile("dnn/tflite/" + modelName + ".tflite"));
    testModel(net, modelName, inp, l1, lInf);
}

// https://google.github.io/mediapipe/solutions/face_mesh
TEST_P(Test_TFLite, face_landmark)
{
    if (backend == DNN_BACKEND_CUDA && target == DNN_TARGET_CUDA_FP16)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA_FP16);
    double l1 = 0.066, lInf = 0.21;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.15;
        lInf = 0.82;
    }
    testModel("face_landmark", Size(192, 192), l1, lInf);
}

// https://google.github.io/mediapipe/solutions/face_detection
TEST_P(Test_TFLite, face_detection_short_range)
{
    double l1 = 0, lInf = 2e-4;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.04;
        lInf = 0.8;
    }
    testModel("face_detection_short_range", Size(128, 128), l1, lInf);
}

// https://google.github.io/mediapipe/solutions/selfie_segmentation
TEST_P(Test_TFLite, selfie_segmentation)
{
    double l1 = 0.002, lInf = 0.24;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.01;
        lInf = 0.48;
    }
    testModel("selfie_segmentation", Size(256, 256), l1, lInf);
}

TEST_P(Test_TFLite, max_unpooling)
{
    if (backend == DNN_BACKEND_CUDA)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA);

#if defined(INF_ENGINE_RELEASE) && INF_ENGINE_VER_MAJOR_LT(2022010000)
        if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
            applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH, CV_TEST_TAG_DNN_SKIP_IE_VERSION);
#endif

    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target != DNN_TARGET_CPU) {
        if (target == DNN_TARGET_OPENCL_FP16) applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_OPENCL_FP16, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
        if (target == DNN_TARGET_OPENCL)      applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_OPENCL, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
        if (target == DNN_TARGET_MYRIAD)      applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
    }

    if (backend == DNN_BACKEND_OPENCV && target == DNN_TARGET_OPENCL_FP16)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_OPENCL_FP16);

    // Due Max Unpoling is a numerically unstable operation and small difference between frameworks
    // might lead to positional difference of maximal elements in the tensor, this test checks
    // behavior of Max Unpooling layer only.
    Net net = readNet(findDataFile("dnn/tflite/hair_segmentation.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input = imread(findDataFile("cv/shared/lena.png"));
    cvtColor(input, input, COLOR_BGR2RGBA);
    input = input.mul(Scalar(1, 1, 1, 0));
    input = blobFromImage(input, 1.0 / 255);
    testInputShapes(net, {input});
    net.setInput(input);

    std::vector<std::vector<Mat> > outs;
    net.forward(outs, {"p_re_lu_1", "max_pooling_with_argmax2d", "conv2d_86", "max_unpooling2d_2"});

    ASSERT_EQ(outs.size(), 4);
    ASSERT_EQ(outs[0].size(), 1);
    ASSERT_EQ(outs[1].size(), 2);
    ASSERT_EQ(outs[2].size(), 1);
    ASSERT_EQ(outs[3].size(), 1);
    Mat poolInp = outs[0][0];
    Mat poolOut = outs[1][0];
    Mat poolIds = outs[1][1];
    Mat unpoolInp = outs[2][0];
    Mat unpoolOut = outs[3][0];

    ASSERT_EQ(poolInp.size, unpoolOut.size);
    ASSERT_EQ(poolOut.size, poolIds.size);
    ASSERT_EQ(poolOut.size, unpoolInp.size);

    ASSERT_EQ(countNonZero(poolInp), poolInp.total());

    for (int c = 0; c < 32; ++c) {
        float *poolInpData = poolInp.ptr<float>(0, c);
        float *poolOutData = poolOut.ptr<float>(0, c);
        float *poolIdsData = poolIds.ptr<float>(0, c);
        float *unpoolInpData = unpoolInp.ptr<float>(0, c);
        float *unpoolOutData = unpoolOut.ptr<float>(0, c);
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                int maxIdx = (y * 128 + x) * 2;
                std::vector<int> indices{maxIdx + 1, maxIdx + 128, maxIdx + 129};
                std::string errMsg = format("Channel %d, y: %d, x: %d", c, y, x);
                for (int idx : indices) {
                    if (poolInpData[idx] > poolInpData[maxIdx]) {
                        EXPECT_EQ(unpoolOutData[maxIdx], 0.0f) << errMsg;
                        maxIdx = idx;
                    }
                }
                EXPECT_EQ(poolInpData[maxIdx], poolOutData[y * 64 + x]) << errMsg;
                if (backend != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH) {
                    EXPECT_EQ(poolIdsData[y * 64 + x], (float)maxIdx) << errMsg;
                }
                EXPECT_EQ(unpoolOutData[maxIdx], unpoolInpData[y * 64 + x]) << errMsg;
            }
        }
    }
}

TEST_P(Test_TFLite, EfficientDet_int8) {
    if (target != DNN_TARGET_CPU || (backend != DNN_BACKEND_OPENCV &&
        backend != DNN_BACKEND_TIMVX && backend != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)) {
        throw SkipTestException("Only OpenCV, TimVX and OpenVINO targets support INT8 on CPU");
    }
    Net net = readNet(findDataFile("dnn/tflite/coco_efficientdet_lite0_v1_1.0_quant_2021_09_06.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat img = imread(findDataFile("dnn/dog416.png"));
    Mat blob = blobFromImage(img, 1.0, Size(320, 320));

    net.setInput(blob);
    Mat out = net.forward();
    Mat_<float> ref({3, 7}, {
        0, 7, 0.62890625, 0.6014542579650879, 0.13300055265426636, 0.8977657556533813, 0.292389452457428,
        0, 17, 0.56640625, 0.15983937680721283, 0.35905322432518005, 0.5155506730079651, 0.9409466981887817,
        0, 1, 0.5, 0.14357104897499084, 0.2240825891494751, 0.7183101177215576, 0.9140362739562988
    });
    normAssertDetections(ref, out, "", 0.5, 0.05, 0.1);
}

TEST_P(Test_TFLite, replicate_by_pack) {
    double l1 = 0, lInf = 0;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL)
    {
        l1 = 4e-4;
        lInf = 2e-3;
    }
    testLayer("replicate_by_pack", l1, lInf);
}

TEST_P(Test_TFLite, split) {
    testLayer("split");
}

TEST_P(Test_TFLite, fully_connected) {
    if (backend == DNN_BACKEND_VKCOM)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_VULKAN);
    testLayer("fully_connected");
}

TEST_P(Test_TFLite, permute) {
    testLayer("permutation_3d");
    // Temporarily disabled as TFLiteConverter produces a incorrect graph in this case
    //testLayer("permutation_4d_0123");
    testLayer("permutation_4d_0132");
    testLayer("permutation_4d_0213");
    testLayer("permutation_4d_0231");
}

TEST_P(Test_TFLite, global_average_pooling_2d) {
    testLayer("global_average_pooling_2d");
}

TEST_P(Test_TFLite, global_max_pooling_2d) {
    testLayer("global_max_pooling_2d");
}

TEST_P(Test_TFLite, leakyRelu) {
    testLayer("leakyRelu");
}

TEST_P(Test_TFLite, StridedSlice) {
    testLayer("strided_slice");
}

TEST_P(Test_TFLite, face_blendshapes)
{
    Mat inp = blobFromNPY(findDataFile("dnn/tflite/face_blendshapes_inp.npy"));
    testModel("face_blendshapes", inp);
}

TEST_P(Test_TFLite, maximum)
{
    Net net = readNetFromTFLite(findDataFile("dnn/tflite/maximum.tflite"));

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input_x = blobFromNPY(findDataFile("dnn/tflite/maximum_input_x.npy"));
    Mat input_y = blobFromNPY(findDataFile("dnn/tflite/maximum_input_y.npy"));

    net.setInput(input_x, "x");
    net.setInput(input_y, "y");

    Mat out = net.forward();
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/maximum_output.npy"));

    double l1 = 1e-5;
    double lInf = 1e-4;

    if (target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16)
    {
        l1 = 1e-3;
        lInf = 1e-3;
    }

    normAssert(ref, out, "", l1, lInf);
}

TEST_P(Test_TFLite, minimum)
{
    Net net = readNetFromTFLite(findDataFile("dnn/tflite/minimum.tflite"));

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input_x = blobFromNPY(findDataFile("dnn/tflite/minimum_input_x.npy"));
    Mat input_y = blobFromNPY(findDataFile("dnn/tflite/minimum_input_y.npy"));

    net.setInput(input_x, "x");
    net.setInput(input_y, "y");

    Mat out = net.forward();
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/minimum_output.npy"));

    double l1 = 1e-5;
    double lInf = 1e-4;

    if (target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16)
    {
        l1 = 1e-3;
        lInf = 1e-3;
    }

    normAssert(ref, out, "", l1, lInf);
}

static std::string tfliteBoundsModel(const char* name)
{
    return findDataFile(std::string("dnn/tflite/") + name + ".tflite");
}

static void expectTFLiteRejected(const char* model, const char* reason)
{
    try
    {
        (void)readNetFromTFLite(tfliteBoundsModel(model));
        FAIL() << "Malformed TFLite tensor was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos);
    }
}

TEST(Test_TFLite_Importer, ControlPadding)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteControl")));
}

TEST(Test_TFLite_Importer, ShortInt32Buffer)
{
    expectTFLiteRejected("tfliteShortBuffer", "tensor requires");
}

TEST(Test_TFLite_Importer, ShortInt32ElementWidth)
{
    expectTFLiteRejected("tfliteShortElementWidth", "tensor requires 32 bytes but its buffer has 16 bytes");
}

TEST(Test_TFLite_Importer, NegativeShape)
{
    expectTFLiteRejected("tfliteNegativeShape", "negative dimension");
}

TEST(Test_TFLite_Importer, OverflowShape)
{
    expectTFLiteRejected("tfliteOverflowShape", "overflows size_t");
}

TEST(Test_TFLite_Importer, BufferIndexEqualCount)
{
    expectTFLiteRejected("tfliteInvalidBufferIndex", "tensor buffer index is out of range");
}

TEST(Test_TFLite_Importer, BufferIndexUintMax)
{
    expectTFLiteRejected("tfliteHugeBufferIndex", "tensor buffer index is out of range");
}

TEST(Test_TFLite_Importer, Int8Control)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteInt8Control")));
}

TEST(Test_TFLite_Importer, ShortInt8Buffer)
{
    expectTFLiteRejected("tfliteShortInt8Buffer", "tensor requires 8 bytes but its buffer has 4 bytes");
}

TEST(Test_TFLite_Importer, ScalarControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteScalarControl")));
}

TEST(Test_TFLite_Importer, ZeroElementControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteZeroElementControl")));
}

TEST(Test_TFLite_Importer, EmptyDataControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteEmptyDataControl")));
}

TEST(Test_TFLite_Importer, ZeroFirstOverflow)
{
    expectTFLiteRejected("tfliteZeroFirstOverflow", "overflows size_t");
}

TEST(Test_TFLite_Importer, ZeroLastOverflow)
{
    expectTFLiteRejected("tfliteZeroLastOverflow", "overflows size_t");
}

TEST(Test_TFLite_Importer, SparseTensor)
{
    expectTFLiteRejected("tfliteSparseTensor", "sparse tensors are not supported");
}

INSTANTIATE_TEST_CASE_P(/**/, Test_TFLite, dnnBackendsAndTargets());

// The models below are assembled in memory with the generated TFLite schema API, so these tests
// need no external model files.
namespace tflite_fixture {

using flatbuffers::FlatBufferBuilder;
using flatbuffers::Offset;
using namespace opencv_tflite;

static std::vector<uint8_t> int32Bytes(const std::vector<int32_t>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
    if (!bytes.empty())
        std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> firstBytes(const std::vector<uint8_t>& bytes, size_t count)
{
    return std::vector<uint8_t>(bytes.begin(), bytes.begin() + count);
}

// TfLitePoolParams fields up to and including `activation`, as MediaPipe serializes them.
static std::vector<uint8_t> poolParams(int strideW = 2, int strideH = 2, int filterW = 2, int filterH = 2)
{
    return int32Bytes({1 /*padding SAME*/, strideW, strideH, filterW, filterH, 0 /*activation*/});
}

static std::vector<uint8_t> transposeConvParams(int strideW = 2, int strideH = 2)
{
    return int32Bytes({1 /*padding SAME*/, strideW, strideH});
}

struct Case
{
    // operator code
    int8_t deprecatedCode = BuiltinOperator_MAX_POOL_2D;
    const char* customCode = nullptr;
    // operator
    uint32_t opcodeIndex = 0;
    std::vector<int32_t> inputs{0};
    std::vector<int32_t> outputs{1};
    int poolOptions = 1;  // 0: none, 1: Pool2DOptions(2,2,2,2), 2: Conv2DOptions in the Pool2DOptions slot,
                          // 3: FullyConnectedOptions
    int strideW = 2, strideH = 2, filterW = 2, filterH = 2;
    bool hasCustomOptions = false;
    std::vector<uint8_t> customOptions;
    // tensors; every tensor but an optional unnamed one gets a name
    std::vector<std::vector<int32_t> > shapes{{1, 4, 4, 1}, {1, 2, 2, 1}};
    int unnamedTensor = -1;
    std::vector<std::vector<uint8_t> > buffers{std::vector<uint8_t>()};
    std::vector<uint32_t> tensorBuffers{0, 0};
    std::vector<int32_t> graphInputs{0}, graphOutputs{1};
    // optional second operator, a custom operator with operator code 1
    const char* secondCustomCode = nullptr;
    std::vector<uint8_t> secondCustomOptions;
    std::vector<int32_t> secondInputs, secondOutputs;
};

static Case maxPool()
{
    return Case();
}

static Case customOp(const char* code, std::vector<uint8_t> options, bool present = true)
{
    Case c;
    c.deprecatedCode = BuiltinOperator_CUSTOM;
    c.customCode = code;
    c.poolOptions = 0;
    c.hasCustomOptions = present;
    c.customOptions = options;
    return c;
}

static Case argmaxPool(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("MaxPoolingWithArgmax2D", options, present);
    c.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}, {1, 2, 2, 1}};
    c.tensorBuffers = {0, 0, 0};
    c.outputs = {1, 2};
    c.graphOutputs = {1, 2};
    return c;
}

static Case unpooling(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("MaxUnpooling2D", options, present);
    c.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 0, 0};
    c.inputs = {0, 1};
    c.outputs = {2};
    c.graphInputs = {0, 1};
    c.graphOutputs = {2};
    return c;
}

static Case transposeConv(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("Convolution2DTransposeBias", options, present);
    c.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 1, 2, 0};
    c.buffers = {std::vector<uint8_t>(),
                 std::vector<uint8_t>(4 * sizeof(float), 0),
                 std::vector<uint8_t>(sizeof(float), 0)};
    c.inputs = {0, 1, 2};
    c.outputs = {3};
    return c;
}

// MaxPoolingWithArgmax2D feeding both of its outputs to MaxUnpooling2D.
static Case argmaxPoolThenUnpooling()
{
    Case c = argmaxPool(poolParams());
    c.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 0, 0, 0};
    c.graphOutputs = {3};
    c.secondCustomCode = "MaxUnpooling2D";
    c.secondCustomOptions = poolParams();
    c.secondInputs = {1, 2};
    c.secondOutputs = {3};
    return c;
}

// A fully connected operator whose optional bias input is omitted (-1).
static Case fullyConnectedWithoutBias()
{
    Case c;
    c.deprecatedCode = BuiltinOperator_FULLY_CONNECTED;
    c.poolOptions = 3;
    c.shapes = {{1, 4}, {2, 4}, {1, 2}};
    c.tensorBuffers = {0, 1, 0};
    c.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>(8 * sizeof(float), 0)};
    c.inputs = {0, 1, -1};
    c.outputs = {2};
    c.graphOutputs = {2};
    return c;
}

static Case dequantize()
{
    Case c;
    c.deprecatedCode = BuiltinOperator_DEQUANTIZE;
    c.poolOptions = 0;
    return c;
}

static std::vector<char> build(const Case& c)
{
    FlatBufferBuilder fbb;

    std::vector<Offset<OperatorCode> > codes;
    codes.push_back(CreateOperatorCodeDirect(fbb, c.deprecatedCode, c.customCode, 1,
                                             (BuiltinOperator)c.deprecatedCode));
    if (c.secondCustomCode)
        codes.push_back(CreateOperatorCodeDirect(fbb, BuiltinOperator_CUSTOM, c.secondCustomCode, 1,
                                                 BuiltinOperator_CUSTOM));

    std::vector<Offset<Tensor> > tensors;
    for (size_t i = 0; i < c.shapes.size(); ++i)
    {
        const std::string name = i == 0 ? "input" : cv::format("tensor%d", (int)i);
        tensors.push_back(CreateTensorDirect(fbb, &c.shapes[i], TensorType_FLOAT32, c.tensorBuffers[i],
                                             (int)i == c.unnamedTensor ? nullptr : name.c_str(),
                                             0, false, 0, nullptr, true));
    }

    Offset<void> builtin;
    BuiltinOptions builtinType = BuiltinOptions_NONE;
    if (c.poolOptions == 1)
    {
        builtinType = BuiltinOptions_Pool2DOptions;
        builtin = CreatePool2DOptions(fbb, Padding_SAME, c.strideW, c.strideH, c.filterW, c.filterH,
                                      ActivationFunctionType_NONE).Union();
    }
    else if (c.poolOptions == 2)
    {
        builtinType = BuiltinOptions_Conv2DOptions;
        builtin = CreateConv2DOptions(fbb, Padding_SAME, 1, 1, ActivationFunctionType_NONE).Union();
    }
    else if (c.poolOptions == 3)
    {
        builtinType = BuiltinOptions_FullyConnectedOptions;
        builtin = CreateFullyConnectedOptions(fbb, ActivationFunctionType_NONE).Union();
    }

    std::vector<Offset<Operator> > operators;
    operators.push_back(CreateOperatorDirect(fbb, c.opcodeIndex, &c.inputs, &c.outputs, builtinType, builtin,
                                             c.hasCustomOptions ? &c.customOptions : nullptr));
    if (c.secondCustomCode)
        operators.push_back(CreateOperatorDirect(fbb, 1, &c.secondInputs, &c.secondOutputs, BuiltinOptions_NONE, 0,
                                                 &c.secondCustomOptions));

    std::vector<Offset<SubGraph> > subgraphs;
    subgraphs.push_back(CreateSubGraphDirect(fbb, &tensors, &c.graphInputs, &c.graphOutputs, &operators, "main"));

    std::vector<Offset<Buffer> > buffers;
    for (size_t i = 0; i < c.buffers.size(); ++i)
        buffers.push_back(c.buffers[i].empty() ? CreateBuffer(fbb) : CreateBufferDirect(fbb, &c.buffers[i]));

    FinishModelBuffer(fbb, CreateModelDirect(fbb, 3, &codes, &subgraphs, "fixture", &buffers));
    return std::vector<char>(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
}

}  // namespace tflite_fixture

static void expectTFLiteAccepted(const tflite_fixture::Case& c)
{
    const std::vector<char> model = tflite_fixture::build(c);
    EXPECT_NO_THROW(readNetFromTFLite(model.data(), model.size()));
}

static void expectTFLiteRejected(const tflite_fixture::Case& c, const char* reason)
{
    SCOPED_TRACE(reason);
    const std::vector<char> model = tflite_fixture::build(c);
    try
    {
        (void)readNetFromTFLite(model.data(), model.size());
        FAIL() << "Invalid TFLite model was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
    }
}

TEST(Test_TFLite_Importer, OperatorOutputsAndOpcode)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(maxPool());

    Case noOutputs = maxPool();
    noOutputs.outputs = {};
    expectTFLiteRejected(noOutputs, "operator has no outputs");

    Case negativeOutput = maxPool();
    negativeOutput.outputs = {-1};
    expectTFLiteRejected(negativeOutput, "output tensor index must be non-negative");

    Case outputOutOfRange = maxPool();
    outputOutOfRange.outputs = {2};
    expectTFLiteRejected(outputOutOfRange, "output tensor index out of range");

    // A flatbuffer vector element is addressed by offset and never resolves to a null pointer,
    // so the null-tensor and null-operator-code assertions have no malformed-model witness.
    Case unnamedOutput = maxPool();
    unnamedOutput.unnamedTensor = 1;
    expectTFLiteRejected(unnamedOutput, "outputName");

    Case opcodeOutOfRange = maxPool();
    opcodeOutOfRange.opcodeIndex = 3;
    expectTFLiteRejected(opcodeOutOfRange, "opcode_index out of range");

    Case customWithoutCode = customOp(nullptr, poolParams());
    expectTFLiteRejected(customWithoutCode, "customCode");
}

TEST(Test_TFLite_Importer, OperatorTensorIndexes)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(argmaxPoolThenUnpooling());
    expectTFLiteAccepted(fullyConnectedWithoutBias());

    // The second output of the first operator is out of range and the second operator consumes it.
    Case laterOutputOutOfRange = argmaxPoolThenUnpooling();
    laterOutputOutOfRange.outputs = {1, 7};
    laterOutputOutOfRange.secondInputs = {1, 7};
    expectTFLiteRejected(laterOutputOutOfRange, "output tensor index out of range");

    Case laterOutputNegative = argmaxPool(poolParams());
    laterOutputNegative.outputs = {1, -2};
    expectTFLiteRejected(laterOutputNegative, "output tensor index must be non-negative");

    Case inputOutOfRange = maxPool();
    inputOutOfRange.inputs = {2};
    expectTFLiteRejected(inputOutOfRange, "input tensor index out of range");

    Case inputNegative = maxPool();
    inputNegative.inputs = {-2};
    expectTFLiteRejected(inputNegative, "input tensor index must be non-negative or -1");

    Case optionalInputOutOfRange = fullyConnectedWithoutBias();
    optionalInputOutOfRange.inputs = {0, 1, 3};
    expectTFLiteRejected(optionalInputOutOfRange, "input tensor index out of range");
}

TEST(Test_TFLite_Importer, SubgraphInputs)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(maxPool());

    Case inputOutOfRange = maxPool();
    inputOutOfRange.graphInputs = {2};
    expectTFLiteRejected(inputOutOfRange, "subgraph input tensor index out of range");

    Case inputNegative = maxPool();
    inputNegative.graphInputs = {-1};
    expectTFLiteRejected(inputNegative, "subgraph input tensor index must be non-negative");

    Case unnamedInput = maxPool();
    unnamedInput.unnamedTensor = 0;
    expectTFLiteRejected(unnamedInput, "inputName");
}

TEST(Test_TFLite_Importer, DequantizeInputs)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(dequantize());

    Case noInputs = dequantize();
    noInputs.inputs = {};
    expectTFLiteRejected(noInputs, "DEQUANTIZE operator requires an input");

    Case omittedInput = dequantize();
    omittedInput.inputs = {-1};
    expectTFLiteRejected(omittedInput, "DEQUANTIZE input must not be omitted");
}

TEST(Test_TFLite_Importer, PoolingOptions)
{
    using namespace tflite_fixture;

    Case noOptions = maxPool();
    noOptions.poolOptions = 0;
    expectTFLiteRejected(noOptions, "options");

    Case wrongOptions = maxPool();
    wrongOptions.poolOptions = 2;
    expectTFLiteRejected(wrongOptions, "options");

    Case zeroStrideW = maxPool();
    zeroStrideW.strideW = 0;
    expectTFLiteRejected(zeroStrideW, "stride_w must be positive");

    Case zeroStrideH = maxPool();
    zeroStrideH.strideH = 0;
    expectTFLiteRejected(zeroStrideH, "stride_h must be positive");

    Case zeroFilterW = maxPool();
    zeroFilterW.filterW = 0;
    expectTFLiteRejected(zeroFilterW, "filter_w must be positive");

    Case zeroFilterH = maxPool();
    zeroFilterH.filterH = 0;
    expectTFLiteRejected(zeroFilterH, "filter_h must be positive");
}

TEST(Test_TFLite_Importer, MaxPoolingWithArgmaxOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(argmaxPool(poolParams()));
    expectTFLiteRejected(argmaxPool(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(argmaxPool(firstBytes(poolParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(argmaxPool(poolParams(0, 2, 2, 2)), "stride_w must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 0, 2, 2)), "stride_h must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 2, 0, 2)), "filter_w must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 2, 2, 0)), "filter_h must be positive");
}

TEST(Test_TFLite_Importer, MaxUnpoolingOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(unpooling(poolParams()));
    expectTFLiteRejected(unpooling(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(unpooling(firstBytes(poolParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(unpooling(poolParams(0, 2, 2, 2)), "stride_w must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 0, 2, 2)), "stride_h must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 2, 0, 2)), "filter_w must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 2, 2, 0)), "filter_h must be positive");
}

TEST(Test_TFLite_Importer, TransposeConvolutionOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(transposeConv(transposeConvParams()));
    expectTFLiteRejected(transposeConv(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(transposeConv(firstBytes(transposeConvParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(transposeConv(transposeConvParams(0, 2)), "stride_w must be positive");
    expectTFLiteRejected(transposeConv(transposeConvParams(2, 0)), "stride_h must be positive");
}

namespace tflite_input_bounds_fixture {

using flatbuffers::FlatBufferBuilder;
using flatbuffers::Offset;
using namespace opencv_tflite;

enum OptionsKind
{
    OPT_NONE = 0,
    OPT_ADD,
    OPT_CONV2D,
    OPT_DW_CONV2D,
    OPT_RESHAPE,
    OPT_CONCAT,
    OPT_PACK,
    OPT_RESIZE_BILINEAR,
    OPT_REDUCER,
    OPT_SPLIT,
    OPT_STRIDED_SLICE,
    OPT_FULLY_CONNECTED,
    OPT_POOL2D
};

struct QuantSpec
{
    bool present = false;
    bool hasScale = true;
    std::vector<float> scale{0.5f};
    bool hasZeroPoint = true;
    std::vector<int64_t> zeroPoint{0};

    static QuantSpec valid(float s = 0.5f, int64_t zp = 0)
    {
        QuantSpec q;
        q.present = true;
        q.hasScale = true;
        q.scale = {s};
        q.hasZeroPoint = true;
        q.zeroPoint = {zp};
        return q;
    }
};

struct Spec
{
    BuiltinOperator op = BuiltinOperator_ADD;
    const char* customCode = nullptr;
    OptionsKind optionsKind = OPT_NONE;
    std::vector<int32_t> reshapeNewShape;
    bool hasCustomOptions = false;
    std::vector<uint8_t> customOptions;
    std::vector<int32_t> inputs;
    std::vector<int32_t> outputs;
    bool hasSecondOp = false;
    BuiltinOperator secondOp = BuiltinOperator_ADD;
    OptionsKind secondOptionsKind = OPT_NONE;
    std::vector<int32_t> secondInputs;
    std::vector<int32_t> secondOutputs;
    std::vector<int32_t> graphInputs;
    std::vector<int32_t> graphOutputs;
    std::vector<std::vector<int32_t> > shapes;
    std::vector<TensorType> types;
    std::vector<uint32_t> tensorBuffers;
    std::vector<std::vector<uint8_t> > buffers{std::vector<uint8_t>()};
    bool quantized = false;
    std::vector<QuantSpec> tensorQuants;
    int unnamedTensor = -1;
    int shapelessTensor = -1;
};

template <typename T>
static std::vector<uint8_t> rawBytes(const std::vector<T>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty())
        std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> floatBytes(const std::vector<float>& values)
{
    return rawBytes<float>(values);
}

static void makeBuiltinOptions(FlatBufferBuilder& fbb, OptionsKind kind,
                               const std::vector<int32_t>& reshapeNewShape,
                               int32_t packValuesCount,
                               BuiltinOptions& builtinType, Offset<void>& builtin)
{
    builtinType = BuiltinOptions_NONE;
    builtin = 0;
    switch (kind)
    {
    case OPT_ADD:
        builtinType = BuiltinOptions_AddOptions;
        builtin = CreateAddOptions(fbb, ActivationFunctionType_NONE).Union();
        break;
    case OPT_CONV2D:
        builtinType = BuiltinOptions_Conv2DOptions;
        builtin = CreateConv2DOptions(fbb, Padding_SAME, 1, 1, ActivationFunctionType_NONE).Union();
        break;
    case OPT_DW_CONV2D:
        builtinType = BuiltinOptions_DepthwiseConv2DOptions;
        builtin = CreateDepthwiseConv2DOptions(fbb, Padding_SAME, 1, 1, 1, ActivationFunctionType_NONE).Union();
        break;
    case OPT_RESHAPE:
        builtinType = BuiltinOptions_ReshapeOptions;
        builtin = CreateReshapeOptionsDirect(fbb, reshapeNewShape.empty() ? nullptr : &reshapeNewShape).Union();
        break;
    case OPT_CONCAT:
        builtinType = BuiltinOptions_ConcatenationOptions;
        builtin = CreateConcatenationOptions(fbb, 1, ActivationFunctionType_NONE).Union();
        break;
    case OPT_PACK:
        builtinType = BuiltinOptions_PackOptions;
        builtin = CreatePackOptions(fbb, packValuesCount, 0).Union();
        break;
    case OPT_RESIZE_BILINEAR:
        builtinType = BuiltinOptions_ResizeBilinearOptions;
        builtin = CreateResizeBilinearOptions(fbb, false, false).Union();
        break;
    case OPT_REDUCER:
        builtinType = BuiltinOptions_ReducerOptions;
        builtin = CreateReducerOptions(fbb, false).Union();
        break;
    case OPT_SPLIT:
        builtinType = BuiltinOptions_SplitOptions;
        builtin = CreateSplitOptions(fbb, 1).Union();
        break;
    case OPT_STRIDED_SLICE:
        builtinType = BuiltinOptions_StridedSliceOptions;
        builtin = CreateStridedSliceOptions(fbb, 0, 0, 0, 0, 0).Union();
        break;
    case OPT_FULLY_CONNECTED:
        builtinType = BuiltinOptions_FullyConnectedOptions;
        builtin = CreateFullyConnectedOptions(fbb, ActivationFunctionType_NONE).Union();
        break;
    case OPT_POOL2D:
        builtinType = BuiltinOptions_Pool2DOptions;
        builtin = CreatePool2DOptions(fbb, Padding_SAME, 2, 2, 2, 2, ActivationFunctionType_NONE).Union();
        break;
    case OPT_NONE:
    default:
        break;
    }
}

static std::vector<char> buildModel(const Spec& s)
{
    FlatBufferBuilder fbb;
    std::vector<Offset<OperatorCode> > codes;
    codes.push_back(CreateOperatorCodeDirect(fbb, static_cast<int8_t>(s.op), s.customCode, 1, s.op));
    if (s.hasSecondOp)
        codes.push_back(CreateOperatorCodeDirect(fbb, static_cast<int8_t>(s.secondOp), nullptr, 1, s.secondOp));

    std::vector<float> defaultScale{0.5f};
    std::vector<int64_t> defaultZero{0};

    std::vector<Offset<Tensor> > tensors;
    for (size_t i = 0; i < s.shapes.size(); ++i)
    {
        const std::string name = i == 0 ? "input" : cv::format("tensor%d", (int)i);
        const TensorType tt = i < s.types.size() ? s.types[i] : TensorType_FLOAT32;
        const uint32_t bufIdx = i < s.tensorBuffers.size() ? s.tensorBuffers[i] : 0u;
        Offset<QuantizationParameters> qp = 0;
        if (i < s.tensorQuants.size())
        {
            const QuantSpec& q = s.tensorQuants[i];
            if (q.present)
            {
                qp = CreateQuantizationParametersDirect(
                    fbb, nullptr, nullptr,
                    q.hasScale ? &q.scale : nullptr,
                    q.hasZeroPoint ? &q.zeroPoint : nullptr);
            }
        }
        else if (s.quantized)
        {
            qp = CreateQuantizationParametersDirect(fbb, nullptr, nullptr, &defaultScale, &defaultZero);
        }
        tensors.push_back(CreateTensorDirect(fbb,
                                             (int)i == s.shapelessTensor ? nullptr : &s.shapes[i],
                                             tt, bufIdx,
                                             (int)i == s.unnamedTensor ? nullptr : name.c_str(),
                                             qp, false, 0, nullptr, true));
    }

    Offset<void> builtin = 0;
    BuiltinOptions builtinType = BuiltinOptions_NONE;
    makeBuiltinOptions(fbb, s.optionsKind, s.reshapeNewShape,
                       static_cast<int32_t>(s.inputs.size()), builtinType, builtin);

    std::vector<Offset<Operator> > operators;
    operators.push_back(CreateOperatorDirect(fbb, 0, &s.inputs, &s.outputs, builtinType, builtin,
                                             s.hasCustomOptions ? &s.customOptions : nullptr));
    if (s.hasSecondOp)
    {
        Offset<void> secondBuiltin = 0;
        BuiltinOptions secondBuiltinType = BuiltinOptions_NONE;
        makeBuiltinOptions(fbb, s.secondOptionsKind, s.reshapeNewShape,
                           static_cast<int32_t>(s.secondInputs.size()), secondBuiltinType, secondBuiltin);
        operators.push_back(CreateOperatorDirect(fbb, 1, &s.secondInputs, &s.secondOutputs,
                                                 secondBuiltinType, secondBuiltin));
    }

    std::vector<Offset<SubGraph> > subgraphs;
    subgraphs.push_back(CreateSubGraphDirect(fbb, &tensors, &s.graphInputs, &s.graphOutputs, &operators, "main"));

    std::vector<Offset<Buffer> > buffers;
    for (size_t i = 0; i < s.buffers.size(); ++i)
        buffers.push_back(s.buffers[i].empty() ? CreateBuffer(fbb) : CreateBufferDirect(fbb, &s.buffers[i]));

    FinishModelBuffer(fbb, CreateModelDirect(fbb, 3, &codes, &subgraphs, "input_bounds", &buffers));
    return std::vector<char>(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
}

static void expectRejected(const Spec& s, const char* reason)
{
    SCOPED_TRACE(reason);
    const std::vector<char> model = buildModel(s);
    try
    {
        (void)readNetFromTFLite(model.data(), model.size());
        FAIL() << "Invalid TFLite model was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
    }
}

static Net expectAccepted(const Spec& s)
{
    const std::vector<char> model = buildModel(s);
    Net net;
    EXPECT_NO_THROW(net = readNetFromTFLite(model.data(), model.size()));
    return net;
}

static Spec makeBinaryAdd(bool int8Mode = false)
{
    Spec s;
    s.op = BuiltinOperator_ADD;
    s.optionsKind = OPT_ADD;
    s.shapes = {{1, 4}, {1, 4}, {1, 4}};
    s.types = int8Mode
        ? std::vector<TensorType>{TensorType_INT8, TensorType_INT8, TensorType_INT8}
        : std::vector<TensorType>{TensorType_FLOAT32, TensorType_FLOAT32, TensorType_FLOAT32};
    s.tensorBuffers = {0, 0, 0};
    s.inputs = {0, 1};
    s.outputs = {2};
    s.graphInputs = {0, 1};
    s.graphOutputs = {2};
    s.quantized = int8Mode;
    if (int8Mode)
        s.tensorQuants = {QuantSpec::valid(), QuantSpec::valid(), QuantSpec::valid()};
    return s;
}

static Spec makeConv(BuiltinOperator op, bool int8Mode = false, bool withBias = false)
{
    Spec s;
    s.op = op;
    s.optionsKind = (op == BuiltinOperator_CONV_2D) ? OPT_CONV2D : OPT_DW_CONV2D;
    if (withBias)
    {
        // Tensors: 0=input, 1=filter, 2=bias, 3=output
        s.shapes = {{1, 2, 2, 1}, {1, 1, 1, 1}, {1}, {1, 2, 2, 1}};
        if (int8Mode)
        {
            s.types = {TensorType_INT8, TensorType_INT8, TensorType_INT32, TensorType_INT8};
            s.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>{1}, rawBytes<int32_t>({0})};
            s.quantized = true;
            s.tensorQuants = {QuantSpec::valid(), QuantSpec::valid(), QuantSpec::valid(), QuantSpec::valid()};
        }
        else
        {
            s.types = {TensorType_FLOAT32, TensorType_FLOAT32, TensorType_FLOAT32, TensorType_FLOAT32};
            s.buffers = {std::vector<uint8_t>(), floatBytes({2.0f}), floatBytes({0.0f})};
        }
        s.tensorBuffers = {0, 1, 2, 0};
        s.inputs = {0, 1, 2};
        s.outputs = {3};
        s.graphInputs = {0};
        s.graphOutputs = {3};
        return s;
    }

    // OHWI filter [1, 1, 1, 1] works for both CONV_2D and DEPTHWISE_CONV_2D
    s.shapes = {{1, 2, 2, 1}, {1, 1, 1, 1}, {1, 2, 2, 1}};
    if (int8Mode)
    {
        s.types = {TensorType_INT8, TensorType_INT8, TensorType_INT8};
        s.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>{1}};
        s.quantized = true;
        s.tensorQuants = {QuantSpec::valid(), QuantSpec::valid(), QuantSpec::valid()};
    }
    else
    {
        s.types = {TensorType_FLOAT32, TensorType_FLOAT32, TensorType_FLOAT32};
        s.buffers = {std::vector<uint8_t>(), floatBytes({2.0f})};
    }
    s.tensorBuffers = {0, 1, 0};
    s.inputs = {0, 1, -1};
    s.outputs = {2};
    s.graphInputs = {0};
    s.graphOutputs = {2};
    return s;
}

}  // namespace tflite_input_bounds_fixture

TEST(Test_TFLite_Importer, EltwiseOmittedAndUnderArityInputs)
{
    using namespace tflite_input_bounds_fixture;

    // Benign two-input FP32 ADD control with forward verification.
    {
        Spec ok = makeBinaryAdd(false);
        Net net = expectAccepted(ok);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat a = (Mat_<float>(1, 4) << 1.0f, 2.0f, 3.0f, 4.0f);
        Mat b = (Mat_<float>(1, 4) << 10.0f, 20.0f, 30.0f, 40.0f);
        net.setInput(a, "input");
        net.setInput(b, "tensor1");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 11.0f, 22.0f, 33.0f, 44.0f);
        normAssert(ref, out);
    }

    // Primary reproducer pattern: trailing omitted optional input (-1), under-arity, and out-of-range inputs in ADD.
    {
        Spec trailingMinus1 = makeBinaryAdd(false);
        trailingMinus1.inputs = {0, 1, -1};
        expectRejected(trailingMinus1, "ADD input 2 must not be omitted");

        Spec secondMinus1 = makeBinaryAdd(false);
        secondMinus1.inputs = {0, -1};
        expectRejected(secondMinus1, "ADD input 1 must not be omitted");

        Spec firstMinus1 = makeBinaryAdd(false);
        firstMinus1.inputs = {-1, 0};
        expectRejected(firstMinus1, "ADD input 0 must not be omitted");

        Spec oneInput = makeBinaryAdd(false);
        oneInput.inputs = {0};
        expectRejected(oneInput, "ADD operator requires at least 2 input(s)");

        Spec zeroInputs = makeBinaryAdd(false);
        zeroInputs.inputs = {};
        expectRejected(zeroInputs, "ADD operator requires at least 2 input(s)");

        Spec outOfRange = makeBinaryAdd(false);
        outOfRange.inputs = {0, 99};
        expectRejected(outOfRange, "operator input tensor index out of range");

        Spec negTwo = makeBinaryAdd(false);
        negTwo.inputs = {0, -2};
        expectRejected(negTwo, "operator input tensor index must be non-negative or -1");

        // Absent AddOptions falls back to ActivationFunctionType_NONE safely.
        Spec noOpts = makeBinaryAdd(false);
        noOpts.optionsKind = OPT_NONE;
        expectAccepted(noOpts);
    }

    // Benign FP32 ADD with a constant second tensor, plus unnamed constant rejection.
    {
        Spec constAdd = makeBinaryAdd(false);
        constAdd.graphInputs = {0};
        constAdd.tensorBuffers = {0, 1, 0};
        constAdd.buffers = {std::vector<uint8_t>(), floatBytes({0.5f, 1.5f, 2.5f, 3.5f})};
        Net net = expectAccepted(constAdd);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat a = (Mat_<float>(1, 4) << 1.0f, 2.0f, 3.0f, 4.0f);
        net.setInput(a, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 1.5f, 3.5f, 5.5f, 7.5f);
        normAssert(ref, out);

        Spec unnamedConst = constAdd;
        unnamedConst.unnamedTensor = 1;
        expectRejected(unnamedConst, "tensorName");
    }

    // Unary Eltwise (NEG): valid 1-input control and negative arity / -1 cases.
    {
        Spec neg;
        neg.op = BuiltinOperator_NEG;
        neg.shapes = {{1, 4}, {1, 4}};
        neg.tensorBuffers = {0, 0};
        neg.inputs = {0};
        neg.outputs = {1};
        neg.graphInputs = {0};
        neg.graphOutputs = {1};
        expectAccepted(neg);

        Spec negEmpty = neg;
        negEmpty.inputs = {};
        expectRejected(negEmpty, "NEG operator requires at least 1 input(s)");

        Spec negOmitted = neg;
        negOmitted.inputs = {-1};
        expectRejected(negOmitted, "NEG input 0 must not be omitted");

        Spec negTrailingOmitted = neg;
        negTrailingOmitted.inputs = {0, -1};
        expectRejected(negTrailingOmitted, "NEG input 1 must not be omitted");
    }

    // INT8 ADD: valid control, omitted -1 rejection, and every scalar quantization invariant conjunct.
    {
        Spec int8Add = makeBinaryAdd(true);
        expectAccepted(int8Add);

        Spec int8Omitted = int8Add;
        int8Omitted.inputs = {0, -1};
        expectRejected(int8Omitted, "ADD input 1 must not be omitted");

        // Output tensor quantization conjuncts (tensor index 2).
        {
            Spec noQuant = int8Add;
            noQuant.tensorQuants[2].present = false;
            expectRejected(noQuant, "ADD output tensor is missing quantization parameters");

            Spec noScale = int8Add;
            noScale.tensorQuants[2].hasScale = false;
            expectRejected(noScale, "ADD output tensor is missing quantization scale");

            Spec emptyScale = int8Add;
            emptyScale.tensorQuants[2].scale.clear();
            expectRejected(emptyScale, "ADD output tensor quantization scale must have 1 element");

            Spec multiScale = int8Add;
            multiScale.tensorQuants[2].scale = {0.5f, 0.25f};
            expectRejected(multiScale, "ADD output tensor quantization scale must have 1 element");

            Spec noZero = int8Add;
            noZero.tensorQuants[2].hasZeroPoint = false;
            expectRejected(noZero, "ADD output tensor is missing quantization zero_point");

            Spec emptyZero = int8Add;
            emptyZero.tensorQuants[2].zeroPoint.clear();
            expectRejected(emptyZero, "ADD output tensor quantization zero_point must have 1 element");

            Spec multiZero = int8Add;
            multiZero.tensorQuants[2].zeroPoint = {0, 1};
            expectRejected(multiZero, "ADD output tensor quantization zero_point must have 1 element");

            Spec zeroScale = int8Add;
            zeroScale.tensorQuants[2].scale = {0.0f};
            expectRejected(zeroScale, "ADD output quantization scale must be non-zero");

            Spec overflowZero = int8Add;
            overflowZero.tensorQuants[2].zeroPoint = {std::numeric_limits<int64_t>::max()};
            expectRejected(overflowZero, "ADD output tensor quantization zero_point out of int range");
        }

        // Input tensor quantization conjuncts (tensor indices 0 and 1).
        {
            Spec noQuant = int8Add;
            noQuant.tensorQuants[1].present = false;
            expectRejected(noQuant, "ADD input tensor is missing quantization parameters");

            Spec noScale = int8Add;
            noScale.tensorQuants[0].hasScale = false;
            expectRejected(noScale, "ADD input tensor is missing quantization scale");

            Spec emptyScale = int8Add;
            emptyScale.tensorQuants[1].scale.clear();
            expectRejected(emptyScale, "ADD input tensor quantization scale must have 1 element");

            Spec multiScale = int8Add;
            multiScale.tensorQuants[1].scale = {0.5f, 0.25f};
            expectRejected(multiScale, "ADD input tensor quantization scale must have 1 element");

            Spec noZero = int8Add;
            noZero.tensorQuants[1].hasZeroPoint = false;
            expectRejected(noZero, "ADD input tensor is missing quantization zero_point");

            Spec emptyZero = int8Add;
            emptyZero.tensorQuants[1].zeroPoint.clear();
            expectRejected(emptyZero, "ADD input tensor quantization zero_point must have 1 element");

            Spec multiZero = int8Add;
            multiZero.tensorQuants[0].zeroPoint = {0, 1};
            expectRejected(multiZero, "ADD input tensor quantization zero_point must have 1 element");

            Spec underflowZero = int8Add;
            underflowZero.tensorQuants[1].zeroPoint = {std::numeric_limits<int64_t>::min()};
            expectRejected(underflowZero, "ADD input tensor quantization zero_point out of int range");
        }
    }
}

TEST(Test_TFLite_Importer, ConvAndReshapeOptionalInputs)
{
    using namespace tflite_input_bounds_fixture;

    // FP32 CONV_2D with omitted optional bias (-1) stays accepted and runs forward cleanly.
    {
        Spec conv = makeConv(BuiltinOperator_CONV_2D, false);
        Net net = expectAccepted(conv);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        normAssert(Mat(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(2.0f)), out);

        Spec omitInp = conv;
        omitInp.inputs = {-1, 1};
        expectRejected(omitInp, "CONV_2D required input 0 must not be omitted");

        Spec omitFilter = conv;
        omitFilter.inputs = {0, -1};
        expectRejected(omitFilter, "CONV_2D required input 1 must not be omitted");

        Spec underArity = conv;
        underArity.inputs = {0};
        expectRejected(underArity, "CONV_2D operator requires at least 2 input(s)");

        Spec extraOmitted = conv;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectRejected(extraOmitted, "CONV_2D input 3 must not be omitted");

        Spec non4dFilter = conv;
        non4dFilter.shapes[1] = {1, 1};
        expectRejected(non4dFilter, "convolution filter must be a non-empty 4D constant tensor");

        Spec empty4dFilter = conv;
        empty4dFilter.shapes[1] = {0, 1, 1, 1};
        expectRejected(empty4dFilter, "convolution filter must be a non-empty 4D constant tensor");

        Spec int8ConvNoBias = makeConv(BuiltinOperator_CONV_2D, true, false);
        expectRejected(int8ConvNoBias, "INT8 convolution requires a bias tensor");

        Spec int8ConvValid = makeConv(BuiltinOperator_CONV_2D, true, true);
        expectAccepted(int8ConvValid);

        Spec int8ConvNoFilterQuant = int8ConvValid;
        int8ConvNoFilterQuant.tensorQuants[1].present = false;
        expectRejected(int8ConvNoFilterQuant, "INT8 convolution filter is missing quantization parameters");

        Spec int8ConvNoFilterScale = int8ConvValid;
        int8ConvNoFilterScale.tensorQuants[1].hasScale = false;
        expectRejected(int8ConvNoFilterScale, "INT8 convolution filter is missing quantization scale");
    }

    // FP32 DEPTHWISE_CONV_2D with omitted optional bias (-1) stays accepted; required slots and INT8 quant guarded.
    {
        Spec dw = makeConv(BuiltinOperator_DEPTHWISE_CONV_2D, false);
        Net net = expectAccepted(dw);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        normAssert(Mat(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(2.0f)), out);

        Spec omitInp = dw;
        omitInp.inputs = {-1, 1};
        expectRejected(omitInp, "DEPTHWISE_CONV_2D required input 0 must not be omitted");

        Spec omitFilter = dw;
        omitFilter.inputs = {0, -1};
        expectRejected(omitFilter, "DEPTHWISE_CONV_2D required input 1 must not be omitted");

        Spec underArity = dw;
        underArity.inputs = {0};
        expectRejected(underArity, "DEPTHWISE_CONV_2D operator requires at least 2 input(s)");

        Spec extraOmitted = dw;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectRejected(extraOmitted, "DEPTHWISE_CONV_2D input 3 must not be omitted");

        Spec non4dFilter = dw;
        non4dFilter.shapes[1] = {1, 1};
        expectRejected(non4dFilter, "depthwise convolution filter must be a non-empty 4D constant tensor");

        Spec int8DwNoBias = makeConv(BuiltinOperator_DEPTHWISE_CONV_2D, true, false);
        expectRejected(int8DwNoBias, "INT8 depthwise convolution requires a bias tensor");

        Spec int8DwValid = makeConv(BuiltinOperator_DEPTHWISE_CONV_2D, true, true);
        expectAccepted(int8DwValid);

        Spec int8DwNoFilterQuant = int8DwValid;
        int8DwNoFilterQuant.tensorQuants[1].present = false;
        expectRejected(int8DwNoFilterQuant, "INT8 depthwise convolution filter is missing quantization parameters");

        Spec int8DwNoFilterScale = int8DwValid;
        int8DwNoFilterScale.tensorQuants[1].hasScale = false;
        expectRejected(int8DwNoFilterScale, "INT8 depthwise convolution filter is missing quantization scale");
    }

    // FULLY_CONNECTED: omitted optional bias (-1) runs forward cleanly; required inputs 0/1 and extra -1 guarded.
    {
        Spec fc;
        fc.op = BuiltinOperator_FULLY_CONNECTED;
        fc.optionsKind = OPT_FULLY_CONNECTED;
        fc.shapes = {{1, 2}, {2, 2}, {1, 2}};
        fc.tensorBuffers = {0, 1, 0};
        fc.buffers = {std::vector<uint8_t>(), floatBytes({1.0f, 0.0f, 0.0f, 2.0f})};
        fc.inputs = {0, 1, -1};
        fc.outputs = {2};
        fc.graphInputs = {0};
        fc.graphOutputs = {2};
        Net net = expectAccepted(fc);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp = (Mat_<float>(1, 2) << 3.0f, 4.0f);
        net.setInput(inp, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 2) << 3.0f, 8.0f);
        normAssert(ref, out);

        Spec omitInp = fc;
        omitInp.inputs = {-1, 1};
        expectRejected(omitInp, "FULLY_CONNECTED required input 0 must not be omitted");

        Spec omitWeights = fc;
        omitWeights.inputs = {0, -1};
        expectRejected(omitWeights, "FULLY_CONNECTED required input 1 must not be omitted");

        Spec underArity = fc;
        underArity.inputs = {0};
        expectRejected(underArity, "FULLY_CONNECTED operator requires at least 2 input(s)");

        Spec extraOmitted = fc;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectRejected(extraOmitted, "FULLY_CONNECTED input 3 must not be omitted");
    }

    // Convolution2DTransposeBias: required inputs 0/1, extra -1, and 4D filter guarded.
    {
        Spec deconv;
        deconv.op = BuiltinOperator_CUSTOM;
        deconv.customCode = "Convolution2DTransposeBias";
        deconv.hasCustomOptions = true;
        deconv.customOptions = tflite_fixture::transposeConvParams();
        deconv.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1}, {1, 4, 4, 1}};
        deconv.tensorBuffers = {0, 1, 2, 0};
        deconv.buffers = {std::vector<uint8_t>(),
                          std::vector<uint8_t>(4 * sizeof(float), 0),
                          std::vector<uint8_t>(sizeof(float), 0)};
        deconv.inputs = {0, 1, 2};
        deconv.outputs = {3};
        deconv.graphInputs = {0};
        deconv.graphOutputs = {3};

        Spec omitInp = deconv;
        omitInp.inputs = {-1, 1, 2};
        expectRejected(omitInp, "Convolution2DTransposeBias required input 0 must not be omitted");

        Spec omitFilter = deconv;
        omitFilter.inputs = {0, -1, 2};
        expectRejected(omitFilter, "Convolution2DTransposeBias required input 1 must not be omitted");

        Spec underArity = deconv;
        underArity.inputs = {0};
        expectRejected(underArity, "Convolution2DTransposeBias operator requires at least 2 input(s)");

        Spec extraOmitted = deconv;
        extraOmitted.inputs = {0, 1, 2, -1};
        expectRejected(extraOmitted, "Convolution2DTransposeBias input 3 must not be omitted");

        Spec non4dFilter = deconv;
        non4dFilter.shapes[1] = {2, 2};
        expectRejected(non4dFilter, "deconvolution filter must be a non-empty 4D constant tensor");
    }

    // RESHAPE: omitted optional shape tensor (-1) falls back to ReshapeOptions; input 0 and options guarded.
    {
        Spec reshape;
        reshape.op = BuiltinOperator_RESHAPE;
        reshape.optionsKind = OPT_RESHAPE;
        reshape.reshapeNewShape = {1, 4};
        reshape.shapes = {{1, 2, 2}, {1, 4}};
        reshape.tensorBuffers = {0, 0};
        reshape.inputs = {0, -1};
        reshape.outputs = {1};
        reshape.graphInputs = {0};
        reshape.graphOutputs = {1};
        Net net = expectAccepted(reshape);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        EXPECT_EQ(shape(out), MatShape({1, 4}));

        Spec omitInp = reshape;
        omitInp.inputs = {-1};
        expectRejected(omitInp, "RESHAPE required input 0 must not be omitted");

        Spec zeroInps = reshape;
        zeroInps.inputs = {};
        expectRejected(zeroInps, "RESHAPE operator requires at least 1 input(s)");

        Spec extraOmitted = reshape;
        extraOmitted.inputs = {0, -1, -1};
        expectRejected(extraOmitted, "RESHAPE input 2 must not be omitted");

        Spec missingOpts = reshape;
        missingOpts.optionsKind = OPT_NONE;
        expectRejected(missingOpts, "options");

        Spec missingNewShape = reshape;
        missingNewShape.reshapeNewShape.clear();
        expectRejected(missingNewShape, "options->new_shape()");
    }
}

TEST(Test_TFLite_Importer, SiblingOperatorsInputBounds)
{
    using namespace tflite_input_bounds_fixture;

    // CONCATENATION: valid 2-input control, omitted -1, empty inputs, and unnamed const tensor.
    {
        Spec concat;
        concat.op = BuiltinOperator_CONCATENATION;
        concat.optionsKind = OPT_CONCAT;
        concat.shapes = {{1, 2}, {1, 2}, {1, 4}};
        concat.tensorBuffers = {0, 1, 0};
        concat.buffers = {std::vector<uint8_t>(), floatBytes({1.0f, 2.0f})};
        concat.inputs = {0, 1};
        concat.outputs = {2};
        concat.graphInputs = {0};
        concat.graphOutputs = {2};
        expectAccepted(concat);

        Spec omitSecond = concat;
        omitSecond.inputs = {0, -1};
        expectRejected(omitSecond, "CONCATENATION input 1 must not be omitted");

        Spec omitFirst = concat;
        omitFirst.inputs = {-1, 0};
        expectRejected(omitFirst, "CONCATENATION input 0 must not be omitted");

        Spec empty = concat;
        empty.inputs = {};
        expectRejected(empty, "CONCATENATION operator requires at least 1 input(s)");

        Spec unnamed = concat;
        unnamed.unnamedTensor = 1;
        expectRejected(unnamed, "tensorName");
    }

    // PACK: valid control, omitted -1, empty inputs, unnamed input tensor, and shapeless input tensor.
    {
        Spec pack;
        pack.op = BuiltinOperator_PACK;
        pack.optionsKind = OPT_PACK;
        pack.shapes = {{1, 2}, {1, 2}, {2, 1, 2}};
        pack.tensorBuffers = {0, 0, 0};
        pack.inputs = {0, 1};
        pack.outputs = {2};
        pack.graphInputs = {0, 1};
        pack.graphOutputs = {2};
        expectAccepted(pack);

        Spec unnamed = pack;
        unnamed.unnamedTensor = 1;
        unnamed.graphInputs = {0};
        expectRejected(unnamed, "inpName");

        Spec shapeless = pack;
        shapeless.shapelessTensor = 1;
        shapeless.graphInputs = {0};
        expectRejected(shapeless, "inpShape");

        Spec omitSecond = pack;
        omitSecond.inputs = {0, -1};
        expectRejected(omitSecond, "PACK input 1 must not be omitted");

        Spec omitFirst = pack;
        omitFirst.inputs = {-1, 0};
        expectRejected(omitFirst, "PACK input 0 must not be omitted");

        Spec empty = pack;
        empty.inputs = {};
        expectRejected(empty, "PACK operator requires at least 1 input(s)");
    }

    // PAD, RESIZE_BILINEAR, TRANSPOSE, MEAN (parseReduce), SPLIT, PRELU: 2 required inputs, no -1.
    auto checkBinaryOp = [](BuiltinOperator op, OptionsKind optKind, const char* opName) {
        Spec s;
        s.op = op;
        s.optionsKind = optKind;
        s.shapes = {{1, 2, 2, 1}, {2}, {1, 2, 2, 1}};
        s.types = {TensorType_FLOAT32, TensorType_INT32, TensorType_FLOAT32};
        s.tensorBuffers = {0, 0, 0};
        s.outputs = {2};
        s.graphInputs = {0};
        s.graphOutputs = {2};

        s.inputs = {0, -1};
        expectRejected(s, cv::format("%s input 1 must not be omitted", opName).c_str());
        s.inputs = {-1, 1};
        expectRejected(s, cv::format("%s input 0 must not be omitted", opName).c_str());
        s.inputs = {0};
        expectRejected(s, cv::format("%s operator requires at least 2 input(s)", opName).c_str());
    };
    checkBinaryOp(BuiltinOperator_PAD, OPT_NONE, "PAD");
    checkBinaryOp(BuiltinOperator_RESIZE_BILINEAR, OPT_RESIZE_BILINEAR, "RESIZE_BILINEAR");
    checkBinaryOp(BuiltinOperator_TRANSPOSE, OPT_NONE, "TRANSPOSE");
    checkBinaryOp(BuiltinOperator_MEAN, OPT_REDUCER, "MEAN");
    checkBinaryOp(BuiltinOperator_SPLIT, OPT_SPLIT, "SPLIT");
    checkBinaryOp(BuiltinOperator_PRELU, OPT_NONE, "PRELU");

    // STRIDED_SLICE: 4 required inputs, no -1.
    {
        Spec ss;
        ss.op = BuiltinOperator_STRIDED_SLICE;
        ss.optionsKind = OPT_STRIDED_SLICE;
        ss.shapes = {{1, 4}, {2}, {2}, {2}, {1, 4}};
        ss.tensorBuffers = {0, 0, 0, 0, 0};
        ss.outputs = {4};
        ss.graphInputs = {0};
        ss.graphOutputs = {4};

        ss.inputs = {0, 1, 2, -1};
        expectRejected(ss, "STRIDED_SLICE input 3 must not be omitted");
        ss.inputs = {-1, 1, 2, 3};
        expectRejected(ss, "STRIDED_SLICE input 0 must not be omitted");
        ss.inputs = {0, 1, 2};
        expectRejected(ss, "STRIDED_SLICE operator requires at least 4 input(s)");
    }

    // TFLite_Detection_PostProcess: 3 required inputs, no -1.
    {
        Spec det;
        det.op = BuiltinOperator_CUSTOM;
        det.customCode = "TFLite_Detection_PostProcess";
        det.shapes = {{1, 1, 4}, {1, 1, 2}, {1, 4}, {1, 1, 4}};
        det.tensorBuffers = {0, 0, 0, 0};
        det.outputs = {3};
        det.graphInputs = {0, 1};
        det.graphOutputs = {3};

        det.inputs = {0, -1, 2};
        expectRejected(det, "TFLite_Detection_PostProcess input 1 must not be omitted");
        det.inputs = {0, 1};
        expectRejected(det, "TFLite_Detection_PostProcess operator requires at least 3 input(s)");
    }

    // Unary / pooling / activation / quant operators: reject empty or -1 inputs.
    auto checkUnaryOp = [](BuiltinOperator op, OptionsKind optKind, const char* customCode,
                           const char* opName, bool int8Mode = false) {
        Spec s;
        s.op = op;
        s.customCode = customCode;
        s.optionsKind = optKind;
        s.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}};
        if (int8Mode)
        {
            s.types = {TensorType_INT8, TensorType_INT8};
            s.quantized = true;
        }
        s.tensorBuffers = {0, 0};
        s.outputs = {1};
        s.graphInputs = {0};
        s.graphOutputs = {1};
        if (customCode)
        {
            s.hasCustomOptions = true;
            s.customOptions = tflite_fixture::poolParams();
        }

        s.inputs = {-1};
        expectRejected(s, cv::format("%s input 0 must not be omitted", opName).c_str());
        s.inputs = {};
        expectRejected(s, cv::format("%s operator requires at least 1 input(s)", opName).c_str());
    };
    checkUnaryOp(BuiltinOperator_MAX_POOL_2D, OPT_POOL2D, nullptr, "MAX_POOL_2D");
    checkUnaryOp(BuiltinOperator_CUSTOM, OPT_NONE, "MaxPoolingWithArgmax2D", "MaxPoolingWithArgmax2D");
    checkUnaryOp(BuiltinOperator_QUANTIZE, OPT_NONE, nullptr, "QUANTIZE");
    checkUnaryOp(BuiltinOperator_SOFTMAX, OPT_NONE, nullptr, "SOFTMAX");
    checkUnaryOp(BuiltinOperator_SOFTMAX, OPT_NONE, nullptr, "SOFTMAX", true);
    checkUnaryOp(BuiltinOperator_CAST, OPT_NONE, nullptr, "CAST");
    checkUnaryOp(BuiltinOperator_RELU, OPT_NONE, nullptr, "RELU");

    // MaxUnpooling2D: 2 required inputs, no -1.
    {
        Spec unpool;
        unpool.op = BuiltinOperator_CUSTOM;
        unpool.customCode = "MaxUnpooling2D";
        unpool.hasCustomOptions = true;
        unpool.customOptions = tflite_fixture::poolParams();
        unpool.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}};
        unpool.tensorBuffers = {0, 0, 0};
        unpool.outputs = {2};
        unpool.graphInputs = {0, 1};
        unpool.graphOutputs = {2};
        unpool.inputs = {0, -1};
        expectRejected(unpool, "MaxUnpooling2D input 1 must not be omitted");
        unpool.inputs = {0};
        expectRejected(unpool, "MaxUnpooling2D operator requires at least 2 input(s)");
    }

    // DEQUANTIZE: reject trailing omitted input (-1) on both empty-buffer and constant-buffer fast paths.
    {
        Spec deqEmpty;
        deqEmpty.op = BuiltinOperator_DEQUANTIZE;
        deqEmpty.shapes = {{1, 4}, {1, 4}};
        deqEmpty.tensorBuffers = {0, 0};
        deqEmpty.inputs = {0, -1};
        deqEmpty.outputs = {1};
        deqEmpty.graphInputs = {0};
        deqEmpty.graphOutputs = {1};
        expectRejected(deqEmpty, "DEQUANTIZE input 1 must not be omitted");

        // Constant FP16 tensor [1.0, 2.0, 3.0, 4.0] converted on the populateNet fast path, then added to graph input.
        Spec deqConst;
        deqConst.op = BuiltinOperator_DEQUANTIZE;
        deqConst.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}};
        deqConst.types = {TensorType_FLOAT32, TensorType_FLOAT16, TensorType_FLOAT32, TensorType_FLOAT32};
        deqConst.tensorBuffers = {0, 1, 0, 0};
        deqConst.buffers = {std::vector<uint8_t>(), rawBytes<uint16_t>({0x3c00, 0x4000, 0x4200, 0x4400})};
        deqConst.inputs = {1};
        deqConst.outputs = {2};
        deqConst.hasSecondOp = true;
        deqConst.secondOp = BuiltinOperator_ADD;
        deqConst.secondOptionsKind = OPT_ADD;
        deqConst.secondInputs = {0, 2};
        deqConst.secondOutputs = {3};
        deqConst.graphInputs = {0};
        deqConst.graphOutputs = {3};

        Net net = expectAccepted(deqConst);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp = (Mat_<float>(1, 4) << 10.0f, 20.0f, 30.0f, 40.0f);
        net.setInput(inp, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 11.0f, 22.0f, 33.0f, 44.0f);
        normAssert(ref, out);

        // Same non-empty constant buffer with trailing -1 must be rejected before the early-continue fast path.
        Spec deqConstTrailingMinus1 = deqConst;
        deqConstTrailingMinus1.inputs = {1, -1};
        expectRejected(deqConstTrailingMinus1, "DEQUANTIZE input 1 must not be omitted");
    }
}

TEST(Test_TFLite_Importer, OptionalSlotIndexBounds)
{
    using namespace tflite_input_bounds_fixture;
    const char* outOfRange = "input tensor index out of range";

    // CONV_2D and DEPTHWISE_CONV_2D: -1 in the bias slot stays accepted, while a non-negative
    // bias index and any trailing index must be valid tensor indexes.
    const BuiltinOperator convOps[] = {BuiltinOperator_CONV_2D, BuiltinOperator_DEPTHWISE_CONV_2D};
    for (BuiltinOperator convOp : convOps)
    {
        SCOPED_TRACE(EnumNameBuiltinOperator(convOp));
        Spec conv = makeConv(convOp, false);
        expectAccepted(conv);
        const int32_t numTensors = static_cast<int32_t>(conv.shapes.size());

        Spec bias = conv;
        bias.inputs = {0, 1, numTensors};
        expectRejected(bias, outOfRange);
        bias.inputs = {0, 1, std::numeric_limits<int32_t>::max()};
        expectRejected(bias, outOfRange);

        Spec trailing = conv;
        trailing.inputs = {0, 1, -1, numTensors};
        expectRejected(trailing, outOfRange);
    }

    // FULLY_CONNECTED: same policy for the optional bias slot.
    {
        Spec fc;
        fc.op = BuiltinOperator_FULLY_CONNECTED;
        fc.optionsKind = OPT_FULLY_CONNECTED;
        fc.shapes = {{1, 2}, {2, 2}, {1, 2}};
        fc.tensorBuffers = {0, 1, 0};
        fc.buffers = {std::vector<uint8_t>(), floatBytes({1.0f, 0.0f, 0.0f, 2.0f})};
        fc.inputs = {0, 1, -1};
        fc.outputs = {2};
        fc.graphInputs = {0};
        fc.graphOutputs = {2};
        expectAccepted(fc);

        Spec bias = fc;
        bias.inputs = {0, 1, 3};
        expectRejected(bias, outOfRange);

        Spec trailing = fc;
        trailing.inputs = {0, 1, -1, 3};
        expectRejected(trailing, outOfRange);
    }

    // Convolution2DTransposeBias: same policy for the optional bias slot.
    {
        Spec deconv;
        deconv.op = BuiltinOperator_CUSTOM;
        deconv.customCode = "Convolution2DTransposeBias";
        deconv.hasCustomOptions = true;
        deconv.customOptions = tflite_fixture::transposeConvParams();
        deconv.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1}, {1, 4, 4, 1}};
        deconv.tensorBuffers = {0, 1, 2, 0};
        deconv.buffers = {std::vector<uint8_t>(),
                          std::vector<uint8_t>(4 * sizeof(float), 0),
                          std::vector<uint8_t>(sizeof(float), 0)};
        deconv.inputs = {0, 1, 2};
        deconv.outputs = {3};
        deconv.graphInputs = {0};
        deconv.graphOutputs = {3};
        expectAccepted(deconv);

        Spec bias = deconv;
        bias.inputs = {0, 1, 4};
        expectRejected(bias, outOfRange);

        Spec trailing = deconv;
        trailing.inputs = {0, 1, 2, 4};
        expectRejected(trailing, outOfRange);
    }

    // RESHAPE: the optional shape tensor may be -1 or a valid constant tensor, never out of range.
    {
        Spec reshape;
        reshape.op = BuiltinOperator_RESHAPE;
        reshape.optionsKind = OPT_RESHAPE;
        reshape.reshapeNewShape = {1, 4};
        reshape.shapes = {{1, 2, 2}, {2}, {1, 4}};
        reshape.types = {TensorType_FLOAT32, TensorType_INT32, TensorType_FLOAT32};
        reshape.tensorBuffers = {0, 1, 0};
        reshape.buffers = {std::vector<uint8_t>(), rawBytes<int32_t>({1, 4})};
        reshape.outputs = {2};
        reshape.graphInputs = {0};
        reshape.graphOutputs = {2};

        reshape.inputs = {0, -1};
        expectAccepted(reshape);

        reshape.inputs = {0, 1};
        Net net = expectAccepted(reshape);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        net.setInput(Mat(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f)), "input");
        EXPECT_EQ(shape(net.forward()), MatShape({1, 4}));

        Spec shapeIdx = reshape;
        shapeIdx.inputs = {0, 3};
        expectRejected(shapeIdx, outOfRange);

        Spec trailing = reshape;
        trailing.inputs = {0, -1, 3};
        expectRejected(trailing, outOfRange);
    }
}

TEST(Test_TFLite_Importer, FixedArityPerOperator)
{
    using namespace tflite_input_bounds_fixture;

    // Every dispatched operator with its minimum number of inputs. An input list one entry
    // short must be rejected before the operator parser reads past the end of it.
    struct Arity
    {
        BuiltinOperator op;
        const char* customCode;
        int minInputs;
    };
    const Arity operators[] = {
        {BuiltinOperator_CONV_2D, nullptr, 2},
        {BuiltinOperator_DEPTHWISE_CONV_2D, nullptr, 2},
        {BuiltinOperator_FULLY_CONNECTED, nullptr, 2},
        {BuiltinOperator_CUSTOM, "Convolution2DTransposeBias", 2},
        {BuiltinOperator_ADD, nullptr, 2},
        {BuiltinOperator_MUL, nullptr, 2},
        {BuiltinOperator_SUB, nullptr, 2},
        {BuiltinOperator_DIV, nullptr, 2},
        {BuiltinOperator_SQUARED_DIFFERENCE, nullptr, 2},
        {BuiltinOperator_MAXIMUM, nullptr, 2},
        {BuiltinOperator_MINIMUM, nullptr, 2},
        {BuiltinOperator_PAD, nullptr, 2},
        {BuiltinOperator_CUSTOM, "MaxUnpooling2D", 2},
        {BuiltinOperator_RESIZE_BILINEAR, nullptr, 2},
        {BuiltinOperator_RESIZE_NEAREST_NEIGHBOR, nullptr, 2},
        {BuiltinOperator_TRANSPOSE, nullptr, 2},
        {BuiltinOperator_REDUCE_MAX, nullptr, 2},
        {BuiltinOperator_MEAN, nullptr, 2},
        {BuiltinOperator_SUM, nullptr, 2},
        {BuiltinOperator_SPLIT, nullptr, 2},
        {BuiltinOperator_PRELU, nullptr, 2},
        {BuiltinOperator_CUSTOM, "TFLite_Detection_PostProcess", 3},
        {BuiltinOperator_STRIDED_SLICE, nullptr, 4},
        {BuiltinOperator_RESHAPE, nullptr, 1},
        {BuiltinOperator_SQRT, nullptr, 1},
        {BuiltinOperator_RSQRT, nullptr, 1},
        {BuiltinOperator_NEG, nullptr, 1},
        {BuiltinOperator_RELU, nullptr, 1},
        {BuiltinOperator_HARD_SWISH, nullptr, 1},
        {BuiltinOperator_LOGISTIC, nullptr, 1},
        {BuiltinOperator_LEAKY_RELU, nullptr, 1},
        {BuiltinOperator_MAX_POOL_2D, nullptr, 1},
        {BuiltinOperator_AVERAGE_POOL_2D, nullptr, 1},
        {BuiltinOperator_CUSTOM, "MaxPoolingWithArgmax2D", 1},
        {BuiltinOperator_CONCATENATION, nullptr, 1},
        {BuiltinOperator_PACK, nullptr, 1},
        {BuiltinOperator_QUANTIZE, nullptr, 1},
        {BuiltinOperator_DEQUANTIZE, nullptr, 1},
        {BuiltinOperator_SOFTMAX, nullptr, 1},
        {BuiltinOperator_CAST, nullptr, 1},
    };
    for (const Arity& a : operators)
    {
        const std::string name = a.customCode ? a.customCode : EnumNameBuiltinOperator(a.op);
        SCOPED_TRACE(name);
        Spec s;
        s.op = a.op;
        s.customCode = a.customCode;
        s.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}, {1, 4}};
        s.tensorBuffers = {0, 0, 0, 0, 0};
        for (int i = 0; i < a.minInputs - 1; ++i)
            s.inputs.push_back(i);
        s.outputs = {4};
        s.graphInputs = {0};
        s.graphOutputs = {4};
        const std::string reason = a.op == BuiltinOperator_DEQUANTIZE
            ? std::string("DEQUANTIZE operator requires an input")
            : cv::format("%s operator requires at least %d input(s)", name.c_str(), a.minInputs);
        expectRejected(s, reason.c_str());
    }

    // Operators without an importer in this branch are rejected cleanly whatever their arity.
    const BuiltinOperator unsupported[] = {BuiltinOperator_SLICE, BuiltinOperator_TOPK_V2,
                                           BuiltinOperator_SELECT};
    for (BuiltinOperator op : unsupported)
    {
        SCOPED_TRACE(EnumNameBuiltinOperator(op));
        Spec s;
        s.op = op;
        s.shapes = {{1, 4}, {1, 4}};
        s.tensorBuffers = {0, 0};
        s.inputs = {0};
        s.outputs = {1};
        s.graphInputs = {0};
        s.graphOutputs = {1};
        expectRejected(s, EnumNameBuiltinOperator(op));
    }
}

}}  // namespace

#endif  // OPENCV_TEST_DNN_TFLITE
