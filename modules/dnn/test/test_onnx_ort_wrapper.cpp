// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "npy_blob.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_ONNXRUNTIME

static std::string _tf(const std::string& filename, bool required = true)
{
    return findDataFile(std::string("dnn/onnx/") + filename, required);
}

static cv::dnn::Net readNetFromONNX_ORT(const std::string& onnxModelPath)
{
    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnxModelPath, cv::dnn::ENGINE_ORT);
    EXPECT_FALSE(net.empty());
    return net;
}

TEST(Test_ONNX_ORT_Wrapper, SingleInputSingleOutput)
{
    const std::string basename = "convolution";
    const std::string onnxmodel = _tf("models/" + basename + ".onnx", true);

    cv::Mat input = blobFromNPY(_tf("data/input_" + basename + ".npy"));
    cv::Mat ref = blobFromNPY(_tf("data/output_" + basename + ".npy"));

    cv::dnn::Net net = readNetFromONNX_ORT(onnxmodel);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    net.setInput(input);
    cv::Mat out = net.forward();

    normAssert(ref, out, "ORT 1in/1out convolution", 1e-5, 1e-4);
}

TEST(Test_ONNX_ORT_Wrapper, MultipleInputSingleOutput)
{
    const std::string basename = "min";
    const std::string onnxmodel = _tf("models/" + basename + ".onnx", true);

    cv::Mat inp0 = blobFromNPY(_tf("data/input_" + basename + "_0.npy"));
    cv::Mat inp1 = blobFromNPY(_tf("data/input_" + basename + "_1.npy"));
    cv::Mat ref = blobFromNPY(_tf("data/output_" + basename + ".npy"));

    cv::dnn::Net net = readNetFromONNX_ORT(onnxmodel);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    net.setInput(inp0, "0");
    net.setInput(inp1, "1");
    cv::Mat out = net.forward();

    normAssert(ref, out, "ORT 2in/1out min", 1e-5, 1e-4);
}

TEST(Test_ONNX_ORT_Wrapper, SingleInputMultipleOutput)
{
    const std::string basename = "top_k";
    const std::string onnxmodel = _tf("models/" + basename + ".onnx", true);

    cv::Mat input = cv::dnn::readTensorFromONNX(_tf("data/input_" + basename + ".pb"));
    cv::Mat ref_val = cv::dnn::readTensorFromONNX(_tf("data/output_" + basename + "_0.pb"));
    cv::Mat ref_ind = cv::dnn::readTensorFromONNX(_tf("data/output_" + basename + "_1.pb"));

    cv::dnn::Net net = readNetFromONNX_ORT(onnxmodel);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    net.setInput(input);
    std::vector<cv::Mat> outputs;
    net.forward(outputs, std::vector<std::string>{"values", "indices"});
    ASSERT_EQ(outputs.size(), 2u);

    normAssert(ref_val, outputs[0], "ORT top_k values", 1e-5, 1e-4);
    normAssert(ref_ind, outputs[1], "ORT top_k indices", 0.0, 0.0);
}

// Covers the ORT wrapper's multi-output path: four named detection tensors per graph.
static void runSSDDetectorORT(const std::string& model)
{
    cv::Mat img = imread(findDataFile("dnn/street.png"));
    ASSERT_FALSE(img.empty());
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, rgb, cv::Size(300, 300));
    if (!rgb.isContinuous()) rgb = rgb.clone();
    int s[] = {1, 300, 300, 3};
    cv::Mat blob(4, s, CV_8U, rgb.data);

    cv::dnn::Net net = readNetFromONNX_ORT(_tf("models/" + model));
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    net.setInput(blob);

    std::vector<cv::Mat> outs;
    net.forward(outs, std::vector<std::string>{
        "detection_boxes:0", "detection_scores:0", "detection_classes:0", "num_detections:0"});
    ASSERT_EQ(outs.size(), 4u);
    int nd = static_cast<int>(outs[3].ptr<float>()[0]);
    EXPECT_GE(nd, 1);
}

TEST(Test_ONNX_ORT_Wrapper, SSD_MobileNet_v1)
{
    runSSDDetectorORT("ssd_mobilenet_v1_coco.onnx");
}

TEST(Test_ONNX_ORT_Wrapper, SSD_MobileNet_v2)
{
    runSSDDetectorORT("ssd_mobilenet_v2_coco_2018_03_29.onnx");
}

TEST(Test_ONNX_ORT_Wrapper, SSD_Inception_v2)
{
    runSSDDetectorORT("ssd_inception_v2_coco_2017_11_17.onnx");
}

#ifdef __APPLE__
// CoreML execution provider: the GPU for the OpenCL targets, the Neural Engine for NPU.
typedef testing::TestWithParam<int> Test_ONNX_ORT_Wrapper_CoreML;

TEST_P(Test_ONNX_ORT_Wrapper_CoreML, convolution)
{
    const int target = GetParam();
    const std::string basename = "convolution";
    cv::Mat input = blobFromNPY(_tf("data/input_" + basename + ".npy"));
    cv::Mat ref = blobFromNPY(_tf("data/output_" + basename + ".npy"));

    cv::dnn::Net net = readNetFromONNX_ORT(_tf("models/" + basename + ".onnx"));
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(target);
    net.setInput(input);
    cv::Mat out = net.forward();

    const bool fp16 = target != cv::dnn::DNN_TARGET_OPENCL;
    normAssert(ref, out, "ORT CoreML convolution", fp16 ? 4e-3 : 1e-5, fp16 ? 2e-2 : 1e-4);
}

TEST_P(Test_ONNX_ORT_Wrapper_CoreML, SSD_MobileNet_v1)
{
    applyTestTag(CV_TEST_TAG_MEMORY_512MB);
    cv::Mat img = imread(findDataFile("dnn/street.png"));
    ASSERT_FALSE(img.empty());
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, rgb, cv::Size(300, 300));
    int s[] = {1, 300, 300, 3};
    cv::Mat blob(4, s, CV_8U, rgb.data);
    const std::vector<std::string> names{
        "detection_boxes:0", "detection_scores:0", "detection_classes:0", "num_detections:0"};

    cv::dnn::Net ref = readNetFromONNX_ORT(_tf("models/ssd_mobilenet_v1_coco.onnx"));
    ref.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    ref.setInput(blob);
    std::vector<cv::Mat> refOuts;
    ref.forward(refOuts, names);

    cv::dnn::Net net = readNetFromONNX_ORT(_tf("models/ssd_mobilenet_v1_coco.onnx"));
    net.setPreferableTarget(GetParam());
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, names);
    ASSERT_EQ(outs.size(), 4u);
    ASSERT_EQ(refOuts[3].ptr<float>()[0], outs[3].ptr<float>()[0]);
    normAssert(refOuts[1], outs[1], "scores", 1e-2, 5e-2);
}

INSTANTIATE_TEST_CASE_P(/**/, Test_ONNX_ORT_Wrapper_CoreML, testing::Values(
    (int)cv::dnn::DNN_TARGET_OPENCL, (int)cv::dnn::DNN_TARGET_OPENCL_FP16, (int)cv::dnn::DNN_TARGET_NPU));
#endif  // __APPLE__

#else  // HAVE_ONNXRUNTIME

TEST(Test_ONNX_ORT_Wrapper, DISABLED_NoONNXRuntime) {}

#endif

}} // namespace
