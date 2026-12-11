/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/core/parallel/parallel_backend.hpp>
#include "npy_blob.hpp"
#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/all_layers.hpp>
#include <opencv2/dnn/layer.details.hpp>  // CV_DNN_REGISTER_LAYER_CLASS

#ifdef HAVE_INF_ENGINE
#include <thread>
#endif

namespace opencv_test { namespace {

template<typename TString>
static String _tf(TString filename)
{
    String basetestdir = getOpenCVExtraDir();
    size_t len = basetestdir.size();
    if(len > 0 && basetestdir[len-1] != '/' && basetestdir[len-1] != '\\')
        return (basetestdir + "/dnn/layers") + filename;
    return (basetestdir + "dnn/layers/") + filename;
}

#if GTEST_HAS_DEATH_TEST
class NonZeroGroupingBackend CV_FINAL : public cv::parallel::ParallelForAPI
{
public:
    NonZeroGroupingBackend() : calls(0) {}

    void parallel_for(int tasks, FN_parallel_for_body_cb_t callback, void* data) CV_OVERRIDE
    {
        const int firstEnd = calls++ == 0 ? std::min(2, tasks) : 1;
        callback(0, firstEnd, data);
        for (int stripe = firstEnd; stripe < tasks; ++stripe)
            callback(stripe, stripe + 1, data);
    }

    int getThreadNum() const CV_OVERRIDE { return 0; }
    int getNumThreads() const CV_OVERRIDE { return 4; }
    int setNumThreads(int) CV_OVERRIDE { return 4; }
    const char* getName() const CV_OVERRIDE { return "NonZeroGrouping"; }

    int calls;
};
#endif

TEST(Layer_NonZeroDeathTest, partition_independence)
{
#if GTEST_HAS_DEATH_TEST
    // Re-execution needs GTest's saved working directory. Fork-only execution is
    // unsafe when the test process already has threads (for example, on macOS).
    const bool canReexec = ::testing::UnitTest::GetInstance()->original_working_dir()[0] != '\0';
    if (!canReexec)
        throw SkipTestException("NonZero partition test requires GTest subprocess support");
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    // Keep the process-global backend override in the child, including on assertion failure.
    EXPECT_EXIT(([] {
        Mat input(4, 8, CV_32F, Scalar(1));
        LayerParams params;
        Ptr<Layer> layer = NonZeroLayer::create(params);
        std::vector<Mat> inputs{input}, internals;
        std::vector<Mat> outputs{Mat(2, (int)input.total(), CV_64S, Scalar(-999))};
        auto backend = std::make_shared<NonZeroGroupingBackend>();
        cv::parallel::setParallelForBackend(backend, false);
        cv::setNumThreads(4);
        layer->forward(inputs, outputs, internals);

        ASSERT_EQ(2, backend->calls);
        ASSERT_EQ((size_t)1, outputs.size());
        ASSERT_EQ(2, outputs[0].dims);
        ASSERT_EQ(input.dims, outputs[0].rows);
        ASSERT_EQ((int)input.total(), outputs[0].cols);
        ASSERT_EQ(CV_64SC1, outputs[0].type());
        for (int i = 0; i < (int)input.total(); ++i)
        {
            EXPECT_EQ(i / input.cols, outputs[0].ptr<int64>(0)[i]) << "column " << i;
            EXPECT_EQ(i % input.cols, outputs[0].ptr<int64>(1)[i]) << "column " << i;
        }
        std::exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
    }()), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
#else
    throw SkipTestException("NonZero partition test requires Google Test process isolation");
#endif
}

void testReshape(const MatShape& inputShape, const MatShape& targetShape,
                 int axis = 0, int num_axes = -1,
                 MatShape mask = MatShape())
{
    LayerParams params;
    params.set("axis", axis);
    params.set("num_axes", num_axes);
    if (!mask.empty())
    {
        params.set("dim", DictValue::arrayInt<int*>(&mask[0], mask.size()));
    }

    Mat inp(inputShape.size(), &inputShape[0], CV_32F);
    std::vector<Mat> inpVec(1, inp);
    std::vector<Mat> outVec, intVec;

    Ptr<Layer> rl = LayerFactory::createLayerInstance("Reshape", params);
    runLayer(rl, inpVec, outVec);

    Mat& out = outVec[0];
    MatShape shape = out.shape();
    EXPECT_EQ(shape, targetShape);
}

typedef testing::TestWithParam<tuple<int, int, int, bool, bool, float, float> > Layer_Gemm_Kernels;

TEST_P(Layer_Gemm_Kernels, Accuracy)
{
    const int M = get<0>(GetParam()), N = get<1>(GetParam()), K = get<2>(GetParam());
    const bool transA = get<3>(GetParam()), transB = get<4>(GetParam());
    const float alpha = get<5>(GetParam()), beta = get<6>(GetParam());
    Mat a(transA ? K : M, transA ? M : K, CV_32F);
    Mat b(transB ? N : K, transB ? K : N, CV_32F);
    Mat c(M, N, CV_32F);
    RNG& rng = theRNG();
    rng.fill(a, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(b, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(c, RNG::UNIFORM, -1.f, 1.f);

    LayerParams params;
    params.set("transA", transA);
    params.set("transB", transB);
    params.set("alpha", alpha);
    params.set("beta", beta);
    params.set("have_bias", true);
    Ptr<Layer> layer = GemmLayer::create(params);
    std::vector<Mat> inputs{a, b, c}, outputs;
    runLayer(layer, inputs, outputs);

    Mat expected;
    cv::gemm(a, b, alpha, c, beta, expected,
             (transA ? GEMM_1_T : 0) | (transB ? GEMM_2_T : 0));
    ASSERT_EQ(1u, outputs.size());
    ASSERT_EQ(expected.size(), outputs[0].size());
    EXPECT_LE(cv::norm(expected, outputs[0], NORM_INF), 1e-4);
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Gemm_Kernels, testing::Combine(
    testing::Values(1, 5), testing::Values(1, 7, 17, 65),
    testing::Values(1, 5, 19), testing::Bool(), testing::Bool(),
    testing::Values(1.f, 0.75f), testing::Values(0.f, 1.f)));

typedef testing::TestWithParam<tuple<int, int, int> > Layer_SDPA_Kernels;

TEST_P(Layer_SDPA_Kernels, Accuracy)
{
    const int M = get<0>(GetParam()), K = get<1>(GetParam()), N = get<2>(GetParam());
    const int D = 19;
    const int qShape[] = {1, 1, M, D}, ktShape[] = {1, 1, D, K}, vShape[] = {1, 1, K, N};
    Mat q(4, qShape, CV_32F), kt(4, ktShape, CV_32F), v(4, vShape, CV_32F);
    RNG& rng = theRNG();
    rng.fill(q, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(kt, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(v, RNG::UNIFORM, -1.f, 1.f);
    LayerParams params;
    params.set("scale", 2.f);
    Ptr<Layer> layer = SDPALayer::create(params);
    std::vector<Mat> inputs{q, kt, v}, outputs;
    runLayer(layer, inputs, outputs);

    Mat scores;
    cv::gemm(q.reshape(1, M), kt.reshape(1, D), 0.5, Mat(), 0., scores);
    for (int i = 0; i < M; ++i)
    {
        Mat row = scores.row(i);
        double maximum;
        minMaxLoc(row, nullptr, &maximum);
        row -= maximum;
        cv::exp(row, row);
        row /= cv::sum(row)[0];
    }
    Mat expected;
    cv::gemm(scores, v.reshape(1, K), 1., Mat(), 0., expected);
    ASSERT_EQ(1u, outputs.size());
    ASSERT_EQ(MatShape({1, M, N}), shape(outputs[0]));
    EXPECT_LE(cv::norm(expected, outputs[0].reshape(1, M), NORM_INF), 1e-4);
}

// M=1 enters MLAS's SGEMV fast path; K=259 crosses the FlashAttention block
// boundary, exercising both zero and accumulate modes with odd-sized tails.
INSTANTIATE_TEST_CASE_P(/**/, Layer_SDPA_Kernels, testing::Combine(
    testing::Values(1, 5), testing::Values(1, 7, 259), testing::Values(1, 17, 65)));

// An empty query gives an empty output instead of an exception.
TEST(Layer_SDPA, empty_query)
{
    const int qShape[] = {1, 2, 0, 8}, ktShape[] = {1, 2, 8, 5}, vShape[] = {1, 2, 5, 4};
    Mat q(4, qShape, CV_32F), kt(4, ktShape, CV_32F), v(4, vShape, CV_32F);
    randu(kt, -1.f, 1.f);
    randu(v, -1.f, 1.f);
    Ptr<Layer> layer = SDPALayer::create(LayerParams());
    std::vector<Mat> inputs{q, kt, v}, outputs;
    ASSERT_NO_THROW(runLayer(layer, inputs, outputs));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ(MatShape({1, 0, 8}), shape(outputs[0]));
}

// QuantizeLinear requires exactly one output, which the shared runLayer() does not request.
static Mat runQuantizeLinear(LayerParams& lp, std::vector<Mat>& inputs)
{
    Ptr<Layer> layer = LayerFactory::createLayerInstance("QuantizeLinear", lp);
    std::vector<MatShape> inShapes, outShapes, internals;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (const Mat& m : inputs) { inShapes.push_back(shape(m)); inTypes.push_back(cv::dnn::MatType(m.type())); }
    layer->getMemoryShapes(inShapes, 1, outShapes, internals);
    layer->getTypes(inTypes, 1, 0, outTypes, internalTypes);
    std::vector<Mat> outputs{Mat(outShapes[0], outTypes[0])}, intp;
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, intp);
    return outputs[0];
}

// Per-tensor INT4/UINT4 output has to saturate to the 4-bit range on every path,
// including the x86 AVX2 per-tensor one, so the input is long enough for its
// 8-lane loop and its scalar tail.
TEST(Layer_Test_QuantizeLinear, int4_per_tensor_saturates)
{
    const int n = 35;
    const float vals[6] = {-100.f, -7.f, 0.f, 6.f, 40.f, 1000.f};
    Mat x(1, n, CV_32F);
    for (int i = 0; i < n; i++)
        x.at<float>(0, i) = vals[i % 6];
    const int one = 1;
    Mat scale(1, &one, CV_32F, Scalar(1.f));  // rank-1 per-tensor scale, as ONNX exports it

    {
        LayerParams lp;
        lp.set("axis", 1);
        lp.set("output_onnx_dtype", 22);  // ONNX INT4, stored as CV_8S
        Mat zp(1, &one, CV_8S, Scalar(1));
        std::vector<Mat> inputs{x, scale, zp};
        Mat out = runQuantizeLinear(lp, inputs);
        ASSERT_EQ(CV_8S, out.type());
        const int expected[6] = {-8, -6, 1, 7, 7, 7};
        for (int i = 0; i < n; i++)
            EXPECT_EQ(expected[i % 6], (int)out.at<schar>(0, i)) << "i=" << i;
    }
    {
        LayerParams lp;
        lp.set("axis", 1);
        lp.set("output_onnx_dtype", 21);  // ONNX UINT4, stored as CV_8U
        Mat zp(1, &one, CV_8U, Scalar(2));
        std::vector<Mat> inputs{x, scale, zp};
        Mat out = runQuantizeLinear(lp, inputs);
        ASSERT_EQ(CV_8U, out.type());
        const int expected[6] = {0, 0, 2, 8, 15, 15};
        for (int i = 0; i < n; i++)
            EXPECT_EQ(expected[i % 6], (int)out.at<uchar>(0, i)) << "i=" << i;
    }
}

// GatherBlockQuantized's optional zero_points was only shape-checked when its rank was
// positive, so a rank-0 scalar slipped through getMemoryShapes. forward() then indexes it as
// zp[x * zpStride + b / components], up to one packed byte per block per quantized row, and
// read past the one-element tensor. A scalar is a concrete shape, so it is rejected now.
TEST(Layer_Test_GatherBlockQuantized, scalar_zero_points_is_rejected)
{
    LayerParams lp;
    lp.set("gather_axis", 0);
    lp.set("quantize_axis", 1);
    lp.set("block_size", 16);
    lp.set("bits", 8);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("GatherBlockQuantized", lp);

    const int G = 4, Q = 32, n_blk = 2;   // quantize_axis_dim = 32, block_size 16 -> 2 blocks
    int dshape[2] = {G, Q};
    Mat data(2, dshape, CV_8U, Scalar(0));
    int ishape[1] = {1};
    Mat indices(1, ishape, CV_32S, Scalar(G - 1));   // last row -> largest zero_points index
    int sshape[2] = {G, n_blk};
    Mat scales(2, sshape, CV_32F, Scalar(1.f));

    std::vector<MatShape> outShapes, internals;
    std::vector<MatShape> inShapes{shape(data), shape(indices), shape(scales), MatShape()};

    // An unknown rank, as a non-constant zero_points input has during import: deferred, since
    // allocateLayerOutputs() runs shape inference again with the concrete shape.
    EXPECT_NO_THROW(layer->getMemoryShapes(inShapes, 1, outShapes, internals));

    // A rank-0 scalar zero_points, where the valid shape is [G, n_blk].
    inShapes[3] = MatShape::scalar();
    EXPECT_THROW(layer->getMemoryShapes(inShapes, 1, outShapes, internals), cv::Exception);

    // A correctly sized zero_points [G, n_blk] still runs.
    Mat zp(2, sshape, CV_8U, Scalar(1));
    inShapes[3] = shape(zp);
    ASSERT_NO_THROW(layer->getMemoryShapes(inShapes, 1, outShapes, internals));

    std::vector<cv::dnn::MatType> inTypes{CV_8U, CV_32S, CV_32F, CV_8U}, outTypes, internalTypes;
    layer->getTypes(inTypes, 1, 0, outTypes, internalTypes);
    std::vector<Mat> inputs{data, indices, scales, zp};
    std::vector<Mat> outputs{Mat(outShapes[0], outTypes[0])}, intp;
    layer->finalize(inputs, outputs);
    EXPECT_NO_THROW(layer->forward(inputs, outputs, intp));
}

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_LogSoftmax;
TEST_P(Layer_Test_LogSoftmax, DoesNotUnderflow)
{
    const int backendId = get<0>(GetParam());
    const int targetId = get<1>(GetParam());

    // log(softmax(x)) is -inf once x is about 104 below the maximum, where exp underflows.
    // The 17-element row also goes through the SIMD loops.
    std::vector<float> data = {1000.f, 1001.f, 1002.f, -1000.f, 0.f, 1000.f};
    for (int i = 0; i < 17; i++)
        data.push_back(100.f * i - 800.f);

    for (int len : {3, 17})
    {
        SCOPED_TRACE(len);
        const int rows = len == 3 ? 2 : 1;
        Mat input(rows, len, CV_32F, data.data() + (len == 3 ? 0 : 6));

        LayerParams lp;
        lp.type = "Softmax";
        lp.name = "logSoftmax";
        lp.set("axis", 1);
        lp.set("log_softmax", true);
        Net net;
        net.addLayerToPrev(lp.name, lp.type, lp);
        net.setPreferableBackend(backendId);
        net.setPreferableTarget(targetId);
        net.setInput(input);
        Mat out = net.forward();

        Mat ref(rows, len, CV_32F);
        for (int r = 0; r < rows; r++)
        {
            const float* x = input.ptr<float>(r);
            double maxVal = *std::max_element(x, x + len), sum = 0;
            for (int c = 0; c < len; c++)
                sum += std::exp(x[c] - maxVal);
            for (int c = 0; c < len; c++)
                ref.at<float>(r, c) = static_cast<float>(x[c] - maxVal - std::log(sum));
        }
        double l1 = 1e-4, lInf = 1e-4;
        if (targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_CPU_FP16)
            DNNTestLayer::getDefaultThresholds(backendId, targetId, &l1, &lInf);
        normAssert(ref, out.reshape(1, rows), "", l1, lInf);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_LogSoftmax,
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false));

TEST(Layer_Test_Reshape, Accuracy)
{
    {
        int inp[] = {4, 3, 1, 2};
        int out[] = {4, 3, 2};
        testReshape(MatShape(inp, inp + 4), MatShape(out, out + 3), 2, 1);
    }
    {
        int inp[] = {1, 128, 4, 4};
        int out[] = {1, 2048};
        int mask[] = {-1, 2048};
        testReshape(MatShape(inp, inp + 4), MatShape(out, out + 2), 0, -1,
                    MatShape(mask, mask + 2));
    }
    {
        int inp[] = {1, 2, 3};
        int out[] = {3, 1, 2};
        int mask[] = {3, 1, 2};
        testReshape(MatShape(inp, inp + 3), MatShape(out, out + 3), 0, -1,
                    MatShape(mask, mask + 3));
    }
}

// Legacy models spell a flatten-to-(1, total) as a 2D shape whose second element is wrong.
static MatShape reshape2OutShape(const MatShape& inpShape, const std::vector<int>& spec,
                                 bool allowZero = false)
{
    LayerParams params;
    params.set("shape", DictValue::arrayInt<const int*>(spec.data(), spec.size()));
    if (allowZero)
        params.set("allowzero", 1);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Reshape2", params);

    std::vector<MatShape> outputs, internals;
    layer->getMemoryShapes(std::vector<MatShape>(1, inpShape), 1, outputs, internals);
    return outputs[0];
}

TEST(Layer_Test_Reshape2, legacy_shape_spec)
{
    EXPECT_EQ(MatShape({1, 7}), reshape2OutShape(MatShape({1, 7}), {1, 5}));
    EXPECT_EQ(MatShape({1, 7}), reshape2OutShape(MatShape({1, 7}), {0, 5}));
    EXPECT_EQ(MatShape({1, 24}), reshape2OutShape(MatShape({1, 2, 3, 4}), {0, 5}));

    // a spec that already matches is not the legacy case
    EXPECT_EQ(MatShape({1, 7}), reshape2OutShape(MatShape({7}), {1, 7}));
    EXPECT_EQ(MatShape({1, 24}), reshape2OutShape(MatShape({1, 2, 3, 4}), {0, -1}));
    EXPECT_EQ(MatShape({2, 12}), reshape2OutShape(MatShape({2, 3, 4}), {0, -1}));
}

// ONNX allowzero: a 0 in the shape is a zero-size axis instead of "copy this axis from the input"
TEST(Layer_Test_Reshape2, allowzero)
{
    // 2D legacy path: without allowzero, (0, 5) on a (1, 0) input would be taken for the
    // legacy (1, total) spelling; with allowzero the 0 must stay a real zero-size axis
    EXPECT_EQ(MatShape({0, 5}), reshape2OutShape(MatShape({1, 0}), {0, 5}, true));
    EXPECT_EQ(MatShape({3, 0}), reshape2OutShape(MatShape({0, 3}), {3, 0}, true));
    // without allowzero, 0 still copies the input axis
    EXPECT_EQ(MatShape({2, 3}), reshape2OutShape(MatShape({2, 3}), {0, 3}));
    // N-D path (test_reshape_allowzero_reordered)
    EXPECT_EQ(MatShape({3, 4, 0}), reshape2OutShape(MatShape({0, 3, 4}), {3, 4, 0}, true));
}

TEST(Layer_Test_Reshape2, allowzero_block_layout)
{
    // a 0 in the channel position keeps the block layout only when it means "copy C";
    // with allowzero it is a zero-size channel axis, so the layer must fall back to NCHW
    const int spec[] = {1, 0, 4, 4};
    LayerParams params;
    params.set("shape", DictValue::arrayInt<const int*>(spec, 4));
    params.set("allowzero", 1);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Reshape2", params);

    std::vector<DataLayout> desiredInputs, outputs;
    layer->getLayouts(std::vector<DataLayout>(1, DATA_LAYOUT_BLOCK), desiredInputs, 1, outputs);
    ASSERT_EQ(1u, desiredInputs.size());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ(DATA_LAYOUT_NCHW, desiredInputs[0]);
    EXPECT_EQ(DATA_LAYOUT_UNKNOWN, outputs[0]);
}

class Layer_LSTM_Test : public ::testing::Test
{
public:
    int numInp, numOut;
    Mat Wh, Wx, b, h, c;
    Ptr<LSTMLayer> layer;
    std::vector<Mat> inputs, outputs;

    Layer_LSTM_Test() {}

    void init(const MatShape &inpShape_, const MatShape &outShape_,
              bool produceCellOutput, bool useTimestampDim)
    {
        numInp = total(inpShape_);
        numOut = total(outShape_);

        Wh = Mat::ones(4 * numOut, numOut, CV_32F);
        Wx = Mat::ones(4 * numOut, numInp, CV_32F);
        b  = Mat::ones(4 * numOut, 1, CV_32F);
        h  = Mat::ones(4, numOut, CV_32F);
        c  = Mat::ones(4, numOut, CV_32F);

        LayerParams lp;
        lp.blobs.resize(5);
        lp.blobs[0] = Wh;
        lp.blobs[1] = Wx;
        lp.blobs[2] = b;
        lp.blobs[3] = h;
        lp.blobs[4] = c;

        lp.set<bool>("produce_cell_output", produceCellOutput);
        lp.set<bool>("use_timestamp_dim", useTimestampDim);

        layer = LSTMLayer::create(lp);
        layer->setOutShape(outShape_);
    }
};

TEST_F(Layer_LSTM_Test, get_set_test)
{
    const int TN = 4;
    MatShape inpShape = shape(5, 3, 2);
    MatShape outShape = shape(3, 1, 2);
    MatShape inpResShape = concat(shape(TN), inpShape);
    MatShape outResShape = concat(shape(TN), outShape);

    init(inpShape, outShape, true, false);
    layer->setOutShape(outShape);

    Mat C((int)outResShape.size(), &outResShape[0], CV_32F);
    randu(C, -1., 1.);
    Mat H = C.clone();
    randu(H, -1., 1.);

    Mat inp((int)inpResShape.size(), &inpResShape[0], CV_32F);
    randu(inp, -1., 1.);

    inputs.push_back(inp);
    runLayer(layer, inputs, outputs);

    EXPECT_EQ(2u, outputs.size());

    //print(outResShape, "outResShape");
    //print(shape(outputs[0]), "out0");
    //print(shape(outputs[0]), "out1");

    EXPECT_EQ(outResShape, shape(outputs[0]));
    EXPECT_EQ(outResShape, shape(outputs[1]));

    EXPECT_EQ(0, layer->inputNameToIndex("x"));
    EXPECT_EQ(0, layer->outputNameToIndex("h"));
    EXPECT_EQ(1, layer->outputNameToIndex("c"));
}

TEST(Layer_LSTM_Test_Accuracy_with_, CaffeRecurrent)
{
    LayerParams lp;
    lp.blobs.resize(5);
    lp.blobs[0] = blobFromNPY(_tf("lstm.prototxt.w_2.npy"));  // Wh
    lp.blobs[1] = blobFromNPY(_tf("lstm.prototxt.w_0.npy"));  // Wx
    lp.blobs[2] = blobFromNPY(_tf("lstm.prototxt.w_1.npy"));  // bias
    lp.blobs[3] = Mat::zeros(2, 17, CV_32F);                     // h_0
    lp.blobs[4] = Mat::zeros(2, 17, CV_32F);                     // c_0
    Ptr<LSTMLayer> layer = LSTMLayer::create(lp);

    Mat inp = blobFromNPY(_tf("recurrent.input.npy"));
    std::vector<Mat> inputs(1, inp), outputs;
    runLayer(layer, inputs, outputs);

    Mat h_t_reference = blobFromNPY(_tf("lstm.prototxt.h_1.npy"));
    normAssert(h_t_reference, outputs[0]);
}

TEST(Layer_LSTM_Test_Accuracy_with_, HiddenParams)
{
    Mat Wx = blobFromNPY(_tf("lstm.hidden.W.npy"));
    Mat Wh = blobFromNPY(_tf("lstm.hidden.R.npy"));
    Mat b = blobFromNPY(_tf("lstm.hidden.B.npy"));
    Mat h0 = blobFromNPY(_tf("lstm.hidden.h0.npy"));
    Mat c0 = blobFromNPY(_tf("lstm.hidden.c0.npy"));

    const int numHidden = 3;
    const int numDirs = Wx.size[0];
    const int numFeatures = Wx.size[2];

    b = b.reshape(1, b.size[0]);
    Mat bx = b.colRange(0, b.cols / 2);
    Mat bh = b.colRange(b.cols / 2, b.cols);
    b = bx + bh;

    // IFGO->IGFO
    for (int k = 0; k < numDirs; ++k)
    {
        float* WxData = Wx.ptr<float>(k);
        float* WhData = Wh.ptr<float>(k);
        float* biasData = b.ptr<float>(k);
        for (int j = 0; j < numHidden; ++j)
        {
            for (int i = 0; i < numFeatures; ++i)
            {
                std::swap(WxData[(numHidden + j) * numFeatures + i],
                          WxData[(numHidden * 2 + j) * numFeatures + i]);
            }
            for (int i = 0; i < numHidden; ++i)
            {
                std::swap(WhData[(numHidden + j) * numHidden + i],
                          WhData[(numHidden * 2 + j) * numHidden + i]);
            }
            std::swap(biasData[numHidden + j], biasData[numHidden * 2 + j]);
        }
    }

    Wx = Wx.reshape(1, Wx.size[0] * Wx.size[1]);
    Wh = Wh.reshape(1, Wh.size[0] * Wh.size[1]);
    h0 = h0.reshape(1, h0.size[0] * h0.size[1]);
    c0 = c0.reshape(1, c0.size[0] * c0.size[1]);

    LayerParams lstmParams;
    lstmParams.blobs.resize(5);
    lstmParams.blobs[0] = Wh;
    lstmParams.blobs[1] = Wx;
    lstmParams.blobs[2] = b;
    lstmParams.blobs[3] = h0;
    lstmParams.blobs[4] = c0;
    lstmParams.set("bidirectional", false);
    Ptr<LSTMLayer> layer = LSTMLayer::create(lstmParams);

    Mat inp = blobFromNPY(_tf("lstm.hidden.input.npy"));
    std::vector<Mat> inputs(1, inp), outputs;
    runLayer(layer, inputs, outputs);

    Mat h_t_reference = blobFromNPY(_tf("lstm.hidden.output.npy"));
    normAssert(h_t_reference, outputs[0]);
}

// Reference LSTM from the ONNX definition (gates [i; o; f; c]); Y is [T, D, N, H], Y_h and Y_c are [D, N, H].
static void lstmReference(const Mat& X, const Mat& W, const Mat& R, const Mat& B,
                          const Mat& h0, const Mat& c0, bool reverse,
                          Mat& expectedY, Mat& expectedYh, Mat& expectedYc)
{
    const int T = X.size[0], N = X.size[1], I = X.size[2];
    const int D = W.size[0], H = W.size[1] / 4;
    const auto sigmoid = [](double v) { return 1. / (1. + std::exp(-v)); };

    expectedY.create(shape(T, D, N, H), CV_32F);
    expectedYh.create(shape(D, N, H), CV_32F);
    expectedYc.create(shape(D, N, H), CV_32F);

    std::vector<double> h(H), c(H), gates(4 * H);
    for (int d = 0; d < D; d++)
    {
        const float* wData = W.ptr<float>(d);
        const float* rData = R.ptr<float>(d);
        const float* bData = B.ptr<float>(d);
        const bool rev = reverse || d == 1;
        for (int s = 0; s < N; s++)
        {
            for (int j = 0; j < H; j++)
            {
                h[j] = h0.ptr<float>(d, s)[j];
                c[j] = c0.ptr<float>(d, s)[j];
            }
            for (int step = 0; step < T; step++)
            {
                const int t = rev ? (T - 1 - step) : step;
                const float* x = X.ptr<float>(t, s);
                for (int g = 0; g < 4 * H; g++)
                {
                    double p = bData[g] + bData[4 * H + g];
                    for (int i = 0; i < I; i++)
                        p += x[i] * wData[g * I + i];
                    for (int k = 0; k < H; k++)
                        p += h[k] * rData[g * H + k];
                    gates[g] = p;
                }
                float* y = expectedY.ptr<float>(t, d, s);
                for (int j = 0; j < H; j++)
                {
                    const double ig = sigmoid(gates[j]), og = sigmoid(gates[H + j]);
                    const double fg = sigmoid(gates[2 * H + j]), cg = std::tanh(gates[3 * H + j]);
                    c[j] = fg * c[j] + ig * cg;
                    h[j] = og * std::tanh(c[j]);
                    y[j] = (float)h[j];
                }
            }
            for (int j = 0; j < H; j++)
            {
                expectedYh.ptr<float>(d, s)[j] = (float)h[j];
                expectedYc.ptr<float>(d, s)[j] = (float)c[j];
            }
        }
    }
}

// Batch 1 with hidden_size >= 128 splits each direction's hidden units across threads at every timestep.
static void testLSTM2BatchOneParallel(bool bidirectional, bool reverse, int H)
{
    const int T = 5, N = 1, I = 16, D = bidirectional ? 2 : 1;
    const float k = 1.f / std::sqrt((float)H);   // PyTorch-style init keeps the gates out of saturation

    Mat X({T, N, I}, CV_32F);
    Mat W({D, 4 * H, I}, CV_32F);   // ONNX W: [Wi; Wo; Wf; Wc]
    Mat R({D, 4 * H, H}, CV_32F);   // ONNX R: [Ri; Ro; Rf; Rc]
    Mat B({D, 8 * H}, CV_32F);      // ONNX B: [Wb; Rb]
    Mat h0({D, N, H}, CV_32F), c0({D, N, H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -k, k);
    randu(R, -k, k);
    randu(B, -k, k);
    randu(h0, -1.f, 1.f);
    randu(c0, -1.f, 1.f);

    LayerParams lp;
    lp.type = "LSTM2";
    lp.name = "lstm2_batch1";
    lp.set("hidden_size", H);
    lp.set("bidirectional", bidirectional);
    lp.set("reverse", reverse);
    lp.set("produce_output_yh", true);
    lp.set("produce_cell_output", true);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    // ONNX input order X, W, R, B, sequence_lens, initial_h, initial_c; sequence_lens stays empty
    std::vector<Mat> inputs = {X, W, R, B, Mat(), h0, c0};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 3, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)3);
    EXPECT_EQ(outShapes[0], shape(T, D, N, H));
    layer->getTypes(inTypes, 3, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));

    // 4 threads give every direction at least two hidden-unit chunks
    const int prevThreads = getNumThreads();
    setNumThreads(4);
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);
    setNumThreads(prevThreads);

    Mat expectedY, expectedYh, expectedYc;
    lstmReference(X, W, R, B, h0, c0, reverse, expectedY, expectedYh, expectedYc);

    normAssert(outputs[0], expectedY, "LSTM2 Y", 1e-4, 1e-4);
    normAssert(outputs[1], expectedYh, "LSTM2 Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], expectedYc, "LSTM2 Y_c", 1e-4, 1e-4);
}

// With 2 chunks per direction, 136 rounds up to 72-unit chunks, so the second chunk is partial.
TEST(Layer_LSTM2_Test_Accuracy_, BatchOneBidirectionalParallel)
{
    testLSTM2BatchOneParallel(true, false, 136);
}

TEST(Layer_LSTM2_Test_Accuracy_, BatchOneReverseParallel)
{
    testLSTM2BatchOneParallel(false, true, 128);
}

TEST(Layer_GRU_Test_Accuracy_with_, Pytorch)
{
    Mat Wx = blobFromNPY(_tf("gru.W.npy"));
    Mat Wh = blobFromNPY(_tf("gru.R.npy"));
    Mat b = blobFromNPY(_tf("gru.B.npy"));
    Mat h0 = blobFromNPY(_tf("gru.h0.npy"));

    Wx = Wx.reshape(1, Wx.size[0] * Wx.size[1]);
    Wh = Wh.reshape(1, Wh.size[0] * Wh.size[1]);
    h0 = h0.reshape(1, h0.size[0] * h0.size[1]);
    b = b.reshape(1, b.size[0]);

    LayerParams gruParams;
    gruParams.blobs.resize(4);
    gruParams.blobs[0] = Wh;
    gruParams.blobs[1] = Wx;
    gruParams.blobs[2] = b;
    gruParams.blobs[3] = h0;
    gruParams.set("bidirectional", false);
    Ptr<GRULayer> layer = GRULayer::create(gruParams);

    Mat inp = blobFromNPY(_tf("gru.input.npy"));
    std::vector<Mat> inputs(1, inp), outputs;
    runLayer(layer, inputs, outputs);

    Mat h_t_reference = blobFromNPY(_tf("gru.output.npy"));
    normAssert(h_t_reference, outputs[0]);
}

// Reference GRU from the ONNX definition (linear_before_reset = 0):
//   z = sigmoid(x*Wz^T + h*Rz^T + Wbz + Rbz),   r = sigmoid(x*Wr^T + h*Rr^T + Wbr + Rbr)
//   n = tanh(x*Wh^T + (r (*) h)*Rh^T + Wbh + Rbh),   h = z (*) h + (1 - z) (*) n
// `reverse` walks backwards, `lens` limits a sample to t < lens[s], `clip` > 0 bounds each gate.
// expectedY is [T, 1, N, H], expectedYh is [1, N, H].
static void gruReference(const Mat& X, const Mat& W, const Mat& R, const Mat& B,
                         const std::vector<int>& lens, bool reverse, float clip,
                         Mat& expectedY, Mat& expectedYh)
{
    const int T = X.size[0], N = X.size[1], I = X.size[2];
    const int H = W.size[1] / 3;
    const auto clamped = [clip](double v) {
        if (clip <= 0.f)
            return v;
        return std::max(-(double)clip, std::min(v, (double)clip));
    };

    const float* xData = X.ptr<float>();
    const float* wData = W.ptr<float>();
    const float* rData = R.ptr<float>();
    const float* bData = B.ptr<float>();

    expectedY.create(shape(T, 1, N, H), CV_32F);
    expectedYh.create(shape(1, N, H), CV_32F);

    std::vector<double> z(H), r(H), n(H), h(H);
    for (int s = 0; s < N; s++)
    {
        std::fill(h.begin(), h.end(), 0.);   // initial_h defaults to zero
        const int len = lens.empty() ? T : lens[s];
        for (int step = 0; step < T; step++)
        {
            const int t = reverse ? (T - 1 - step) : step;
            if (t < len)
            {
                const float* x = xData + (t * N + s) * I;
                for (int j = 0; j < H; j++)
                {
                    double pz = bData[j] + bData[3 * H + j];
                    double pr = bData[H + j] + bData[3 * H + H + j];
                    for (int i = 0; i < I; i++)
                    {
                        pz += x[i] * wData[j * I + i];
                        pr += x[i] * wData[(H + j) * I + i];
                    }
                    for (int k = 0; k < H; k++)
                    {
                        pz += h[k] * rData[j * H + k];
                        pr += h[k] * rData[(H + j) * H + k];
                    }
                    z[j] = 1. / (1. + std::exp(-clamped(pz)));
                    r[j] = 1. / (1. + std::exp(-clamped(pr)));
                }
                for (int j = 0; j < H; j++)
                {
                    double pn = bData[2 * H + j] + bData[3 * H + 2 * H + j];
                    for (int i = 0; i < I; i++)
                        pn += x[i] * wData[(2 * H + j) * I + i];
                    for (int k = 0; k < H; k++)
                        pn += (r[k] * h[k]) * rData[(2 * H + j) * H + k];
                    n[j] = std::tanh(clamped(pn));
                }
                for (int j = 0; j < H; j++)
                    h[j] = z[j] * h[j] + (1. - z[j]) * n[j];
            }
            for (int j = 0; j < H; j++)
                expectedY.ptr<float>()[(t * N + s) * H + j] = (t < len) ? (float)h[j] : 0.f;
        }
        for (int j = 0; j < H; j++)
            expectedYh.ptr<float>()[s * H + j] = (float)h[j];
    }
}

// Output #0 of a recurrent op is Y, #1 is Y_h; a lone declared output can only mean Y.
TEST(Layer_GRU_Test_Accuracy_, SingleOutputIsSequenceY)
{
    const int T = 3, N = 2, I = 4, H = 5;

    Mat X({T, N, I}, CV_32F);
    Mat W({1, 3 * H, I}, CV_32F);   // ONNX W: [Wz; Wr; Wh]
    Mat R({1, 3 * H, H}, CV_32F);   // ONNX R: [Rz; Rr; Rh]
    Mat B({1, 6 * H}, CV_32F);      // ONNX B: [Wbz; Wbr; Wbh; Rbz; Rbr; Rbh]
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    // W/R/B are passed as inputs, exactly like the ONNX importer does.
    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_single_output";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    // A single declared output => requiredOutputs == 1.
    layer->getMemoryShapes(inShapes, 1, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)1);
    EXPECT_EQ(outShapes[0], shape(T, 1, N, H));  // Y, not Y_h
    layer->getTypes(inTypes, 1, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat expected, expectedYh;
    gruReference(X, W, R, B, std::vector<int>(), false, 0.f, expected, expectedYh);

    normAssert(outputs[0], expected, "GRU single output must be Y", 1e-4, 1e-4);
}

// direction == "reverse": Y[t] is the state after seeing x[t..T-1], Y_h the one after the last step.
TEST(Layer_GRU_Test_Accuracy_, ReverseDirection)
{
    const int T = 3, N = 2, I = 4, H = 5;

    Mat X({T, N, I}, CV_32F);
    Mat W({1, 3 * H, I}, CV_32F);
    Mat R({1, 3 * H, H}, CV_32F);
    Mat B({1, 6 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_reverse";
    lp.set("direction", "reverse");
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 2, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)2);
    EXPECT_EQ(outShapes[0], shape(T, 1, N, H));
    EXPECT_EQ(outShapes[1], shape(1, N, H));
    layer->getTypes(inTypes, 2, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat expectedY, expectedYh;
    gruReference(X, W, R, B, std::vector<int>(), true, 0.f, expectedY, expectedYh);

    normAssert(outputs[0], expectedY, "GRU(reverse) Y", 1e-4, 1e-4);
    normAssert(outputs[1], expectedYh, "GRU(reverse) Y_h", 1e-4, 1e-4);
}

// direction == "reverse" is a single backward sweep, so two-direction weights are rejected.
TEST(Layer_GRU_Test_Accuracy_, ReverseWithTwoDirectionWeightsIsRejected)
{
    const int T = 3, N = 2, I = 4, H = 5;

    Mat X({T, N, I}, CV_32F);
    Mat W({2, 3 * H, I}, CV_32F);   // two directions
    Mat R({2, 3 * H, H}, CV_32F);
    Mat B({2, 6 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_reverse_two_directions";
    lp.set("direction", "reverse");
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    for (size_t i = 0; i < inputs.size(); i++)
        inShapes.push_back(shape(inputs[i]));

    // The mix must be rejected here in shape inference, not later in forward().
    EXPECT_THROW(layer->getMemoryShapes(inShapes, 2, outShapes, internalShapes), cv::Exception);
}

// ONNX sequence_lens: each entry stops after its own length, so Y is zero-padded past it.
TEST(Layer_GRU_Test_Accuracy_, SequenceLens)
{
    const int T = 4, N = 3, I = 4, H = 5;
    // one sample of each interesting kind: full length, truncated, and empty
    const int lens[N] = {4, 2, 0};

    Mat X({T, N, I}, CV_32F);
    Mat W({1, 3 * H, I}, CV_32F);
    Mat R({1, 3 * H, H}, CV_32F);
    Mat B({1, 6 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    Mat lensMat(1, N, CV_32S);
    for (int n = 0; n < N; n++)
        lensMat.at<int>(0, n) = lens[n];

    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_seq_lens";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B, lensMat};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 2, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)2);
    EXPECT_EQ(outShapes[0], shape(T, 1, N, H));
    EXPECT_EQ(outShapes[1], shape(1, N, H));
    layer->getTypes(inTypes, 2, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat expectedY, expectedYh;
    gruReference(X, W, R, B, std::vector<int>(lens, lens + N), false, 0.f, expectedY, expectedYh);

    normAssert(outputs[0], expectedY, "GRU(sequence_lens) Y", 1e-4, 1e-4);
    normAssert(outputs[1], expectedYh, "GRU(sequence_lens) Y_h", 1e-4, 1e-4);
}

// sequence_lens with reverse: the sweep starts at lens[s] - 1, so Y is zero on the padding.
TEST(Layer_GRU_Test_Accuracy_, ReverseSequenceLens)
{
    const int T = 4, N = 3, I = 4, H = 5;
    const int lens[N] = {4, 2, 0};

    Mat X({T, N, I}, CV_32F);
    Mat W({1, 3 * H, I}, CV_32F);
    Mat R({1, 3 * H, H}, CV_32F);
    Mat B({1, 6 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    Mat lensMat(1, N, CV_32S);
    for (int n = 0; n < N; n++)
        lensMat.at<int>(0, n) = lens[n];

    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_reverse_seq_lens";
    lp.set("direction", "reverse");
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B, lensMat};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 2, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)2);
    EXPECT_EQ(outShapes[0], shape(T, 1, N, H));
    EXPECT_EQ(outShapes[1], shape(1, N, H));
    layer->getTypes(inTypes, 2, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat expectedY, expectedYh;
    gruReference(X, W, R, B, std::vector<int>(lens, lens + N), true, 0.f, expectedY, expectedYh);

    normAssert(outputs[0], expectedY, "GRU(reverse, sequence_lens) Y", 1e-4, 1e-4);
    normAssert(outputs[1], expectedYh, "GRU(reverse, sequence_lens) Y_h", 1e-4, 1e-4);
}

// The ONNX `clip` attribute bounds the activation input (the gates before sigmoid/tanh), not their output.
TEST(Layer_GRU_Test_Accuracy_, Clip)
{
    const int T = 3, N = 2, I = 4, H = 5;
    const float clip = 0.3f;   // small enough that it binds for the weights below

    Mat X({T, N, I}, CV_32F);
    Mat W({1, 3 * H, I}, CV_32F);
    Mat R({1, 3 * H, H}, CV_32F);
    Mat B({1, 6 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    LayerParams lp;
    lp.type = "GRU";
    lp.name = "gru_clip";
    lp.set("clip", clip);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 2, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)2);
    layer->getTypes(inTypes, 2, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat expectedY, expectedYh;
    gruReference(X, W, R, B, std::vector<int>(), false, clip, expectedY, expectedYh);

    normAssert(outputs[0], expectedY, "GRU(clip) Y", 1e-4, 1e-4);
    normAssert(outputs[1], expectedYh, "GRU(clip) Y_h", 1e-4, 1e-4);
}

TEST(Layer_RNN_Test_Accuracy_with_, CaffeRecurrent)
{
    Ptr<RNNLayer> layer = RNNLayer::create(LayerParams());

    layer->setWeights(
                blobFromNPY(_tf("rnn.prototxt.w_0.npy")),
                blobFromNPY(_tf("rnn.prototxt.w_1.npy")),
                blobFromNPY(_tf("rnn.prototxt.w_2.npy")),
                blobFromNPY(_tf("rnn.prototxt.w_3.npy")),
                blobFromNPY(_tf("rnn.prototxt.w_4.npy")) );

    std::vector<Mat> output, input(1, blobFromNPY(_tf("recurrent.input.npy")));
    runLayer(layer, input, output);

    Mat h_ref = blobFromNPY(_tf("rnn.prototxt.h_1.npy"));
    normAssert(h_ref, output[0]);
}

TEST(Layer_LSTM_Test_Accuracy_, Reverse)
{
    // This handcrafted setup calculates (approximately) the prefix sum of the
    // input, assuming the inputs are suitably small.
    cv::Mat input(2, 1, CV_32FC1);
    input.at<float>(0, 0) = 1e-5f;
    input.at<float>(1, 0) = 2e-5f;

    cv::Mat Wx(4, 1, CV_32FC1);
    Wx.at<float>(0, 0) = 0.f;  // Input gate
    Wx.at<float>(1, 0) = 0.f;  // Forget gate
    Wx.at<float>(2, 0) = 0.f;  // Output gate
    Wx.at<float>(3, 0) = 1.f;  // Update signal

    cv::Mat Wh(4, 1, CV_32FC1);
    Wh.at<float>(0, 0) = 0.f;  // Input gate
    Wh.at<float>(1, 0) = 0.f;  // Forget gate
    Wh.at<float>(2, 0) = 0.f;  // Output gate
    Wh.at<float>(3, 0) = 0.f;  // Update signal

    cv::Mat bias(4, 1, CV_32FC1);
    bias.at<float>(0, 0) = 1e10f;  // Input gate - always allows input to c
    bias.at<float>(1, 0) = 1e10f;  // Forget gate - never forget anything on c
    bias.at<float>(2, 0) = 1e10f;  // Output gate - always output everything
    bias.at<float>(3, 0) = 0.f;  // Update signal

    cv::Mat hInternal = cv::Mat::zeros(1, 1, CV_32FC1);
    cv::Mat cInternal = cv::Mat::zeros(1, 1, CV_32FC1);

    LayerParams lp;
    lp.set("reverse", true);
    lp.set("use_timestamp_dim", true);
    lp.blobs.clear();
    lp.blobs.push_back(Wh);
    lp.blobs.push_back(Wx);
    lp.blobs.push_back(bias);
    lp.blobs.push_back(hInternal);
    lp.blobs.push_back(cInternal);

    cv::Ptr<cv::dnn::LSTMLayer> layer = LSTMLayer::create(lp);
    std::vector<cv::Mat> outputs;
    std::vector<cv::Mat> inputs;
    inputs.push_back(input);
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(1, outputs.size());
    cv::Mat out = outputs[0];
    ASSERT_EQ(3, out.dims);
    ASSERT_EQ(shape(2, 1, 1), shape(out));
    float* data = reinterpret_cast<float*>(out.data);
    EXPECT_NEAR(std::tanh(1e-5f) + std::tanh(2e-5f), data[0], 1e-10);
    EXPECT_NEAR(std::tanh(2e-5f), data[1], 1e-10);
}

// Run LSTM2 like the ONNX importer: W/R/B as inputs, all three outputs. Bidirectional weights carry
// one block per direction (W is (dirs, 4H, I), R is (dirs, 4H, H), B is (dirs, 8H)).
static void runLSTM2(const Mat& X, const Mat& W, const Mat& R, const Mat& B, int H,
                     bool reverse, const std::vector<int>& lens, std::vector<Mat>& outputs,
                     float clip = 0.f, bool inputForget = false, bool bidirectional = false)
{
    LayerParams lp;
    lp.type = "LSTM2";
    lp.name = "lstm2_test";
    lp.set("hidden_size", H);
    lp.set("is_onnx", true);
    lp.set("reverse", reverse);
    lp.set("bidirectional", bidirectional);
    lp.set("produce_sequence_y", true);
    lp.set("produce_output_yh", true);
    lp.set("produce_cell_output", true);
    lp.set("const_weights", false);
    if (clip > 0.f)
        lp.set("clip", clip);
    if (inputForget)
        lp.set("input_forget", 1);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs = {X, W, R, B};
    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    if (!lens.empty())
    {
        Mat lensMat(1, (int)lens.size(), CV_32S);
        for (size_t i = 0; i < lens.size(); i++)
            lensMat.at<int>(0, (int)i) = lens[i];
        inputs.push_back(lensMat);
    }
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    layer->getMemoryShapes(inShapes, 3, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)3);
    layer->getTypes(inTypes, 3, (int)internalShapes.size(), outTypes, internalTypes);

    outputs.clear();
    std::vector<Mat> internals;
    for (size_t i = 0; i < outShapes.size(); i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);
}

// Reference from the ONNX LSTM equations (W/R in [i, o, f, c] order, B in [Wbi, Wbo, Wbf, Wbc,
// Rbi, Rbo, Rbf, Rbc]). `lens` mirrors sequence_lens; empty means full length for every sample.
// Direction 0 runs forward, direction 1 backwards with its own weights when `numDirs` is 2.
static void lstm2Reference(const Mat& X, const Mat& W, const Mat& R, const Mat& B, int H,
                           bool reverse, const std::vector<int>& lens,
                           Mat& Y, Mat& Yh, Mat& Yc, float clip = 0.f, bool inputForget = false,
                           int numDirs = 1)
{
    const auto clamped = [clip](double v) {
        return clip > 0.f ? std::max(-(double)clip, std::min(v, (double)clip)) : v;
    };
    const int T = X.size[0], N = X.size[1], I = X.size[2];
    Y = Mat::zeros(shape(T, numDirs, N, H), CV_32F);
    Yh = Mat::zeros(shape(numDirs, N, H), CV_32F);
    Yc = Mat::zeros(shape(numDirs, N, H), CV_32F);
    const float* xData = X.ptr<float>();
    std::vector<double> ii(H), oo(H), ff(H), cc(H), h(H), c(H);
    for (int d = 0; d < numDirs; d++)
    {
        const bool rev = reverse || d == 1;
        const float* wData = W.ptr<float>() + d * 4 * H * I;
        const float* rData = R.ptr<float>() + d * 4 * H * H;
        const float* bData = B.ptr<float>() + d * 8 * H;
        for (int s = 0; s < N; s++)
        {
            const int len = lens.empty() ? T : lens[s];
            std::fill(h.begin(), h.end(), 0.);
            std::fill(c.begin(), c.end(), 0.);
            for (int k = 0; k < T; k++)
            {
                const int t = rev ? (T - 1 - k) : k;
                if (t < len)
                {
                    const float* x = xData + (t * N + s) * I;
                    for (int j = 0; j < H; j++)
                    {
                        double pi = bData[j] + bData[4 * H + j];
                        double po = bData[H + j] + bData[4 * H + H + j];
                        double pf = bData[2 * H + j] + bData[4 * H + 2 * H + j];
                        double pc = bData[3 * H + j] + bData[4 * H + 3 * H + j];
                        for (int i = 0; i < I; i++)
                        {
                            pi += x[i] * wData[j * I + i];
                            po += x[i] * wData[(H + j) * I + i];
                            pf += x[i] * wData[(2 * H + j) * I + i];
                            pc += x[i] * wData[(3 * H + j) * I + i];
                        }
                        for (int m = 0; m < H; m++)
                        {
                            pi += h[m] * rData[j * H + m];
                            po += h[m] * rData[(H + j) * H + m];
                            pf += h[m] * rData[(2 * H + j) * H + m];
                            pc += h[m] * rData[(3 * H + j) * H + m];
                        }
                        ii[j] = 1. / (1. + std::exp(-clamped(pi)));
                        oo[j] = 1. / (1. + std::exp(-clamped(po)));
                        ff[j] = 1. / (1. + std::exp(-clamped(pf)));
                        cc[j] = std::tanh(clamped(pc));
                    }
                    for (int j = 0; j < H; j++)
                    {
                        if (inputForget)
                            ff[j] = 1. - ii[j];   // coupled gates
                        c[j] = ff[j] * c[j] + ii[j] * cc[j];
                        h[j] = oo[j] * std::tanh(c[j]);
                    }
                }
                // Past its length a sample contributes zeros to Y.
                for (int j = 0; j < H; j++)
                    Y.ptr<float>()[((t * numDirs + d) * N + s) * H + j] = (t < len) ? (float)h[j] : 0.f;
            }
            // The state this direction's scan finished on.
            for (int j = 0; j < H; j++)
            {
                Yh.ptr<float>()[(d * N + s) * H + j] = (float)h[j];
                Yc.ptr<float>()[(d * N + s) * H + j] = (float)c[j];
            }
        }
    }
}

// ONNX sequence_lens: an entry stops at its own length; Y_h/Y_c are the states it finished with.
TEST(Layer_LSTM2_Test_Accuracy_, SequenceLens)
{
    const int T = 4, N = 3, I = 4, H = 5;
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    // full length, truncated and empty
    const std::vector<int> lens = {4, 2, 0};
    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, false, lens, outputs);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, false, lens, Y, Yh, Yc);
    normAssert(outputs[0], Y, "LSTM2(sequence_lens) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(sequence_lens) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(sequence_lens) Y_c", 1e-4, 1e-4);
}

// direction=reverse scans backwards, so the states reported as Y_h/Y_c are left after x[0].
TEST(Layer_LSTM2_Test_Accuracy_, ReverseFinalState)
{
    const int T = 4, N = 3, I = 4, H = 5;
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, true, std::vector<int>(), outputs);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, true, std::vector<int>(), Y, Yh, Yc);
    normAssert(outputs[0], Y, "LSTM2(reverse) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(reverse) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(reverse) Y_c", 1e-4, 1e-4);
}

// direction=reverse with sequence_lens: each sample starts at its own last valid timestep.
TEST(Layer_LSTM2_Test_Accuracy_, ReverseSequenceLens)
{
    const int T = 4, N = 3, I = 4, H = 5;
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    // full length, truncated and empty: hits the reverse start and the zero padding
    const std::vector<int> lens = {4, 2, 0};
    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, true, lens, outputs);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, true, lens, Y, Yh, Yc);
    normAssert(outputs[0], Y, "LSTM2(reverse, sequence_lens) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(reverse, sequence_lens) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(reverse, sequence_lens) Y_c", 1e-4, 1e-4);
}

// Bidirectional runs both scans over the same input, each with its own weights, so Y_h/Y_c carry one
// final state per direction - the forward scan ends at t=len-1, the reverse scan at t=0.
TEST(Layer_LSTM2_Test_Accuracy_, BidirectionalSequenceLens)
{
    const int T = 4, N = 3, I = 4, H = 5, D = 2;
    Mat X({T, N, I}, CV_32F);
    Mat W({D, 4 * H, I}, CV_32F);
    Mat R({D, 4 * H, H}, CV_32F);
    Mat B({D, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    // full length, truncated, and one sample with no steps at all
    const std::vector<int> lens = {4, 2, 0};
    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, false, lens, outputs, 0.f, false, true);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, false, lens, Y, Yh, Yc, 0.f, false, D);
    normAssert(outputs[0], Y, "LSTM2(bidirectional, sequence_lens) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(bidirectional, sequence_lens) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(bidirectional, sequence_lens) Y_c", 1e-4, 1e-4);
}

// The ONNX `clip` attribute bounds the input of the activations to [-clip, clip].
TEST(Layer_LSTM2_Test_Accuracy_, Clip)
{
    const int T = 4, N = 3, I = 4, H = 5;
    const float clip = 0.3f;   // binds for the weights below
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, false, std::vector<int>(), outputs, clip);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, false, std::vector<int>(), Y, Yh, Yc, clip);
    normAssert(outputs[0], Y, "LSTM2(clip) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(clip) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(clip) Y_c", 1e-4, 1e-4);
}

// ONNX input_forget couples the gates: f_t = 1 - i_t.
TEST(Layer_LSTM2_Test_Accuracy_, InputForget)
{
    const int T = 4, N = 3, I = 4, H = 5;
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    std::vector<Mat> outputs;
    runLSTM2(X, W, R, B, H, false, std::vector<int>(), outputs, 0.f, true);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, false, std::vector<int>(), Y, Yh, Yc, 0.f, true);
    normAssert(outputs[0], Y, "LSTM2(input_forget) Y", 1e-4, 1e-4);
    normAssert(outputs[1], Yh, "LSTM2(input_forget) Y_h", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(input_forget) Y_c", 1e-4, 1e-4);
}

// A node may declare Y_c and skip Y_h (empty output #1); slots are positional.
TEST(Layer_LSTM2_Test_Accuracy_, CellOutputWithoutHiddenOutput)
{
    const int T = 4, N = 3, I = 4, H = 5;
    Mat X({T, N, I}, CV_32F);
    Mat W({1, 4 * H, I}, CV_32F);
    Mat R({1, 4 * H, H}, CV_32F);
    Mat B({1, 8 * H}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(W, -1.f, 1.f);
    randu(R, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    // what parseLSTM() sets for outputs ['Y', '', 'Y_c']
    LayerParams lp;
    lp.type = "LSTM2";
    lp.name = "lstm2_yc_without_yh";
    lp.set("hidden_size", H);
    lp.set("is_onnx", true);
    lp.set("produce_sequence_y", true);
    lp.set("produce_output_yh", false);
    lp.set("produce_cell_output", true);
    lp.set("const_weights", false);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {X, W, R, B};

    std::vector<MatShape> inShapes, outShapes, internalShapes;
    std::vector<cv::dnn::MatType> inTypes, outTypes, internalTypes;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        inShapes.push_back(shape(inputs[i]));
        inTypes.push_back(inputs[i].type());
    }

    const int slots = 3;   // Y, Y_h (unused) and Y_c
    layer->getMemoryShapes(inShapes, slots, outShapes, internalShapes);
    ASSERT_EQ(outShapes.size(), (size_t)slots);
    EXPECT_EQ(outShapes[0], shape(T, 1, N, H));
    EXPECT_EQ(outShapes[1], shape(1, N, H));   // unused Y_h slot
    EXPECT_EQ(outShapes[2], shape(1, N, H));   // Y_c
    layer->getTypes(inTypes, slots, (int)internalShapes.size(), outTypes, internalTypes);

    std::vector<Mat> outputs, internals;
    for (int i = 0; i < slots; i++)
        outputs.push_back(Mat(outShapes[i], outTypes[i]));
    for (size_t i = 0; i < internalShapes.size(); i++)
        internals.push_back(Mat(internalShapes[i], internalTypes[i]));
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    Mat Y, Yh, Yc;
    lstm2Reference(X, W, R, B, H, false, std::vector<int>(), Y, Yh, Yc);
    normAssert(outputs[0], Y, "LSTM2(Y_c without Y_h) Y", 1e-4, 1e-4);
    normAssert(outputs[2], Yc, "LSTM2(Y_c without Y_h) Y_c", 1e-4, 1e-4);
}


class Layer_RNN_Test : public ::testing::Test
{
public:
    int nX, nH, nO, nT, nS;
    Mat Whh, Wxh, bh, Who, bo;
    Ptr<RNNLayer> layer;

    std::vector<Mat> inputs, outputs;

    Layer_RNN_Test()
    {
        nT = 3;
        nS = 5;
        nX = 31;
        nH = 64;
        nO = 100;

        Whh = Mat::ones(nH, nH, CV_32F);
        Wxh = Mat::ones(nH, nX, CV_32F);
        bh  = Mat::ones(nH, 1, CV_32F);
        Who = Mat::ones(nO, nH, CV_32F);
        bo  = Mat::ones(nO, 1, CV_32F);

        layer = RNNLayer::create(LayerParams());
        layer->setProduceHiddenOutput(true);
        layer->setWeights(Wxh, bh, Whh, Who, bo);
    }
};

TEST_F(Layer_RNN_Test, get_set_test)
{
    int sz[] = { nT, nS, 1, nX };
    Mat inp(4, sz, CV_32F);
    randu(inp, -1., 1.);
    inputs.push_back(inp);
    runLayer(layer, inputs, outputs);

    EXPECT_EQ(outputs.size(), 2u);
    EXPECT_EQ(shape(outputs[0]), shape(nT, nS, nO));
    EXPECT_EQ(shape(outputs[1]), shape(nT, nS, nH));
}

TEST(Layer_MHARoPe_Test_Accuracy_with_, Pytorch)
{
    Mat QKV = blobFromNPY(_tf("mha_rope.QKV.npy"));
    Mat QKV_bias = blobFromNPY(_tf("mha_rope.QKV_bias.npy"));
    std::vector<int> qkv_hidden_sizes = { 256, 256, 256 };
    LayerParams mhaParams;
    mhaParams.blobs.resize(2);
    mhaParams.blobs[0] = QKV;
    mhaParams.blobs[1] = QKV_bias;
    mhaParams.set("num_heads", 4);
    mhaParams.set(
        "qkv_hidden_sizes",
        DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size())
    );
    mhaParams.set("do_rotary", true);

    Ptr<AttentionLayer> layer = AttentionLayer::create(mhaParams);
    Mat inp = blobFromNPY(_tf("mha_rope.input.npy"));
    std::vector<Mat> inputs(1, inp), outputs;
    runLayer(layer, inputs, outputs);
    Mat h_t_reference = blobFromNPY(_tf("mha_rope.output.npy"));
    normAssert(h_t_reference, outputs[0]);
}

static void runRotaryEmbedding(int64_t pos0, int64_t pos1, int dim_head, int cache_width,
                               std::vector<Mat>& outputs, int input_type = CV_32F)
{
    const int B = 1, S = 2, num_heads = 1, seq_len_max = 8;

    Mat input(std::vector<int>{B, S, num_heads * dim_head}, input_type, Scalar(1.f));
    Mat cos_cache(std::vector<int>{seq_len_max, cache_width}, CV_32F, Scalar(0.5f));
    Mat sin_cache(std::vector<int>{seq_len_max, cache_width}, CV_32F, Scalar(0.5f));
    Mat pos(std::vector<int>{B, S}, CV_64S);
    pos.at<int64_t>(0, 0) = pos0;
    pos.at<int64_t>(0, 1) = pos1;

    LayerParams lp;
    lp.set("num_heads", num_heads);
    std::vector<Mat> inputs{input, cos_cache, sin_cache, pos};
    runLayer(RotaryEmbeddingLayer::create(lp), inputs, outputs);
}

TEST(Layer_RotaryEmbedding, gather_position_ids)
{
    std::vector<Mat> outputs;
    runRotaryEmbedding(0, 1, 4, 2, outputs);
    ASSERT_EQ(1u, outputs.size());
    // real = 1*0.5 - 1*0.5, imag = 1*0.5 + 1*0.5
    Mat ref(std::vector<int>{1, 2, 4}, CV_32F);
    float* r = ref.ptr<float>();
    for (int t = 0; t < 2; ++t)
    {
        r[t * 4 + 0] = r[t * 4 + 1] = 0.f;
        r[t * 4 + 2] = r[t * 4 + 3] = 1.f;
    }
    normAssert(ref, outputs[0]);
}

TEST(Layer_RotaryEmbedding, rejects_negative_position_id)
{
    std::vector<Mat> outputs;
    try
    {
        runRotaryEmbedding(-1, 0, 4, 2, outputs);
        FAIL() << "negative position id was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_EQ(cv::Error::StsOutOfRange, e.code);
    }
}

TEST(Layer_RotaryEmbedding, rejects_cache_width_mismatch)
{
    std::vector<Mat> outputs;
    // the cache rows are strided by rotary_dim / 2, so their width must be exactly that:
    // dim_head 8 needs width 4, and a wider cache would be read with the wrong stride
    EXPECT_THROW(runRotaryEmbedding(0, 1, 8, 2, outputs), cv::Exception);
    EXPECT_THROW(runRotaryEmbedding(0, 1, 4, 4, outputs), cv::Exception);
}

TEST(Layer_RotaryEmbedding, rejects_fp16_input)
{
    // the kernels compute in float32; a 2-byte input must not be reinterpreted as float32
    std::vector<Mat> outputs;
    EXPECT_THROW(runRotaryEmbedding(0, 1, 4, 2, outputs, CV_16F), cv::Exception);
}

TEST(Layer_RotaryEmbedding, rejects_num_heads_mismatch_4d)
{
    const int B = 1, H = 2, S = 2, D = 4;
    Mat input(std::vector<int>{B, H, S, D}, CV_32F, Scalar(1.f));
    Mat cos_cache(std::vector<int>{B, S, D / 2}, CV_32F, Scalar(0.5f));
    Mat sin_cache(std::vector<int>{B, S, D / 2}, CV_32F, Scalar(0.5f));
    std::vector<Mat> inputs{input, cos_cache, sin_cache};
    std::vector<Mat> outputs;

    LayerParams lp;
    runLayer(RotaryEmbeddingLayer::create(lp), inputs, outputs);
    ASSERT_EQ(1u, outputs.size());

    // 4d input defines the head count; a larger num_heads attribute would index past the tensor
    lp.set("num_heads", H + 1);
    EXPECT_THROW(runLayer(RotaryEmbeddingLayer::create(lp), inputs, outputs), cv::Exception);
}

TEST(Layer_Attention, rank4_input_matches_rank3)
{
    const int B0 = 2, B1 = 3, S = 17, C = 64, NH = 4;
    std::vector<int> qkv_hidden_sizes = { C, C, C };
    Mat W(std::vector<int>{C, 3 * C}, CV_32F), bias(std::vector<int>{3 * C}, CV_32F);
    randu(W, -1.f, 1.f);
    randu(bias, -1.f, 1.f);
    LayerParams lp;
    lp.blobs.push_back(W);
    lp.blobs.push_back(bias);
    lp.set("num_heads", NH);
    lp.set("qkv_hidden_sizes", DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size()));

    Mat x4(std::vector<int>{B0, B1, S, C}, CV_32F);
    randu(x4, -1.f, 1.f);
    Mat x3 = x4.reshape(1, std::vector<int>{B0 * B1, S, C});
    std::vector<Mat> in4(1, x4), in3(1, x3), out4, out3;
    // As recorded by the fusion for a QKV reshape to [B0 * B1, S, H, D].
    LayerParams lp4 = lp;
    int batch_dims[] = {1, 0, 1}, inferred[] = {-1};
    lp4.set("qkv_batch", DictValue::arrayInt(batch_dims, 3));
    lp4.set("qkv_seq", DictValue::arrayInt(inferred, 1));
    runLayer(AttentionLayer::create(lp4), in4, out4);
    runLayer(AttentionLayer::create(lp), in3, out3);

    EXPECT_EQ(shape(out4[0]), shape(x4));
    normAssert(out3[0].reshape(1, std::vector<int>{B0, B1, S, C}), out4[0]);
}

// The fusion records how the replaced QKV reshape grouped the tokens, as {factor, input dims...} or
// {-1} for inferred. Any grouping is a view of the same tokens; without a record the input is 3D.
TEST(Layer_Attention, groups_tokens_like_the_qkv_reshape)
{
    // C divides the 48 tokens, so a grouping by the hidden dim is not caught by the count alone.
    const int B0 = 2, B1 = 3, S = 8, C = 16, NH = 4;
    std::vector<int> qkv_hidden_sizes = { C, C, C };
    Mat W(std::vector<int>{C, 3 * C}, CV_32F), bias(std::vector<int>{3 * C}, CV_32F);
    randu(W, -1.f, 1.f);
    randu(bias, -1.f, 1.f);
    LayerParams lp;
    lp.blobs.push_back(W);
    lp.blobs.push_back(bias);
    lp.set("num_heads", NH);
    lp.set("qkv_hidden_sizes", DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size()));

    auto grouped = [&](std::vector<int> batch, std::vector<int> seq) {
        LayerParams p = lp;
        p.set("qkv_batch", DictValue::arrayInt(batch.data(), (int)batch.size()));
        p.set("qkv_seq", DictValue::arrayInt(seq.data(), (int)seq.size()));
        return p;
    };
    auto run = [](const LayerParams& p, const Mat& x) {
        std::vector<Mat> in(1, x), out;
        runLayer(AttentionLayer::create(p), in, out);
        return out[0];
    };
    auto rejects = [](const LayerParams& p, const MatShape& inp) {
        std::vector<MatShape> outs, internals;
        EXPECT_ANY_THROW(AttentionLayer::create(p)->getMemoryShapes({inp}, 1, outs, internals));
    };

    Mat x4(std::vector<int>{B0, B1, S, C}, CV_32F);
    randu(x4, -1.f, 1.f);
    // A QKV reshape to [B0, B1 * S, H, D]: each B0 item attends over all of its B1 * S tokens.
    Mat ref = run(lp, x4.reshape(1, std::vector<int>{B0, B1 * S, C}));
    ref = ref.reshape(1, std::vector<int>{B0, B1, S, C});
    normAssert(ref, run(grouped({1, 0}, {1, 1, 2}), x4));
    normAssert(ref, run(grouped({B0}, {-1}), x4));
    normAssert(ref, run(grouped({-1}, {1, 1, 2}), x4));
    normAssert(ref, run(grouped({1, -4}, {1, -3, -2}), x4));

    rejects(lp, shape(x4));
    rejects(grouped({5}, {-1}), shape(x4));
    rejects(grouped({1, 3}, {-1}), shape(x4));
}

typedef testing::TestWithParam<tuple<int, int> > Layer_Attention_v_hidden;
TEST_P(Layer_Attention_v_hidden, qk_v_head_sizes_differ)
{
    // The output width is Hv, which may be smaller or larger than the input width C.
    const int Hv = get<0>(GetParam()), output_ndims = get<1>(GetParam());
    const int B = 2, S = 9, C = 32, NH = 2, Hqk = C / 2, N = 2 * Hqk + Hv;
    const int dqk = Hqk / NH, dv = Hv / NH;
    std::vector<int> qkv_hidden_sizes = { Hqk, Hqk, Hv };
    Mat W(C, N, CV_32F), bias(std::vector<int>{N}, CV_32F), x(std::vector<int>{B, S, C}, CV_32F);
    randu(W, -1.f, 1.f); randu(bias, -1.f, 1.f); randu(x, -1.f, 1.f);
    LayerParams lp;
    lp.blobs.push_back(W);
    lp.blobs.push_back(bias);
    lp.set("num_heads", NH);
    lp.set("qkv_hidden_sizes", DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size()));
    lp.set("output_ndims", output_ndims);
    std::vector<Mat> in(1, x), out;
    runLayer(AttentionLayer::create(lp), in, out);

    Mat P = x.reshape(1, B * S) * W + repeat(Mat(1, N, CV_32F, bias.ptr<float>()), B * S, 1);
    Mat ref(B * S, Hv, CV_32F);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < NH; h++) {
            Mat rows = P.rowRange(b * S, (b + 1) * S);
            Mat q = rows.colRange(h * dqk, (h + 1) * dqk);
            Mat k = rows.colRange(Hqk + h * dqk, Hqk + (h + 1) * dqk);
            Mat v = rows.colRange(2 * Hqk + h * dv, 2 * Hqk + (h + 1) * dv);
            Mat s = q * k.t() * (1.0 / std::sqrt((double)dqk));
            for (int r = 0; r < S; r++) {
                double mx; minMaxLoc(s.row(r), nullptr, &mx);
                Mat e; exp(s.row(r) - mx, e);
                Mat(e / sum(e)[0]).copyTo(s.row(r));
            }
            Mat(s * v).copyTo(ref(Range(b * S, (b + 1) * S), Range(h * dv, (h + 1) * dv)));
        }
    std::vector<int> ref_shape = output_ndims == 3 ? std::vector<int>{B, S, Hv} : std::vector<int>{B * S, Hv};
    ASSERT_EQ(MatShape(ref_shape), out[0].shape());
    normAssert(ref.reshape(1, ref_shape), out[0]);
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_Attention_v_hidden, Combine(
    Values(16, 32, 48),  // Hv < C, Hv == C, Hv > C
    Values(3, 2)         // output_ndims
));

// 600 tokens give three blocks of 256 keys, the last one partial
TEST(Layer_Attention, flash_across_kv_blocks)
{
    ScopedNoMlas noMlas;
    const int B = 2, S = 600, C = 32, NH = 2, d = C / NH;
    std::vector<int> qkv_hidden_sizes = { C, C, C };
    Mat W(C, 3 * C, CV_32F), bias(std::vector<int>{3 * C}, CV_32F), x(std::vector<int>{B, S, C}, CV_32F);
    randu(W, -0.3f, 0.3f); randu(bias, -0.3f, 0.3f); randu(x, -1.f, 1.f);
    LayerParams lp;
    lp.blobs.push_back(W);
    lp.blobs.push_back(bias);
    lp.set("num_heads", NH);
    lp.set("qkv_hidden_sizes", DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size()));
    Ptr<AttentionLayer> layer = AttentionLayer::create(lp);

    std::vector<MatShape> outShapes, internals;
    layer->getMemoryShapes({shape(x)}, 1, outShapes, internals);
    EXPECT_EQ((size_t)1, internals[1].total()) << "no S x S score matrix without a mask";

    std::vector<Mat> in(1, x), out;
    runLayer(layer, in, out);

    Mat P = x.reshape(1, B * S) * W + repeat(Mat(1, 3 * C, CV_32F, bias.ptr<float>()), B * S, 1);
    Mat ref(B * S, C, CV_32F);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < NH; h++) {
            Mat rows = P.rowRange(b * S, (b + 1) * S);
            Mat q = rows.colRange(h * d, (h + 1) * d);
            Mat k = rows.colRange(C + h * d, C + (h + 1) * d);
            Mat v = rows.colRange(2 * C + h * d, 2 * C + (h + 1) * d);
            Mat s = q * k.t() * (1.0 / std::sqrt((double)d));
            for (int r = 0; r < S; r++) {
                double mx; minMaxLoc(s.row(r), nullptr, &mx);
                Mat e; exp(s.row(r) - mx, e);
                Mat(e / sum(e)[0]).copyTo(s.row(r));
            }
            Mat(s * v).copyTo(ref(Range(b * S, (b + 1) * S), Range(h * d, (h + 1) * d)));
        }
    normAssert(ref.reshape(1, std::vector<int>{B, S, C}), out[0]);
}

// The additive mask is applied per score tile; shapes broadcast right-aligned to [B, NH, S, S].
TEST(Layer_Attention, flash_with_mask)
{
    const int B = 2, S = 600, C = 32, NH = 2, d = C / NH;
    std::vector<int> qkv_hidden_sizes = { C, C, C };
    Mat W(C, 3 * C, CV_32F), bias(std::vector<int>{3 * C}, CV_32F), x(std::vector<int>{B, S, C}, CV_32F);
    randu(W, -0.3f, 0.3f); randu(bias, -0.3f, 0.3f); randu(x, -1.f, 1.f);
    LayerParams lp;
    lp.blobs.push_back(W);
    lp.blobs.push_back(bias);
    lp.set("num_heads", NH);
    lp.set("qkv_hidden_sizes", DictValue::arrayInt(&qkv_hidden_sizes[0], qkv_hidden_sizes.size()));
    Mat P = x.reshape(1, B * S) * W + repeat(Mat(1, 3 * C, CV_32F, bias.ptr<float>()), B * S, 1);

    const std::vector<std::vector<int> > maskShapes = { {S, S}, {B, 1, 1, S}, {B, NH, S, S}, {NH, S, 1} };
    for (const std::vector<int>& ms : maskShapes)
    {
        SCOPED_TRACE(cv::format("mask %s", MatShape(ms).str().c_str()));
        Mat mask(ms, CV_32F);
        randu(mask, -2.f, 2.f);
        if (ms.back() == S)
        {
            // every 7th key is masked out completely
            Mat rows = mask.reshape(1, (int)(mask.total() / S));
            for (int j = 3; j < S; j += 7)
                rows.col(j).setTo(-INFINITY);
        }
        auto maskAt = [&](int b, int h, int q, int k) {
            const int idx[4] = {b, h, q, k}, nd = (int)ms.size();
            size_t ofs = 0;
            for (int t = 0; t < nd; t++)
                ofs = ofs * ms[t] + (ms[t] == 1 ? 0 : idx[4 - nd + t]);
            return mask.ptr<float>()[ofs];
        };

        Ptr<AttentionLayer> layer = AttentionLayer::create(lp);
        std::vector<MatShape> outShapes, internals;
        layer->getMemoryShapes({shape(x), shape(mask)}, 1, outShapes, internals);
        EXPECT_EQ((size_t)1, internals[1].total()) << "no S x S score matrix with a mask";

        std::vector<Mat> in{x, mask}, out;
        runLayer(layer, in, out);

        Mat ref(B * S, C, CV_32F);
        for (int b = 0; b < B; b++)
            for (int h = 0; h < NH; h++) {
                Mat rows = P.rowRange(b * S, (b + 1) * S);
                Mat q = rows.colRange(h * d, (h + 1) * d);
                Mat k = rows.colRange(C + h * d, C + (h + 1) * d);
                Mat v = rows.colRange(2 * C + h * d, 2 * C + (h + 1) * d);
                Mat s = q * k.t() * (1.0 / std::sqrt((double)d));
                for (int r = 0; r < S; r++) {
                    float* sr = s.ptr<float>(r);
                    for (int j = 0; j < S; j++)
                        sr[j] += maskAt(b, h, r, j);
                    double mx; minMaxLoc(s.row(r), nullptr, &mx);
                    Mat e; exp(s.row(r) - mx, e);
                    Mat(e / sum(e)[0]).copyTo(s.row(r));
                }
                Mat(s * v).copyTo(ref(Range(b * S, (b + 1) * S), Range(h * d, (h + 1) * d)));
            }
        normAssert(ref.reshape(1, std::vector<int>{B, S, C}), out[0]);
    }
}

// Plain attention in double: Y[b, i, h*Dv + :] = softmax(Q K^T / scale) V, with K given transposed.
static Mat referenceSDPA(const Mat& Q, const Mat& KT, const Mat& V, double scale)
{
    const int B = Q.size[0], H = Q.size[1], Sq = Q.size[2], D = Q.size[3];
    const int Skv = V.size[2], Dv = V.size[3];
    Mat Y(std::vector<int>{B, Sq, H * Dv}, CV_32F);
    std::vector<double> s(Skv);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < Sq; i++)
            {
                const float* q = Q.ptr<float>(b, h) + (size_t)i * D;
                const float* kt = KT.ptr<float>(b, h);
                const float* v = V.ptr<float>(b, h);
                double mx = -DBL_MAX, sum = 0;
                for (int j = 0; j < Skv; j++)
                {
                    double d = 0;
                    for (int c = 0; c < D; c++)
                        d += (double)q[c] * kt[(size_t)c * Skv + j];
                    s[j] = d / scale;
                    mx = std::max(mx, s[j]);
                }
                for (int j = 0; j < Skv; j++)
                    sum += (s[j] = std::exp(s[j] - mx));
                float* y = Y.ptr<float>(b, i) + h * Dv;
                for (int c = 0; c < Dv; c++)
                {
                    double acc = 0;
                    for (int j = 0; j < Skv; j++)
                        acc += s[j] * v[(size_t)j * Dv + c];
                    y[c] = (float)(acc / sum);
                }
            }
    return Y;
}

// B, H, Sq, Skv, D, Dv, input range: several Q and K/V blocks (256), Dv != D and large scores.
typedef testing::TestWithParam<tuple<int, int, int, int, int, int, float> > Test_SDPA_Accuracy;
TEST_P(Test_SDPA_Accuracy, Accuracy)
{
    // Without MLAS the SDPA layer runs flashAttention(): the core engine kernel on AArch64, the generic loop elsewhere.
    ScopedNoMlas noMlas;
    const int B = get<0>(GetParam()), H = get<1>(GetParam()), Sq = get<2>(GetParam()), Skv = get<3>(GetParam());
    const int D = get<4>(GetParam()), Dv = get<5>(GetParam());
    const float range = get<6>(GetParam());
    Mat Q(std::vector<int>{B, H, Sq, D}, CV_32F), KT(std::vector<int>{B, H, D, Skv}, CV_32F);
    Mat V(std::vector<int>{B, H, Skv, Dv}, CV_32F);
    RNG& rng = theRNG();
    rng.fill(Q, RNG::UNIFORM, -range, range);
    rng.fill(KT, RNG::UNIFORM, -range, range);
    rng.fill(V, RNG::UNIFORM, -1.f, 1.f);
    const double scale = std::sqrt((double)D);

    LayerParams lp;
    lp.type = "SDPA";
    lp.name = "sdpa";
    lp.set("scale", (float)scale);
    Net net;
    const int id = net.addLayer(lp.name, lp.type, lp);
    net.connect(0, 0, id, 0);
    net.connect(0, 1, id, 1);
    net.connect(0, 2, id, 2);
    net.setInputsNames({"q", "kt", "v"});
    net.setInput(Q, "q");
    net.setInput(KT, "kt");
    net.setInput(V, "v");
    Mat out = net.forward();

    Mat ref = referenceSDPA(Q, KT, V, scale);
    ASSERT_EQ(ref.total(), out.total());
    EXPECT_LE(cvtest::norm(ref.reshape(1, 1), out.reshape(1, 1), NORM_INF), 2e-5);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_SDPA_Accuracy, testing::Values(
    make_tuple(1, 2, 7, 5, 16, 16, 1.f),
    make_tuple(2, 3, 50, 50, 64, 64, 1.f),
    make_tuple(1, 2, 300, 600, 48, 40, 1.f),
    make_tuple(2, 2, 257, 513, 32, 24, 1.f),
    make_tuple(1, 2, 64, 700, 64, 32, 6.f)));

typedef testing::TestWithParam<tuple<Vec4i, Vec2i, bool> > Scale_untrainable;
TEST_P(Scale_untrainable, Accuracy)
{
    Vec4i inpShapeVec = get<0>(GetParam());
    int axis = get<1>(GetParam())[0];
    int weightsDims = get<1>(GetParam())[1];
    bool testFusion = get<2>(GetParam());
    const int inpShape[] = {inpShapeVec[0], inpShapeVec[1], inpShapeVec[2], inpShapeVec[3]};

    // Create a network with two inputs. Scale layer multiplies a first input to
    // a second one. See http://caffe.berkeleyvision.org/tutorial/layers/scale.html
    Net net;
    // Check that this version of Scale layer won't be fused with Convolution layer.
    if (testFusion)
    {
        LayerParams lp;
        lp.set("kernel_size", 1);
        lp.set("num_output", 3);
        lp.set("group", 3);
        lp.set("bias_term", false);
        lp.type = "Convolution";
        lp.name = "testConv";

        std::vector<int> weightsShape(4);
        weightsShape[0] = 3;  // #outChannels
        weightsShape[1] = 1;  // #inpChannels / group
        weightsShape[2] = 1;  // height
        weightsShape[3] = 1;  // width
        Mat weights(weightsShape, CV_32F);
        weights.setTo(1);
        lp.blobs.push_back(weights);
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    LayerParams lp;
    lp.type = "Scale";
    lp.name = "testLayer";
    lp.set("axis", axis);
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    Mat input(4, inpShape, CV_32F);
    Mat weights(weightsDims, &inpShape[axis], CV_32F);
    randu(input, -1, 1);
    randu(weights, -1, 1);

    std::vector<String> inpNames(2);
    inpNames[0] = "scale_input";
    inpNames[1] = "scale_weights";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(weights, inpNames[1]);
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    Mat out = net.forward();

    Mat ref(input.size, CV_32F);
    float* inpData = (float*)input.data;
    float* refData = (float*)ref.data;
    float* weightsData = (float*)weights.data;
    int spatialSize = 1;
    for (int i = axis + weightsDims; i < 4; ++i)
        spatialSize *= inpShape[i];
    for (int i = 0; i < ref.total(); ++i)
    {
        float w = weightsData[(i / spatialSize) % weights.total()];
        refData[i] = inpData[i] * w;
    }
    normAssert(out, ref);
}

INSTANTIATE_TEST_CASE_P(Layer_Test, Scale_untrainable, Combine(
/*input size*/   Values(Vec4i(2, 3, 4, 5)),
/*axis, #dims*/  Values(Vec2i(0, 1), Vec2i(0, 2), Vec2i(0, 3), Vec2i(0, 4),
                                     Vec2i(1, 1), Vec2i(1, 2), Vec2i(1, 3),
                                                  Vec2i(2, 1), Vec2i(2, 2),
                                                               Vec2i(3, 1)),
/*conv fusion*/  testing::Bool()
));

typedef testing::TestWithParam<tuple<Vec4i, Vec4i, int, int, int> > Crop;
TEST_P(Crop, Accuracy)
{
    Vec4i inpShapeVec = get<0>(GetParam());
    Vec4i sizShapeVec = get<1>(GetParam());
    int axis = get<2>(GetParam());
    int numOffsets = get<3>(GetParam());
    int offsetVal = get<4>(GetParam());
    const int inpShape[] = {inpShapeVec[0], inpShapeVec[1], inpShapeVec[2], inpShapeVec[3]};
    const int sizShape[] = {sizShapeVec[0], sizShapeVec[1], sizShapeVec[2], sizShapeVec[3]};

    // Create a network with two inputs. Crop layer crops a first input to
    // the size of a second one.
    // See http://caffe.berkeleyvision.org/tutorial/layers/crop.html
    Net net;

    LayerParams lp;
    lp.name = "testCrop";
    lp.type = "Crop";
    lp.set("axis", axis);
    if (numOffsets > 0)
    {
        std::vector<int> offsets(numOffsets, offsetVal);
        lp.set("offset", DictValue::arrayInt<int*>(&offsets[0], offsets.size()));
    }
    else
        offsetVal = 0;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    Mat inpImage(4, inpShape, CV_32F);
    Mat sizImage(4, sizShape, CV_32F);
    randu(inpImage, -1, 1);
    randu(sizImage, -1, 1);

    std::vector<String> inpNames(2);
    inpNames[0] = "cropImage";
    inpNames[1] = "sizImage";
    net.setInputsNames(inpNames);
    net.setInput(inpImage, inpNames[0]);
    net.setInput(sizImage, inpNames[1]);
    net.setPreferableBackend(DNN_BACKEND_OPENCV);

    // There are a few conditions that represent invalid input to the crop
    // layer, so in those cases we want to verify an exception is thrown.

    bool shouldThrowException = false;
    if (numOffsets > 1 && numOffsets != 4 - axis)
        shouldThrowException = true;
    else
        for (int i = axis; i < 4; i++)
            if (sizShape[i] + offsetVal > inpShape[i])
                shouldThrowException = true;

    Mat out;
    if (shouldThrowException)
    {
        ASSERT_ANY_THROW(out = net.forward());
        return;
    }
    else
        out = net.forward();

    // Finally, compare the cropped output blob from the DNN layer (out)
    // to a reference blob (ref) that we compute here.

    std::vector<Range> crop_range;
    crop_range.resize(4, Range::all());
    for (int i = axis; i < 4; i++)
        crop_range[i] = Range(offsetVal, sizShape[i] + offsetVal);

    Mat ref(sizImage.size, CV_32F);
    inpImage(&crop_range[0]).copyTo(ref);
    normAssert(out, ref);
}

INSTANTIATE_TEST_CASE_P(Layer_Test, Crop, Combine(
/*input blob shape*/    Values(Vec4i(1, 3, 20, 30)),
/*cropsize blob shape*/ Values(Vec4i(1, 3, 10, 12)),
/*start axis*/          Values(0, 1, 2),
/*number of offsets*/   Values(0, 1, 2, 4),
/*offset value*/        Values(3, 4)
));

class Test_Caffe_layers : public DNNTestLayer {};

// Check that by default average pooling layer should not count zero padded values
// into the normalization area.
TEST_P(Test_Caffe_layers, Average_pooling_kernel_area)
{
    LayerParams lp;
    lp.name = "testAvePool";
    lp.type = "Pooling";
    lp.set("kernel_size", 2);
    lp.set("stride", 2);
    lp.set("pool", "AVE");

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    // 1 2 | 3
    // 4 5 | 6
    // ----+--
    // 7 8 | 9
    Mat inp = Mat_<float>({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    Mat ref = Mat_<float>({2, 2}, {(1 + 2 + 4 + 5) / 4.f, (3 + 6) / 2.f, (7 + 8) / 2.f, 9});
    Mat tmp = blobFromImage(inp);
    net.setInput(blobFromImage(inp));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat out = net.forward();
    normAssert(out, blobFromImage(ref));
}

// Test PriorBoxLayer in case of no aspect ratios (just squared proposals).
TEST_P(Test_Caffe_layers, PriorBox_squares)
{
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && target == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
    LayerParams lp;
    lp.name = "testPriorBox";
    lp.type = "PriorBox";
    lp.set("min_size", 2);
    lp.set("flip", true);
    lp.set("clip", true);
    float variance[] = {0.1f, 0.1f, 0.2f, 0.2f};
    float aspectRatios[] = {1.0f};  // That should be ignored.
    lp.set("variance", DictValue::arrayReal<float*>(&variance[0], 4));
    lp.set("aspect_ratio", DictValue::arrayReal<float*>(&aspectRatios[0], 1));

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 0, id, 1);  // The second input is an input image. Shapes are used for boxes normalization.
    Mat inp(1, 2, CV_32F);
    randu(inp, -1, 1);
    net.setInput(blobFromImage(inp));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat out = net.forward();

    Mat ref = Mat_<float>({4, 4}, {
            0.0, 0.0, 0.75, 1.0,
            0.25, 0.0, 1.0, 1.0,
            0.1f, 0.1f, 0.2f, 0.2f,
            0.1f, 0.1f, 0.2f, 0.2f
    });
    double l1 = 1e-5;
    if (target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD || target == DNN_TARGET_CUDA_FP16)
        l1 = 2e-5;
    normAssert(out.reshape(1, 4), ref, "", l1);
}

typedef TestWithParam<tuple<int, int> > Layer_Test_DWconv_Prelu;
TEST_P(Layer_Test_DWconv_Prelu, Accuracy)
{
    // Test case
    // input       img size 3x16x16  value all 1
    //   |
    //   v
    // dw_conv     weight[0]=-1 weight[1]=-2 weight[2]=-3   bias={1,2,3}
    //   |
    //   v
    // prelu       weight={1,2,3}
    //   |
    //   v
    // output      out size 3x14x14  if right: out[0]=-8 out[0]=-32 out[0]=-72
    //             but current opencv output: out[0]=-24 out[0]=-48 out[0]=-72

    const int num_input = get<0>(GetParam());   //inpChannels
    const int group = 3;                        //outChannels=group when group>1
    const int num_output = get<1>(GetParam());
    const int kernel_depth = num_input/group;
    CV_Assert_N(num_output >= group, num_output % group == 0, num_input % group == 0);

    Net net;
    //layer 1: dwconv
    LayerParams lp;
    lp.name = "dwconv";
    lp.type = "Convolution";
    lp.set("kernel_size", 3);
    lp.set("num_output", num_output);
    lp.set("pad", 0);
    lp.set("group", group);
    lp.set("stride", 1);
    lp.set("engine", "CAFFE");
    lp.set("bias_term", "true");

    std::vector<int> weightsShape(4);
    weightsShape[0] = num_output;   // #outChannels
    weightsShape[1] = kernel_depth; // #inpChannels / group
    weightsShape[2] = 3;            // height
    weightsShape[3] = 3;            // width
    Mat weights(weightsShape, CV_32F, Scalar(1));

    //assign weights
    for (int i = 0; i < weightsShape[0]; ++i)
    {
        for (int j = 0; j < weightsShape[1]; ++j)
        {
            for (int k = 0; k < weightsShape[2]; ++k)
            {
                for (int l = 0; l < weightsShape[3]; ++l)
                {
                    weights.ptr<float>(i, j, k)[l]=-1*(i+1);
                }
            }
        }
    }
    lp.blobs.push_back(weights);

    //assign bias
    Mat bias(1, num_output, CV_32F, Scalar(1));
    for (int i = 0; i < 1; ++i)
    {
        for (int j = 0; j < num_output; ++j)
        {
            bias.ptr<float>(i)[j]=j+1;
        }
    }
    lp.blobs.push_back(bias);
    net.addLayerToPrev(lp.name, lp.type, lp);

    //layer 2: prelu
    LayerParams lpr;
    lpr.name = "dw_relu";
    lpr.type = "PReLU";
    Mat weightsp(1, num_output, CV_32F, Scalar(1));

    //assign weights
    for (int i = 0; i < 1; ++i)
    {
        for (int j = 0; j < num_output; ++j)
        {
            weightsp.ptr<float>(i)[j]=j+1;
        }
    }

    lpr.blobs.push_back(weightsp);
    net.addLayerToPrev(lpr.name, lpr.type, lpr);

    int shape[] = {1, num_input, 16, 16};
    Mat in_blob(4, &shape[0], CV_32FC1, Scalar(1));

    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.enableWinograd(false);
    net.setInput(in_blob);
    Mat out = net.forward();

    //assign target
    std::vector<int> outShape(4);
    outShape[0] = 1;
    outShape[1] = num_output;       // outChannels
    outShape[2] = 14;          // height
    outShape[3] = 14;          // width
    Mat target(outShape, CV_32F, Scalar(1));
    for (int i = 0; i < outShape[0]; ++i)
    {
        for (int j = 0; j < outShape[1]; ++j)
        {
            for (int k = 0; k < outShape[2]; ++k)
            {
                for (int l = 0; l < outShape[3]; ++l)
                {
                    target.ptr<float>(i, j, k)[l]=(-9*kernel_depth*(j+1)+j+1)*(j+1);
                }
            }
        }
    }

    normAssert(out, target);
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_DWconv_Prelu, Combine(Values(3, 6), Values(3, 6)));

#ifdef HAVE_INF_ENGINE
// Using Intel's Model Optimizer generate .xml and .bin files:
// ./ModelOptimizer -w /path/to/caffemodel -d /path/to/prototxt \
//                  -p FP32 -i -b ${batch_size} -o /path/to/output/folder
typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_Convolution_DLDT;
TEST_P(Layer_Test_Convolution_DLDT, multithreading)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    if (backendId != DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && backendId != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        throw SkipTestException("No support for async forward");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    std::string xmlPath = _tf("layer_convolution.xml");
    std::string binPath = _tf("layer_convolution.bin");
    Net firstNet = readNet(xmlPath, binPath);
    Net secondNet = readNet(xmlPath, binPath);
    Mat inp = blobFromNPY(_tf("blob.npy"));

    firstNet.setInput(inp);
    secondNet.setInput(inp);
    firstNet.setPreferableBackend(backendId);
    firstNet.setPreferableTarget(targetId);
    secondNet.setPreferableBackend(backendId);
    secondNet.setPreferableTarget(targetId);

    Mat out1, out2;
    std::thread t1([&]{out1 = firstNet.forward();});
    std::thread t2([&]{out2 = secondNet.forward();});

    t1.join();
    t2.join();

    Mat ref = blobFromNPY(_tf("layer_convolution.npy"));
    double l1 = (targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD) ? 1.5e-3 : 1e-5;
    double lInf = (targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD) ? 1.8e-2 : 1e-4;
    normAssert(out1, ref, "first thread", l1, lInf);
    normAssert(out2, ref, "second thread", l1, lInf);
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Convolution_DLDT,
    dnnBackendsAndTargetsIE()
);

// 1. Create a .prototxt file with the following network:
// layer {
//   type: "Input" name: "data" top: "data"
//   input_param { shape { dim: 1 dim: 2 dim: 3 } }
// }
// layer {
//   type: "Input" name: "second_input" top: "second_input"
//   input_param { shape { dim: 1 dim: 2 dim: 3 } }
// }
// layer {
//  type: "Eltwise" name: "output" top: "output"
//  bottom: "data" bottom: "second_input"
//  eltwise_param { operation: SUM }
// }
//
// 2. Create a .caffemodel file using Caffe:
//
// import caffe
// net = caffe.Net('/path/to/prototxt', caffe.TEST)
// net.save('/path/to/caffemodel')
//
// 3. Convert using ModelOptimizer.
typedef testing::TestWithParam<tuple<int, int, Target, std::vector<int> > > Test_DLDT_two_inputs_3dim;
TEST_P(Test_DLDT_two_inputs_3dim, as_IR)
{
    int firstInpType = get<0>(GetParam());
    int secondInpType = get<1>(GetParam());
    Target targetId = get<2>(GetParam());

    Net net = readNet(_tf("net_two_inputs.xml"), _tf("net_two_inputs.bin"));
    std::vector<int> inpSize = get<3>(GetParam());
    Mat firstInp(3, inpSize.data(), firstInpType);
    Mat secondInp(3, inpSize.data(), secondInpType);
    randu(firstInp, 0, 255);
    randu(secondInp, 0, 255);

    net.setInput(firstInp, "data");
    net.setInput(secondInp, "second_input");
    net.setPreferableTarget(targetId);

    double l1 = ((targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD) &&
                 (firstInpType == CV_32F || secondInpType == CV_32F)) ? 0.06 : 0.0;
    double lInf = ((targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD) &&
                   (firstInpType == CV_32F || secondInpType == CV_32F)) ? 0.23 : 0.0;

    Mat out = net.forward();

    Mat ref;
    cv::add(firstInp, secondInp, ref, Mat(), CV_32F);
    normAssert(out, ref, "", l1, lInf);
}

std::vector< std::vector<int> > list_sizes{ {1, 2, 3}, {3, 2, 1}, {5, 5, 5}, {13, 7, 11} };

INSTANTIATE_TEST_CASE_P(/*nothing*/, Test_DLDT_two_inputs_3dim, Combine(
  Values(CV_8U, CV_32F), Values(CV_8U, CV_32F),
  testing::ValuesIn(getAvailableTargets(DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019)),
  testing::ValuesIn(list_sizes)
));

class UnsupportedLayer : public Layer
{
public:
    UnsupportedLayer(const LayerParams &params) : Layer(params) {}

    static Ptr<Layer> create(const LayerParams& params)
    {
        return Ptr<Layer>(new UnsupportedLayer(params));
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    virtual void forward(cv::InputArrayOfArrays inputs, cv::OutputArrayOfArrays outputs, cv::OutputArrayOfArrays internals) CV_OVERRIDE {}
};

typedef DNNTestLayer Test_DLDT_layers;

static void test_dldt_fused_output(Backend backend, Target target)
{
    static const int kNumChannels = 3;
    Net net;
    {
        LayerParams lp;
        lp.set("kernel_size", 1);
        lp.set("num_output", 3);
        lp.set("bias_term", false);
        lp.type = "Convolution";
        lp.name = "testConv";
        lp.blobs.push_back(Mat({kNumChannels, 1, 1, 1}, CV_32F, Scalar(1)));
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    {
        LayerParams lp;
        lp.set("bias_term", false);
        lp.type = "Scale";
        lp.name = "testScale";
        lp.blobs.push_back(Mat({kNumChannels}, CV_32F, Scalar(1)));
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    {
        LayerParams lp;
        net.addLayerToPrev("unsupported_layer", "Unsupported", lp);
    }
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    net.setInput(Mat({1, 1, 2, 3}, CV_32FC1, Scalar(1)));
    net.forward();
}

TEST_P(Test_DLDT_layers, fused_output)
{
    CV_DNN_REGISTER_LAYER_CLASS(Unsupported, UnsupportedLayer);
    try
    {
        test_dldt_fused_output(backend, target);
    }
    catch (const std::exception& e)
    {
        ADD_FAILURE() << "Exception: " << e.what();
    }
    catch(...)
    {
        ADD_FAILURE() << "Unknown exception";
    }
    LayerFactory::unregisterLayer("Unsupported");
}

TEST_P(Test_DLDT_layers, multiple_networks)
{
    Net nets[2];
    for (int i = 0; i < 2; ++i)
    {
        nets[i].setInputsNames(std::vector<String>(1, format("input_%d", i)));

        LayerParams lp;
        lp.set("kernel_size", 1);
        lp.set("num_output", 1);
        lp.set("bias_term", false);
        lp.type = "Convolution";
        lp.name = format("testConv_%d", i);
        lp.blobs.push_back(Mat({1, 1, 1, 1}, CV_32F, Scalar(1 + i)));
        nets[i].addLayerToPrev(lp.name, lp.type, lp);
        nets[i].setPreferableBackend(backend);
        nets[i].setPreferableTarget(target);
        nets[i].setInput(Mat({1, 1, 2, 3}, CV_32FC1, Scalar(1)));
    }
    Mat out_1 = nets[0].forward();
    Mat out_2 = nets[1].forward();
    // After the second model is initialized we try to receive an output from the first network again.
    out_1 = nets[0].forward();
    normAssert(2 * out_1, out_2);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Test_DLDT_layers, dnnBackendsAndTargets());

#endif  // HAVE_INF_ENGINE

typedef DNNTestLayer Layer_Test_SharedBuffers;

static LayerParams sharedBuffersLayer(const std::string& name, const std::string& type)
{
    LayerParams lp;
    lp.name = name;
    lp.type = type;
    return lp;
}

static LayerParams sharedBuffersConv(const std::string& name, int inC, int outC, int kernel, int pad)
{
    LayerParams lp = sharedBuffersLayer(name, "Convolution");
    lp.set("kernel_size", kernel);
    lp.set("num_output", outC);
    lp.set("pad", pad);
    lp.set("bias_term", true);
    Mat weights({outC, inC, kernel, kernel}, CV_32F);
    theRNG().fill(weights, RNG::UNIFORM, -0.2f, 0.2f);
    Mat bias(1, outC, CV_32F);
    theRNG().fill(bias, RNG::UNIFORM, -0.1f, 0.1f);
    lp.blobs.push_back(weights);
    lp.blobs.push_back(bias);
    return lp;
}

static Mat runSharedBuffersNet(std::vector<LayerParams> layers, const Mat& input, int backend, int target)
{
    Net net;
    for (LayerParams& lp : layers)
        net.addLayerToPrev(lp.name, lp.type, lp);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    net.setInput(input);
    return net.forward().clone();
}

TEST_P(Layer_Test_SharedBuffers, reused_buffer_with_new_shape)
{
    std::vector<LayerParams> layers;
    layers.push_back(sharedBuffersConv("conv1", 3, 16, 3, 1));
    layers.push_back(sharedBuffersLayer("relu1", "ReLU"));
    layers.push_back(sharedBuffersConv("conv2", 16, 8, 3, 1));
    LayerParams pool = sharedBuffersLayer("pool1", "Pooling");
    pool.set("pool", "max");
    pool.set("kernel_size", 2);
    pool.set("stride", 2);
    layers.push_back(pool);
    layers.push_back(sharedBuffersConv("conv3", 8, 32, 1, 0));
    layers.push_back(sharedBuffersLayer("relu2", "ReLU"));
    layers.push_back(sharedBuffersConv("conv4", 32, 4, 3, 1));

    Mat input({2, 3, 32, 32}, CV_32F);
    theRNG().fill(input, RNG::UNIFORM, 0.f, 1.f);

    Mat ref = runSharedBuffersNet(layers, input, DNN_BACKEND_OPENCV, DNN_TARGET_CPU);
    Mat out = runSharedBuffersNet(layers, input, backend, target);
    normAssert(ref, out, "", default_l1, default_lInf);
}

TEST_P(Layer_Test_SharedBuffers, inplace_flatten_then_softmax)
{
    std::vector<LayerParams> layers;
    layers.push_back(sharedBuffersConv("conv1", 3, 6, 3, 1));
    layers.push_back(sharedBuffersLayer("flatten", "Flatten"));
    LayerParams softmax = sharedBuffersLayer("softmax", "Softmax");
    softmax.set("axis", 1);
    layers.push_back(softmax);

    Mat input({2, 3, 8, 8}, CV_32F);
    theRNG().fill(input, RNG::UNIFORM, 0.f, 1.f);

    Mat ref = runSharedBuffersNet(layers, input, DNN_BACKEND_OPENCV, DNN_TARGET_CPU);
    Mat out = runSharedBuffersNet(layers, input, backend, target);
    ASSERT_EQ(shape(ref), shape(out));
    normAssert(ref, out, "", default_l1, default_lInf);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Layer_Test_SharedBuffers, dnnBackendsAndTargets());

// Test a custom layer.
class CustomInterpLayer CV_FINAL : public Layer
{
public:
    CustomInterpLayer(const LayerParams &params) : Layer(params)
    {
        zoomFactor = params.get<int>("zoom_factor", 0);
        outWidth = params.get<int>("width", 0);
        outHeight = params.get<int>("height", 0);
    }

    static Ptr<Layer> create(LayerParams& params)
    {
        return Ptr<Layer>(new CustomInterpLayer(params));
    }

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        const int batchSize = inputs[0][0];
        const int numChannels = inputs[0][1];
        const int inpHeight = inputs[0][2];
        const int inpWidth = inputs[0][3];

        MatShape outShape(4);
        outShape[0] = batchSize;
        outShape[1] = numChannels;
        outShape[2] = outHeight != 0 ? outHeight : (inpHeight + (inpHeight - 1) * (zoomFactor - 1));
        outShape[3] = outWidth != 0 ? outWidth : (inpWidth + (inpWidth - 1) * (zoomFactor - 1));
        outputs.assign(1, outShape);
        return false;
    }

    virtual void finalize(InputArrayOfArrays, OutputArrayOfArrays outputs_arr) CV_OVERRIDE
    {
        std::vector<Mat> outputs;
        outputs_arr.getMatVector(outputs);

        if (!outWidth && !outHeight)
        {
            outHeight = outputs[0].size[2];
            outWidth = outputs[0].size[3];
        }
    }

    // Implementation of this custom layer is based on https://github.com/cdmh/deeplab-public/blob/master/src/caffe/layers/interp_layer.cpp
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

        Mat& inp = inputs[0];
        Mat& out = outputs[0];
        const float* inpData = (float*)inp.data;
        float* outData = (float*)out.data;

        const int batchSize = inp.size[0];
        const int numChannels = inp.size[1];
        const int inpHeight = inp.size[2];
        const int inpWidth = inp.size[3];

        const float rheight = (outHeight > 1) ? static_cast<float>(inpHeight - 1) / (outHeight - 1) : 0.f;
        const float rwidth = (outWidth > 1) ? static_cast<float>(inpWidth - 1) / (outWidth - 1) : 0.f;
        for (int h2 = 0; h2 < outHeight; ++h2)
        {
            const float h1r = rheight * h2;
            const int h1 = h1r;
            const int h1p = (h1 < inpHeight - 1) ? 1 : 0;
            const float h1lambda = h1r - h1;
            const float h0lambda = 1.f - h1lambda;
            for (int w2 = 0; w2 < outWidth; ++w2)
            {
                const float w1r = rwidth * w2;
                const int w1 = w1r;
                const int w1p = (w1 < inpWidth - 1) ? 1 : 0;
                const float w1lambda = w1r - w1;
                const float w0lambda = 1.f - w1lambda;
                const float* pos1 = inpData + h1 * inpWidth + w1;
                float* pos2 = outData + h2 * outWidth + w2;
                for (int c = 0; c < batchSize * numChannels; ++c)
                {
                    pos2[0] =
                      h0lambda * (w0lambda * pos1[0] + w1lambda * pos1[w1p]) +
                      h1lambda * (w0lambda * pos1[h1p * inpWidth] + w1lambda * pos1[h1p * inpWidth + w1p]);
                    pos1 += inpWidth * inpHeight;
                    pos2 += outWidth * outHeight;
                }
            }
        }
    }

private:
    int outWidth, outHeight, zoomFactor;
};

INSTANTIATE_TEST_CASE_P(/*nothing*/, Test_Caffe_layers, dnnBackendsAndTargets());

TEST(Layer_Test_PoolingIndices, Accuracy)
{
    Net net;

    LayerParams lp;
    lp.set("pool", "max");
    lp.set("kernel_w", 2);
    lp.set("kernel_h", 2);
    lp.set("stride_w", 2);
    lp.set("stride_h", 2);
    lp.set("pad_w", 0);
    lp.set("pad_h", 0);
    lp.name = "testLayer.name";  // This test also checks that OpenCV lets use names with dots.
    lp.type = "Pooling";
    net.addLayerToPrev(lp.name, lp.type, lp);

    Mat inp(10, 10, CV_8U);
    randu(inp, 0, 255);

    Mat maxValues(5, 5, CV_32F, Scalar(-1)), indices(5, 5, CV_64S, Scalar(-1));
    for (int y = 0; y < 10; ++y)
    {
        int dstY = y / 2;
        for (int x = 0; x < 10; ++x)
        {
            int dstX = x / 2;
            uint8_t val = inp.at<uint8_t>(y, x);
            if ((float)inp.at<uint8_t>(y, x) > maxValues.at<float>(dstY, dstX))
            {
                maxValues.at<float>(dstY, dstX) = val;
                indices.at<int64_t>(dstY, dstX) = y * 10 + x;
            }
        }
    }
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setInput(blobFromImage(inp));

    std::vector<Mat> outputs;
    net.forward(outputs, lp.name);
    normAssert(maxValues, outputs[0].reshape(1, 5));
    normAssert(indices, outputs[1].reshape(1, 5));
}

// The input shape and the pool type are test parameters, so a failing case names the
// configuration it belongs to.
typedef testing::TestWithParam<tuple<MatShape, bool> > Layer_Test_GlobalPooling;

struct GlobalPoolingParamName
{
    std::string operator()(const testing::TestParamInfo<Layer_Test_GlobalPooling::ParamType>& info) const
    {
        const MatShape sizes = std::get<0>(info.param);
        std::string name = cv::format("N%d", sizes[0]);
        for (size_t i = 1; i < sizes.size(); i++)
            name += cv::format("x%d", sizes[i]);
        return name + (std::get<1>(info.param) ? "_max" : "_ave");
    }
};

TEST_P(Layer_Test_GlobalPooling, NDSpatialDimensions)
{
    const MatShape sizes = std::get<0>(GetParam());
    const bool useMax = std::get<1>(GetParam());
    Mat inp((int)sizes.size(), sizes.data(), CV_32F);
    randu(inp, -1, 1);

    // One row per (batch, channel) plane; the planes are contiguous in memory.
    const int nplanes = sizes[0] * sizes[1];
    Mat planes = inp.reshape(1, nplanes);
    Mat ref(nplanes, 1, CV_32F);
    for (int i = 0; i < nplanes; i++)
    {
        double maxVal;
        cv::minMaxIdx(planes.row(i), NULL, &maxVal);
        const double sum = cv::sum(planes.row(i))[0];
        ref.at<float>(i) = useMax ? (float)maxVal : (float)(sum / planes.cols);
    }

    LayerParams lp;
    lp.name = "testGlobalPooling";
    lp.type = "Pooling";
    lp.set("pool", useMax ? "MAX" : "AVE");
    lp.set("global_pooling", true);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);

    std::vector<Mat> input(1, inp), output;
    runLayer(layer, input, output);

    // Expected output shape is N x C x 1 x ... x 1.
    ASSERT_EQ(output[0].dims, (int)sizes.size());
    for (int d = 2; d < output[0].dims; d++)
        ASSERT_EQ(output[0].size[d], 1) << "d = " << d;

    normAssert(ref, output[0].reshape(1, nplanes), "", 1e-6, 1e-6);
}

TEST_P(Layer_Test_GlobalPooling, QuantizedNDSpatialDimensions)
{
    const MatShape sizes = std::get<0>(GetParam());
    const bool useMax = std::get<1>(GetParam());
    const int nplanes = sizes[0] * sizes[1];
    Mat inp((int)sizes.size(), sizes.data(), CV_8S);
    randu(inp, -100, 100);

    Mat planes = inp.reshape(1, nplanes);
    Mat ref(nplanes, 1, CV_8S);
    for (int i = 0; i < nplanes; i++)
    {
        double maxVal;
        cv::minMaxIdx(planes.row(i), NULL, &maxVal);
        const double sum = cv::sum(planes.row(i))[0];
        ref.at<int8_t>(i) = useMax ? saturate_cast<int8_t>(maxVal)
                                   : saturate_cast<int8_t>(std::round(sum / planes.cols));
    }

    LayerParams lp;
    lp.name = "testGlobalPoolingInt8";
    lp.type = "PoolingInt8";
    lp.set("pool", useMax ? "max" : "ave");
    lp.set("global_pooling", true);
    lp.set("zeropoints", 0);
    lp.set("scales", 1.f);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);

    std::vector<MatShape> inputs(1, shape(inp)), outputs, internals;
    layer->getMemoryShapes(inputs, 1, outputs, internals);
    ASSERT_EQ(outputs[0].size(), sizes.size());
    for (int d = 2; d < (int)outputs[0].size(); d++)
        ASSERT_EQ(outputs[0][d], 1) << "d = " << d;

    std::vector<Mat> input(1, inp), output(1, Mat(outputs[0], CV_8S));
    layer->finalize(input, output);
    layer->forward(input, output, std::vector<Mat>());

    const Mat got = output[0].reshape(1, nplanes);
    for (int j = 0; j < nplanes; j++)
        EXPECT_EQ((int)got.at<int8_t>(j), (int)ref.at<int8_t>(j)) << "j = " << j;
}

// The quantized layer shares the parameters of the float one, so both are checked on two
// spatial dimensions (4-D input) and on the three the layer can describe (5-D input).
INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_GlobalPooling, testing::Combine(
    testing::Values(MatShape{2, 3, 4, 5}, MatShape{2, 3, 4, 5, 6}),
    testing::Bool()),
    GlobalPoolingParamName());

typedef testing::TestWithParam<tuple<MatShape, bool> > Layer_Test_GlobalPoolingBlock;
TEST_P(Layer_Test_GlobalPoolingBlock, EmptyBatch)
{
    const MatShape sizes = std::get<0>(GetParam());
    const bool useMax = std::get<1>(GetParam());
    const int C0 = 8;
    std::vector<int> blockSizes(sizes.begin(), sizes.end());
    blockSizes[1] = (sizes[1] + C0 - 1) / C0;
    blockSizes.push_back(C0);
    Mat inp(MatShape(blockSizes, DATA_LAYOUT_BLOCK, sizes[1]), CV_32F);

    LayerParams lp;
    lp.name = "testGlobalPoolingBlock";
    lp.type = "Pooling";
    lp.set("pool", useMax ? "MAX" : "AVE");
    lp.set("global_pooling", true);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);

    std::vector<MatShape> inputs(1, inp.shape()), outputs, internals;
    layer->getMemoryShapes(inputs, 1, outputs, internals);
    std::vector<Mat> input(1, inp), output(1, Mat(outputs[0], CV_32F));
    layer->finalize(input, output);
    layer->forward(input, output, std::vector<Mat>());

    MatShape expected = inp.shape();
    for (int d = 2; d < expected.dims - 1; d++)
        expected[d] = 1;
    EXPECT_EQ(expected, output[0].shape());
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_GlobalPoolingBlock, testing::Combine(
    testing::Values(MatShape{0, 16, 4, 5}),
    testing::Bool()),
    GlobalPoolingParamName());

// Normalization of rows whose mean is large against their spread. E[x^2] - E[x]^2 in float loses
// the variance there; each layer is compared with an FP64 computation from the same input.
static Mat normRowsRef64F(const Mat& x, int rows, int len, double eps, Mat* invStdDev = NULL)
{
    CV_Assert(x.type() == CV_32F && x.isContinuous() && x.total() == (size_t)rows * len);
    Mat ref(x.dims, x.size.p, CV_32F);
    if (invStdDev)
        invStdDev->create(rows, 1, CV_32F);
    for (int r = 0; r < rows; r++)
    {
        const float* xr = x.ptr<float>() + (size_t)r * len;
        float* yr = ref.ptr<float>() + (size_t)r * len;
        double mean = 0, var = 0;
        for (int i = 0; i < len; i++)
            mean += xr[i];
        mean /= len;
        for (int i = 0; i < len; i++)
            var += (xr[i] - mean) * (xr[i] - mean);
        const double invStd = 1. / std::sqrt(var / len + eps);
        for (int i = 0; i < len; i++)
            yr[i] = (float)((xr[i] - mean) * invStd);
        if (invStdDev)
            invStdDev->at<float>(r) = (float)invStd;
    }
    return ref;
}

static Mat runNormLayer(LayerParams& lp, std::vector<Mat> inputs)
{
    std::vector<Mat> outputs;
    runLayer(LayerFactory::createLayerInstance(lp.type, lp), inputs, outputs);
    return outputs[0];
}

TEST(Layer_Test_Norm_LargeOffset, Accuracy_CPU)
{
    const float eps = 1e-5f;
    // float holds a mean of 10000 to half an ulp, 2^-11; over the standard deviation 1/sqrt(12),
    // that moves the outputs by 1.7e-3
    const double l1 = 2.5e-3, lInf = 2.5e-3;
    // values around 10000 with a spread of +-0.5: the mean is about 35000 standard deviations
    Mat x(std::vector<int>{2, 4, 8, 8}, CV_32F);
    randu(x, -0.5f, 0.5f);
    x += Scalar(10000);
    const Mat x3d = x.reshape(1, std::vector<int>{2, 4, 64});
    const Mat ones64(std::vector<int>{64}, CV_32F, Scalar(1)), zeros64(std::vector<int>{64}, CV_32F, Scalar(0));
    const Mat ones4(std::vector<int>{4}, CV_32F, Scalar(1)), zeros4(std::vector<int>{4}, CV_32F, Scalar(0));
    // MVN, LayerNormalization over the last axis and InstanceNormalization all normalize the 64 values of each (n, c)
    Mat invStdRef;
    const Mat ref = normRowsRef64F(x, 8, 64, eps, &invStdRef);
    const Mat ref3d = ref.reshape(1, std::vector<int>{2, 4, 64});
    {
        LayerParams lp;
        lp.type = "MVN";
        lp.name = "mvn";
        lp.set("normalize_variance", true);
        lp.set("eps", eps);
        normAssert(ref, runNormLayer(lp, {x}), "MVN", l1, lInf);
        // a 1024 x 1024 plane: on long rows the float sums also drop digits of the mean
        Mat xl(std::vector<int>{1, 1, 1024, 1024}, CV_32F);
        randu(xl, -0.5f, 0.5f);
        xl += Scalar(10000);
        normAssert(normRowsRef64F(xl, 1, 1024 * 1024, eps), runNormLayer(lp, {xl}), "MVN, 1024 x 1024", l1, lInf);
    }
    {
        LayerParams lp;
        lp.type = "LayerNormalization";
        lp.name = "ln";
        lp.set("axis", 2);
        lp.set("epsilon", eps);
        normAssert(ref3d, runNormLayer(lp, {x3d, ones64, zeros64}), "LayerNormalization", l1, lInf);
        normAssert(ref3d, runNormLayer(lp, {x3d, ones64}), "LayerNormalization without bias", l1, lInf);
    }
    {
        LayerParams lp;
        lp.type = "InstanceNormalization";
        lp.name = "in";
        lp.set("epsilon", eps);
        normAssert(ref, runNormLayer(lp, {x, ones4, zeros4}), "InstanceNormalization", l1, lInf);
    }
    {
        LayerParams lp;
        lp.type = "GroupNormalization";
        lp.name = "gn";
        lp.set("epsilon", eps);
        lp.set("num_groups", 2);
        normAssert(normRowsRef64F(x, 4, 128, eps), runNormLayer(lp, {x, ones4, zeros4}), "GroupNormalization",
                   l1, lInf);
    }
    {
        // LayerNormalization with its InvStdDev output
        LayerParams lp;
        lp.type = "LayerNormalization2";
        lp.name = "ln2";
        lp.set("axis", 2);
        lp.set("epsilon", eps);
        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        std::vector<Mat> inputs = {x3d, ones64, zeros64}, outputs;
        std::vector<MatShape> inputShapes, outputShapes, internals;
        for (const Mat& m : inputs)
            inputShapes.push_back(m.shape());
        layer->getMemoryShapes(inputShapes, 3, outputShapes, internals);
        for (const MatShape& s : outputShapes)
            outputs.push_back(Mat(s, CV_32F));
        layer->finalize(inputs, outputs);
        layer->forward(inputs, outputs, std::vector<Mat>());
        normAssert(ref3d, outputs[0], "LayerNormalization2", l1, lInf);
        normAssert(invStdRef.reshape(1, (int)outputs[2].total()), outputs[2].reshape(1, (int)outputs[2].total()),
                   "LayerNormalization2 InvStdDev", 1e-5, 1e-4);
    }
    {
        // GroupNormalization and InstanceNormalization on the block layout, channels in blocks of 8
        const int C0 = 8, spatial = 8 * 8;
        Mat xc(std::vector<int>{1, 16, 8, 8}, CV_32F);
        randu(xc, -0.5f, 0.5f);
        xc += Scalar(10000);
        Mat blk(MatShape(std::vector<int>{1, 2, 8, 8, C0}, DATA_LAYOUT_BLOCK, 16), CV_32F);
        for (int c = 0; c < 16; c++)
            for (int p = 0; p < spatial; p++)
                blk.ptr<float>()[((c / C0) * spatial + p) * C0 + c % C0] = xc.ptr<float>()[c * spatial + p];
        const Mat ones16(std::vector<int>{16}, CV_32F, Scalar(1)), zeros16(std::vector<int>{16}, CV_32F, Scalar(0));
        auto runBlockNorm = [&](LayerParams& lp) {
            Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
            std::vector<Mat> inputs = {blk, ones16, zeros16}, outputs;
            std::vector<MatShape> inputShapes, outputShapes, internals;
            for (const Mat& m : inputs)
                inputShapes.push_back(m.shape());
            layer->getMemoryShapes(inputShapes, 1, outputShapes, internals);
            outputs.push_back(Mat(outputShapes[0], CV_32F));
            layer->finalize(inputs, outputs);
            layer->forward(inputs, outputs, std::vector<Mat>());
            Mat got(xc.dims, xc.size.p, CV_32F);
            for (int c = 0; c < 16; c++)
                for (int p = 0; p < spatial; p++)
                    got.ptr<float>()[c * spatial + p] = outputs[0].ptr<float>()[((c / C0) * spatial + p) * C0 + c % C0];
            return got;
        };
        // Both block kernels fold the mean into the bias, x * s + (b - mean * s), which rounds at the scale of 10000 * s
        {
            LayerParams lp;
            lp.type = "GroupNormalization";
            lp.name = "gn_block";
            lp.set("epsilon", eps);
            lp.set("num_groups", 4);
            normAssert(normRowsRef64F(xc, 4, 4 * spatial, eps), runBlockNorm(lp), "GroupNormalization, block layout", 1e-2, 1e-2);
        }
        {
            LayerParams lp;
            lp.type = "InstanceNormalization";
            lp.name = "in_block";
            lp.set("epsilon", eps);
            normAssert(normRowsRef64F(xc, 16, spatial, eps), runBlockNorm(lp), "InstanceNormalization, block layout", 1e-2, 1e-2);
        }
    }
}

typedef testing::TestWithParam<tuple<Vec4i, int, tuple<Backend, Target> > > Layer_Test_ShuffleChannel;
TEST_P(Layer_Test_ShuffleChannel, Accuracy)
{
    Vec4i inpShapeVec = get<0>(GetParam());
    int group = get<1>(GetParam());
    ASSERT_EQ(inpShapeVec[1] % group, 0);
    const int groupSize = inpShapeVec[1] / group;
    int backendId = get<0>(get<2>(GetParam()));
    int targetId = get<1>(get<2>(GetParam()));

    Net net;
    LayerParams lp;
    lp.set("group", group);
    lp.type = "ShuffleChannel";
    lp.name = "testLayer";
    net.addLayerToPrev(lp.name, lp.type, lp);

    const int inpShape[] = {inpShapeVec[0], inpShapeVec[1], inpShapeVec[2], inpShapeVec[3]};
    Mat inp(4, inpShape, CV_32F);
    randu(inp, 0, 255);

    net.setInput(inp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    double l1 = 1e-5, lInf = 1e-4;
    if (targetId == DNN_TARGET_OPENCL_FP16)
    {
        l1 = 5e-2;
        lInf = 7e-2;
    }
    else if (targetId == DNN_TARGET_CUDA_FP16)
    {
        l1 = 0.06;
        lInf = 0.07;
    }
    for (int n = 0; n < inpShapeVec[0]; ++n)
    {
        for (int c = 0; c < inpShapeVec[1]; ++c)
        {
            Mat outChannel = getPlane(out, n, c);
            Mat inpChannel = getPlane(inp, n, groupSize * (c % group) + c / group);
            normAssert(outChannel, inpChannel, "", l1, lInf);
        }
    }
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_ShuffleChannel, Combine(
/*input shape*/  Values(Vec4i(1, 6, 5, 7), Vec4i(3, 12, 1, 4)),
/*group*/        Values(1, 2, 3, 6), dnnBackendsAndTargets(/*with IE*/ false)
));

TEST(Layer_Test_ReduceMean, accuracy_input_0)
{
    vector<int> szData = { 2, 1, 2, 1 ,2 };
    std::vector<float> initData = { 0, 1, 2, 3, 4, 5, 6, 7 };
    Mat inpInitA(szData, CV_32FC1, Mat(initData).data);
    std::vector<float> resAxes0 = { 2, 3, 4, 5 };
    std::vector<float> resAxes1 = { 0, 1, 2, 3, 4, 5, 6, 7 };
    std::vector<float> resAxes2 = { 1, 2, 5, 6 };
    std::vector<float> resAxes3 = { 0, 1, 2, 3, 4, 5, 6, 7 };
    std::vector<float> resAxes4 = { 0.5, 2.5, 4.5, 6.5 };
    std::vector < vector<float>> resReduceMean = { resAxes0, resAxes1, resAxes2, resAxes3, resAxes4 };


    for (int i = 0; i < resReduceMean.size(); i++)
    {
        Net net;
        LayerParams lp;
        lp.set("keepdims", 0);
        lp.type = "Reduce";
        lp.set("reduce", "MEAN");
        lp.name = "testReduceMean";
        lp.set("axes", i);
        lp.blobs.push_back(inpInitA);

        net.addLayerToPrev(lp.name, lp.type, lp);
        net.setInput(inpInitA);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);

        Mat output = net.forward();
        MatShape gt_shape;
        for (int j = 0; j < szData.size(); j++)
        {
            if (i == j) continue;
            gt_shape.push_back(szData[j]);
        }

        EXPECT_EQ(gt_shape, shape(output));
        normAssert(output, Mat(gt_shape, CV_32F, resReduceMean[i].data()));
    }
}


// A Reduce over more than two axes carries the odometer index into the next
// reduced axis; doing so used to drop the steps of the axes above it.
TEST(Layer_Test_Reduce, NonContiguousAxes)
{
    const int sizes[] = {3, 3, 3, 3};
    const int ndims = 4;
    Mat inp(ndims, sizes, CV_32F);
    randu(inp, -1, 1);

    const std::vector<std::vector<int> > axesSets = { {0, 2, 3}, {0, 1, 3} };
    const char* ops[] = {"MEAN", "SUM"};

    for (int a = 0; a < (int)axesSets.size(); a++)
    {
        for (int o = 0; o < 2; o++)
        {
            const std::vector<int>& axes = axesSets[a];
            const bool useMean = o == 0;

            // keepdims=true, so the reduced dimensions are 1 in the reference.
            std::vector<int> outShape(ndims, 1);
            int reduceCount = 1;
            for (int i = 0; i < ndims; i++)
            {
                if (std::find(axes.begin(), axes.end(), i) == axes.end())
                    outShape[i] = sizes[i];
                else
                    reduceCount *= sizes[i];
            }

            Mat ref(outShape, CV_32F, Scalar(0));
            Mat refFlat = ref.reshape(1, 1);
            const float* src = inp.ptr<float>();
            for (int i = 0; i < (int)inp.total(); i++)
            {
                int idx[ndims], offset = i, dst = 0;
                for (int d = ndims - 1; d >= 0; d--)
                {
                    idx[d] = offset % sizes[d];
                    offset /= sizes[d];
                }
                for (int d = 0; d < ndims; d++)
                {
                    const bool reduced = std::find(axes.begin(), axes.end(), d) != axes.end();
                    dst = dst * outShape[d] + (reduced ? 0 : idx[d]);
                }
                refFlat.at<float>(dst) += src[i];
            }
            if (useMean)
                ref *= 1.f / reduceCount;

            LayerParams lp;
            lp.name = "testReduce";
            lp.type = "Reduce2";
            lp.set("reduce", ops[o]);
            lp.set("keepdims", true);
            lp.set("axes", DictValue::arrayInt(&axes[0], (int)axes.size()));
            Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);

            std::vector<Mat> input(1, inp), output;
            runLayer(layer, input, output);

            EXPECT_EQ(shape(output[0]), shape(ref)) << "axes #" << a << ", op " << ops[o];
            normAssert(ref.reshape(1, 1), output[0].reshape(1, 1), "", 1e-6, 1e-6);
        }
    }
}

// Check if relu is not fused to convolution if we requested it's output
TEST(Layer_Test_Convolution, relu_fusion)
{
    Net net;
    {
        LayerParams lp;
        lp.set("kernel_size", 1);
        lp.set("num_output", 1);
        lp.set("bias_term", false);
        lp.type = "Convolution";
        lp.name = "testConv";

        int weightsShape[] = {1, 1, 1, 1};
        Mat weights(4, &weightsShape[0], CV_32F, Scalar(1));
        lp.blobs.push_back(weights);
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    {
        LayerParams lp;
        lp.type = "ReLU";
        lp.name = "testReLU";
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    int sz[] = {1, 1, 2, 3};
    Mat input(4, &sz[0], CV_32F);
    randu(input, -1.0, -0.1);
    net.setInput(input);
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    Mat output = net.forward("testConv");
    normAssert(input, output);
}

typedef testing::TestWithParam<tuple<bool, tuple<Backend, Target> > > Layer_Test_Eltwise_unequal;
TEST_P(Layer_Test_Eltwise_unequal, accuracy_input_0_truncate)
{
    bool weighted = get<0>(GetParam());
    int backendId = get<0>(get<1>(GetParam()));
    int targetId = get<1>(get<1>(GetParam()));

    if (backendId == DNN_BACKEND_CUDA && weighted)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA);

    Net net;
    LayerParams lp;
    lp.type = "Eltwise";
    lp.name = "testLayer";
    lp.set<std::string>("output_channels_mode", "input_0_truncate");

    const int inpShapes[][4] = {{1, 4, 2, 2}, {1, 5, 2, 2}, {1, 3, 2, 2}};
    const int out_channels = inpShapes[0][1];
    std::vector<String> inpNames(3);
    std::vector<Mat> inputs(3);

    std::vector<float> weights(3, 1);
    if (weighted)
    {
        for (int i = 0; i < inputs.size(); ++i)
            weights[i] = -0.125f + i * 0.25f;
        lp.set("coeff", DictValue::arrayReal<float*>(&weights[0], weights.size()));
    }

    int eltwiseId = net.addLayer(lp.name, lp.type, lp);
    for (int i = 0; i < inputs.size(); ++i)
    {
        inputs[i].create(4, inpShapes[i], CV_32F);
        size_t total = inputs[i].total();
        for (size_t j = 0; j < total; j++)
            inputs[i].ptr<float>()[j] = j + i * 100;
        inpNames[i] = format("input_%d", i);
        net.connect(0, i, eltwiseId, i);
    }
    Mat ref(4, inpShapes[0], CV_32F, Scalar(0));

    net.setInputsNames(inpNames);
    for (int i = 0; i < inputs.size(); ++i)
    {
        //std::cout << ref.reshape(1,1) << endl;
        net.setInput(inputs[i], inpNames[i]);
        for (size_t batchId = 0; batchId < ref.size[0]; batchId++)
        {
            int input_channels = inputs[i].size[1];
            Range ranges[4] = { Range(batchId, batchId + 1), Range(0, std::min(out_channels, input_channels)), Range::all(), Range::all() };
            Mat ref_slice = ref(ranges);
            Mat input_slice = inputs[i](ranges);
            ref_slice += weights[i] * input_slice;
        }
    }

    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();
    normAssert(out, ref);
    if (testing::Test::HasFailure())
    {
        std::cout << out.reshape(1,1) << endl;
        std::cout << ref.reshape(1,1) << endl;
    }
}

TEST_P(Layer_Test_Eltwise_unequal, accuracy_input_0)
{
    bool weighted = get<0>(GetParam());
    int backendId = get<0>(get<1>(GetParam()));
    int targetId = get<1>(get<1>(GetParam()));

    Net net;
    LayerParams lp;
    lp.type = "Eltwise";
    lp.name = "testLayer";
    lp.set<std::string>("output_channels_mode", "input_0");

    if (backendId == DNN_BACKEND_CUDA && weighted)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA);

    const int inpShapes[][4] = {{1, 4, 2, 2}, {1, 2, 2, 2}, {1, 3, 2, 2}};
    const int out_channels = inpShapes[0][1];
    std::vector<String> inpNames(3);
    std::vector<Mat> inputs(3);

    std::vector<float> weights(3, 1);
    if (weighted)
    {
        for (int i = 0; i < inputs.size(); ++i)
            weights[i] = -0.125f + i * 0.25f;
        lp.set("coeff", DictValue::arrayReal<float*>(&weights[0], weights.size()));
    }

    int eltwiseId = net.addLayer(lp.name, lp.type, lp);
    for (int i = 0; i < inputs.size(); ++i)
    {
        inputs[i].create(4, inpShapes[i], CV_32F);
        size_t total = inputs[i].total();
        for (size_t j = 0; j < total; j++)
            inputs[i].ptr<float>()[j] = j + i * 100;
        inpNames[i] = format("input_%d", i);
        net.connect(0, i, eltwiseId, i);
    }
    Mat ref(4, inpShapes[0], CV_32F, Scalar(0));

    net.setInputsNames(inpNames);
    for (int i = 0; i < inputs.size(); ++i)
    {
        //std::cout << ref.reshape(1,1) << endl;
        net.setInput(inputs[i], inpNames[i]);
        for (size_t batchId = 0; batchId < ref.size[0]; batchId++)
        {
            int input_channels = inputs[i].size[1];
            Range ranges[4] = { Range(batchId, batchId + 1), Range(0, std::min(out_channels, input_channels)), Range::all(), Range::all() };
            Mat ref_slice = ref(ranges);
            Mat input_slice = inputs[i](ranges);
            ref_slice += weights[i] * input_slice;
        }
    }

    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();
    normAssert(out, ref);
    if (testing::Test::HasFailure())
    {
        std::cout << out.reshape(1,1) << endl;
        std::cout << ref.reshape(1,1) << endl;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Eltwise_unequal, Combine(
    testing::Bool(),
    dnnBackendsAndTargets()
));


struct Layer_Test_Eltwise_bcast : testing::TestWithParam<tuple<string, int, tuple<Backend, Target>>>
{
public:
    void test_bcast()
    {
        string op = get<0>(GetParam());
        int dim = get<1>(GetParam());
        tuple<Backend, Target> backend_target= get<2>(GetParam());
        int backend = get<0>(backend_target);
        int target = get<1>(backend_target);

        if (backend == DNN_BACKEND_CUDA && dim > 4)
            applyTestTag(CV_TEST_TAG_LONG);

        vector<vector<int>> dim_shape_list;
        get_all_arr(dim_shape_list, dim);
        replace(dim_shape_list, 1, 3);
        // same shape
        for (int i = 0; i < dim_shape_list.size(); i++)
            for (int j = 0; j < dim_shape_list.size(); j++)
                run(dim_shape_list[i], dim_shape_list[j], op, backend, target);

        vector<vector<int>> sub_shape_list;
        vector<vector<int>> tmp;
        for(int i = 1; i < dim; i++){
            get_all_arr(tmp, i);
            replace(tmp, 1, 3);
            sub_shape_list.insert(sub_shape_list.end(), tmp.begin(), tmp.end());
        }

        // diff shape
        for (const auto &shp1: dim_shape_list)
            for (const auto &shp2: sub_shape_list)
                run(shp1, shp2, op, backend, target);

        // diff shape
        for (const auto &shp1: sub_shape_list)
            for (const auto &shp2: dim_shape_list)
                run(shp1, shp2, op, backend, target);
    }

private:
    // give n to generate all n-D arrays with 0 or 1
    static void get_all_arr(vector<vector<int>> &arr, int n)
    {
        int total = 1 << n;
        arr.assign(total, vector<int>(n, -1));
        for (int i = 0; i < total; i++)
            for (int j = 0; j < n; j++)
                arr[i][j] = (i >> (n - j - 1)) & 1;
    }

    // zero will replace all 0, one will replace all 1
    static void replace(vector<vector<int>> &arr, int zero, int one)
    {
        for (int i = 0; i < arr.size(); i++)
            for (int j = 0; j < arr[0].size(); j++)
                arr[i][j] = arr[i][j] ? one : zero;
    }

    static void run(const vector<int> &a_shape, const vector<int> &b_shape, const String &op, const int backend, const int target)
    {
        Mat a = Mat::zeros((int) a_shape.size(), a_shape.data(), CV_32FC1);
        Mat b = Mat::ones((int) b_shape.size(), b_shape.data(), CV_32FC1);

        Net net;
        LayerParams lp;
        lp.type = "NaryEltwise";
        lp.name = "testLayer";
        lp.set("operation", op);
        int id = net.addLayerToPrev(lp.name, lp.type, lp);
        net.connect(0, 1, id, 1);

        vector<String> inpNames(2);
        inpNames[0] = "a";
        inpNames[1] = "b";
        net.setInputsNames(inpNames);
        net.setInput(a, inpNames[0]);
        net.setInput(b, inpNames[1]);

        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);

        Mat re;
        re = net.forward();
        auto ptr_re = (float *) re.data;
        for (int i = 0; i < re.total(); i++)
            if (op == "sum"){
                ASSERT_EQ(1, ptr_re[i]); // sum result should be 1
            }
    }
};

TEST_P(Layer_Test_Eltwise_bcast, brute_force)
{
    test_bcast();
}

// This test is to verify whether the broadcast operations of unidirectional and bidirectional,
// as well as tensors with same and different shapes, can be forwarded correctly.
// This can ensure that the elementwise layer does not have any errors when forwarding.
//
// To test which cases the backend will fallback to the cpu, replace the fallback command like
// `return Ptr<BackendNode>();` in `initCUDA()` with `throw std::runtime_error("fallback");`
//
// To test more operators, add more ops after "sum".
// Default only "sum" is tested, because for the most cases they have the same implementation.
INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Eltwise_bcast, Combine(
        Values("sum"),
        Values(1, 2, 3, 4, 5),
        dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_Resize;
TEST_P(Layer_Test_Resize, change_input)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());

    Net net;
    LayerParams lp;
    lp.type = "Resize";
    lp.name = "testLayer";
    lp.set("zoom_factor", 2);
    lp.set("interpolation", "nearest");
    net.addLayerToPrev(lp.name, lp.type, lp);

    for (int i = 0; i < 2; ++i)
    {
        Mat inp(4 + i, 5 + i, CV_8UC3), ref;
        randu(inp, 0, 255);
        resize(inp, ref, Size(0, 0), 2, 2, INTER_NEAREST);
        ref = blobFromImage(ref);

        net.setInput(blobFromImage(inp));
        net.setPreferableBackend(backendId);
        net.setPreferableTarget(targetId);
        Mat out = net.forward();
        normAssert(out, ref);
    }
}

// ONNX folds a constant "scales" input of Resize into zoom_factor_x/y.  The sampling
// step along an axis is then 1/scale, which is not the same as in/out whenever in*scale
// is not integral: a 4x5 input with scales=0.5 gives a 2x2 output, so the step is 2 and
// not 5/2.  Resize2Layer used to derive the step from the shapes and produced different
// pixels from onnxruntime for that case.
TEST_P(Layer_Test_Resize, downscale_uses_given_scales)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV)
        throw SkipTestException("Resize2 layer is implemented for the OpenCV backend only");

    const int inH = 4, inW = 5;
    const float scale = 0.5f;
    Mat inp(inH, inW, CV_32F);
    for (int y = 0; y < inH; ++y)
        for (int x = 0; x < inW; ++x)
            inp.at<float>(y, x) = (float)(y * inW + x);

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("zoom_factor_y", (double)scale);
    lp.set("zoom_factor_x", (double)scale);
    lp.set("interpolation", "opencv_linear");
    lp.set("coordinate_transformation_mode", "half_pixel");

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setInput(blobFromImage(inp));
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    const int outH = cvFloor(inH * scale), outW = cvFloor(inW * scale);
    ASSERT_EQ(outH, out.size[2]);
    ASSERT_EQ(outW, out.size[3]);

    // ONNX half_pixel: src = (dst + 0.5) / scale - 0.5, bilinear with edge clamping.
    const float step = 1.f / scale;
    Mat ref(outH, outW, CV_32F);
    for (int i = 0; i < outH; ++i)
    {
        float sy = std::min(std::max((i + 0.5f) * step - 0.5f, 0.f), (float)(inH - 1));
        int y0 = cvFloor(sy), y1 = std::min(y0 + 1, inH - 1);
        float fy = sy - y0;
        for (int j = 0; j < outW; ++j)
        {
            float sx = std::min(std::max((j + 0.5f) * step - 0.5f, 0.f), (float)(inW - 1));
            int x0 = cvFloor(sx), x1 = std::min(x0 + 1, inW - 1);
            float fx = sx - x0;
            ref.at<float>(i, j) = (1 - fy) * ((1 - fx) * inp.at<float>(y0, x0) + fx * inp.at<float>(y0, x1))
                                + fy * ((1 - fx) * inp.at<float>(y1, x0) + fx * inp.at<float>(y1, x1));
        }
    }

    normAssert(out.reshape(1, std::vector<int>{outH, outW}), ref);
}

// ONNX antialias filter taps for one axis: a triangle of support 1/scale, stretched
// when downscaling, sampled at (dst + 0.5)/scale - 0.5 and edge-clamped.
static void resizeAAReferenceWeights(int inS, int outS, float scale,
                                     std::vector<std::vector<int> >& idx,
                                     std::vector<std::vector<float> >& wgt)
{
    const float step = 1.f / scale;
    const float support = step >= 1.f ? step : 1.f;
    const float inv = step >= 1.f ? 1.f / step : 1.f;
    idx.assign(outS, std::vector<int>());
    wgt.assign(outS, std::vector<float>());
    for (int o = 0; o < outS; ++o)
    {
        const float center = (o + 0.5f) * step - 0.5f;
        const int lo = cvFloor(center - support + 0.5f);
        const int hi = cvFloor(center + support + 0.5f);
        std::vector<float> acc(inS, 0.f);
        float total = 0.f;
        for (int x = lo; x <= hi; ++x)
        {
            const float t = std::abs((x - center) * inv);
            const float w = t < 1.f ? 1.f - t : 0.f;
            acc[std::min(std::max(x, 0), inS - 1)] += w;
            total += w;
        }
        for (int x = 0; x < inS; ++x)
        {
            if (acc[x] != 0.f)
            {
                idx[o].push_back(x);
                wgt[o].push_back(total != 0.f ? acc[x] / total : 0.f);
            }
        }
    }
}

// The antialias filter support is 1/scale as well, so the same folded-scale case
// must not stretch the filter by the in/out ratio instead.
TEST_P(Layer_Test_Resize, antialias_downscale_uses_given_scales)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV)
        throw SkipTestException("Resize2 layer is implemented for the OpenCV backend only");

    const int inH = 4, inW = 5;
    const float scale = 0.5f;
    Mat inp(inH, inW, CV_32F);
    for (int y = 0; y < inH; ++y)
        for (int x = 0; x < inW; ++x)
            inp.at<float>(y, x) = (float)(y * inW + x);

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("zoom_factor_y", (double)scale);
    lp.set("zoom_factor_x", (double)scale);
    lp.set("interpolation", "opencv_linear");
    lp.set("coordinate_transformation_mode", "half_pixel");
    lp.set("antialias", 1);

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setInput(blobFromImage(inp));
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    const int outH = cvFloor(inH * scale), outW = cvFloor(inW * scale);
    ASSERT_EQ(outH, out.size[2]);
    ASSERT_EQ(outW, out.size[3]);

    std::vector<std::vector<int> > xi, yi;
    std::vector<std::vector<float> > xw, yw;
    resizeAAReferenceWeights(inW, outW, scale, xi, xw);
    resizeAAReferenceWeights(inH, outH, scale, yi, yw);

    Mat tmp(inH, outW, CV_32F, Scalar(0));
    for (int y = 0; y < inH; ++y)
        for (int ox = 0; ox < outW; ++ox)
        {
            float acc = 0.f;
            for (size_t k = 0; k < xi[ox].size(); ++k)
                acc += xw[ox][k] * inp.at<float>(y, xi[ox][k]);
            tmp.at<float>(y, ox) = acc;
        }

    Mat ref(outH, outW, CV_32F);
    for (int oy = 0; oy < outH; ++oy)
        for (int ox = 0; ox < outW; ++ox)
        {
            float acc = 0.f;
            for (size_t k = 0; k < yi[oy].size(); ++k)
                acc += yw[oy][k] * tmp.at<float>(yi[oy][k], ox);
            ref.at<float>(oy, ox) = acc;
        }

    normAssert(out.reshape(1, std::vector<int>{outH, outW}), ref);
}

// align_corners lines up the corners of the input and the output, so its step is
// (in - 1) / (out - 1) with the integer output length, not (in - 1) / (in * scale - 1).
TEST_P(Layer_Test_Resize, align_corners_downscale)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV)
        throw SkipTestException("Resize2 layer is implemented for the OpenCV backend only");

    const int inH = 5, inW = 7;
    const float scale = 0.5f;
    Mat inp(inH, inW, CV_32F);
    for (int y = 0; y < inH; ++y)
        for (int x = 0; x < inW; ++x)
            inp.at<float>(y, x) = 3.f * (y * inW + x);

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("zoom_factor_y", (double)scale);
    lp.set("zoom_factor_x", (double)scale);
    lp.set("interpolation", "bilinear");
    lp.set("align_corners", true);
    lp.set("coordinate_transformation_mode", "align_corners");

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setInput(blobFromImage(inp));
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    const int outH = cvFloor(inH * scale), outW = cvFloor(inW * scale);
    ASSERT_EQ(outH, out.size[2]);
    ASSERT_EQ(outW, out.size[3]);

    // src = dst * (in - 1) / (out - 1), bilinear with edge clamping.
    const float stepY = outH > 1 ? float(inH - 1) / (outH - 1) : 0.f;
    const float stepX = outW > 1 ? float(inW - 1) / (outW - 1) : 0.f;
    Mat ref(outH, outW, CV_32F);
    for (int i = 0; i < outH; ++i)
    {
        const float sy = std::min(std::max(i * stepY, 0.f), (float)(inH - 1));
        const int y0 = cvFloor(sy), y1 = std::min(y0 + 1, inH - 1);
        const float fy = sy - y0;
        for (int j = 0; j < outW; ++j)
        {
            const float sx = std::min(std::max(j * stepX, 0.f), (float)(inW - 1));
            const int x0 = cvFloor(sx), x1 = std::min(x0 + 1, inW - 1);
            const float fx = sx - x0;
            ref.at<float>(i, j) = (1 - fy) * ((1 - fx) * inp.at<float>(y0, x0) + fx * inp.at<float>(y0, x1))
                                + fy * ((1 - fx) * inp.at<float>(y1, x0) + fx * inp.at<float>(y1, x1));
        }
    }

    // the corners match exactly, and the interior step is (in - 1) / (out - 1)
    const Mat out2d = out.reshape(1, std::vector<int>{outH, outW});
    EXPECT_FLOAT_EQ(inp.at<float>(0, 0), out2d.at<float>(0, 0));
    EXPECT_FLOAT_EQ(inp.at<float>(0, inW - 1), out2d.at<float>(0, outW - 1));
    EXPECT_FLOAT_EQ(3.f * stepX, out2d.at<float>(0, 1));
    // the kernel samples the last row and column 1e-6 short of the edge
    normAssert(out2d, ref, "", 5e-5, 1e-4);
}

// Nearest only copies values, so CV_64S input must come out unchanged.
// It used to go through CV_32F, which rounds values above 2^24.
TEST_P(Layer_Test_Resize, nearest_int64_keeps_precision)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV)
        throw SkipTestException("Resize2 layer is implemented for the OpenCV backend only");

    const int64_t vals[] = {16777217, 123456789012LL};
    Mat inp(std::vector<int>{1, 1, 1, 2}, CV_64S);
    int64_t* inpData = inp.ptr<int64_t>();
    inpData[0] = vals[0];
    inpData[1] = vals[1];

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("zoom_factor_y", 1);
    lp.set("zoom_factor_x", 2);
    lp.set("interpolation", "nearest");

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setInput(inp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    ASSERT_EQ(CV_64S, out.depth());
    ASSERT_EQ(4, (int)out.total());
    const int64_t* outData = out.ptr<int64_t>();
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(vals[i / 2], outData[i]) << "i=" << i;
}

// tf_crop_and_resize with a box that reaches the input edge maps the last
// output pixel exactly onto the last input pixel, which is inside the input.
// Bilinear used to treat it as out of bounds and write extrapolation_value.
TEST_P(Layer_Test_Resize, tf_crop_and_resize_bilinear_edge)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV)
        throw SkipTestException("Resize2 layer is implemented for the OpenCV backend only");

    Mat inp(std::vector<int>{1, 1, 4, 4}, CV_32F);
    for (int i = 0; i < 16; ++i)
        inp.ptr<float>()[i] = (float)i;

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("height", 3);
    lp.set("width", 3);
    lp.set("interpolation", "bilinear");
    lp.set("coordinate_transformation_mode", "tf_crop_and_resize");
    lp.set("extrapolation_value", -1.f);

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setInput(inp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    const float ref[] = {
         0.f,  1.5f,  3.f,
         6.f,  7.5f,  9.f,
        12.f, 13.5f, 15.f
    };
    ASSERT_EQ(9, (int)out.total());
    for (int i = 0; i < 9; ++i)
        EXPECT_FLOAT_EQ(ref[i], out.ptr<float>()[i]) << "i=" << i;
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Resize, dnnBackendsAndTargets());

struct Layer_Test_Slice : public testing::TestWithParam<tuple<Backend, Target> >
{
    template<int DIMS>
    void test_slice(const int* inputShape, const int* begin, const int* end)
    {
        int backendId = get<0>(GetParam());
        int targetId = get<1>(GetParam());

        Mat input(DIMS, inputShape, CV_32FC1, Scalar::all(0));
        for (int i = 0; i < (int)input.total(); ++i)
            input.ptr<float>()[i] = (float)i;

        std::vector<Range> range(DIMS);
        for (int i = 0; i < DIMS; ++i)
            range[i] = Range(begin[i], end[i]);

        Net net;
        LayerParams lp;
        lp.type = "Slice";
        lp.name = "testLayer";
        lp.set("begin", DictValue::arrayInt<int*>((int*)&begin[0], DIMS));
        lp.set("end", DictValue::arrayInt<int*>((int*)&end[0], DIMS));
        net.addLayerToPrev(lp.name, lp.type, lp);

        {
            net.setInput(input);
            net.setPreferableBackend(backendId);
            net.setPreferableTarget(targetId);
            Mat out = net.forward();

            EXPECT_GT(cv::norm(out, NORM_INF), 0);
            normAssert(out, input(range));
#if 0
            cout << input(range).clone().reshape(1, 1) << endl;
            cout << out.reshape(1, 1) << endl;
#endif
        }
    }
};

TEST_P(Layer_Test_Slice, slice_channels_17762)
{
    const int inputShape[4] = {1, 16, 6, 8};
    const int begin[] = {0, 4, 0, 0};
    const int end[] = {1, 8, 6, 8};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_channels_with_batch_17762)
{
    const int inputShape[4] = {4, 4, 3, 4};
    const int begin[] = {0, 1, 0, 0};
    const int end[] = {4, 3, 3, 4};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_channels_and_batch_17762)
{
    int backend = get<0>(GetParam());
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER, CV_TEST_TAG_DNN_SKIP_IE_VERSION);

    const int inputShape[4] = {4, 4, 3, 4};
    const int begin[] = {2, 1, 0, 0};
    const int end[] = {4, 3, 3, 4};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_rows)
{
    const int inputShape[4] = {1, 2, 6, 4};
    const int begin[] = {0, 0, 4, 0};
    const int end[] = {1, 2, 6, 4};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_cols)
{
    const int inputShape[4] = {1, 2, 3, 8};
    const int begin[] = {0, 0, 0, 4};
    const int end[] = {1, 2, 3, 8};
    test_slice<4>(inputShape, begin, end);
}


TEST_P(Layer_Test_Slice, slice_complex_1_unaligned)
{
    const int inputShape[4] = {1, 4, 2, 3};
    const int begin[] = {0, 2, 1, 0};
    const int end[] = {1, 3, 2, 2};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_complex_2_x4)
{
    const int inputShape[4] = {1, 3, 2, 4};
    const int begin[] = {0, 2, 1, 0};
    const int end[] = {1, 3, 2, 2};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, slice_complex_3)
{
    const int inputShape[4] = {1, 6, 4, 8};
    const int begin[] = {0, 2, 1, 4};
    const int end[] = {1, 4, 3, 8};
    test_slice<4>(inputShape, begin, end);
}

TEST_P(Layer_Test_Slice, variable_input_shape)
{
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());

    int begin[] = {0, 0, 0, 0};
    int end[] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};

    Net net;
    LayerParams lp;
    lp.type = "Slice";
    lp.name = "testLayer";
    lp.set("begin", DictValue::arrayInt<int*>(&begin[0], 4));
    lp.set("end", DictValue::arrayInt<int*>(&end[0], 4));
    net.addLayerToPrev(lp.name, lp.type, lp);

    for (int i = 0; i < 2; ++i)
    {
        Mat inp(4 + i, 5 + i, CV_8UC1);
        randu(inp, 0, 255);
        inp = blobFromImage(inp);

        net.setInput(inp);
        net.setPreferableBackend(backendId);
        net.setPreferableTarget(targetId);
        Mat out = net.forward();

        normAssert(out, inp);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Slice, dnnBackendsAndTargets());

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_BatchNorm;
TEST_P(Layer_Test_BatchNorm, fusion)
{
    // This tests reinitializes network by forwarding different batch size input.
    // We check BatchNorm layer weights restoring after fusion.
    int backendId = get<0>(GetParam());
    int targetId = get<1>(GetParam());
    const int ch = 4;

    Mat mean(1, ch, CV_32F), var(1, ch, CV_32F), weights(1, ch, CV_32F);
    randu(mean, 0, 1);
    randu(var, 0, 1);
    randu(weights, 0, 1);

    Net net;
    {
        LayerParams lp;
        lp.type = "BatchNorm";
        lp.name = "bn";
        lp.set("has_weight", false);
        lp.set("has_bias", false);
        lp.blobs.push_back(mean);
        lp.blobs.push_back(var);
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    {
        LayerParams lp;
        lp.type = "Scale";
        lp.name = "scale";
        lp.set("has_bias", false);
        lp.blobs.push_back(weights);
        net.addLayerToPrev(lp.name, lp.type, lp);
    }

    Mat inp(4, 5, CV_32FC(ch));
    randu(inp, 0, 1);

    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);

    net.setInput(blobFromImage(inp));
    Mat ref = net.forward();

    net.setInput(blobFromImages(std::vector<Mat>(2, inp)));
    Mat out = net.forward();

    for (int i = 0; i < 2; ++i)
    {
        std::vector<Range> ranges(4, Range::all());
        ranges[0].start = i;
        ranges[0].end = i + 1;
        normAssert(out(ranges), ref);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_BatchNorm, dnnBackendsAndTargets());

class TestLayerFusion : public DNNTestLayer {
public:
    static void makeDefaultTestConvolutionLayer(LayerParams& convParams, int in_channels, int num_filters, bool bias_term)
    {
        const int kernel_h = 3, kernel_w = 3;
        const int pad_h = kernel_h / 2, pad_w = kernel_w / 2;

        convParams.set("kernel_h", kernel_h);
        convParams.set("kernel_w", kernel_w);
        convParams.set("pad_h", pad_h);
        convParams.set("pad_w", pad_w);
        convParams.set("num_output", num_filters);
        convParams.set("bias_term", bias_term);
        convParams.type = "Convolution";
        convParams.name = "convolution";

        float conv_init_magnitude = 1.0f / in_channels / kernel_h / kernel_w;
        int weightsShape[] = {num_filters, in_channels, kernel_h, kernel_w};
        Mat weights(4, &weightsShape[0], CV_32F);
        randu(weights, -conv_init_magnitude, conv_init_magnitude);
        convParams.blobs.push_back(weights);
        if (bias_term)
        {
            Mat bias(1, num_filters, CV_32F);
            randu(bias, -1.0f, 1.0f);
            convParams.blobs.push_back(bias);
        }
    }

    static void makeDefaultTestActivationLayer(LayerParams& activationParams, const std::string& type, int in_channels)
    {
        activationParams.type = type;
        activationParams.name = "activation";
        if (activationParams.type == "ReLU")
            activationParams.set("negative_slope", 0.1f);
        else if (activationParams.type == "Power")
        {
            activationParams.set("power", 2.0f);
            activationParams.set("scale", 0.5f);
            activationParams.set("shift", 0.3f);
        }
        else if (activationParams.type == "ReLU6")
        {
            activationParams.set("min_value", -1.0f);
            activationParams.set("max_value", 1.0f);
        }
        else if (activationParams.type == "ChannelsPReLU")
        {
            Mat scales(1, in_channels, CV_32F);
            randu(scales, -1.0f, 1.0f);
            activationParams.blobs.push_back(scales);
        }
        else if (activationParams.type == "Exp")
        {
            activationParams.set("base", -1.0f);
            activationParams.set("scale", 0.3f);
            activationParams.set("shift", 0.6f);
        }
        else if (activationParams.type == "ELU")
        {
            activationParams.set("alpha", 1.0f);
        }
        else if (activationParams.type == "HardSigmoid")
        {
            activationParams.set("alpha", 0.2f);
            activationParams.set("beta", 0.5f);
        }
    }

    static void makeDefaultTestEltwiseLayer(LayerParams& eltwiseParams, const std::string& op, bool withCoefficients)
    {
        eltwiseParams.type = "Eltwise";
        eltwiseParams.name = "eltwise";
        eltwiseParams.set("operation", op);
        if (withCoefficients)
        {
            float coeff[] = {0.3f, 0.5f};
            eltwiseParams.set("coeff", DictValue::arrayReal<float*>(coeff, 2));
        }
    }

    static void test(Mat& input, Net& net, Backend backendId, Target targetId, std::vector<int> expectedFusedLayers = std::vector<int>(), double l1 = 0.0, double lInf = 0.0)
    {
        DNNTestLayer::checkBackend(backendId, targetId);

        net.enableFusion(false);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        net.setInput(input);
        Mat outputReference = net.forward().clone();
        std::vector<double> refTimings;
        net.getPerfProfile(refTimings);
        for (int i = 0; i < refTimings.size(); i++)
        {
            CV_Assert(refTimings[i] != 0.0);
        }

        net.enableFusion(true);
        net.setPreferableBackend(backendId);
        net.setPreferableTarget(targetId);
        net.setInput(input);
        Mat outputTest = net.forward().clone();
        std::vector<double> testTimings;
        net.getPerfProfile(testTimings);
        for (int i = 0; i < testTimings.size(); i++)
        {
            if(std::find(expectedFusedLayers.begin(), expectedFusedLayers.end(), i + 1) != expectedFusedLayers.end())
            {
                EXPECT_EQ(testTimings[i], 0.0);
            }
            else
            {
                EXPECT_NE(testTimings[i], 0.0);
            }
        }

        // double ref_max_value, ref_min_value;
        // minMaxLoc(outputReference.reshape(1, 1), &ref_min_value, &ref_max_value);
        // std::cout << "reference range: " << ref_min_value << ' ' << ref_max_value << std::endl;

        double default_l1, default_lInf;
        DNNTestLayer::getDefaultThresholds(backendId, targetId, &default_l1, &default_lInf);
        if (l1 == 0.0)
            l1 = default_l1;
        if (lInf == 0.0)
            lInf = default_lInf;
        normAssert(outputReference, outputTest, "", l1, lInf);
    }

    static testing::internal::ParamGenerator<std::string> eltwiseOpList()
    {
        // TODO: automate list generation
        return Values("sum", "max", "min", "prod", "div");
    }

    static testing::internal::ParamGenerator<std::string> activationLayersList()
    {
        // TODO: automate list generation
        return Values("ReLU", "ReLU6", "ChannelsPReLU", "TanH", "Swish", "Mish", "Sigmoid", "ELU",
                       "AbsVal", "BNLL", "Power", "Exp", "HardSwish", "HardSigmoid", "Gelu", "GeluApproximation");
    }

    static testing::internal::ParamGenerator<tuple<Backend, Target> > dnnBackendsAndTargetsForFusionTests()
    {
        return dnnBackendsAndTargets(/* withInferenceEngine = */ false,
                                     /* obsolete_withHalide = */ false,
                                     /* withCpuOCV = */ true,
                                     /* withVkCom = */ false,
                                     /* withCUDA = */ true,
                                     /* withNgraph = */false); // OCV OpenCL + OCV CPU + CUDA
    }
};

typedef TestWithParam<tuple<bool, std::string, tuple<Backend, Target> > > ConvolutionActivationFusion;
TEST_P(ConvolutionActivationFusion, Accuracy)
{
    //          input
    //            |
    // -----------------------
    // |     convolution     |
    // -----------------------
    //            |
    // -----------------------
    // |     activation      |
    // -----------------------
    //            |
    //         output

    const int batch_size = 2, in_channels = 16;
    const int in_height = 16, in_width = 16;
    int inputShape[] = {batch_size, in_channels, in_height, in_width};
    Mat input(4, &inputShape[0], CV_32F);
    randu(input, 1.0f, 2.0f);

    bool bias_term = get<0>(GetParam());
    LayerParams convParams;
    TestLayerFusion::makeDefaultTestConvolutionLayer(convParams, in_channels, in_channels, bias_term);

    std::string actType = get<1>(GetParam());
    LayerParams activationParams;
    TestLayerFusion::makeDefaultTestActivationLayer(activationParams, actType, in_channels);

    Backend backendId = get<0>(get<2>(GetParam()));
    Target targetId = get<1>(get<2>(GetParam()));

    Net net;
    int convId = net.addLayer(convParams.name, convParams.type, convParams);
    int activId = net.addLayerToPrev(activationParams.name, activationParams.type, activationParams);
    net.connect(0, 0, convId, 0);

    std::vector<int> expectedFusedLayers;
    if (backendId == DNN_BACKEND_OPENCV)
    {
        if (targetId == DNN_TARGET_CPU || targetId == DNN_TARGET_CPU_FP16)
            expectedFusedLayers.push_back(activId); // all activations are fused
        else if (targetId == DNN_TARGET_OPENCL || targetId == DNN_TARGET_OPENCL_FP16)
        {
            if (actType == "ReLU" || actType == "ChannelsPReLU" || actType == "ReLU6" || actType == "TanH" /*|| actType == "Power"*/)
                expectedFusedLayers.push_back(activId);
        }
    }
    else if (backendId == DNN_BACKEND_CUDA)
    {
        if (actType == "ReLU" || actType == "ReLU6" || actType == "TanH" || actType == "Swish" ||
            actType == "Mish" || actType == "Sigmoid" || actType == "Power")
                expectedFusedLayers.push_back(activId);
    }
    TestLayerFusion::test(input, net, backendId, targetId, expectedFusedLayers);
}
INSTANTIATE_TEST_CASE_P(TestLayerFusion, ConvolutionActivationFusion, Combine(
/* bias */       testing::Bool(),
/* activation */ TestLayerFusion::activationLayersList(),
                 TestLayerFusion::dnnBackendsAndTargetsForFusionTests()
));

typedef TestWithParam<tuple<bool, std::string, bool, tuple<Backend, Target> > > ConvolutionEltwiseFusion;
TEST_P(ConvolutionEltwiseFusion, Accuracy)
{
    //                 input
    //                   |
    //    -------------------------------
    //    |                             |
    //    |                      ---------------
    //    |                      | convolution |
    //    |                      ---------------
    //    |                             |
    //    |       ----------------      |
    //    --------|  eltwise op  |-------
    //            ----------------
    //                   |
    //                 output

    const int batch_size = 2, in_channels = 16;
    const int in_height = 16, in_width = 16;
    int inputShape[] = {batch_size, in_channels, in_height, in_width};
    Mat input(4, &inputShape[0], CV_32F);
    randu(input, 1.0f, 2.0f); // avoid small values to test eltwise div

    bool bias_term = get<0>(GetParam());
    LayerParams convParams;
    TestLayerFusion::makeDefaultTestConvolutionLayer(convParams, in_channels, in_channels, bias_term);

    std::string eltwiseOp = get<1>(GetParam());
    bool weightedEltwise = get<2>(GetParam());
    if (eltwiseOp != "sum" && weightedEltwise)
        throw SkipTestException("weighted eltwise not supported");
    LayerParams eltwiseParams;
    TestLayerFusion::makeDefaultTestEltwiseLayer(eltwiseParams, eltwiseOp, weightedEltwise);

    Net net;
    int convId = net.addLayer(convParams.name, convParams.type, convParams);
    int eltwiseId = net.addLayer(eltwiseParams.name, eltwiseParams.type, eltwiseParams);
    net.connect(0, 0, convId, 0);
    net.connect(convId, 0, eltwiseId, 0);
    net.connect(0, 0, eltwiseId, 1);

    Backend backendId = get<0>(get<3>(GetParam()));
    Target targetId = get<1>(get<3>(GetParam()));

    std::vector<int> expectedFusedLayers;
    if (backendId == DNN_BACKEND_CUDA && eltwiseOp == "sum" && !weightedEltwise)
        expectedFusedLayers.push_back(eltwiseId);
    TestLayerFusion::test(input, net, backendId, targetId, expectedFusedLayers);
}
INSTANTIATE_TEST_CASE_P(TestLayerFusion, ConvolutionEltwiseFusion, Combine(
/* bias */              testing::Bool(),
/* eltwise op */        TestLayerFusion::eltwiseOpList(),
/* eltwise weighted */  testing::Bool(),
                        TestLayerFusion::dnnBackendsAndTargetsForFusionTests()
));

typedef TestWithParam<tuple<bool, std::string, bool, std::string, tuple<Backend, Target> > > ConvolutionEltwiseActivationFusion;
TEST_P(ConvolutionEltwiseActivationFusion, Accuracy)
{
    //                 input
    //                   |
    //    -------------------------------
    //    |                             |
    //    |                      ---------------
    //    |                      | convolution |
    //    |                      ---------------
    //    |                             |
    //    |       ----------------      |
    //    --------|  eltwise op  |-------
    //            ----------------
    //                   |
    //            ----------------
    //            |  activation  |
    //            ----------------
    //                   |
    //                output

    const int batch_size = 2, in_channels = 16;
    const int in_height = 16, in_width = 16;
    int inputShape[] = {batch_size, in_channels, in_height, in_width};
    Mat input(4, &inputShape[0], CV_32F);
    randu(input, 1.0f, 2.0f); // avoid small values to test eltwise div

    bool bias_term = get<0>(GetParam());
    LayerParams convParams;
    TestLayerFusion::makeDefaultTestConvolutionLayer(convParams, in_channels, in_channels, bias_term);

    std::string eltwiseOp = get<1>(GetParam());
    bool weightedEltwise = get<2>(GetParam());
    if (eltwiseOp != "sum" && weightedEltwise)
            throw SkipTestException("weighted eltwise not supported");
    LayerParams eltwiseParams;
    TestLayerFusion::makeDefaultTestEltwiseLayer(eltwiseParams, eltwiseOp, weightedEltwise);

    std::string actType = get<3>(GetParam());
    LayerParams activationParams;
    TestLayerFusion::makeDefaultTestActivationLayer(activationParams, actType, in_channels);

    Backend backendId = get<0>(get<4>(GetParam()));
    Target targetId = get<1>(get<4>(GetParam()));

    Net net;
    int convId = net.addLayer(convParams.name, convParams.type, convParams);
    int eltwiseId = net.addLayer(eltwiseParams.name, eltwiseParams.type, eltwiseParams);
    int activId = net.addLayer(activationParams.name, activationParams.type, activationParams);
    net.connect(0, 0, convId, 0);
    net.connect(convId, 0, eltwiseId, 0);
    net.connect(0, 0, eltwiseId, 1);
    net.connect(eltwiseId, 0, activId, 0);

    std::vector<int> expectedFusedLayers;
    if (backendId == DNN_BACKEND_OPENCV)
    {
        if (targetId == DNN_TARGET_CPU || targetId == DNN_TARGET_CPU_FP16)
            expectedFusedLayers.push_back(activId); // activation is fused with eltwise layer
        else if (targetId == DNN_TARGET_OPENCL || targetId == DNN_TARGET_OPENCL_FP16)
        {
            if (eltwiseOp == "sum" && !weightedEltwise &&
                (actType == "ReLU" || actType == "ChannelsPReLU" /*|| actType == "Power"*/)
            )
            {
                expectedFusedLayers.push_back(eltwiseId);
                expectedFusedLayers.push_back(activId);
            }
        }
    }
    else if(backendId == DNN_BACKEND_CUDA)
    {
        if (eltwiseOp == "sum" && !weightedEltwise)
        {
            expectedFusedLayers.push_back(eltwiseId);
            if (actType == "ReLU" || actType == "ReLU6" || actType == "TanH" || actType == "Swish" ||
                actType == "Mish" || actType == "Sigmoid" || actType == "Power")
                expectedFusedLayers.push_back(activId);
        }
    }
    TestLayerFusion::test(input, net, backendId, targetId, expectedFusedLayers);
}
INSTANTIATE_TEST_CASE_P(TestLayerFusion, ConvolutionEltwiseActivationFusion, Combine(
/* bias */              testing::Bool(),
/* eltwise op */        TestLayerFusion::eltwiseOpList(),
/* eltwise weighted */  testing::Bool(),
/* activation */        TestLayerFusion::activationLayersList(),
                        TestLayerFusion::dnnBackendsAndTargetsForFusionTests()
));

typedef TestWithParam<tuple<bool, std::string, std::string, bool, tuple<Backend, Target> > > ConvolutionActivationEltwiseFusion;
TEST_P(ConvolutionActivationEltwiseFusion, Accuracy)
{
    //                 input
    //                   |
    //    -------------------------------
    //    |                             |
    //    |                     ----------------
    //    |                     |  convolution |
    //    |                     ----------------
    //    |                             |
    //    |                     ----------------
    //    |                     |  activation  |
    //    |                     ----------------
    //    |                             |
    //    |       ----------------      |
    //    --------| eltwise sum  |-------
    //            ----------------
    //                   |

    const int batch_size = 2, in_channels = 16;
    const int in_height = 16, in_width = 16;
    int inputShape[] = {batch_size, in_channels, in_height, in_width};
    Mat input(4, &inputShape[0], CV_32F);
    randu(input, 1.0f, 2.0f); // avoid small values to test eltwise div

    bool bias_term = get<0>(GetParam());
    LayerParams convParams;
    TestLayerFusion::makeDefaultTestConvolutionLayer(convParams, in_channels, in_channels, bias_term);

    std::string actType = get<1>(GetParam());
    LayerParams activationParams;
    TestLayerFusion::makeDefaultTestActivationLayer(activationParams, actType, in_channels);

    std::string eltwiseOp = get<2>(GetParam());
    bool weightedEltwise = get<3>(GetParam());
    if (eltwiseOp != "sum" && weightedEltwise)
            throw SkipTestException("weighted eltwise not supported");
    LayerParams eltwiseParams;
    TestLayerFusion::makeDefaultTestEltwiseLayer(eltwiseParams, eltwiseOp, weightedEltwise);

    Backend backendId = get<0>(get<4>(GetParam()));
    Target targetId = get<1>(get<4>(GetParam()));

    Net net;
    int convId = net.addLayer(convParams.name, convParams.type, convParams);
    int activId = net.addLayer(activationParams.name, activationParams.type, activationParams);
    int eltwiseId = net.addLayer(eltwiseParams.name, eltwiseParams.type, eltwiseParams);
    net.connect(0, 0, convId, 0);
    net.connect(convId, 0, activId, 0);
    net.connect(activId, 0, eltwiseId, 0);
    net.connect(0, 0, eltwiseId, 1);

    std::vector<int> expectedFusedLayers;
    if (backendId == DNN_BACKEND_OPENCV)
    {
        if (targetId == DNN_TARGET_CPU || targetId == DNN_TARGET_CPU_FP16)
            expectedFusedLayers.push_back(activId); // activation fused with convolution
        else if (targetId == DNN_TARGET_OPENCL || targetId == DNN_TARGET_OPENCL_FP16)
        {
            if (actType == "ReLU" || actType == "ChannelsPReLU" || actType == "ReLU6" || actType == "TanH" /*|| actType == "Power"*/)
                expectedFusedLayers.push_back(activId); // activation fused with convolution
        }
    }
    else if(backendId == DNN_BACKEND_CUDA)
    {
        if (actType == "ReLU" || actType == "ReLU6" || actType == "TanH" || actType == "Swish" ||
            actType == "Mish" || actType == "Sigmoid" || actType == "Power")
        {
                expectedFusedLayers.push_back(activId);
                if (eltwiseOp == "sum" && !weightedEltwise)
                    expectedFusedLayers.push_back(eltwiseId);
        }
    }
    TestLayerFusion::test(input, net, backendId, targetId, expectedFusedLayers);
}
INSTANTIATE_TEST_CASE_P(TestLayerFusion, ConvolutionActivationEltwiseFusion, Combine(
/* bias */              testing::Bool(),
/* activation */        TestLayerFusion::activationLayersList(),
/* eltwise op */        TestLayerFusion::eltwiseOpList(),
/* eltwise weighted */  testing::Bool(),
                        TestLayerFusion::dnnBackendsAndTargetsForFusionTests()
));

TEST(Layer_LSTM, repeatedInference)
{
    std::string onnx_file_path = findDataFile("dnn/onnx/models/onnxscript_lstm.onnx", true);

    // Test parameters
    const int batch_size = 1;
    const int seq_length = 5;
    const int input_size = 6;
    const int hidden_size = 4;
    const int num_directions = 1;

    // Create random input tensors
    int x_shape [] = {seq_length, batch_size, input_size};
    int h_0_shape [] = {num_directions, batch_size, hidden_size};
    int c_0_shape [] = {num_directions, batch_size, hidden_size};

    Mat X(3, x_shape, CV_32F);
    Mat h_0(3, h_0_shape, CV_32F);
    Mat c_0(3, c_0_shape, CV_32F);

    randu(X, 0, 1);
    randu(h_0, 0, 1);
    randu(c_0, 0, 1);

    // Load and run ONNX model
    dnn::Net net = dnn::readNet(onnx_file_path);
    std::vector<std::string> outputNames = {"Y", "Y_h", "Y_c"};

    std::vector<std::vector<Mat>> all_outputs;
    // Run the model twice
    for (int i = 0; i < 2; i++) {

        net.setInput(X, "X");
        net.setInput(h_0, "initial_h");
        net.setInput(c_0, "initial_c");

        std::vector<Mat> outputs;
        net.forward(outputs, outputNames);
        // std::cout << "........pass " << (i + 1) << " done........" << std::endl;
        all_outputs.push_back(outputs);
    }
    // convert to assertions
    double diff0 = cv::norm(all_outputs[0][0], all_outputs[1][0], NORM_L1);
    double diff1 = cv::norm(all_outputs[0][1], all_outputs[1][1], NORM_L1);
    double diff2 = cv::norm(all_outputs[0][2], all_outputs[1][2], NORM_L1);
    EXPECT_EQ(diff0, 0.);
    EXPECT_EQ(diff1, 0.);
    EXPECT_EQ(diff2, 0.);
}

TEST(Layer_If, resize)
{
    const std::string imgname   = findDataFile("cv/shared/lena.png", true);
    const std::string modelname = findDataFile("dnn/onnx/models/if_layer.onnx", true);

    dnn::Net net = dnn::readNetFromONNX(modelname, ENGINE_OPENCV);
    Mat src = imread(imgname), blob;
    dnn::blobFromImage(src, blob, 1.0, cv::Size(), cv::Scalar(), false, false);

    for (int f = 0; f <= 1; f++) {
        Mat cond(1, 1, CV_BoolC1, cv::Scalar(f));

        net.setInput(cond, "cond");
        net.setInput(blob, "image");

        std::vector<Mat> outs;
        net.forward(outs);

        std::vector<Mat> images;
        dnn::imagesFromBlob(outs[0], images);
        EXPECT_EQ(images.size(), 1u);
        EXPECT_EQ(images[0].rows*(4 >> f), src.rows);
        EXPECT_EQ(images[0].cols*(4 >> f), src.cols);
    }
}

TEST(Layer_If, subgraph_name_scoping)
{
    const std::string modelname = findDataFile("dnn/onnx/models/subgraph_name_scoping.onnx", true);
    dnn::Net net = dnn::readNetFromONNX(modelname, ENGINE_OPENCV);

    int xshape[1] = {2};
    Mat x(1, xshape, CV_32F);
    x.at<float>(0) = 1.f;
    x.at<float>(1) = 2.f;

    for (int f = 0; f <= 1; f++) {
        Mat cond(1, 1, CV_BoolC1, cv::Scalar(f));

        net.setInput(cond, "cond");
        net.setInput(x.clone(), "x");

        std::vector<Mat> outs;
        net.forward(outs, std::vector<String>{"sum_outer", "branch_val"});
        ASSERT_EQ(outs.size(), 2u);

        // sum_outer = x + outer "shared" ([10, 20]).
        const float* sumP = outs[0].ptr<float>();
        EXPECT_FLOAT_EQ(sumP[0], 11.f);
        EXPECT_FLOAT_EQ(sumP[1], 22.f);

        // branch_val is the body's locally-scoped "shared": [1, 2] or [100, 200].
        const float* brP = outs[1].ptr<float>();
        if (f) {
            EXPECT_FLOAT_EQ(brP[0], 1.f);
            EXPECT_FLOAT_EQ(brP[1], 2.f);
        } else {
            EXPECT_FLOAT_EQ(brP[0], 100.f);
            EXPECT_FLOAT_EQ(brP[1], 200.f);
        }
    }
}

TEST(Layer_Size, onnx_1d)
{
    const std::string modelname = findDataFile("dnn/onnx/models/test_size_1d_model.onnx", true);
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelname, ENGINE_OPENCV);

    int sz1d[1] = {7};
    cv::Mat x(1, sz1d, CV_32F);
    cv::randu(x, 0, 1);
    net.setInput(x);

    std::vector<cv::Mat> outs;
    net.forward(outs);

    ASSERT_EQ(outs.size(), 1u);
    EXPECT_EQ(outs[0].total(), (size_t)1);
    EXPECT_EQ(outs[0].type(), CV_64S);
    EXPECT_EQ(outs[0].at<int64_t>(0), static_cast<int64_t>(sz1d[0]));
}

TEST(Layer_Size, onnx_0d_scalar)
{
    const std::string modelname = findDataFile("dnn/onnx/models/test_size_0d_model.onnx", true);
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelname, ENGINE_OPENCV);

    cv::Mat x(1, 1, CV_32F);
    x.at<float>(0, 0) = 3.14f;
    net.setInput(x);

    std::vector<cv::Mat> outs;
    net.forward(outs);

    ASSERT_EQ(outs.size(), 1u);
    EXPECT_EQ(outs[0].total(), (size_t)1);
    EXPECT_EQ(outs[0].type(), CV_64S);
    EXPECT_EQ(outs[0].at<int64_t>(0), 1);
}

TEST(Layer_GatherCast, preserves_float_cast)
{
    const std::string modelname = findDataFile("dnn/onnx/models/gather_cast_float.onnx", true);
    Net net = readNetFromONNX(modelname, ENGINE_OPENCV);
    ASSERT_FALSE(net.empty());
    ASSERT_TRUE(net.getMainGraph());

    int inputShape[] = {2, 3};
    Mat input(2, inputShape, CV_32F, Scalar(0));
    net.setInput(input, "input");

    std::vector<Mat> outputs;
    net.forward(outputs, std::vector<String>{"output"});

    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].total(), (size_t)1);
    EXPECT_EQ(outputs[0].type(), CV_32F);
    EXPECT_FLOAT_EQ(outputs[0].ptr<float>()[0], 2.f);
}

TEST(Layer_MulCast, preserves_float_cast)
{
    const std::string modelname = findDataFile("dnn/onnx/models/mul_cast_float.onnx", true);
    Net net = readNetFromONNX(modelname, ENGINE_OPENCV);
    ASSERT_FALSE(net.empty());
    ASSERT_TRUE(net.getMainGraph());

    int inputShape[] = {2, 3};
    Mat input(2, inputShape, CV_32F, Scalar(0));
    net.setInput(input, "input");

    std::vector<Mat> outputs;
    net.forward(outputs, std::vector<String>{"output"});

    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].total(), (size_t)2);
    EXPECT_EQ(outputs[0].type(), CV_32F);
    EXPECT_FLOAT_EQ(outputs[0].ptr<float>()[0], 2.f);
    EXPECT_FLOAT_EQ(outputs[0].ptr<float>()[1], 2.f);
}

TEST(ConvolutionWinograd, Accuracy)
{
    Mat weights({2, 1, 3, 3}, CV_32F);
    randn(weights, 0, 1);

    // Check convolution can switch between implementations on changed shape.
    auto getNet = [&]() {
        Net net;
        LayerParams lp;
        lp.name = "conv";
        lp.type = "Convolution";
        lp.set("kernel_size", 3);
        lp.set("num_output", 2);
        lp.set("pad", 0);
        lp.set("stride", 1);
        lp.set("bias_term", false);

        lp.blobs.push_back(weights);
        net.addLayerToPrev(lp.name, lp.type, lp);
        return net;
    };

    Mat inpSmall({1, 1, 5, 5}, CV_32F);
    Mat inpLarge({1, 1, 64, 64}, CV_32F);
    randn(inpSmall, 0, 1);
    randn(inpLarge, 0, 1);

    Net net1 = getNet();
    Net net2 = getNet();
    net1.setInput(inpSmall);
    net2.setInput(inpLarge);
    Mat refSmall = net1.forward();
    Mat refLarge = net2.forward();

    net1.setInput(inpLarge);
    net2.setInput(inpSmall);
    Mat outLarge = net1.forward();
    Mat outSmall = net2.forward();

    normAssert(outSmall, refSmall, "Small input after large", 0.0, 0.0);
    normAssert(outLarge, refLarge, "Large input after small", 0.0, 0.0);
}

class TESTKVCache : public testing::TestWithParam<std::string>
{
public:
    void testKVCache(const std::string& layout)
    {
        std::string model_path = "dnn/onnx/models/test_attention_kv_cache_" + layout + ".onnx";

        Net netWithKVCache = readNetFromONNX(findDataFile(model_path, true), cv::dnn::ENGINE_OPENCV);
        netWithKVCache.enableKVCache();
        Net netWithoutKVCache = readNetFromONNX(findDataFile(model_path, true), cv::dnn::ENGINE_OPENCV);

        int T = 523, Nq = 8, Nkv = 4, D = 256;
        // Keep the prefill larger than one cache page, then exercise generation
        // across the partially filled last page.
        int T_pref = T - 7;

        std::vector<int> q_sz, k_sz, v_sz;
        if (layout == "3d") {
            q_sz = {1, T, Nq * D};
            k_sz = {1, T, Nkv * D};
            v_sz = {1, T, Nkv * D};
        } else {
            q_sz = {1, Nq, T, D};
            k_sz = {1, Nkv, T, D};
            v_sz = {1, Nkv, T, D};
        }

        Mat Q_all(q_sz, CV_32F);
        Mat K_all(k_sz, CV_32F);
        Mat V_all(v_sz, CV_32F);

        cv::randn(Q_all, 0.0, 1.0);
        cv::randn(K_all, 0.0, 1.0);
        cv::randn(V_all, 0.0, 1.0);

        std::vector<int> mask_sz = {1, Nq, T, T};
        Mat mask(mask_sz, CV_32S, cv::Scalar(0));

        int* mask_ptr = (int*)mask.data;
        for (int n = 0; n < Nq; n++) {
            for (int i = 0; i < T; i++) {
                for (int j = 0; j < T; j++) {
                    int idx = n * T * T +
                              i * T + j;
                    if (i < T_pref) {
                        if (j < T_pref) mask_ptr[idx] = 1;
                    } else {
                        if (j <= i) mask_ptr[idx] = 1;
                    }
                }
            }
        }


        Mat Y;
        if (layout == "3d") {
            std::vector<int> sz = {1, T, Nq * D};
            Y = Mat(sz, CV_32F);
        } else {
            std::vector<int> sz = {1, Nq, T, D};
            Y = Mat(sz, CV_32F);
        }
        Y.setTo(0);

        std::vector<Range> ranges_pref = (layout == "3d")
                         ? std::vector<Range>{Range::all(), Range(0, T_pref), Range::all()}
                         : std::vector<Range>{Range::all(), Range::all(), Range(0, T_pref), Range::all()};

        Mat Q_pref = Q_all(ranges_pref);
        Mat K_pref = K_all(ranges_pref);
        Mat V_pref = V_all(ranges_pref);

        // 1.  Prefill
        netWithKVCache.setInput(Q_pref, "Q");
        netWithKVCache.setInput(K_pref, "K");
        netWithKVCache.setInput(V_pref, "V");
        Mat prefillResult = netWithKVCache.forward(); // prefill
        prefillResult.copyTo(Y(ranges_pref));
        // 2. Generate
        for(int t = T_pref; t < T; t++)
        {
            std::vector<Range> ranges_gen = (layout == "3d")
                                          ? std::vector<Range>{Range::all(), Range(t, t + 1), Range::all()}
                                          : std::vector<Range>{Range::all(), Range::all(), Range(t, t + 1), Range::all()};

            netWithKVCache.setInput(Q_all(ranges_gen), "Q");
            netWithKVCache.setInput(K_all(ranges_gen), "K");
            netWithKVCache.setInput(V_all(ranges_gen), "V");

            Mat nextToken = netWithKVCache.forward();
            nextToken.copyTo(Y(ranges_gen));
        }

        // 3. Standard path
        netWithoutKVCache.setInput(Q_all, "Q");
        netWithoutKVCache.setInput(K_all, "K");
        netWithoutKVCache.setInput(V_all, "V");
        netWithoutKVCache.setInput(mask, "Mask");

        Mat Yref = netWithoutKVCache.forward();

        std::string msg = "Attention generate " + layout + ": KV vs standard";
        normAssert(Y, Yref, msg.c_str(), 1e-3, 1e-3);
    }

    // Generate in multi-token chunks (chunked prefill / speculative decode) with the page pool
    // pre-reserved. Must match the non-cached full run; reserveTokens below the full length
    // exercises reservation as a hint rather than a limit.
    void testKVCacheChunkedReserve(const std::string& layout, int reserveTokens)
    {
        std::string model_path = "dnn/onnx/models/test_attention_kv_cache_" + layout + ".onnx";

        Net netWithKVCache = readNetFromONNX(findDataFile(model_path, true), cv::dnn::ENGINE_OPENCV);
        netWithKVCache.enableKVCache();
        Net netWithoutKVCache = readNetFromONNX(findDataFile(model_path, true), cv::dnn::ENGINE_OPENCV);

        int T = 523, Nq = 8, Nkv = 4, D = 256;
        int T_pref = T - 37;    // generate the tail in chunks, incl. a partial last chunk
        int chunk = 5;

        netWithKVCache.reserveKVCache(reserveTokens);   // static pre-allocation

        std::vector<int> q_sz, k_sz, v_sz;
        if (layout == "3d") { q_sz = {1, T, Nq * D}; k_sz = {1, T, Nkv * D}; v_sz = {1, T, Nkv * D}; }
        else                { q_sz = {1, Nq, T, D}; k_sz = {1, Nkv, T, D}; v_sz = {1, Nkv, T, D}; }

        Mat Q_all(q_sz, CV_32F), K_all(k_sz, CV_32F), V_all(v_sz, CV_32F);
        cv::randn(Q_all, 0.0, 1.0); cv::randn(K_all, 0.0, 1.0); cv::randn(V_all, 0.0, 1.0);

        std::vector<int> mask_sz = {1, Nq, T, T};
        Mat mask(mask_sz, CV_32S, cv::Scalar(0));
        int* mask_ptr = (int*)mask.data;
        for (int n = 0; n < Nq; n++)
            for (int i = 0; i < T; i++)
                for (int j = 0; j < T; j++) {
                    int idx = n * T * T + i * T + j;
                    if (i < T_pref) { if (j < T_pref) mask_ptr[idx] = 1; }
                    else            { if (j <= i)      mask_ptr[idx] = 1; }
                }

        Mat Y(q_sz, CV_32F); Y.setTo(0);

        // Prefill (lo=0) then generate in multi-token chunks. A chunk needs within-chunk
        // causality supplied explicitly (this model is not is_causal), so feed the reference
        // mask restricted to queries [lo,hi) against the cache [0,hi).
        for (int lo = 0; lo < T; )
        {
            int hi = (lo == 0) ? T_pref : std::min(lo + chunk, T);
            std::vector<Range> qr = (layout == "3d")
                                    ? std::vector<Range>{ Range::all(), Range(lo, hi), Range::all() }
                                    : std::vector<Range>{ Range::all(), Range::all(), Range(lo, hi), Range::all() };
            std::vector<Range> mr = { Range::all(), Range::all(), Range(lo, hi), Range(0, hi) };

            netWithKVCache.setInput(Q_all(qr), "Q");
            netWithKVCache.setInput(K_all(qr), "K");
            netWithKVCache.setInput(V_all(qr), "V");
            netWithKVCache.setInput(mask(mr).clone(), "Mask");
            netWithKVCache.forward().copyTo(Y(qr));
            lo = hi;
        }

        // 3. Reference: full sequence, no cache
        netWithoutKVCache.setInput(Q_all, "Q");
        netWithoutKVCache.setInput(K_all, "K");
        netWithoutKVCache.setInput(V_all, "V");
        netWithoutKVCache.setInput(mask, "Mask");
        Mat Yref = netWithoutKVCache.forward();

        std::string msg = "Attention chunked+reserve " + layout + ": KV vs standard";
        normAssert(Y, Yref, msg.c_str(), 1e-3, 1e-3);
    }
};

TEST_P(TESTKVCache, layouts)
{
    testKVCache(GetParam());
}

TEST_P(TESTKVCache, chunked_reserve)
{
    testKVCacheChunkedReserve(GetParam(), 523);
}

// Reservation is a hint, not a cap: the pool still grows past it.
TEST_P(TESTKVCache, reserve_underrun)
{
    testKVCacheChunkedReserve(GetParam(), 100);
}

TEST_P(TESTKVCache, reserve_requires_enable)
{
    std::string model_path = "dnn/onnx/models/test_attention_kv_cache_" + GetParam() + ".onnx";
    Net net = readNetFromONNX(findDataFile(model_path, true), cv::dnn::ENGINE_OPENCV);
    EXPECT_THROW(net.reserveKVCache(128), cv::Exception);

    net.enableKVCache();
    EXPECT_NO_THROW(net.reserveKVCache(128));
    EXPECT_THROW(net.reserveKVCache(-1), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(KV_Cache, TESTKVCache, testing::Values("3d", "4d"));



TEST(Layer_Test_GeluApprox, NoNaN_LargeInput)
{
    LayerParams lp;
    lp.type = "GeluApproximation";
    lp.name = "test_gelu_approx";
    Ptr<Layer> layer = LayerFactory::createLayerInstance("GeluApproximation", lp);
    ASSERT_TRUE(layer != nullptr);

    float data[] = {-15.f, -10.f, -7.4f, -1.f, 0.f, 1.f, 5.f, 10.6f, 15.f, 20.f};
    int dims[] = {1, 1, 10};
    Mat inp(3, dims, CV_32F, data);
    std::vector<Mat> inpVec = {inp};
    std::vector<Mat> outVec;

    runLayer(layer, inpVec, outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);

    Mat& out = outVec[0];
    for (int i = 0; i < 10; i++) {
        float val = out.ptr<float>()[i];
        EXPECT_FALSE(cvIsNaN(val)) << "NaN at index " << i << " (input=" << data[i] << ")";
        EXPECT_FALSE(cvIsInf(val)) << "Inf at index " << i << " (input=" << data[i] << ")";
    }

    EXPECT_NEAR(out.ptr<float>()[9], 20.f, 0.01f);
    EXPECT_NEAR(out.ptr<float>()[0], 0.f, 1e-6f);
    EXPECT_NEAR(out.ptr<float>()[4], 0.f, 1e-6f);
}

TEST(Layer_Test_TanH, NoNaN_LargeInput)
{
    LayerParams lp;
    lp.type = "TanH";
    lp.name = "test_tanh";
    Ptr<Layer> layer = LayerFactory::createLayerInstance("TanH", lp);
    ASSERT_TRUE(layer != nullptr);

    // Overflowing values go first; in the scalar tail tanhf() would mask the NaN.
    const int len = 64;
    float data[len];
    for (int i = 0; i < len / 2; i++)
        data[i] = (i % 2 == 0 ? 1.f : -1.f) * (45.f + i);
    for (int i = len / 2; i < len; i++)
        data[i] = -4.f + 0.25f * (i - len / 2);

    int dims[] = {1, 1, len};
    Mat inp(3, dims, CV_32F, data);
    std::vector<Mat> inpVec = {inp};
    std::vector<Mat> outVec;

    runLayer(layer, inpVec, outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);

    Mat& out = outVec[0];
    for (int i = 0; i < len; i++) {
        float val = out.ptr<float>()[i];
        EXPECT_FALSE(cvIsNaN(val)) << "NaN at index " << i << " (input=" << data[i] << ")";
        EXPECT_FALSE(cvIsInf(val)) << "Inf at index " << i << " (input=" << data[i] << ")";
        EXPECT_NEAR(val, std::tanh(data[i]), 1e-6f) << "index " << i;
    }
}

// Softmax/LogSoftmax before ONNX opset 13 coerce the input to the 2D tensor
// [a_0*...*a_{axis-1}, a_axis*...*a_{n-1}], so axis=1 on a 2x3x4 input normalises the 12
// values of the flattened tail per sample instead of the 3 values of the axis.
TEST(Layer_Test_Softplus, FiniteTails)
{
    LayerParams lp;
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Softplus", lp);
    Mat x(1, 129, CV_32F);
    for (int i = 0; i < x.cols; ++i)
        x.at<float>(i) = i % 2 == 0 ? 120.f : -20.f;
    std::vector<Mat> inputs = {x}, outputs;
    runLayer(layer, inputs, outputs);
    for (int i = 0; i < x.cols; ++i)
    {
        const double expected = std::log1p(std::exp(static_cast<double>(x.at<float>(i))));
        EXPECT_NEAR(expected, outputs[0].at<float>(i), expected * 1e-5);
    }
}

TEST(Layer_Test_Softmax, Coerced2dReducesFlattenedTail)
{
    LayerParams lp;
    lp.type = "Softmax";
    lp.name = "test_softmax";
    lp.set("axis", 1);
    lp.set("coerced_2d", true);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Softmax", lp);
    ASSERT_TRUE(layer != nullptr);

    const int rows = 2, tail = 12;
    int dims[] = {rows, 3, 4};
    Mat inp(3, dims, CV_32F);
    randu(inp, -2.f, 2.f);
    std::vector<Mat> inpVec = {inp};
    std::vector<Mat> outVec;

    runLayer(layer, inpVec, outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);
    const Mat& out = outVec[0];

    for (int n = 0; n < rows; n++)
    {
        const float* inRow = inp.ptr<float>(n);
        const float* outRow = out.ptr<float>(n);
        float maxVal = inRow[0];
        for (int i = 1; i < tail; i++)
            maxVal = std::max(maxVal, inRow[i]);
        double sum = 0;
        for (int i = 0; i < tail; i++)
            sum += std::exp(inRow[i] - maxVal);
        for (int i = 0; i < tail; i++)
            EXPECT_NEAR(outRow[i], std::exp(inRow[i] - maxVal) / sum, 1e-6f) << "row " << n << " index " << i;
    }
}

TEST(Layer_Test_Softmax, NoNaN_AllNegInf)
{
    LayerParams lp;
    lp.type = "Softmax";
    lp.name = "test_softmax";
    lp.set("axis", 1);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Softmax", lp);
    ASSERT_TRUE(layer != nullptr);

    int dims[] = {1, 8};
    Mat inp(2, dims, CV_32F, Scalar(-std::numeric_limits<float>::infinity()));
    std::vector<Mat> inpVec = {inp};
    std::vector<Mat> outVec;

    runLayer(layer, inpVec, outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);

    Mat& out = outVec[0];
    for (int i = 0; i < 8; i++) {
        float val = out.ptr<float>()[i];
        EXPECT_FALSE(cvIsNaN(val)) << "NaN at index " << i;
        EXPECT_FALSE(cvIsInf(val)) << "Inf at index " << i;
        EXPECT_EQ(val, 0.f) << "Expected 0 at index " << i;
    }
}

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_Gemm_SquareTranspose;
TEST_P(Layer_Test_Gemm_SquareTranspose, ReshapeBatch)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    const int K = 16;
    Mat B(K, K, CV_32F), C(std::vector<int>{K}, CV_32F);
    randu(B, -1.f, 1.f);
    B.at<float>(0, 1) += 1.f;
    B.at<float>(1, 0) -= 1.f;
    randu(C, -0.5f, 0.5f);
    const Mat B_orig = B.clone();

    LayerParams lp;
    lp.type = "Gemm";
    lp.name = "gemm_square_notrans";
    lp.set("transA", false);
    lp.set("transB", false);
    lp.set("constB", true);
    lp.set("constC", true);
    lp.set("have_bias", true);
    lp.set("real_ndims_C", 1);
    lp.blobs.push_back(B);
    lp.blobs.push_back(C);

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);

    double l1, lInf;
    DNNTestLayer::getDefaultThresholds(backendId, targetId, &l1, &lInf);

    const int batches[] = {1, 3, 1};
    for (size_t step = 0; step < sizeof(batches) / sizeof(batches[0]); ++step)
    {
        const int M = batches[step];
        Mat A(M, K, CV_32F);
        randu(A, -1.f, 1.f);

        Mat ref = A * B_orig;
        for (int r = 0; r < M; ++r)
            ref.row(r) += C.reshape(1, 1);

        net.setInput(A);
        Mat out = net.forward();
        normAssert(ref, out, format("step=%zu M=%d", step, M).c_str(), l1, lInf);
        EXPECT_EQ(0.0, cvtest::norm(net.getParam(id, 0), B_orig, NORM_INF));
    }
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Gemm_SquareTranspose, dnnBackendsAndTargets());

TEST(Test_Gemm, FastGemmBlockedTails)
{
    struct TestCase
    {
        int M, N, K;
        bool transB;
    };
    const TestCase cases[] = {
        {7, 15, 129, false},  // partial M/N and K tail
        {8, 16, 128, false}, // one full RVV micro-tile
        {9, 17, 65, false},  // full tile plus M/N/K tails
        {31, 33, 129, true}  // multiple tiles and transposed B
    };

    for (const TestCase& tc : cases)
    {
        Mat A(tc.M, tc.K, CV_32F);
        Mat B(tc.transB ? tc.N : tc.K, tc.transB ? tc.K : tc.N, CV_32F);
        randu(A, -1.f, 1.f);
        randu(B, -1.f, 1.f);

        LayerParams lp;
        lp.type = "Gemm";
        lp.name = "fast_gemm_blocked_tails";
        lp.set("transA", false);
        lp.set("transB", tc.transB);
        lp.set("alpha", 0.75f);
        lp.set("beta", 0.f);
        lp.set("real_ndims_C", 0);
        lp.set("constB", true);
        lp.blobs.push_back(B);

        Net net;
        net.addLayerToPrev(lp.name, lp.type, lp);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        net.setInput(A);
        Mat actual = net.forward();

        Mat expected;
        gemm(A, B, 0.75, noArray(), 0., expected, tc.transB ? GEMM_2_T : 0);
        normAssert(actual, expected, "fastGemm blocked/tail mismatch", 1e-4, 1e-4);
    }
}

TEST(Test_Gemm, FastGemmDynamicTransposeAlphaBeta)
{
    const int M = 11, N = 19, K = 67;
    const float alpha = 0.75f, beta = -0.25f;

    for (int flags = 0; flags < 4; flags++)
    {
        const bool transA = (flags & 1) != 0;
        const bool transB = (flags & 2) != 0;
        Mat A(transA ? K : M, transA ? M : K, CV_32F);
        Mat B(transB ? N : K, transB ? K : N, CV_32F);
        Mat C(M, N, CV_32F);
        randu(A, -1.f, 1.f);
        randu(B, -1.f, 1.f);
        randu(C, -1.f, 1.f);

        LayerParams lp;
        lp.type = "Gemm";
        lp.name = "fast_gemm_dynamic";
        lp.set("transA", transA);
        lp.set("transB", transB);
        lp.set("alpha", alpha);
        lp.set("beta", beta);
        lp.set("have_bias", true);
        lp.set("real_ndims_C", 2);

        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);
        std::vector<Mat> inputs = {A, B, C}, outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);

        Mat expected;
        int gemmFlags = (transA ? GEMM_1_T : 0) | (transB ? GEMM_2_T : 0);
        gemm(A, B, alpha, C, beta, expected, gemmFlags);
        normAssert(outputs[0], expected, "fastGemm dynamic transpose/alpha/beta mismatch", 1e-4, 1e-4);
    }
}

// fuseMatMulConstBToGemm() rewrites MatMul(A, const B) into a Gemm with flatten_a=false so
// that A keeps its leading dims. ONNX MatMul accepts a rank-1 A - it is promoted to (1, K) and
// the leading 1 is squeezed from Y again, so Y is (N,) - and the rewrite inherits that. The
// Gemm has to accept it too, otherwise such a model only runs when B is a runtime input.
TEST(Test_Gemm, Rank1AFromMatMulRewrite)
{
    const int K = 4, N = 6;
    Mat B(K, N, CV_32F);
    randu(B, -1.f, 1.f);

    for (int withBias = 0; withBias <= 1; withBias++)
    {
        for (int depth = CV_32F; depth <= CV_64F; depth++)
        {
            Mat Bd = (depth == CV_32F) ? B : Mat();
            if (depth != CV_32F)
                B.convertTo(Bd, depth);
            Mat bias;
            if (withBias)
            {
                bias = Mat::zeros(1, N, depth);
                randu(bias, -1.f, 1.f);
            }

            LayerParams lp;
            lp.type = "Gemm";
            lp.name = "gemm_rank1_a";
            lp.set("transA", false);
            lp.set("transB", false);
            lp.set("alpha", 1.f);
            lp.set("beta", withBias ? 1.f : 0.f);
            lp.set("constB", true);
            lp.set("const_C", (bool)withBias);
            lp.set("have_bias", (bool)withBias);
            if (withBias)
                lp.set("real_ndims_C", 1);
            lp.set("flatten_a", false);   // the mode the MatMul -> Gemm rewrite uses
            lp.blobs.push_back(Bd);
            if (withBias)
                lp.blobs.push_back(bias);

            Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
            ASSERT_TRUE(layer);

            Mat A(std::vector<int>{K}, depth);
            randu(A, -1.f, 1.f);
            std::vector<Mat> inputs = {A}, outputs;
            runLayer(layer, inputs, outputs);
            ASSERT_EQ(outputs.size(), (size_t)1);
            EXPECT_EQ(shape(outputs[0]), shape(N));   // (N,), as MatMul would produce

            Mat expected(1, N, depth);
            Mat a2d = A.reshape(1, 1);
            if (withBias)
                gemm(a2d, Bd, 1., bias, 1., expected);
            else
                gemm(a2d, Bd, 1., noArray(), 0., expected);
            normAssert(outputs[0].reshape(1, 1), expected, "Gemm rank-1 A mismatch", 1e-4, 1e-4);
        }
    }

    // A plain ONNX Gemm (flatten_a defaults to true) still requires a 2-D A.
    LayerParams plain;
    plain.type = "Gemm";
    plain.name = "gemm_plain_rank1_a";
    plain.set("transA", false);
    plain.set("transB", false);
    plain.blobs.push_back(B);
    Ptr<Layer> plainLayer = LayerFactory::createLayerInstance(plain.type, plain);
    ASSERT_TRUE(plainLayer);
    std::vector<MatShape> inShapes(1, shape(K)), outShapes, internals;
    EXPECT_THROW(plainLayer->getMemoryShapes(inShapes, 1, outShapes, internals), cv::Exception);
}

TEST(Test_MatMul, FastGemmBatchDynamicAndPackedBroadcast)
{
    const int batch = 3, M = 11, N = 19, K = 67;
    Mat A({batch, M, K}, CV_32F);
    Mat dynamicB({batch, N, K}, CV_32F);  // transposed B
    Mat packedB(K, N, CV_32F);            // shared constant B
    randu(A, -1.f, 1.f);
    randu(dynamicB, -1.f, 1.f);
    randu(packedB, -1.f, 1.f);

    auto reference = [&](const Mat& B, bool transB, bool broadcastB)
    {
        Mat expected({batch, M, N}, CV_32F);
        for (int b = 0; b < batch; b++)
        {
            Mat a2d(M, K, CV_32F, A.ptr<float>(b));
            Mat b2d(transB ? N : K, transB ? K : N, CV_32F,
                    broadcastB ? const_cast<float*>(B.ptr<float>()) : const_cast<float*>(B.ptr<float>(b)));
            Mat out2d(M, N, CV_32F, expected.ptr<float>(b));
            gemm(a2d, b2d, 1., noArray(), 0., out2d, transB ? GEMM_2_T : 0);
        }
        return expected;
    };

    LayerParams dynamicParams;
    dynamicParams.type = "MatMul";
    dynamicParams.name = "fast_gemm_batch_dynamic";
    dynamicParams.set("transA", false);
    dynamicParams.set("transB", true);
    Ptr<Layer> dynamicLayer = LayerFactory::createLayerInstance(dynamicParams.type, dynamicParams);
    ASSERT_TRUE(dynamicLayer);
    std::vector<Mat> dynamicInputs = {A, dynamicB}, dynamicOutputs;
    runLayer(dynamicLayer, dynamicInputs, dynamicOutputs);
    ASSERT_EQ(dynamicOutputs.size(), (size_t)1);
    Mat dynamicExpected = reference(dynamicB, true, false);
    normAssert(dynamicOutputs[0], dynamicExpected, "fastGemm dynamic batch mismatch", 1e-4, 1e-4);

    LayerParams packedParams;
    packedParams.type = "MatMul";
    packedParams.name = "fast_gemm_batch_packed";
    packedParams.set("transA", false);
    packedParams.set("transB", false);
    packedParams.blobs.push_back(packedB);
    Ptr<Layer> packedLayer = LayerFactory::createLayerInstance(packedParams.type, packedParams);
    ASSERT_TRUE(packedLayer);
    std::vector<Mat> packedInputs = {A}, packedOutputs;
    runLayer(packedLayer, packedInputs, packedOutputs);
    ASSERT_EQ(packedOutputs.size(), (size_t)1);
    Mat packedExpected = reference(packedB, false, true);
    normAssert(packedOutputs[0], packedExpected, "fastGemm packed broadcast batch mismatch", 1e-4, 1e-4);
}

TEST(Test_MatMul, ConstantRank1WeightPacking)
{
    // [M, K] @ [K] -> [M] with a constant rank-1 weight, as seen in DEIMv2-style graphs.
    const int M = 4960, K = 33;
    Mat A(M, K, CV_32F);
    Mat B(std::vector<int>{K}, CV_32F);  // genuinely rank-1, not [K, 1]
    randu(A, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    LayerParams lp;
    lp.type = "MatMul";
    lp.name = "matmul_constant_rank1_B";
    lp.set("transA", false);
    lp.set("transB", false);
    lp.blobs.push_back(B);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {A}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);

    Mat b2d = B.reshape(1, std::vector<int>{K, 1});
    Mat expected2d;
    gemm(A, b2d, 1., noArray(), 0., expected2d);
    Mat expected = expected2d.reshape(1, std::vector<int>{M});
    normAssert(outputs[0], expected, "MatMul constant rank-1 weight packing mismatch", 1e-4, 1e-4);
}

// A constant weight whose leading dims broadcast against the activations: B has more than
// one batch slice, but fewer than the output batch. The packed-B stride has to be derived
// from the number of slices actually stored in B, not from the (broadcast) output batch.
TEST(Test_MatMul, PackedBroadcastMultipleSlices)
{
    const int A0 = 2, A1 = 1, M = 3, K = 4;
    const int B0 = 1, B1 = 5, N = 6;
    Mat A({A0, A1, M, K}, CV_32F);
    Mat B({B0, B1, K, N}, CV_32F);
    randu(A, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    LayerParams lp;
    lp.type = "MatMul";
    lp.name = "matmul_packed_broadcast_multi_slice";
    lp.set("transA", false);
    lp.set("transB", false);
    lp.blobs.push_back(B);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs = {A}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);

    Mat expected({A0, B1, M, N}, CV_32F);
    for (int i = 0; i < A0; i++)
    {
        for (int j = 0; j < B1; j++)
        {
            Mat a2d(M, K, CV_32F, A.ptr<float>(i, 0));
            Mat b2d(K, N, CV_32F, B.ptr<float>(0, j));
            Mat c2d(M, N, CV_32F, expected.ptr<float>(i, j));
            gemm(a2d, b2d, 1., noArray(), 0., c2d);
        }
    }
    normAssert(outputs[0], expected, "MatMul packed broadcast multi-slice mismatch", 1e-4, 1e-4);
}

// M, N or K == 0 used to divide by zero or read out of bounds.
TEST(Test_MatMul, EmptyDimsDoNotCrash)
{
    const int dims[][3] = {  // {M, K, N}
        {0, 4, 5},  // empty A (no rows)
        {3, 4, 0},  // empty B (no columns)
        {3, 0, 4},  // empty contraction dim
    };
    for (const auto &d : dims)
    {
        const int M = d[0], K = d[1], N = d[2];
        for (bool constB : {false, true})
        {
            Mat A(M, K, CV_32F);
            Mat B(K, N, CV_32F);

            LayerParams lp;
            lp.type = "MatMul";
            lp.name = "matmul_empty_dims";
            if (constB)
                lp.blobs.push_back(B);

            Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
            ASSERT_TRUE(layer);
            std::vector<Mat> inputs = constB ? std::vector<Mat>{A} : std::vector<Mat>{A, B};
            std::vector<Mat> outputs;
            runLayer(layer, inputs, outputs);
            ASSERT_EQ(outputs.size(), (size_t)1);
            ASSERT_EQ(shape(outputs[0]), MatShape({M, N}));

            Mat expected = Mat::zeros(M, N, CV_32F);
            normAssert(outputs[0], expected, "MatMul empty-dims output mismatch", 1e-4, 1e-4);
        }
    }
}

// K == 0 skips the gemm entirely, so beta must be applied to the bias explicitly instead of
// relying on the (never-called) gemm's own beta. Rank-2 bias, both as a constant blob
// (finalize()'s broadcast_bias path) and as a dynamic input (forward()'s own broadcast path).
TEST(Test_MatMul, EmptyKDimAppliesBetaToBias)
{
    const int M = 3, N = 4;
    Mat bias(M, N, CV_32F);
    randu(bias, -1.f, 1.f);
    const float beta = 2.0f;

    for (bool constB : {false, true})
    {
        Mat A(M, 0, CV_32F), B(0, N, CV_32F);

        LayerParams lp;
        lp.type = "MatMul";
        lp.name = "matmul_empty_k_bias";
        lp.set("beta", beta);
        lp.set("real_ndims_C", 2);
        if (constB) {
            lp.blobs.push_back(B);
            lp.blobs.push_back(bias);
        }

        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);
        std::vector<Mat> inputs = constB ? std::vector<Mat>{A} : std::vector<Mat>{A, B, bias};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);

        Mat expected = beta * bias;
        normAssert(outputs[0], expected, "MatMul empty-K bias/beta mismatch", 1e-4, 1e-4);
    }
}

// Backends add the bias themselves, so each must apply beta for every bias rank, both when
// B and the bias are constant blobs and when they are network inputs.
typedef DNNTestLayer Test_MatMul_BiasBeta;
TEST_P(Test_MatMul_BiasBeta, Accuracy)
{
    const int M = 4, K = 8, N = 6;
    const float beta = 2.f;
    Mat A(M, K, CV_32F), B(K, N, CV_32F);
    randu(A, -1.f, 1.f);
    randu(B, -1.f, 1.f);

    Mat biasScalar(1, 1, CV_32F, Scalar(0.75f));
    Mat biasRow(1, N, CV_32F), biasFull(M, N, CV_32F);
    randu(biasRow, -1.f, 1.f);
    randu(biasFull, -1.f, 1.f);

    struct BiasCase { Mat bias, broadcasted; int ndimsC; };
    const BiasCase cases[] = {
        { biasScalar, Mat(M, N, CV_32F, Scalar(0.75f)), 2 },
        { biasRow.reshape(1, std::vector<int>{N}), repeat(biasRow, M, 1), 1 },
        { biasFull, biasFull, 2 },
    };
    for (bool constInputs : {true, false})
    for (const BiasCase& c : cases)
    {
        LayerParams lp;
        lp.type = "MatMul";
        lp.name = "matmul_bias_beta";
        lp.set("beta", beta);
        lp.set("real_ndims_C", c.ndimsC);

        Net net;
        if (constInputs)
        {
            lp.blobs.push_back(B);
            lp.blobs.push_back(c.bias);
            net.addLayerToPrev(lp.name, lp.type, lp);
            net.setInput(A);
        }
        else
        {
            int id = net.addLayerToPrev(lp.name, lp.type, lp);
            net.connect(0, 1, id, 1);
            net.connect(0, 2, id, 2);
            net.setInputsNames({"A", "B", "bias"});
            net.setInput(A, "A");
            net.setInput(B, "B");
            net.setInput(c.bias, "bias");
        }
        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        Mat out = net.forward();

        Mat ref = A * B + beta * c.broadcasted;
        normAssert(out.reshape(1, M), ref, constInputs ? "constant B and bias" : "B and bias as inputs",
                   default_l1, default_lInf);
    }
}
INSTANTIATE_TEST_CASE_P(/**/, Test_MatMul_BiasBeta, dnnBackendsAndTargets());

// Without a bias the gemm runs with beta = 0 and must never read Y: poison it with NaN.
// M = 2 with constant B takes fastGemmThin, M = 37 the packed fastGemmBatch path; dynamic
// B (constB = false) takes the MLAS/fastGemmBatch "truly dynamic B" path in both cases.
TEST(Test_MatMul, NoBiasIgnoresOutputContents)
{
    const int K = 53, N = 67;
    for (int M : {2, 37})
    for (bool constB : {false, true})
    {
        Mat A(M, K, CV_32F), B(K, N, CV_32F);
        randu(A, -1.f, 1.f);
        randu(B, -1.f, 1.f);

        LayerParams lp;
        lp.type = "MatMul";
        lp.name = "matmul_no_bias";
        if (constB)
            lp.blobs.push_back(B);
        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);

        std::vector<Mat> inputs = constB ? std::vector<Mat>{A} : std::vector<Mat>{A, B};
        std::vector<Mat> outputs(1, Mat(M, N, CV_32F, Scalar(std::numeric_limits<float>::quiet_NaN())));
        std::vector<Mat> internals;
        layer->finalize(inputs, outputs);
        layer->forward(inputs, outputs, internals);

        Mat expected;
        gemm(A, B, 1., noArray(), 0., expected);
        normAssert(outputs[0], expected, "MatMul no-bias output mismatch", 1e-4, 1e-4);
    }
}

TEST(Test_SoftmaxCrossEntropyLoss, RejectMismatchedWeightsAndLabels)
{
    const int N = 2, C = 64;
    Mat scores(std::vector<int>{N, C}, CV_32F);
    randu(scores, -1, 1);
    Mat labels(std::vector<int>{N}, CV_32S);
    labels.at<int>(0) = C - 1;
    labels.at<int>(1) = 3;

    LayerParams lp;
    lp.type = "SoftmaxCrossEntropyLoss";
    lp.name = "sce_weights";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // weights must hold one value per class
    std::vector<Mat> inputs{scores, labels, Mat(std::vector<int>{1}, CV_32F, Scalar(1))};
    std::vector<Mat> outputs;
    EXPECT_ANY_THROW(runLayer(layer, inputs, outputs));

    // probability labels must cover every sample of the scores
    Mat probs(std::vector<int>{1, C}, CV_32F, Scalar(1.f / C));
    inputs = {scores, probs};
    EXPECT_ANY_THROW(runLayer(layer, inputs, outputs));

    // valid weights give the weighted mean loss, for both float32 and float16 weights
    Mat weights(std::vector<int>{C}, CV_32F);
    for (int c = 0; c < C; c++)
        weights.at<float>(c) = 0.25f * (c % 8 + 1);

    double num = 0, den = 0;
    for (int n = 0; n < N; n++)
    {
        const float* x = scores.ptr<float>(n);
        double maxv = x[0];
        for (int c = 1; c < C; c++)
            maxv = std::max(maxv, (double)x[c]);
        double sumExp = 0;
        for (int c = 0; c < C; c++)
            sumExp += std::exp(x[c] - maxv);
        const int y = labels.at<int>(n);
        const double wy = weights.at<float>(y);
        num += wy * (std::log(sumExp) + maxv - x[y]);
        den += wy;
    }
    const double ref = num / den;

    for (int wtype : {CV_32F, CV_16F})
    {
        Mat w;
        weights.convertTo(w, wtype);
        inputs = {scores, labels, w};
        ASSERT_NO_THROW(runLayer(layer, inputs, outputs)) << typeToString(wtype);
        ASSERT_EQ(outputs.size(), (size_t)1);
        ASSERT_EQ(outputs[0].total(), (size_t)1);
        EXPECT_NEAR(outputs[0].ptr<float>()[0], ref, 1e-5) << typeToString(wtype);
    }
}

TEST(Test_GatherND, EmptyIndicesDoNotCrash)
{
    for (int indicesType : {CV_32S, CV_64S})
    {
        Mat data(4, 5, CV_32F);
        randu(data, -1, 1);
        Mat indices(std::vector<int>{0, 1}, indicesType);

        LayerParams lp;
        lp.type = "GatherND";
        lp.name = "gathernd_empty_indices";

        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);
        std::vector<Mat> inputs{data, indices};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        ASSERT_EQ(shape(outputs[0]), MatShape({0, 5}));
    }
}

static Ptr<Layer> createCropAndResize(int width, int height)
{
    LayerParams lp;
    lp.type = "CropAndResize";
    lp.name = "test_crop_and_resize";
    lp.set("width", width);
    lp.set("height", height);
    return LayerFactory::createLayerInstance(lp.type, lp);
}

static Mat cropAndResizeInput()
{
    // 1x1x4x4 image with values 1..16 in row-major order.
    Mat inp({1, 1, 4, 4}, CV_32F);
    for (int i = 0; i < 16; i++)
        inp.ptr<float>()[i] = (float)(i + 1);
    return inp;
}

TEST(Layer_Test_CropAndResize, BoxOutsideImageAndBoxCount)
{
    Ptr<Layer> layer = createCropAndResize(2, 2);
    ASSERT_TRUE(layer != nullptr);
    Mat inp = cropAndResizeInput();

    float boxData[] = {0, 0, 0, 0.f, 0.f, 1.f, 1.f,       // whole image
                       0, 0, 0, 0.f, 50.f, 1.f, 60.f,     // rows far below the image
                       0, 0, 0, 0.f, -0.1f, 1.f, 0.9f,    // first row just above the image
                       0, 0, 0, 0.1f, 0.f, 1.1f, 1.f};    // last column just right of the image
    Mat boxes({1, 1, 4, 7}, CV_32F, boxData);

    std::vector<Mat> inputs = {inp, boxes}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), MatShape({4, 1, 2, 2}));
    const float* out = outputs[0].ptr<float>();
    const float expected[] = {1.f, 4.f, 13.f, 16.f,
                              0.f, 0.f, 0.f, 0.f,
                              0.f, 0.f, 11.8f, 14.8f,
                              1.3f, 0.f, 13.3f, 0.f};
    for (int i = 0; i < 16; i++)
        EXPECT_NEAR(out[i], expected[i], 1e-5) << i;

    // Boxes must have [1, 1, N, 7] shape, which the output size is derived from.
    for (const MatShape& badShape : {MatShape({1, 2, 1, 7}), MatShape({1, 2, 7}), MatShape({1, 1, 2, 14})})
    {
        Mat bad(badShape, CV_32F, boxData);
        inputs = {inp, bad};
        EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception) << badShape;
    }
}

TEST(Layer_Test_CropAndResize, SingletonCrop)
{
    Mat inp = cropAndResizeInput();
    float boxData[] = {0, 0, 0, 0.f, 0.f, 1.f, 1.f,
                       0, 0, 0, 0.f, 0.f, 1.f / 3, 2.f / 3};
    Mat boxes({1, 1, 2, 7}, CV_32F, boxData);

    // 1x1 crop samples the box center: (1.5, 1.5) and (1, 0.5).
    {
        Ptr<Layer> layer = createCropAndResize(1, 1);
        std::vector<Mat> inputs = {inp, boxes}, outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(shape(outputs[0]), MatShape({2, 1, 1, 1}));
        EXPECT_NEAR(outputs[0].ptr<float>()[0], 8.5f, 1e-5);
        EXPECT_NEAR(outputs[0].ptr<float>()[1], 5.5f, 1e-5);
    }
    // Width 1, height 2 on the whole image: rows 0 and 3 at column 1.5.
    {
        Ptr<Layer> layer = createCropAndResize(1, 2);
        std::vector<Mat> inputs = {inp, Mat({1, 1, 1, 7}, CV_32F, boxData)}, outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(shape(outputs[0]), MatShape({1, 1, 2, 1}));
        EXPECT_NEAR(outputs[0].ptr<float>()[0], 2.5f, 1e-5);
        EXPECT_NEAR(outputs[0].ptr<float>()[1], 14.5f, 1e-5);
    }
}

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_CropAndResize_Backends;
TEST_P(Layer_Test_CropAndResize_Backends, BoxOutsideImage)
{
    const int backendId = get<0>(GetParam());
    const int targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV && backendId != DNN_BACKEND_CUDA)
        throw SkipTestException("Only OpenCV and CUDA backends implement CropAndResize extrapolation");

    Mat inp({1, 8, 6, 5}, CV_32F);
    randu(inp, -1.f, 1.f);
    float boxData[] = {0, 0, 0, 0.f, 0.f, 1.f, 1.f,
                       0, 0, 0, 0.f, 50.f, 1.f, 60.f,
                       0, 0, 0, -0.2f, -0.1f, 0.9f, 1.3f,
                       0, 0, 0, 0.25f, 0.3f, 0.75f, 0.6f};
    Mat boxes({1, 1, 4, 7}, CV_32F, boxData);

    for (int size : {1, 3})
    {
        Ptr<Layer> layer = createCropAndResize(size, size);
        std::vector<Mat> inputs = {inp, boxes}, refs;
        runLayer(layer, inputs, refs);

        LayerParams lp;
        lp.type = "CropAndResize";
        lp.name = "crop_and_resize";
        lp.set("width", size);
        lp.set("height", size);
        Net net;
        int id = net.addLayer(lp.name, lp.type, lp);
        net.connect(0, 0, id, 0);
        net.connect(0, 1, id, 1);
        net.setInputsNames({"image", "boxes"});
        net.setInput(inp, "image");
        net.setInput(boxes, "boxes");
        net.setPreferableBackend(backendId);
        net.setPreferableTarget(targetId);
        Mat out = net.forward();

        const bool fp16 = targetId == DNN_TARGET_CUDA_FP16 || targetId == DNN_TARGET_OPENCL_FP16 ||
                          targetId == DNN_TARGET_CPU_FP16;
        double l1 = fp16 ? 2e-3 : 1e-5;
        double lInf = fp16 ? 1e-2 : 1e-4;
        normAssert(refs[0], out, format("size=%d", size).c_str(), l1, lInf);
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Layer_Test_CropAndResize_Backends, dnnBackendsAndTargets());


TEST(Test_Compress, AllFalse_WithAxis)
{
    Mat data(3, 4, CV_32F);
    randu(data, -1.0f, 1.0f);
    Mat condition(1, 4, CV_Bool, Scalar::all(0));

    LayerParams lp;
    lp.type = "Compress";
    lp.name = "test_compress_all_false_axis";
    lp.set("axis", 1);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs{data, condition};
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), MatShape({3, 0}));
}

TEST(Test_Compress, AllFalse_WithoutAxis)
{
    Mat data(3, 4, CV_32F);
    randu(data, -1.0f, 1.0f);
    Mat condition(1, 12, CV_Bool, Scalar::all(0));

    LayerParams lp;
    lp.type = "Compress";
    lp.name = "test_compress_all_false_no_axis";

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs{data, condition};
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), MatShape({0}));
}

static Mat reverseSequenceReference(const Mat& X, const std::vector<int64_t>& lensData,
                                    int timeAxis, int batchAxis)
{
    const int rank = X.dims;
    Mat ref = X.clone();   // every element is overwritten below; clone keeps shape and type
    std::vector<int> idx(rank), srcIdx(rank);
    for (size_t flat = 0; flat < (size_t)X.total(); ++flat)
    {
        size_t rem = flat;
        for (int d = rank - 1; d >= 0; --d)
        {
            idx[d] = (int)(rem % X.size[d]);
            rem /= X.size[d];
        }
        srcIdx = idx;
        const int t = idx[timeAxis];
        const int64_t L = lensData[idx[batchAxis]];
        srcIdx[timeAxis] = (int)(t < L ? L - 1 - t : t);
        std::memcpy(ref.ptr(idx.data()), X.ptr(srcIdx.data()), X.elemSize());
    }
    return ref;
}

static std::vector<Mat> makeReverseSequenceInputs(const MatShape& xShape,
                                                  const std::vector<int64_t>& lensData,
                                                  int lensType, int dataType)
{
    Mat X(xShape, dataType);
    if (dataType == CV_32F || dataType == CV_64F)
    {
        randu(X, -1.0, 1.0);
    }
    else
    {
        for (size_t i = 0; i < X.total() * X.elemSize(); ++i)
            X.ptr<uchar>()[i] = (uchar)((i * 37 + 11) & 0xff);
    }

    Mat lens({(int)lensData.size()}, lensType);
    for (size_t i = 0; i < lensData.size(); ++i)
    {
        if (lensType == CV_32S)
            lens.ptr<int32_t>()[i] = (int32_t)lensData[i];
        else
        {
            CV_Assert(lensType == CV_64S);
            lens.ptr<int64_t>()[i] = lensData[i];
        }
    }
    return {X, lens};
}

static Ptr<Layer> makeReverseSequenceLayer(int timeAxis, int batchAxis)
{
    LayerParams lp;
    lp.type = "ReverseSequence";
    lp.name = "reverse_sequence";
    lp.set("time_axis", timeAxis);
    lp.set("batch_axis", batchAxis);
    return LayerFactory::createLayerInstance(lp.type, lp);
}

static void checkReverseSequence(const MatShape& xShape, const std::vector<int64_t>& lensData,
                                 int lensType, int timeAxis, int batchAxis, int dataType)
{
    Ptr<Layer> layer = makeReverseSequenceLayer(timeAxis, batchAxis);
    ASSERT_TRUE(layer) << "ReverseSequence layer is not registered";

    std::vector<Mat> inputs = makeReverseSequenceInputs(xShape, lensData, lensType, dataType);
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), xShape);

    const Mat ref = reverseSequenceReference(inputs[0], lensData, timeAxis, batchAxis);
    EXPECT_DOUBLE_EQ(0.0, cvtest::norm(outputs[0], ref, NORM_INF));
}

TEST(Layer_ReverseSequence_Test_Accuracy_, Reference)
{
    // int16, rank 2, batch-first layout.
    checkReverseSequence(MatShape{4, 4}, {4, 3, 2, 1}, CV_64S, 1, 0, CV_16S);

    // int16, rank 3: each step is a contiguous block of 2 elements.
    checkReverseSequence(MatShape{2, 3, 2}, {3, 1}, CV_64S, 1, 0, CV_16S);

    // time-first layout with int32 sequence_lens.
    checkReverseSequence(MatShape{3, 2, 2}, {3, 3}, CV_32S, 0, 1, CV_16S);

    // float32 with L == 0, L == 1 and L == nTimeStep.
    checkReverseSequence(MatShape{4, 4}, {0, 1, 4, 2}, CV_64S, 1, 0, CV_32F);
}

TEST(Layer_ReverseSequence_Test_Accuracy_, LensOutOfRangeThrows)
{
    Ptr<Layer> layer = makeReverseSequenceLayer(1, 0);
    ASSERT_TRUE(layer);

    std::vector<Mat> outputs;
    std::vector<Mat> tooLong = makeReverseSequenceInputs(MatShape{2, 3}, {4, 1}, CV_64S, CV_32F);
    EXPECT_ANY_THROW(runLayer(layer, tooLong, outputs));   // L > nTimeStep

    std::vector<Mat> negative = makeReverseSequenceInputs(MatShape{2, 3}, {-1, 1}, CV_64S, CV_32F);
    EXPECT_ANY_THROW(runLayer(layer, negative, outputs));  // L < 0

    // 3 batch elements, but only 2 sequence lengths.
    std::vector<Mat> mismatch = makeReverseSequenceInputs(MatShape{3, 4}, {2, 4}, CV_64S, CV_32F);
    EXPECT_ANY_THROW(runLayer(layer, mismatch, outputs));
}

TEST(Layer_Test_CausalConvWithState, RejectMismatchedWeightBiasAndState)
{
    const int B = 2, C = 64, T = 8, K = 4;
    Mat x(std::vector<int>{B, C, T}, CV_32F);
    randu(x, -1, 1);
    Mat w(std::vector<int>{C, 1, K}, CV_32F);
    randu(w, -1, 1);
    Mat bias(std::vector<int>{C}, CV_32F);
    randu(bias, -1, 1);
    Mat past(std::vector<int>{B, C, K - 1}, CV_32F);
    randu(past, -1, 1);

    LayerParams lp;
    lp.type = "CausalConvWithState";
    lp.name = "causal_conv_with_state";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // weight must be [C, 1, K]
    std::vector<Mat> inputs{x, Mat(std::vector<int>{1, 1, K}, CV_32F, Scalar(1))};
    std::vector<Mat> outputs;
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x, Mat(std::vector<int>{C, 2, K}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);

    // bias must be [C]
    inputs = {x, w, Mat(std::vector<int>{1}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x, w, Mat(std::vector<int>{1, C}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);

    // past_state must be [B, C, K - 1]
    inputs = {x, w, bias, Mat(std::vector<int>{B, 1, K - 1}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x, w, bias, Mat(std::vector<int>{1, C, K - 1}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x, w, bias, Mat(std::vector<int>{B, C, K}, CV_32F, Scalar(1))};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);

    // weight, bias and past_state must have the input type, on both the fp32 and the fp16 path
    Mat x16, w16, bias16, past16;
    x.convertTo(x16, CV_16F);
    w.convertTo(w16, CV_16F);
    bias.convertTo(bias16, CV_16F);
    past.convertTo(past16, CV_16F);
    inputs = {x, w16};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x16, w};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x16, w16, bias};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x16, w16, bias16, past};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
    inputs = {x16, w16, bias16, past16};
    EXPECT_NO_THROW(runLayer(layer, inputs, outputs));

    // valid inputs give the depthwise causal convolution, with past_state read per batch
    Mat ref(std::vector<int>{B, C, T}, CV_32F), refState(std::vector<int>{B, C, K - 1}, CV_32F);
    for (int b = 0; b < B; b++)
    {
        for (int c = 0; c < C; c++)
        {
            std::vector<float> pad(K - 1 + T);
            for (int j = 0; j < K - 1; j++)
                pad[j] = past.ptr<float>(b, c)[j];
            for (int t = 0; t < T; t++)
                pad[K - 1 + t] = x.ptr<float>(b, c)[t];
            for (int t = 0; t < T; t++)
            {
                float acc = bias.at<float>(c);
                for (int k = 0; k < K; k++)
                    acc += w.ptr<float>(c)[k] * pad[t + k];
                ref.ptr<float>(b, c)[t] = acc;
            }
            for (int j = 0; j < K - 1; j++)
                refState.ptr<float>(b, c)[j] = pad[T + j];
        }
    }
    inputs = {x, w, bias, past};
    ASSERT_NO_THROW(runLayer(layer, inputs, outputs));
    ASSERT_EQ(outputs.size(), (size_t)2);
    normAssert(ref, outputs[0], "output");
    normAssert(refState, outputs[1], "present_state");
}

typedef testing::TestWithParam<tuple<MatDepth, double> > Layer_Test_Hardmax;
TEST_P(Layer_Test_Hardmax, RowsWithoutValueAboveLowest)
{
    const int depth = get<0>(GetParam());
    const double lowest = get<1>(GetParam());

    LayerParams lp;
    lp.type = "Hardmax";
    lp.name = "test_hardmax";
    lp.set("axis", -1);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // Every element is the lowest value of its type, so none is greater than lowest()
    Mat input(2, 3, depth, Scalar::all(lowest));
    std::vector<Mat> inputs{input}, outputs;
    runLayer(layer, inputs, outputs);

    // Ties go to the first element, so each row must be [1, 0, 0]
    Mat ref(2, 3, depth, Scalar::all(0));
    ref.col(0).setTo(1);
    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(0, cvtest::norm(outputs[0], ref, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Hardmax, Values(
    make_tuple(CV_8U, 0.0),
    make_tuple(CV_8S, -128.0),
    make_tuple(CV_32S, (double)INT_MIN),
    make_tuple(CV_32F, -std::numeric_limits<double>::infinity()),
    make_tuple(CV_64F, -std::numeric_limits<double>::infinity()),
    make_tuple(CV_64S, (double)std::numeric_limits<int64_t>::min()),
    make_tuple(CV_Bool, 0.0)
));

typedef testing::TestWithParam<MatDepth> Layer_Test_OneHot_ValuesDepth;
TEST_P(Layer_Test_OneHot_ValuesDepth, Accuracy)
{
    const int depth = GetParam();

    LayerParams lp;
    lp.type = "OneHot";
    lp.name = "test_onehot";
    lp.set("axis", -1);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // indices {0, 2, 1}, depth 3, values {off = 0, on = 1}
    std::vector<int64_t> idx = {0, 2, 1};
    std::vector<int64_t> numClasses = {3};
    Mat values;
    Mat(std::vector<float>{0.f, 1.f}).convertTo(values, depth);

    std::vector<Mat> inputs{Mat(idx).reshape(1, std::vector<int>{3}),
                            Mat(numClasses).reshape(1, std::vector<int>{1}),
                            values.reshape(1, std::vector<int>{2})}, outputs;
    runLayer(layer, inputs, outputs);

    // Each row has `on` at its index and `off` everywhere else
    Mat ref;
    Mat(std::vector<float>{1, 0, 0,
                           0, 0, 1,
                           0, 1, 0}).reshape(1, 3).convertTo(ref, depth);
    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(outputs[0].depth(), depth);
    EXPECT_EQ(0, cvtest::norm(outputs[0], ref, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_OneHot_ValuesDepth, Values(
    CV_8U, CV_32S, CV_32F, CV_32U, CV_64U, CV_Bool
));

static void testClipMinGreaterThanMax(int depth, bool dynamic)
{
    const int total = 64;
    Mat input(1, total, depth);
    Mat ref(1, total, depth);

    const double minVal = 5.0;
    const double maxVal = 2.0;

    if (depth == CV_32F)
    {
        float* inPtr = input.ptr<float>();
        float* refPtr = ref.ptr<float>();
        for (int i = 0; i < total; ++i)
        {
            inPtr[i] = (float)i * 0.5f - 15.0f;
            refPtr[i] = (float)maxVal;
        }
    }
    else // CV_64F
    {
        double* inPtr = input.ptr<double>();
        double* refPtr = ref.ptr<double>();
        for (int i = 0; i < total; ++i)
        {
            inPtr[i] = (double)i * 0.5 - 15.0;
            refPtr[i] = maxVal;
        }
    }

    LayerParams lp;
    lp.type = "Clip";
    lp.name = "ClipLayer";

    std::vector<Mat> inputs = {input};
    if (!dynamic)
    {
        lp.set("min", (float)minVal);
        lp.set("max", (float)maxVal);
    }
    else
    {
        Mat minMat(1, 1, depth, Scalar(minVal));
        Mat maxMat(1, 1, depth, Scalar(maxVal));
        inputs.push_back(minMat);
        inputs.push_back(maxMat);
    }

    Ptr<Layer> layer = LayerFactory::createLayerInstance("Clip", lp);
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), 1u);
    normAssert(ref, outputs[0], "Clip min > max output mismatch");
}

TEST(Layer_Test_Clip, MinGreaterThanMax_Float32)
{
    testClipMinGreaterThanMax(CV_32F, false);
}

TEST(Layer_Test_Clip, MinGreaterThanMax_Float64)
{
    testClipMinGreaterThanMax(CV_64F, false);
}

TEST(Layer_Test_Clip, DynamicMinGreaterThanMax_Float32)
{
    testClipMinGreaterThanMax(CV_32F, true);
}

TEST(Layer_Test_Clip, DynamicMinGreaterThanMax_Float64)
{
    testClipMinGreaterThanMax(CV_64F, true);
}

typedef testing::TestWithParam<tuple<int, MatDepth> > Layer_Test_Cast_Unsigned;
TEST_P(Layer_Test_Cast_Unsigned, FloatTruncates)
{
    const int onnxType = get<0>(GetParam());
    const int depth = get<1>(GetParam());

    LayerParams lp;
    lp.type = "Cast2";
    lp.name = "test_cast";
    lp.set("to", onnxType);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // ONNX Cast truncates toward zero: 2.7 -> 2 and 5.9 -> 5, not rounded up
    const float inVals[]   = {0.f, 1.2f, 2.7f, 5.9f};
    const double refVals[] = {0, 1, 2, 5};
    Mat input(1, 4, CV_32F, (void*)inVals), ref;
    Mat(1, 4, CV_64F, (void*)refVals).convertTo(ref, depth);

    std::vector<Mat> inputs{input}, outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(depth, outputs[0].depth());
    EXPECT_EQ(0, cvtest::norm(outputs[0], ref, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Cast_Unsigned, Values(
    make_tuple(12, CV_32U),  // ONNX UINT32
    make_tuple(13, CV_64U)   // ONNX UINT64
));

static Mat runOneHot(const Mat& values)
{
    LayerParams lp;
    lp.type = "OneHot";
    lp.name = "test_onehot";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    CV_Assert(layer);

    std::vector<int64_t> idx = {0, 2, 1};
    std::vector<int64_t> depth = {3};
    std::vector<Mat> inputs{Mat(idx).reshape(1, std::vector<int>{3}),
                            Mat(depth).reshape(1, std::vector<int>{1}),
                            values};
    std::vector<Mat> outputs, internals;
    layer->forward(inputs, outputs, internals);
    return outputs[0];
}

TEST(Layer_Test_OneHot, Int8Values)
{
    std::vector<int8_t> v = {-1, 1};  // off, on
    Mat out = runOneHot(Mat(v).reshape(1, std::vector<int>{2}));
    EXPECT_EQ((int)out.at<int8_t>(0, 0), 1);
    EXPECT_EQ((int)out.at<int8_t>(0, 1), -1);
}

TEST(Layer_Test_OneHot, UInt16Values)
{
    std::vector<uint16_t> v = {0, 300};  // off, on
    Mat out = runOneHot(Mat(v).reshape(1, std::vector<int>{2}));
    EXPECT_EQ((int)out.at<uint16_t>(0, 0), 300);
    EXPECT_EQ((int)out.at<uint16_t>(0, 1), 0);
}

typedef testing::TestWithParam<tuple<MatDepth, double> > Layer_Test_Clip_Unsigned;
TEST_P(Layer_Test_Clip_Unsigned, MinOnly)
{
    const int depth = get<0>(GetParam());
    const double typeMax = get<1>(GetParam());

    LayerParams lp;
    lp.type = "Clip";
    lp.name = "test_clip";
    lp.set("min", 2.f);  // no "max": the upper bound is the largest value of the type

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // The largest value checks that the missing max does not clip anything
    const double inVals[]  = {0, 1, 3, typeMax};
    const double refVals[] = {2, 2, 3, typeMax};
    Mat input, ref;
    Mat(1, 4, CV_64F, (void*)inVals).convertTo(input, depth);
    Mat(1, 4, CV_64F, (void*)refVals).convertTo(ref, depth);

    std::vector<Mat> inputs{input}, outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(depth, outputs[0].depth());
    EXPECT_EQ(0, cvtest::norm(outputs[0], ref, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Clip_Unsigned, Values(
    make_tuple(CV_32U, (double)std::numeric_limits<uint32_t>::max()),
    make_tuple(CV_64U, (double)std::numeric_limits<uint64_t>::max())
));

static void testEyeLikeUnsigned(int depth)
{
    LayerParams lp;
    lp.type = "EyeLike";
    lp.name = "testEyeLike";
    Ptr<Layer> layer = LayerFactory::createLayerInstance("EyeLike", lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs(1, Mat(3, 3, depth, Scalar(0)));
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(depth, outputs[0].depth());

    Mat ref = Mat::eye(3, 3, CV_64F);
    Mat out64f;
    outputs[0].convertTo(out64f, CV_64F);
    EXPECT_EQ(0, cvtest::norm(ref, out64f, NORM_INF));
}

TEST(Layer_Test_EyeLike, Unsigned32)
{
    testEyeLikeUnsigned(CV_32U);
}

TEST(Layer_Test_EyeLike, Unsigned64)
{
    testEyeLikeUnsigned(CV_64U);
}

typedef testing::TestWithParam<int> Test_Col2Im_ShapeType;

TEST_P(Test_Col2Im_ShapeType, EmptyInput)
{
    int shapeType = GetParam();
    Mat image_shape(std::vector<int>{2}, shapeType);
    Mat block_shape(std::vector<int>{2}, shapeType);
    if (shapeType == CV_32S)
    {
        image_shape.at<int32_t>(0) = 4;
        image_shape.at<int32_t>(1) = 4;
        block_shape.at<int32_t>(0) = 2;
        block_shape.at<int32_t>(1) = 2;
    }
    else
    {
        image_shape.at<int64_t>(0) = 4;
        image_shape.at<int64_t>(1) = 4;
        block_shape.at<int64_t>(0) = 2;
        block_shape.at<int64_t>(1) = 2;
    }

    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_empty";

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    for (const int N : {0, 1})
    {
        const int C = (N == 0) ? 1 : 0;
        Mat data(std::vector<int>{N, C * 4, 9}, CV_32F);
        std::vector<Mat> inputs{data, image_shape, block_shape};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        ASSERT_EQ(shape(outputs[0]), MatShape({N, C, 4, 4}));
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Col2Im_ShapeType, testing::Values(CV_32S, CV_64S));

TEST(Test_Col2Im, TypeValidation)
{
    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_types";

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<cv::dnn::MatType> outTypes, intTypes;
    EXPECT_NO_THROW(layer->getTypes({CV_32F, CV_32S, CV_32S}, 1, 0, outTypes, intTypes));
    EXPECT_EQ(outTypes, std::vector<cv::dnn::MatType>{CV_32F});
    EXPECT_TRUE(intTypes.empty());

    EXPECT_NO_THROW(layer->getTypes({CV_32F, CV_64S, CV_64S}, 1, 0, outTypes, intTypes));
    EXPECT_EQ(outTypes, std::vector<cv::dnn::MatType>{CV_32F});
    EXPECT_TRUE(intTypes.empty());

    Mat image_shape(std::vector<int>{2}, CV_64S);
    image_shape.at<int64_t>(0) = 4;
    image_shape.at<int64_t>(1) = 4;
    Mat block_shape(std::vector<int>{2}, CV_64S);
    block_shape.at<int64_t>(0) = 2;
    block_shape.at<int64_t>(1) = 2;

    for (int badType : {CV_16F, CV_64F, CV_32S, CV_8U, CV_32FC2})
    {
        SCOPED_TRACE(typeToString(badType));
        EXPECT_THROW(layer->getTypes({badType, CV_64S, CV_64S}, 1, 0, outTypes, intTypes), cv::Exception);

        Mat badData(std::vector<int>{1, 4, 9}, badType, Scalar::all(1));
        std::vector<Mat> inputs{badData, image_shape, block_shape}, outputs(1), internals;
        EXPECT_THROW(layer->forward(inputs, outputs, internals), cv::Exception);
    }

    for (int badShapeType : {CV_32F, CV_16S, CV_32SC2})
    {
        SCOPED_TRACE(typeToString(badShapeType));
        EXPECT_THROW(layer->getTypes({CV_32F, badShapeType, CV_64S}, 1, 0, outTypes, intTypes), cv::Exception);
        EXPECT_THROW(layer->getTypes({CV_32F, CV_64S, badShapeType}, 1, 0, outTypes, intTypes), cv::Exception);

        Mat data(std::vector<int>{1, 4, 9}, CV_32F, Scalar(1.0f));
        Mat badShape(std::vector<int>{2}, badShapeType, Scalar::all(2));
        std::vector<Mat> inputsImg{data, badShape, block_shape}, inputsBlk{data, image_shape, badShape}, outputs(1), internals;
        EXPECT_THROW(layer->forward(inputsImg, outputs, internals), cv::Exception);
        EXPECT_THROW(layer->forward(inputsBlk, outputs, internals), cv::Exception);
    }
}

TEST(Test_Col2Im, OversizedShape)
{
    Mat data(std::vector<int>{1, 4, 9}, CV_32F, Scalar(1.0f));
    Mat block_shape(std::vector<int>{2}, CV_64S);
    block_shape.at<int64_t>(0) = 2;
    block_shape.at<int64_t>(1) = 2;

    Mat image_shape_oversized(std::vector<int>{2}, CV_64S);
    image_shape_oversized.at<int64_t>(0) = (int64_t)std::numeric_limits<int>::max() + 100LL;
    image_shape_oversized.at<int64_t>(1) = 4;

    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_oversized_img";

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs{data, image_shape_oversized, block_shape};
    std::vector<Mat> outputs;
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);

    Mat image_shape_valid(std::vector<int>{2}, CV_64S);
    image_shape_valid.at<int64_t>(0) = 4;
    image_shape_valid.at<int64_t>(1) = 4;

    Mat block_shape_oversized(std::vector<int>{2}, CV_64S);
    block_shape_oversized.at<int64_t>(0) = (int64_t)std::numeric_limits<int>::max() + 100LL;
    block_shape_oversized.at<int64_t>(1) = 2;

    inputs = {data, image_shape_valid, block_shape_oversized};
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
}

TEST(Test_Col2Im, MalformedRank)
{
    Mat data(std::vector<int>{1, 4, 9}, CV_32F, Scalar(1.0f));
    Mat block_shape_1d(std::vector<int>{2}, CV_32S, Scalar(2));
    Mat image_shape_1d(std::vector<int>{2}, CV_32S, Scalar(4));

    // 2-D shape tensor [1, 2] instead of required 1-D [2]
    Mat shape_2d(std::vector<int>{1, 2}, CV_32S, Scalar(2));

    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_malformed_rank";

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputsImg{data, shape_2d, block_shape_1d};
    std::vector<Mat> inputsBlk{data, image_shape_1d, shape_2d};
    std::vector<Mat> outputs;

    EXPECT_THROW(runLayer(layer, inputsImg, outputs), cv::Exception);
    EXPECT_THROW(runLayer(layer, inputsBlk, outputs), cv::Exception);
}

struct Col2ImMalformedCase
{
    const char* name;
    std::vector<int> dataShape;
    std::vector<int> imageShape;
    std::vector<int> blockShape;
    std::vector<int> strides;
    std::vector<int> dilations;
    std::vector<int> pads;
};

static std::ostream& operator<<(std::ostream& os, const Col2ImMalformedCase& tc)
{
    return os << tc.name;
}

typedef testing::TestWithParam<Col2ImMalformedCase> Test_Col2Im_Malformed;

TEST_P(Test_Col2Im_Malformed, InvalidConfig)
{
    const Col2ImMalformedCase& tc = GetParam();
    SCOPED_TRACE(tc.name);

    Mat data(tc.dataShape, CV_32F, Scalar(1.0f));
    Mat image_shape(std::vector<int>{(int)tc.imageShape.size()}, CV_32S);
    for (size_t i = 0; i < tc.imageShape.size(); ++i)
        image_shape.at<int32_t>((int)i) = tc.imageShape[i];
    Mat block_shape(std::vector<int>{(int)tc.blockShape.size()}, CV_32S);
    for (size_t i = 0; i < tc.blockShape.size(); ++i)
        block_shape.at<int32_t>((int)i) = tc.blockShape[i];

    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_malformed";
    if (!tc.strides.empty())
        lp.set("strides", DictValue::arrayInt(tc.strides.data(), (int)tc.strides.size()));
    if (!tc.dilations.empty())
        lp.set("dilations", DictValue::arrayInt(tc.dilations.data(), (int)tc.dilations.size()));
    if (!tc.pads.empty())
        lp.set("pads", DictValue::arrayInt(tc.pads.data(), (int)tc.pads.size()));

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);
    std::vector<Mat> inputs{data, image_shape, block_shape};
    std::vector<Mat> outputs;
    EXPECT_THROW(runLayer(layer, inputs, outputs), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Col2Im_Malformed, testing::Values(
    Col2ImMalformedCase{"zero_stride", {1, 4, 9}, {4, 4}, {2, 2}, {0, 1}, {}, {}},
    Col2ImMalformedCase{"mismatched_strides_len", {1, 4, 9}, {4, 4}, {2, 2}, {1}, {}, {}},
    Col2ImMalformedCase{"zero_dilation", {1, 4, 9}, {4, 4}, {2, 2}, {}, {0, 1}, {}},
    Col2ImMalformedCase{"negative_dilation", {1, 4, 9}, {4, 4}, {2, 2}, {}, {-1, 1}, {}},
    Col2ImMalformedCase{"mismatched_dilations_len", {1, 4, 9}, {4, 4}, {2, 2}, {}, {1}, {}},
    Col2ImMalformedCase{"negative_pad", {1, 4, 9}, {4, 4}, {2, 2}, {}, {}, {-1, 0, 0, 0}},
    Col2ImMalformedCase{"mismatched_pads_len", {1, 4, 9}, {4, 4}, {2, 2}, {}, {}, {0, 0}},
    Col2ImMalformedCase{"spatial_dim_1d", {1, 2, 3}, {4}, {2}, {}, {}, {}},
    Col2ImMalformedCase{"block_shape_len_mismatch", {1, 4, 9}, {4, 4}, {2, 2, 1}, {}, {}, {}},
    Col2ImMalformedCase{"channel_not_divisible", {1, 5, 9}, {4, 4}, {2, 2}, {}, {}, {}}
));

TEST(Test_Col2Im, StaticAndDynamicShapeInference)
{
    // Constant image_shape and block_shape allow static output shape inference before forward().
    Net netStatic = readNetFromONNX(findDataFile("dnn/onnx/models/col2im_spatial_4d.onnx"), ENGINE_OPENCV);
    ASSERT_FALSE(netStatic.empty());
    bool foundStaticLayer = false;
    for (const String& lname : netStatic.getLayerNames())
    {
        Ptr<Layer> layer = netStatic.getLayer(lname);
        if (layer && layer->type == "Col2Im")
        {
            foundStaticLayer = true;
            EXPECT_FALSE(layer->dynamicOutputShapes());
        }
    }
    EXPECT_TRUE(foundStaticLayer);

    std::vector<MatShape> inShapes, outShapes;
    netStatic.getLayerShapes(std::vector<MatShape>{MatShape{1, 16, 1}}, std::vector<int>{CV_32F}, 0, inShapes, outShapes);
    ASSERT_EQ(inShapes.size(), (size_t)1);
    EXPECT_EQ(inShapes[0], MatShape({1, 16, 1}));
    ASSERT_EQ(outShapes.size(), (size_t)1);
    EXPECT_EQ(outShapes[0], MatShape({1, 1, 2, 2, 2, 2}));

    netStatic.getLayerShapes(std::vector<MatShape>{MatShape{2, 16, 1}}, std::vector<int>{CV_32F}, 0, inShapes, outShapes);
    ASSERT_EQ(outShapes.size(), (size_t)1);
    EXPECT_EQ(outShapes[0], MatShape({2, 1, 2, 2, 2, 2}));

    // Non-constant image_shape and block_shape remain dynamic.
    Net netDynamic = readNetFromONNX(findDataFile("dnn/onnx/conformance/node/test_col2im/model.onnx"), ENGINE_OPENCV);
    ASSERT_FALSE(netDynamic.empty());
    bool foundDynamicLayer = false;
    for (const String& lname : netDynamic.getLayerNames())
    {
        Ptr<Layer> layer = netDynamic.getLayer(lname);
        if (layer && layer->type == "Col2Im")
        {
            foundDynamicLayer = true;
            EXPECT_TRUE(layer->dynamicOutputShapes());
        }
    }
    EXPECT_TRUE(foundDynamicLayer);

    inShapes.clear();
    outShapes.clear();
    netDynamic.getLayerShapes(std::vector<MatShape>{}, std::vector<int>{}, 0, inShapes, outShapes);
    ASSERT_EQ(outShapes.size(), (size_t)1);
    EXPECT_TRUE(outShapes[0].empty());
}

TEST(Test_Col2Im, Spatial4DWithAttributes)
{
    Net net = readNet(findDataFile("dnn/onnx/models/col2im_spatial_4d.onnx"));
    ASSERT_FALSE(net.empty());

    Mat data(std::vector<int>{1, 16, 1}, CV_32F);
    for (int i = 0; i < 16; ++i)
        data.at<float>(0, i, 0) = (float)(i + 1);

    net.setInput(data, "data");
    Mat out = net.forward();
    ASSERT_EQ(out.dims, 6);
    EXPECT_EQ(out.size[0], 1);
    EXPECT_EQ(out.size[1], 1);
    EXPECT_EQ(out.size[2], 2);
    EXPECT_EQ(out.size[3], 2);
    EXPECT_EQ(out.size[4], 2);
    EXPECT_EQ(out.size[5], 2);

    ASSERT_EQ(out.type(), CV_32F);
    ASSERT_TRUE(out.isContinuous());
    ASSERT_EQ(out.total(), (size_t)16);
    const float* out_ptr = out.ptr<float>();
    for (int i = 0; i < 16; ++i)
        EXPECT_FLOAT_EQ(out_ptr[i], (float)(i + 1));
}

TEST(Test_Col2Im, FocusedCoordinateOverflow)
{
    // image_shape = [2, 1], block_shape = [2, 1]
    // dilations = [INT_MAX, 1], pads = [INT_MAX, 0, 1, 0], strides = [1, 1]
    // data shape = [1, 2, 3]
    Mat data(std::vector<int>{1, 2, 3}, CV_32F, Scalar(1.0f));
    Mat image_shape(std::vector<int>{2}, CV_32S);
    image_shape.at<int32_t>(0) = 2;
    image_shape.at<int32_t>(1) = 1;

    Mat block_shape(std::vector<int>{2}, CV_32S);
    block_shape.at<int32_t>(0) = 2;
    block_shape.at<int32_t>(1) = 1;

    LayerParams lp;
    lp.type = "Col2Im";
    lp.name = "test_col2im_coord_overflow";

    const int s[2] = {1, 1};
    lp.set("strides", DictValue::arrayInt(s, 2));

    const int d[2] = {std::numeric_limits<int>::max(), 1};
    lp.set("dilations", DictValue::arrayInt(d, 2));

    const int p[4] = {std::numeric_limits<int>::max(), 0, 1, 0};
    lp.set("pads", DictValue::arrayInt(p, 4));

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs{data, image_shape, block_shape};
    std::vector<Mat> outputs;
    EXPECT_NO_THROW(runLayer(layer, inputs, outputs));
    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), MatShape({1, 1, 2, 1}));
    const float* out_ptr = outputs[0].ptr<float>();
    EXPECT_FLOAT_EQ(out_ptr[0], 1.0f);
    EXPECT_FLOAT_EQ(out_ptr[1], 1.0f);
}

TEST(Test_Col2Im, TapRangeBoundaryAndStridedRows)
{
    struct CaseCfg
    {
        int N;
        int C;
        std::vector<int> imageShape;
        std::vector<int> blockShape;
        std::vector<int> strides;
        std::vector<int> dilations;
        std::vector<int> pads;
    };

    const CaseCfg cases[] = {
        {2, 2, {2, 4}, {3, 3}, {1, 1}, {2, 1}, {4, 2, 1, 2}},
        {2, 2, {3, 4, 5}, {2, 2, 2}, {1, 2, 2}, {1, 1, 2}, {1, 1, 1, 1, 1, 1}}
    };

    for (size_t caseIdx = 0; caseIdx < sizeof(cases) / sizeof(cases[0]); ++caseIdx)
    {
        const CaseCfg& tc = cases[caseIdx];
        SCOPED_TRACE(cv::format("case_%zu", caseIdx));

        const int D = (int)tc.imageShape.size();
        int blockProd = 1;
        for (int b : tc.blockShape)
            blockProd *= b;

        std::vector<int> outSpatial(D);
        int L = 1;
        size_t spatialSize = 1;
        for (int d = 0; d < D; ++d)
        {
            int dimPadded = tc.imageShape[d] + tc.pads[d] + tc.pads[d + D];
            int effKernel = (tc.blockShape[d] - 1) * tc.dilations[d] + 1;
            outSpatial[d] = (dimPadded - effKernel) / tc.strides[d] + 1;
            L *= outSpatial[d];
            spatialSize *= (size_t)tc.imageShape[d];
        }

        Mat data(std::vector<int>{tc.N, tc.C * blockProd, L}, CV_32F);
        float* dataPtr = data.ptr<float>();
        for (size_t i = 0; i < data.total(); ++i)
            dataPtr[i] = 0.25f * (float)((i % 29) + 1);

        Mat image_shape(std::vector<int>{D}, CV_32S);
        Mat block_shape(std::vector<int>{D}, CV_32S);
        for (int d = 0; d < D; ++d)
        {
            image_shape.at<int32_t>(d) = tc.imageShape[d];
            block_shape.at<int32_t>(d) = tc.blockShape[d];
        }

        LayerParams lp;
        lp.type = "Col2Im";
        lp.name = cv::format("test_col2im_tap_range_%zu", caseIdx);
        lp.set("strides", DictValue::arrayInt(tc.strides.data(), D));
        lp.set("dilations", DictValue::arrayInt(tc.dilations.data(), D));
        lp.set("pads", DictValue::arrayInt(tc.pads.data(), 2 * D));

        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);

        std::vector<Mat> inputs{data, image_shape, block_shape};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);

        std::vector<int> refShape = {tc.N, tc.C};
        refShape.insert(refShape.end(), tc.imageShape.begin(), tc.imageShape.end());
        ASSERT_EQ(shape(outputs[0]), MatShape(refShape));

        Mat ref(refShape, CV_32F, Scalar(0.0f));
        std::vector<size_t> blockSteps(D, 1), outSteps(D, 1), imgSteps(D, 1);
        for (int d = D - 2; d >= 0; --d)
        {
            blockSteps[d] = blockSteps[d + 1] * (size_t)tc.blockShape[d + 1];
            outSteps[d] = outSteps[d + 1] * (size_t)outSpatial[d + 1];
            imgSteps[d] = imgSteps[d + 1] * (size_t)tc.imageShape[d + 1];
        }

        float* refPtr = ref.ptr<float>();
        for (int n = 0; n < tc.N; ++n)
        {
            for (int c = 0; c < tc.C; ++c)
            {
                size_t nc = (size_t)n * (size_t)tc.C + (size_t)c;
                const float* srcNc = dataPtr + nc * (size_t)blockProd * (size_t)L;
                float* dstNc = refPtr + nc * spatialSize;

                for (int k = 0; k < blockProd; ++k)
                {
                    for (int l = 0; l < L; ++l)
                    {
                        size_t dstOff = 0;
                        bool inBounds = true;
                        for (int d = 0; d < D; ++d)
                        {
                            int k_d = static_cast<int>(((size_t)k / blockSteps[d]) % (size_t)tc.blockShape[d]);
                            int l_d = static_cast<int>(((size_t)l / outSteps[d]) % (size_t)outSpatial[d]);
                            int pos = l_d * tc.strides[d] + k_d * tc.dilations[d] - tc.pads[d];
                            if (pos < 0 || pos >= tc.imageShape[d])
                            {
                                inBounds = false;
                                break;
                            }
                            dstOff += (size_t)pos * imgSteps[d];
                        }
                        if (inBounds)
                            dstNc[dstOff] += srcNc[(size_t)k * (size_t)L + (size_t)l];
                    }
                }
            }
        }

        normAssert(ref, outputs[0], cv::format("tap_range_case_%zu", caseIdx).c_str());
    }
}

static void testReduceUnsigned(int depth, const std::string& op, const std::vector<int>& axes,
                               const Mat& input, const Mat& expectedRef)
{
    LayerParams lp;
    lp.type = "Reduce2";
    lp.name = "testReduce";
    lp.set("reduce", op);
    lp.set("keepdims", true);
    if (!axes.empty())
        lp.set("axes", DictValue::arrayInt(axes.data(), (int)axes.size()));

    Ptr<Layer> layer = LayerFactory::createLayerInstance("Reduce2", lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs(1, input);
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(depth, outputs[0].depth());
    EXPECT_EQ(shape(expectedRef), shape(outputs[0]));

    Mat ref64, out64;
    expectedRef.convertTo(ref64, CV_64F);
    outputs[0].convertTo(out64, CV_64F);
    EXPECT_EQ(0, cvtest::norm(ref64, out64, NORM_INF));
}

typedef testing::TestWithParam<MatDepth> Layer_Test_Reduce_Unsigned;

TEST_P(Layer_Test_Reduce_Unsigned, MaxMinSum)
{
    const int depth = GetParam();

    // Values > 2^31 verify unsigned comparison logic (not treated as negative int32)
    const double inVals[2][3] = {
        {1000000000.0, 3000000000.0, 2000000000.0},
        {4000000000.0,  500000000.0, 2500000000.0}
    };
    Mat input(2, 3, CV_64F, (void*)inVals);
    input.convertTo(input, depth);

    // Max along axis 0: [4000000000, 3000000000, 2500000000]
    {
        const double refVals[1][3] = {
            {4000000000.0, 3000000000.0, 2500000000.0}
        };
        Mat ref(1, 3, CV_64F, (void*)refVals);
        ref.convertTo(ref, depth);
        testReduceUnsigned(depth, "MAX", {0}, input, ref);
    }

    // Min along axis 1: [[1000000000], [500000000]]
    {
        const double refVals[2][1] = {
            {1000000000.0},
            { 500000000.0}
        };
        Mat ref(2, 1, CV_64F, (void*)refVals);
        ref.convertTo(ref, depth);
        testReduceUnsigned(depth, "MIN", {1}, input, ref);
    }

    // Sum along axis 0: [5000000000, 3500000000, 4500000000]
    if (depth == CV_64U)
    {
        const double refVals[1][3] = {
            {5000000000.0, 3500000000.0, 4500000000.0}
        };
        Mat ref(1, 3, CV_64F, (void*)refVals);
        ref.convertTo(ref, depth);
        testReduceUnsigned(depth, "SUM", {0}, input, ref);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_Reduce_Unsigned, Values(
    CV_32U,
    CV_64U
));

TEST(Layer_Test_IsInf, NoDetection)
{
    LayerParams lp;
    lp.type = "IsInf";
    lp.name = "testIsInf";
    lp.set("detect_positive", 0);
    lp.set("detect_negative", 0);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("IsInf", lp);

    const float inf = std::numeric_limits<float>::infinity();
    float data[] = {1.f, inf, -inf, 0.f};
    Mat input(1, 4, CV_32F, data);
    std::vector<Mat> inputs = {input}, outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), (size_t)1);
    for (int i = 0; i < 4; i++)
        EXPECT_EQ(outputs[0].ptr<uchar>()[i], 0) << "index " << i;
}

TEST(Test_TensorScatter, DefaultWriteIndices)
{
    const int shape_past[] = {2, 3, 4};
    const int shape_update[] = {2, 1, 4};
    Mat past(3, shape_past, CV_32F);
    Mat update(3, shape_update, CV_32F);
    randu(past, -1.f, 1.f);
    randu(update, 10.f, 20.f);

    LayerParams lp;
    lp.type = "TensorScatter";
    lp.name = "test_ts_default_indices";
    lp.set("axis", 1);
    lp.set("mode", "linear");

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs = {past, update};
    std::vector<Mat> outputs(1, Mat(3, shape_past, CV_32F));
    std::vector<Mat> internals;
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    for (int b = 0; b < 2; ++b)
    {
        for (int k = 0; k < 4; ++k)
        {
            EXPECT_FLOAT_EQ(outputs[0].at<float>(b, 0, k), update.at<float>(b, 0, k));
            EXPECT_FLOAT_EQ(outputs[0].at<float>(b, 1, k), past.at<float>(b, 1, k));
            EXPECT_FLOAT_EQ(outputs[0].at<float>(b, 2, k), past.at<float>(b, 2, k));
        }
    }
}

TEST(Test_TensorScatter, CircularWrapAround)
{
    const int shape_past[] = {1, 3, 2};
    const int shape_update[] = {1, 2, 2};
    Mat past(3, shape_past, CV_32F);
    Mat update(3, shape_update, CV_32F);
    randu(past, 0.f, 5.f);
    randu(update, 100.f, 200.f);

    int32_t indices_data[] = {2};
    Mat indices(1, 1, CV_32S, indices_data);

    LayerParams lp;
    lp.type = "TensorScatter";
    lp.name = "test_ts_circular";
    lp.set("axis", 1);
    lp.set("mode", "circular");

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs = {past, update, indices};
    std::vector<Mat> outputs(1, Mat(3, shape_past, CV_32F));
    std::vector<Mat> internals;
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);

    for (int k = 0; k < 2; ++k)
    {
        EXPECT_FLOAT_EQ(outputs[0].at<float>(0, 2, k), update.at<float>(0, 0, k));
        EXPECT_FLOAT_EQ(outputs[0].at<float>(0, 0, k), update.at<float>(0, 1, k));
        EXPECT_FLOAT_EQ(outputs[0].at<float>(0, 1, k), past.at<float>(0, 1, k));
    }

    {
        const int shape_past_multi[] = {1, 5, 2};
        const int shape_update_multi[] = {1, 4, 2};
        Mat past_multi(3, shape_past_multi, CV_32F);
        Mat update_multi(3, shape_update_multi, CV_32F);
        randu(past_multi, 0.f, 5.f);
        randu(update_multi, 100.f, 200.f);

        int32_t idx_multi_data[] = {3};
        Mat idx_multi(1, 1, CV_32S, idx_multi_data);
        std::vector<Mat> multi_inputs = {past_multi, update_multi, idx_multi};
        std::vector<Mat> multi_outputs;
        runLayer(layer, multi_inputs, multi_outputs);

        for (int k = 0; k < 2; ++k)
        {
            EXPECT_FLOAT_EQ(multi_outputs[0].at<float>(0, 3, k), update_multi.at<float>(0, 0, k));
            EXPECT_FLOAT_EQ(multi_outputs[0].at<float>(0, 4, k), update_multi.at<float>(0, 1, k));
            EXPECT_FLOAT_EQ(multi_outputs[0].at<float>(0, 0, k), update_multi.at<float>(0, 2, k));
            EXPECT_FLOAT_EQ(multi_outputs[0].at<float>(0, 1, k), update_multi.at<float>(0, 3, k));
            EXPECT_FLOAT_EQ(multi_outputs[0].at<float>(0, 2, k), past_multi.at<float>(0, 2, k));
        }
    }
}


TEST(Test_TensorScatter, Int64MaxWriteIndexLinear)
{
    const int shape_past[] = {1, 4, 2};
    const int shape_update[] = {1, 1, 2};
    Mat past(3, shape_past, CV_32F);
    Mat update(3, shape_update, CV_32F);
    randu(past, 0.f, 1.f);
    randu(update, 10.f, 20.f);

    int64_t indices_data[] = {std::numeric_limits<int64_t>::max()};
    Mat indices(1, 1, CV_64S, indices_data);

    LayerParams lp;
    lp.type = "TensorScatter";
    lp.name = "test_ts_int64_max";
    lp.set("axis", 1);
    lp.set("mode", "linear");

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs = {past, update, indices};
    std::vector<Mat> outputs(1, Mat(3, shape_past, CV_32F));
    std::vector<Mat> internals;
    layer->finalize(inputs, outputs);
    EXPECT_THROW(layer->forward(inputs, outputs, internals), cv::Exception);
}

TEST(Test_TensorScatter, ZeroWorkDomain)
{
    LayerParams lp;
    lp.type = "TensorScatter";
    lp.name = "test_ts_zero_work";
    lp.set("axis", 2);
    lp.set("mode", "linear");

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // Case 1: Empty intermediate dimension (past=[1, 0, 4], update=[1, 0, 1], axis=2)
    {
        const int shape_past[] = {1, 0, 4};
        const int shape_update[] = {1, 0, 1};
        Mat past(3, shape_past, CV_32F);
        Mat update(3, shape_update, CV_32F);
        std::vector<Mat> inputs = {past, update};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        ASSERT_EQ(shape(outputs[0]), MatShape({1, 0, 4}));
    }

    // Case 2: Zero-batch tensor (past=[0, 2, 4], update=[0, 2, 1], axis=2)
    {
        const int shape_past[] = {0, 2, 4};
        const int shape_update[] = {0, 2, 1};
        Mat past(3, shape_past, CV_32F);
        Mat update(3, shape_update, CV_32F);
        std::vector<Mat> inputs = {past, update};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        ASSERT_EQ(shape(outputs[0]), MatShape({0, 2, 4}));
    }

    // Case 3: Zero sequence length (past=[2, 3, 4], update=[2, 0, 4], axis=1) preserves past_cache
    {
        LayerParams lp_seq0;
        lp_seq0.type = "TensorScatter";
        lp_seq0.name = "test_ts_zero_seq";
        lp_seq0.set("axis", 1);
        lp_seq0.set("mode", "linear");
        Ptr<Layer> layer_seq0 = LayerFactory::createLayerInstance(lp_seq0.type, lp_seq0);
        ASSERT_TRUE(layer_seq0);

        const int shape_past[] = {2, 3, 4};
        const int shape_update[] = {2, 0, 4};
        Mat past(3, shape_past, CV_32F);
        Mat update(3, shape_update, CV_32F);
        randu(past, -5.f, 5.f);
        std::vector<Mat> inputs = {past, update};
        std::vector<Mat> outputs;
        runLayer(layer_seq0, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        normAssert(past, outputs[0]);
    }
}


TEST(Test_TensorScatter, ChunkedWorkDomain)
{
    const int shape_past[] = {4, 8, 16};
    const int shape_update[] = {4, 2, 16};
    Mat past(3, shape_past, CV_32F);
    Mat update(3, shape_update, CV_32F);
    randu(past, -1.f, 1.f);
    randu(update, 10.f, 20.f);

    int32_t indices_data[] = {1, 3, 0, 6};
    Mat indices(1, 4, CV_32S, indices_data);

    LayerParams lp;
    lp.type = "TensorScatter";
    lp.name = "test_ts_chunked";
    lp.set("axis", 1);
    lp.set("mode", "linear");

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs = {past, update, indices};
    std::vector<Mat> outputs;
    runLayer(layer, inputs, outputs);

    ASSERT_EQ(outputs.size(), (size_t)1);
    ASSERT_EQ(shape(outputs[0]), shape(past));

    for (int b = 0; b < 4; ++b)
    {
        int write_offset = indices_data[b];
        for (int s = 0; s < 8; ++s)
        {
            for (int k = 0; k < 16; ++k)
            {
                float expected = (s >= write_offset && s < write_offset + 2)
                                     ? update.at<float>(b, s - write_offset, k)
                                     : past.at<float>(b, s, k);
                EXPECT_FLOAT_EQ(outputs[0].at<float>(b, s, k), expected);
            }
        }
    }
}

TEST(Test_TensorScatter, FullOverwriteAndInplace)
{
    // Full overwrite (seq_len == max_seq_len) in linear mode (default write_indices)
    {
        const int shape_past[] = {2, 4, 3};
        Mat past(3, shape_past, CV_32F);
        Mat update(3, shape_past, CV_32F);
        randu(past, -1.f, 1.f);
        randu(update, 10.f, 20.f);

        LayerParams lp;
        lp.type = "TensorScatter";
        lp.name = "test_ts_full_linear";
        lp.set("axis", 1);
        lp.set("mode", "linear");
        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);

        std::vector<Mat> inputs = {past, update};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        normAssert(update, outputs[0]);
    }

    // Full overwrite (seq_len == max_seq_len) in circular mode
    {
        const int shape_past[] = {1, 4, 3};
        Mat past(3, shape_past, CV_32F);
        Mat update(3, shape_past, CV_32F);
        randu(past, -1.f, 1.f);
        randu(update, 10.f, 20.f);

        int32_t idx_val[] = {2};
        Mat indices(1, 1, CV_32S, idx_val);

        LayerParams lp;
        lp.type = "TensorScatter";
        lp.name = "test_ts_full_circular";
        lp.set("axis", 1);
        lp.set("mode", "circular");
        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);

        std::vector<Mat> inputs = {past, update, indices};
        std::vector<Mat> outputs;
        runLayer(layer, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);

        for (int s = 0; s < 4; ++s)
        {
            for (int k = 0; k < 3; ++k)
            {
                EXPECT_FLOAT_EQ(outputs[0].at<float>(0, (2 + s) % 4, k), update.at<float>(0, s, k));
            }
        }
    }

    // In-place aliased output buffer (past_cache and outputs[0] share data pointer)
    {
        const int shape_past[] = {1, 5, 2};
        const int shape_update[] = {1, 2, 2};
        Mat buf(3, shape_past, CV_32F);
        randu(buf, -2.f, 2.f);
        Mat orig = buf.clone();
        Mat update(3, shape_update, CV_32F);
        randu(update, 50.f, 60.f);

        int32_t idx_val[] = {4};
        Mat indices(1, 1, CV_32S, idx_val);

        LayerParams lp;
        lp.type = "TensorScatter";
        lp.name = "test_ts_inplace";
        lp.set("axis", 1);
        lp.set("mode", "circular");
        Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
        ASSERT_TRUE(layer);

        std::vector<Mat> inputs = {buf, update, indices};
        std::vector<Mat> outputs = {buf};
        std::vector<Mat> internals;
        layer->finalize(inputs, outputs);
        layer->forward(inputs, outputs, internals);

        for (int k = 0; k < 2; ++k)
        {
            EXPECT_FLOAT_EQ(buf.at<float>(0, 4, k), update.at<float>(0, 0, k));
            EXPECT_FLOAT_EQ(buf.at<float>(0, 0, k), update.at<float>(0, 1, k));
            EXPECT_FLOAT_EQ(buf.at<float>(0, 1, k), orig.at<float>(0, 1, k));
            EXPECT_FLOAT_EQ(buf.at<float>(0, 2, k), orig.at<float>(0, 2, k));
            EXPECT_FLOAT_EQ(buf.at<float>(0, 3, k), orig.at<float>(0, 3, k));
        }
    }
}

TEST(Test_TensorScatter, InplaceNewEngineGraph)
{
    const std::string model = findDataFile("dnn/onnx/models/tensorscatter_inplace.onnx");
    Net net = readNetFromONNX(model, ENGINE_OPENCV);
    ASSERT_FALSE(net.empty());
    ASSERT_TRUE(net.getMainGraph());
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    const int shape_past[] = {1, 5, 2};
    const int shape_update[] = {1, 2, 2};
    Mat past(3, shape_past, CV_32F);
    Mat update(3, shape_update, CV_32F);
    randu(past, 1.f, 5.f);
    randu(update, 10.f, 20.f);
    int64_t idx_val[] = {4};
    Mat indices(1, 1, CV_64S, idx_val);

    net.setInput(past, "past");
    net.setInput(update, "update");
    net.setInput(indices, "indices");
    Mat out = net.forward();

    ASSERT_EQ(shape(out), MatShape({1, 5, 2}));
    for (int k = 0; k < 2; ++k)
    {
        EXPECT_FLOAT_EQ(out.at<float>(0, 4, k), update.at<float>(0, 0, k));
        EXPECT_FLOAT_EQ(out.at<float>(0, 0, k), update.at<float>(0, 1, k));
        EXPECT_FLOAT_EQ(out.at<float>(0, 1, k), past.at<float>(0, 1, k));
        EXPECT_FLOAT_EQ(out.at<float>(0, 2, k), past.at<float>(0, 2, k));
        EXPECT_FLOAT_EQ(out.at<float>(0, 3, k), past.at<float>(0, 3, k));
    }

    auto extractBufId = [](const String& dumpStr, const String& argName) -> String {
        String key = "\"" + argName + "\"";
        size_t pos = dumpStr.find(key);
        if (pos == String::npos) return String();
        size_t bufPos = dumpStr.find("(buf #", pos);
        size_t endPos = dumpStr.find(")", bufPos);
        if (bufPos == String::npos || endPos == String::npos) return String();
        return dumpStr.substr(bufPos, endPos - bufPos + 1);
    };

    String dumpStr = net.dump();
    String pastBuf = extractBufId(dumpStr, "past_tmp");
    String outBuf = extractBufId(dumpStr, "scattered");
    ASSERT_FALSE(pastBuf.empty());
    EXPECT_EQ(pastBuf, outBuf);
}

TEST(Layer_Test_Hardmax_Axis, coercedTail)
{
    LayerParams lp;
    lp.set("axis", 1);
    lp.set("coerced_2d", true);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Hardmax", lp);
    ASSERT_TRUE(layer);
    int dims[] = {2, 2, 3};
    float data[] = {0, 9, 1, 2, 3, 4, 5, 0, 1, 2, 8, 3};
    float expected[] = {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0};
    std::vector<Mat> inputs{Mat(3, dims, CV_32F, data)}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(0, cvtest::norm(outputs[0], Mat(3, dims, CV_32F, expected), NORM_INF));
}

TEST(Layer_Test_Hardmax_Axis, keepsNegativeAxisAcrossRanks)
{
    LayerParams lp;
    lp.type = "Hardmax";
    lp.name = "test_hardmax";
    lp.set("axis", -1);

    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    // The largest value in each group of 3 is at index 1 and index 0
    float data[] = {0, 5, 1,
                    9, 0, 0};
    float expected[] = {0, 1, 0,
                        1, 0, 0};

    // First run: 2D input [2, 3], so axis -1 is index 1
    std::vector<Mat> inputs{Mat(2, 3, CV_32F, data).clone()}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(0, cvtest::norm(outputs[0], Mat(2, 3, CV_32F, expected), NORM_INF));

    // Second run on the same layer: 3D input [1, 2, 3], so axis -1 must now be index 2
    int sz[] = {1, 2, 3};
    inputs = {Mat(3, sz, CV_32F, data).clone()};
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), (size_t)1);
    EXPECT_EQ(0, cvtest::norm(outputs[0], Mat(3, sz, CV_32F, expected), NORM_INF));
}

TEST(Layer_Test_Gather2, Int64IndexBoundsCheck)
{
    LayerParams lp;
    lp.type = "Gather2";
    lp.name = "test_gather2";
    lp.set("axis", 0);
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    float dataVals[] = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
    Mat data(3, 2, CV_32F, dataVals);

    // Valid positive and negative indices for both CV_32S and CV_64S
    {
        int32_t idx32Vals[] = {-3, 0, -1, 1};
        int64_t idx64Vals[] = {-3, 0, -1, 1};
        float expectedVals[] = {10.f, 20.f, 10.f, 20.f, 50.f, 60.f, 30.f, 40.f};
        Mat expected(4, 2, CV_32F, expectedVals);

        for (int idxType : {CV_32S, CV_64S})
        {
            SCOPED_TRACE(cv::format("valid idxType=%d", idxType));
            Mat idx = (idxType == CV_32S) ? Mat(1, 4, CV_32S, idx32Vals)
                                          : Mat(1, 4, CV_64S, idx64Vals);
            int idxShape[] = {4};
            idx = idx.reshape(1, 1, idxShape);
            std::vector<Mat> inputs = {data, idx}, outputs;
            runLayer(layer, inputs, outputs);
            ASSERT_EQ(outputs.size(), (size_t)1);
            EXPECT_EQ(0, cvtest::norm(outputs[0], expected, NORM_INF));
        }
    }

    // Out-of-range int64 indices, including values that wrap to 0 or -1 when truncated to int32
    const int64_t oob64[] = {
        3,
        -4,
        (int64_t)1 << 32,
        ((int64_t)1 << 32) - 1,
        -((int64_t)1 << 32),
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min()
    };
    for (int64_t badIdx : oob64)
    {
        SCOPED_TRACE(cv::format("oob64=%lld", (long long)badIdx));
        int idxShape[] = {1};
        Mat idx(1, idxShape, CV_64S);
        idx.at<int64_t>(0) = badIdx;
        std::vector<Mat> inputs = {data, idx}, outputs;
        try
        {
            runLayer(layer, inputs, outputs);
            FAIL() << "Expected StsOutOfRange for int64 index " << badIdx;
        }
        catch (const cv::Exception& e)
        {
            EXPECT_EQ(e.code, Error::StsOutOfRange);
        }
    }

    // Out-of-range int32 indices
    for (int32_t badIdx : {3, -4, std::numeric_limits<int32_t>::min()})
    {
        SCOPED_TRACE(cv::format("oob32=%d", badIdx));
        int idxShape[] = {1};
        Mat idx(1, idxShape, CV_32S);
        idx.at<int32_t>(0) = badIdx;
        std::vector<Mat> inputs = {data, idx}, outputs;
        try
        {
            runLayer(layer, inputs, outputs);
            FAIL() << "Expected StsOutOfRange for int32 index " << badIdx;
        }
        catch (const cv::Exception& e)
        {
            EXPECT_EQ(e.code, Error::StsOutOfRange);
        }
    }

    // Multi-slice gather along axis=1 (verifies outer slices and negative indices)
    {
        LayerParams lp1;
        lp1.type = "Gather2";
        lp1.name = "test_gather2_axis1";
        lp1.set("axis", 1);
        Ptr<Layer> layer1 = LayerFactory::createLayerInstance(lp1.type, lp1);
        ASSERT_TRUE(layer1);

        int idxShape[] = {2};
        int64_t idxVals[] = {-1, 0};
        Mat idx(1, idxShape, CV_64S, idxVals);
        float expectedVals[] = {20.f, 10.f, 40.f, 30.f, 60.f, 50.f};
        std::vector<Mat> inputs = {data, idx}, outputs;
        runLayer(layer1, inputs, outputs);
        ASSERT_EQ(outputs.size(), (size_t)1);
        EXPECT_EQ(0, cvtest::norm(outputs[0], Mat(3, 2, CV_32F, expectedVals), NORM_INF));
    }
}

TEST(Layer_Test_LayerNorm2, OptionalMeanAndInvStdDevOutputs)
{
    // Input [2, 2, 4] with power-of-two normalization size (exact in float32 and float64):
    // slice (0,0): [1, 2, 3, 4] -> mean = 2.5, var = 1.25
    // slice (0,1): [2, 4, 6, 8] -> mean = 5.0, var = 5.0
    // slice (1,0): [-3, -1, 1, 3] -> mean = 0.0, var = 5.0
    // slice (1,1): [4, 4, 4, 4] -> mean = 4.0, var = 0.0
    const int xDims[] = {2, 2, 4};
    const int meanDims[] = {2, 2, 1};
    const double xVals[] = {
        1, 2, 3, 4,
        2, 4, 6, 8,
        -3, -1, 1, 3,
        4, 4, 4, 4
    };
    const double scaleVals[] = {2.0, 0.5, 1.0, 1.5};
    const double biasVals[] = {0.5, -1.0, 2.0, -0.25};
    const float eps = 1e-5f;

    const double refMean[] = {2.5, 5.0, 0.0, 4.0};
    const double refVar[] = {1.25, 5.0, 5.0, 0.0};
    double refInvStd[4];
    double refYWithBias[16], refYNoBias[16];
    for (int i = 0; i < 4; ++i)
    {
        refInvStd[i] = 1.0 / std::sqrt(refVar[i] + (double)eps);
        for (int j = 0; j < 4; ++j)
        {
            double normVal = (xVals[i * 4 + j] - refMean[i]) * refInvStd[i] * scaleVals[j];
            refYNoBias[i * 4 + j] = normVal;
            refYWithBias[i * 4 + j] = normVal + biasVals[j];
        }
    }

    auto makeMat = [](int dims, const int* sz, const double* vals, int type) {
        Mat m64(dims, sz, CV_64F);
        std::memcpy(m64.ptr<double>(), vals, m64.total() * sizeof(double));
        if (type == CV_64F)
            return m64;
        Mat m32;
        m64.convertTo(m32, CV_32F);
        return m32;
    };

    for (int type : {CV_32F, CV_64F})
    {
        const double tol = (type == CV_64F) ? 1e-10 : 1e-5;
        Mat x = makeMat(3, xDims, xVals, type);
        Mat scale = makeMat(1, &xDims[2], scaleVals, type);
        Mat bias = makeMat(1, &xDims[2], biasVals, type);
        Mat expectedMean = makeMat(3, meanDims, refMean, type);
        Mat expectedInvStd = makeMat(3, meanDims, refInvStd, type);

        for (bool withBias : {false, true})
        {
            Mat expectedY = makeMat(3, xDims, withBias ? refYWithBias : refYNoBias, type);

            for (int noutputs : {1, 2, 3})
            {
                SCOPED_TRACE(cv::format("type=%d withBias=%d noutputs=%d", type, (int)withBias, noutputs));
                LayerParams lp;
                lp.type = "LayerNormalization2";
                lp.name = "test_layernorm2";
                lp.set("axis", -1);
                lp.set("epsilon", eps);
                lp.blobs.push_back(scale);
                if (withBias)
                    lp.blobs.push_back(bias);

                Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
                ASSERT_TRUE(layer);

                std::vector<Mat> inputs = {x};
                std::vector<MatShape> inpShapes = {shape(x)}, outShapes, intShapes;
                std::vector<cv::dnn::MatType> inpTypes = {cv::dnn::MatType(type)}, outTypes, intTypes;
                layer->getMemoryShapes(inpShapes, noutputs, outShapes, intShapes);
                ASSERT_EQ(outShapes.size(), (size_t)noutputs);
                layer->getTypes(inpTypes, noutputs, (int)intShapes.size(), outTypes, intTypes);

                std::vector<Mat> outputs(noutputs), internals(intShapes.size());
                for (int i = 0; i < noutputs; ++i)
                {
                    outputs[i].create(outShapes[i], outTypes[i]);
                    outputs[i].setTo(Scalar(-999.0));
                }
                layer->finalize(inputs, outputs);
                layer->forward(inputs, outputs, internals);

                EXPECT_LE(cvtest::norm(outputs[0], expectedY, NORM_INF), tol);
                if (noutputs >= 2)
                {
                    EXPECT_LE(cvtest::norm(outputs[1], expectedMean, NORM_INF), tol);
                }
                if (noutputs >= 3)
                {
                    EXPECT_LE(cvtest::norm(outputs[2], expectedInvStd, NORM_INF), tol);
                }
            }
        }
    }
}

TEST(Layer_Test_ScatterND, IndexBoundsCheck)
{
    LayerParams lp;
    lp.type = "ScatterND";
    lp.name = "test_scatternd_bounds";
    Ptr<Layer> layer = LayerFactory::createLayerInstance(lp.type, lp);
    ASSERT_TRUE(layer);

    float dataVals[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    Mat data(3, 2, CV_32F, dataVals);

    // Valid positive and negative indices for both CV_32S and CV_64S
    {
        int32_t idx32Vals[] = {-3, -1};
        int64_t idx64Vals[] = {-3, -1};
        float updVals[] = {10.f, 20.f, 50.f, 60.f};
        float expectedVals[] = {10.f, 20.f, 3.f, 4.f, 50.f, 60.f};
        Mat updates(2, 2, CV_32F, updVals);
        Mat expected(3, 2, CV_32F, expectedVals);

        for (int idxType : {CV_32S, CV_64S})
        {
            SCOPED_TRACE(cv::format("valid idxType=%d", idxType));
            Mat idx = (idxType == CV_32S) ? Mat(2, 1, CV_32S, idx32Vals)
                                          : Mat(2, 1, CV_64S, idx64Vals);
            std::vector<Mat> inputs = {data, idx, updates}, outputs;
            runLayer(layer, inputs, outputs);
            ASSERT_EQ(outputs.size(), (size_t)1);
            EXPECT_EQ(0, cvtest::norm(outputs[0], expected, NORM_INF));
        }
    }

    float oneUpdVals[] = {99.f, 88.f};
    Mat oneUpdate(1, 2, CV_32F, oneUpdVals);

    // Out-of-bounds int64 indices (including modulo wrap-around and 32-bit truncation)
    const int64_t oob64[] = {
        3,
        4,
        -4,
        -6,
        (int64_t)1 << 32,
        ((int64_t)1 << 32) - 1,
        -((int64_t)1 << 32),
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min()
    };
    for (int64_t badIdx : oob64)
    {
        SCOPED_TRACE(cv::format("oob64=%lld", (long long)badIdx));
        Mat idx(1, 1, CV_64S);
        idx.at<int64_t>(0, 0) = badIdx;
        std::vector<Mat> inputs = {data, idx, oneUpdate}, outputs;
        try
        {
            runLayer(layer, inputs, outputs);
            FAIL() << "Expected StsOutOfRange for int64 index " << badIdx;
        }
        catch (const cv::Exception& e)
        {
            EXPECT_EQ(e.code, Error::StsOutOfRange);
        }
    }

    // Out-of-bounds int32 indices (including modulo wrap-around)
    for (int32_t badIdx : {3, 4, -4, -6, std::numeric_limits<int32_t>::min()})
    {
        SCOPED_TRACE(cv::format("oob32=%d", badIdx));
        Mat idx(1, 1, CV_32S);
        idx.at<int32_t>(0, 0) = badIdx;
        std::vector<Mat> inputs = {data, idx, oneUpdate}, outputs;
        try
        {
            runLayer(layer, inputs, outputs);
            FAIL() << "Expected StsOutOfRange for int32 index " << badIdx;
        }
        catch (const cv::Exception& e)
        {
            EXPECT_EQ(e.code, Error::StsOutOfRange);
        }
    }
}

}} // namespace
