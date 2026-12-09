// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test { namespace {

// 3x3, pad 1 convolution of NCHWc8 data, one multiply-add at a time.
static Mat conv3x3Reference(const Mat& inp, const Mat& weights, const Mat& bias, int stride, const MatShape& outShape)
{
    const MatShape inShape = inp.shape();
    const int N = inShape[0], C1 = inShape[1], H = inShape[2], W = inShape[3], C0 = inShape[4];
    const int K1 = outShape[1], Ho = outShape[2], Wo = outShape[3];
    const int K = weights.size[0], C = weights.size[1];
    Mat out(outShape, CV_32F, Scalar::all(0));
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            for (int y = 0; y < Ho; y++)
                for (int x = 0; x < Wo; x++)
                {
                    float sum = bias.at<float>(k);
                    for (int c = 0; c < C; c++)
                        for (int ky = 0; ky < 3; ky++)
                            for (int kx = 0; kx < 3; kx++)
                            {
                                const int iy = y * stride + ky - 1, ix = x * stride + kx - 1;
                                if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                                    continue;
                                const int w[] = {k, c, ky, kx};
                                sum += weights.at<float>(w) *
                                       inp.ptr<float>()[((n * C1 + c / C0) * H * W + iy * W + ix) * C0 + c % C0];
                            }
                    out.ptr<float>()[((n * K1 + k / C0) * Ho * Wo + y * Wo + x) * C0 + k % C0] = sum;
                }
    return out;
}

// Output channel counts give no, one or several pairs of 8-channel blocks,
// with and without an odd or a partial block left over. The small input is run
// as one stripe, so one kernel call goes through several blocks.
typedef testing::TestWithParam<tuple<int, int, int, Size> > Test_Conv2_3x3;
TEST_P(Test_Conv2_3x3, OutputBlocks)
{
    const int C = get<0>(GetParam()), K = get<1>(GetParam()), stride = get<2>(GetParam());
    const int H = get<3>(GetParam()).height, W = get<3>(GetParam()).width;
    const int N = 2, C0 = 8;
    const int C1 = divUp(C, C0), K1 = divUp(K, C0), Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;

    LayerParams lp;
    const int strides[] = {stride, stride}, pads[] = {1, 1, 1, 1};
    lp.set("stride", DictValue::arrayInt(strides, 2));
    lp.set("pad", DictValue::arrayInt(pads, 4));
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, 3, 3}, CV_32F), bias({K}, CV_32F);
    Mat inp(MatShape({N, C1, H, W, C0}, DATA_LAYOUT_BLOCK, C), CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
    // Lanes past the last channel are zero, as the layout transform leaves them.
    for (int c = C; c < C1 * C0; c++)
        for (int n = 0; n < N; n++)
            for (int p = 0; p < H * W; p++)
                inp.ptr<float>()[((n * C1 + c / C0) * H * W + p) * C0 + c % C0] = 0.f;
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inp), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    const Mat ref = conv3x3Reference(inp, weights, bias, stride, MatShape({N, K1, Ho, Wo, C0}, DATA_LAYOUT_BLOCK, K));
    normAssert(ref, outputs[0], "", 1e-4, 1e-3);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_3x3, Combine(
    Values(3, 28),
    Values(6, 8, 16, 24, 28, 32, 56),
    Values(1, 2),
    Values(Size(23, 9), Size(7, 5))));

// Just enough of the ONNX protobuf encoding to describe the model of the test below.
static std::string pbVarint(uint64_t v)
{
    std::string s;
    for (; v >= 128; v >>= 7)
        s += (char)(v | 128);
    return s + (char)v;
}
static std::string pbInt(int field, uint64_t v) { return pbVarint(field << 3) + pbVarint(v); }
static std::string pbBytes(int field, const std::string& v) { return pbVarint((field << 3) | 2) + pbVarint(v.size()) + v; }

static std::string onnxNode(const std::string& op, const std::vector<std::string>& inputs,
                            const std::string& output, const std::string& attributes = std::string())
{
    std::string node;
    for (const std::string& input : inputs)
        node += pbBytes(1, input);
    return pbBytes(1, node + pbBytes(2, output) + pbBytes(4, op) + attributes);
}

static std::string onnxInts(const std::string& name, const std::vector<int>& values)
{
    std::string attribute = pbBytes(1, name) + pbInt(20, 7);
    for (int v : values)
        attribute += pbInt(8, v);
    return pbBytes(5, attribute);
}

static std::string onnxTensor(const std::string& name, const Mat& m)
{
    std::string tensor;
    for (int i = 0; i < m.dims; i++)
        tensor += pbInt(1, m.size[i]);
    const std::string data(m.ptr<char>(), m.total() * m.elemSize());
    return pbBytes(5, tensor + pbInt(2, 1) + pbBytes(8, name) + pbBytes(9, data));
}

static std::string onnxValue(int field, const std::string& name, const std::vector<int>& shape)
{
    std::string dims;
    for (int d : shape)
        dims += pbBytes(1, pbInt(1, d));
    const std::string type = pbBytes(1, pbInt(1, 1) + pbBytes(2, dims));
    return pbBytes(field, pbBytes(1, name) + pbBytes(2, type));
}

// The graph engine fuses what follows the convolution into its kernel:
// a residual with LeakyRelu, or Sigmoid.
typedef testing::TestWithParam<tuple<bool, int, int> > Test_Conv2_3x3_Fused;
TEST_P(Test_Conv2_3x3_Fused, accuracy)
{
    const bool sigmoid = get<0>(GetParam());
    const int K = get<1>(GetParam()), stride = get<2>(GetParam());
    const int N = 2, C = 24, H = 9, W = 23, Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;
    const float alpha = 0.1f;

    Mat weights({K, C, 3, 3}, CV_32F), bias({K}, CV_32F);
    Mat inp({N, C, H, W}, CV_32F), residual({N, K, Ho, Wo}, CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -0.1f, 0.1f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(residual, RNG::UNIFORM, -1.f, 1.f);

    // The residual has to come out of a layer for the convolution to take it together
    // with the activation, so it goes through a 1x1 max pooling.
    std::string graph;
    if (!sigmoid)
        graph += onnxNode("MaxPool", {"r"}, "skip", onnxInts("kernel_shape", {1, 1}));
    graph += onnxNode("Conv", {"x", "w", "b"}, "conv",
                      onnxInts("strides", {stride, stride}) + onnxInts("pads", {1, 1, 1, 1}));
    if (sigmoid)
        graph += onnxNode("Sigmoid", {"conv"}, "y");
    else
    {
        float value = alpha;
        std::string bytes((const char*)&value, sizeof(value));
        const std::string attribute = pbBytes(1, "alpha") + pbVarint((2 << 3) | 5) + bytes + pbInt(20, 1);
        graph += onnxNode("Add", {"conv", "skip"}, "sum") + onnxNode("LeakyRelu", {"sum"}, "y", pbBytes(5, attribute));
    }
    graph += pbBytes(2, "graph") + onnxTensor("w", weights) + onnxTensor("b", bias);
    graph += onnxValue(11, "x", {N, C, H, W});
    if (!sigmoid)
        graph += onnxValue(11, "r", {N, K, Ho, Wo});
    graph += onnxValue(12, "y", {N, K, Ho, Wo});
    const std::string model = pbInt(1, 8) + pbBytes(7, graph) + pbBytes(8, pbInt(2, 13));

    Net net = readNetFromONNX(model.data(), model.size(), ENGINE_OPENCV);
    net.setInput(inp, "x");
    if (!sigmoid)
        net.setInput(residual, "r");
    const Mat out = net.forward();
    // LeakyRelu is imported as ReLU, Add as NaryEltwise.
    ASSERT_EQ(0, net.getLayersCount(sigmoid ? "Sigmoid" : "ReLU"));
    ASSERT_EQ(0, net.getLayersCount("NaryEltwise"));

    Mat ref = conv3x3Reference(inp.reshape(1, std::vector<int>{N, C, H, W, 1}), weights, bias, stride,
                               MatShape({N, K, Ho, Wo, 1}));
    float* r = ref.ptr<float>();
    for (size_t i = 0; i < ref.total(); i++)
    {
        if (sigmoid)
            r[i] = 1.f / (1.f + std::exp(-r[i]));
        else
        {
            const float v = r[i] + residual.ptr<float>()[i];
            r[i] = v < 0 ? alpha * v : v;
        }
    }
    normAssert(ref.reshape(1, std::vector<int>{N, K, Ho, Wo}), out, "", 1e-4, 1e-3);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_3x3_Fused, Combine(
    testing::Bool(),
    Values(16, 28),
    Values(1, 2)));

}}  // namespace
