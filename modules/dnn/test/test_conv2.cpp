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
// with and without an odd or a partial block left over.
typedef testing::TestWithParam<tuple<int, int, int> > Test_Conv2_3x3;
TEST_P(Test_Conv2_3x3, OutputBlocks)
{
    const int C = get<0>(GetParam()), K = get<1>(GetParam()), stride = get<2>(GetParam());
    const int N = 2, H = 9, W = 23, C0 = 8;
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
    Values(1, 2)));

}}  // namespace
