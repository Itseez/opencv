// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test {

// The graph engine's Conv2 layer on NCHWc8 data: 3x3, pad 1.
typedef TestBaseWithParam<tuple<int, int, int, int> > Conv2_3x3;
PERF_TEST_P(Conv2_3x3, forward, Values(
    make_tuple(28, 28, 320, 1),
    make_tuple(56, 56, 160, 1),
    make_tuple(88, 88, 80, 1),
    make_tuple(64, 64, 112, 1),
    make_tuple(56, 88, 160, 2)))
{
    const int C = get<0>(GetParam()), K = get<1>(GetParam()), size = get<2>(GetParam()), stride = get<3>(GetParam());
    const int C0 = 8;

    LayerParams lp;
    const int strides[] = {stride, stride}, pads[] = {1, 1, 1, 1};
    lp.set("stride", DictValue::arrayInt(strides, 2));
    lp.set("pad", DictValue::arrayInt(pads, 4));
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, 3, 3}, CV_32F), bias({K}, CV_32F);
    Mat inp(MatShape({1, divUp(C, C0), size, size, C0}, DATA_LAYOUT_BLOCK, C), CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inp), outputs, internals;
    layer->forward(inputs, outputs, internals);

    TEST_CYCLE() layer->forward(inputs, outputs, internals);

    SANITY_CHECK_NOTHING();
}

}  // namespace
