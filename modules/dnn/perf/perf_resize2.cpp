// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Resize2 (a layer of the new graph engine), called directly.

#include "perf_precomp.hpp"

namespace opencv_test {

// NCHW shape, output size, interpolation, coordinate mode, type, blocked layout
typedef tuple<std::vector<int>, Size, std::string, std::string, perf::MatType, bool> Resize2Params;
typedef TestBaseWithParam<Resize2Params> Layer_Resize2;

PERF_TEST_P_(Layer_Resize2, resize)
{
    const std::vector<int> shape = get<0>(GetParam());
    const Size dsize = get<1>(GetParam());
    const std::string interp = get<2>(GetParam()), coord = get<3>(GetParam());
    const int type = get<4>(GetParam());
    const bool block = get<5>(GetParam());

    LayerParams lp;
    lp.type = "Resize2";
    lp.name = "testLayer";
    lp.set("interpolation", interp);
    lp.set("coordinate_transformation_mode", coord);
    lp.set("nearest_mode", "floor");
    lp.set("height", dsize.height);
    lp.set("width", dsize.width);
    Ptr<Layer> layer = LayerFactory::createLayerInstance("Resize2", lp);

    // The blocked layout the engine gives a Resize after a convolution: [N, C/C0, H, W, C0].
    const int C0 = 8;
    MatShape inpShape(shape);
    if (block)
    {
        std::vector<int> blockSizes = shape;
        blockSizes[1] = (shape[1] + C0 - 1) / C0;
        blockSizes.push_back(C0);
        inpShape = MatShape(blockSizes, DATA_LAYOUT_BLOCK, shape[1]);
    }
    Mat values(inpShape, CV_32F), input;
    randu(values, 0.f, 100.f);
    values.convertTo(input, type);

    std::vector<Mat> inputs{input}, outputs(1), internals;
    layer->forward(inputs, outputs, internals);
    TEST_CYCLE()
    {
        layer->forward(inputs, outputs, internals);
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Resize2, testing::Values(
    // NCHW float, already served by cv::resize
    make_tuple(std::vector<int>{1, 64, 80, 80}, Size(160, 160), "bilinear", "half_pixel", CV_32F, false),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_32F, false),
    make_tuple(std::vector<int>{1, 3, 128, 128}, Size(512, 512), "cubic", "half_pixel", CV_32F, false),
    // blocked layout
    make_tuple(std::vector<int>{1, 64, 80, 80}, Size(160, 160), "bilinear", "half_pixel", CV_32F, true),
    make_tuple(std::vector<int>{1, 32, 160, 160}, Size(80, 80), "bilinear", "half_pixel", CV_32F, true),
    make_tuple(std::vector<int>{1, 128, 40, 40}, Size(80, 80), "bilinear", "pytorch_half_pixel", CV_32F, true),
    make_tuple(std::vector<int>{1, 64, 80, 80}, Size(160, 160), "bilinear", "align_corners", CV_32F, true),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_32F, true),
    make_tuple(std::vector<int>{1, 128, 40, 40}, Size(80, 80), "nearest", "asymmetric", CV_32F, true),
    make_tuple(std::vector<int>{1, 16, 64, 64}, Size(128, 128), "cubic", "half_pixel", CV_32F, true),
    // nearest on the other depths
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_8U, true),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_8S, false),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_32S, false),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_64S, false),
    make_tuple(std::vector<int>{1, 256, 20, 20}, Size(40, 40), "nearest", "asymmetric", CV_64F, false)
));

} // namespace opencv_test
