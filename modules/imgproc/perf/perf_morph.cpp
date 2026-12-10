// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test {

#define TYPICAL_MAT_TYPES_MORPH  CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4
#define TYPICAL_MATS_MORPH       testing::Combine(SZ_ALL_GA, testing::Values(TYPICAL_MAT_TYPES_MORPH))

PERF_TEST_P(Size_MatType, erode, TYPICAL_MATS_MORPH)
{
    Size sz = get<0>(GetParam());
    int type = get<1>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);

    declare.in(src, WARMUP_RNG).out(dst);

    int runs = (sz.width <= 320) ? 15 : 1;
    TEST_CYCLE_MULTIRUN(runs) erode(src, dst, noArray());

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType, dilate, TYPICAL_MATS_MORPH)
{
    Size sz = get<0>(GetParam());
    int type = get<1>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() dilate(src, dst, noArray());

    SANITY_CHECK(dst);
}

CV_ENUM(RectMorphOp, MORPH_ERODE, MORPH_DILATE)
typedef TestBaseWithParam<tuple<RectMorphOp, Size> > RectMorphParams;

PERF_TEST_P(RectMorphParams, rect_8u,
            testing::Combine(testing::Values(MORPH_ERODE, MORPH_DILATE),
                             testing::Values(Size(15, 1), Size(1, 15), Size(15, 15),
                                             Size(31, 1), Size(1, 31), Size(31, 31),
                                             Size(63, 1), Size(1, 63), Size(63, 63))))
{
    const RectMorphOp op = get<0>(GetParam());
    const Size ksize = get<1>(GetParam());
    Mat src(Size(1920, 1080), CV_8UC1), dst(src.size(), src.type());
    const Mat kernel = getStructuringElement(MORPH_RECT, ksize);
    declare.in(src, WARMUP_RNG).out(dst);

    if (op == MORPH_ERODE)
    {
        TEST_CYCLE() cv::erode(src, dst, kernel);
    }
    else
    {
        TEST_CYCLE() cv::dilate(src, dst, kernel);
    }

    // Imgproc_Morphology_Rect8u compares the same kernel shapes against a scalar reference.
    SANITY_CHECK_NOTHING();
}

} // namespace
