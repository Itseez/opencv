// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef perf::TestBaseWithParam<int> WatershedND_Depth;

PERF_TEST_P(WatershedND_Depth, masked_volume, testing::Values(32, 128))
{
    const int depth = GetParam();
    const int shape[] = {depth, depth * 2, depth * 2};
    Mat topography(3, shape, CV_8U);
    Mat markers(3, shape, CV_32S, Scalar::all(0));
    Mat mask(3, shape, CV_8U, Scalar::all(255));
    RNG rng(29721);
    rng.fill(topography, RNG::UNIFORM, 0, 256);
    markers.at<int>(depth / 2, depth, depth / 2) = 1;
    markers.at<int>(depth / 2, depth, depth + depth / 2) = 2;
    const Range gap[] = {Range(depth / 4, depth), Range::all(), Range(depth, depth + 1)};
    mask(gap).setTo(0);
    const Mat connectivity = Mat_<int>({6, 3}, {-1, 0, 0, 0, -1, 0, 0, 0, -1,
                                        0, 0, 1, 0, 1, 0, 1, 0, 0});
    Mat labels;

    // The perf harness records sizes as 2D extents.
    declare.in(topography.reshape(1, 1), markers.reshape(1, 1), mask.reshape(1, 1)).time(15);
    TEST_CYCLE()
    {
        watershedND(topography, markers, mask, connectivity, labels);
    }

    EXPECT_EQ(1, labels.at<int>(depth / 2, depth, depth / 2));
    EXPECT_EQ(2, labels.at<int>(depth / 2, depth, depth + depth / 2));
    EXPECT_EQ(0, labels.at<int>(depth / 2, depth, depth));
    SANITY_CHECK_NOTHING();
}

}} // namespace
