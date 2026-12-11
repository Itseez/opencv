// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef tuple<Vec3i, Vec3i> SizePair;
typedef TestBaseWithParam<tuple<MatType, SizePair, int> > ResizeVolume;

PERF_TEST_P(ResizeVolume, resize, testing::Combine(
    testing::Values(CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC3),
    testing::Values(SizePair(Vec3i(16, 128, 160), Vec3i(32, 192, 240)),   // all axes up
                    SizePair(Vec3i(64, 256, 256), Vec3i(32, 128, 128)),   // all axes down
                    SizePair(Vec3i(32, 256, 256), Vec3i(32, 384, 384)),   // depth unchanged
                    SizePair(Vec3i(32, 256, 256), Vec3i(48, 256, 256))),  // depth only
    testing::Values((int)INTER_NEAREST, (int)INTER_LINEAR)))
{
    const int type = get<0>(GetParam()), interpolation = get<2>(GetParam());
    const Vec3i ssize = get<0>(get<1>(GetParam())), dsize = get<1>(get<1>(GetParam()));

    Mat src(3, ssize.val, type), dst(3, dsize.val, type);
    randu(src, 0, 255);  // declare.in() takes 2D arrays only
    ResizeParams params(Size(dsize[2], dsize[1]), 0, 0, interpolation);
    params.dsizeZ = dsize[0];

    TEST_CYCLE() resize(src, dst, params);

    SANITY_CHECK_NOTHING();
}

}} // namespace
