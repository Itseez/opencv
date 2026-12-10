// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "test_solvepnp_utils.hpp"

namespace opencv_test { namespace {

typedef testing::TestWithParam<double> SolvePnPSQPNPUnitScale;

TEST_P(SolvePnPSQPNPUnitScale, unit_scale)
{
    const double scale = GetParam();
    const Matx33d K(800, 0, 320, 0, 800, 240, 0, 0, 1);
    const Vec3d rGT(0.3, 0.2, -0.1), tGT(0.05, -0.05, 4.0);
    const std::vector<Point3d> unit = pnpTestCube(1.0, Point3d(0, 0, 0));
    std::vector<Point2d> imagePoints;
    projectPoints(unit, rGT, tGT, K, noArray(), imagePoints);

    const std::vector<Point3d> objectPoints = pnpTestCube(scale, Point3d(0, 0, 0));
    Mat rvec, tvec;
    ASSERT_TRUE(solvePnP(objectPoints, imagePoints, K, noArray(), rvec, tvec, false, SOLVEPNP_SQPNP));
    EXPECT_LE(rotationDistanceInf(rvec, rGT), 1e-6);
    EXPECT_LE(cvtest::norm(Mat(tvec / scale), Mat(tGT), NORM_INF), 1e-6);
}

INSTANTIATE_TEST_CASE_P(Calib3d, SolvePnPSQPNPUnitScale, testing::Values(1.0, 1e-3, 3e-4, 1e-4));

TEST(Calib3d_SolvePnP, sqpnp_far_origin)
{
    const Matx33d K(800, 0, 320, 0, 800, 240, 0, 0, 1);
    const Vec3d rGT(0.3, 0.2, -0.1);
    const Point3d offset(3e5, 9e5, 8e5);
    const std::vector<Point3d> objectPoints = pnpTestCube(20.0, offset);
    Matx33d R;
    cv::Rodrigues(rGT, R);
    const Vec3d tGT = Vec3d(0.5, -0.3, 80.0) - R * Vec3d(offset);
    std::vector<Point2d> imagePoints, projected;
    projectPoints(objectPoints, rGT, tGT, K, noArray(), imagePoints);

    Mat rvec, tvec;
    ASSERT_TRUE(solvePnP(objectPoints, imagePoints, K, noArray(), rvec, tvec, false, SOLVEPNP_SQPNP));
    EXPECT_LE(rotationDistanceInf(rvec, rGT), 1e-6);
    projectPoints(objectPoints, rvec, tvec, K, noArray(), projected);
    EXPECT_LE(cvtest::norm(projected, imagePoints, NORM_L2) / std::sqrt((double)projected.size()), 1e-3);
}

}} // namespace
