// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#ifndef OPENCV_TEST_SOLVEPNP_UTILS_HPP
#define OPENCV_TEST_SOLVEPNP_UTILS_HPP

#include "test_precomp.hpp"

namespace opencv_test { namespace {

static std::vector<Point3d> pnpTestCube(double scale, const Point3d& offset)
{
    const double coordinates[12][3] = {
        {-.5, -.5, -.5}, {.5, -.5, -.5}, {.5, .5, -.5}, {-.5, .5, -.5},
        {-.5, -.5,  .5}, {.5, -.5,  .5}, {.5, .5,  .5}, {-.5, .5,  .5},
        {.1, .2, -.3}, {-.2, .1, .25}, {.3, -.15, .05}, {-.35, -.25, -.1}
    };
    std::vector<Point3d> points;
    for (int i = 0; i < 12; ++i)
        points.push_back(Point3d(coordinates[i][0]*scale, coordinates[i][1]*scale,
                                 coordinates[i][2]*scale) + offset);
    return points;
}

static double rotationDistanceInf(InputArray r1, InputArray r2)
{
    Mat R1, R2;
    cv::Rodrigues(r1, R1);
    cv::Rodrigues(r2, R2);
    return cvtest::norm(R1, R2, NORM_INF);
}

}} // namespace

#endif
