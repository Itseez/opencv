/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                        Intel License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000, Intel Corporation, all rights reserved.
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
//   * The name of Intel Corporation may not be used to endorse or promote products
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
#include "opencv2/ts/ocl_test.hpp"

namespace opencv_test { namespace {

class CV_SmallContourMomentTest : public cvtest::BaseTest
{
public:
    CV_SmallContourMomentTest() {}
    ~CV_SmallContourMomentTest() {}
protected:
    void run(int)
    {
        try
        {
            vector<Point> points;
            points.push_back(Point(50, 56));
            points.push_back(Point(53, 53));
            points.push_back(Point(46, 54));
            points.push_back(Point(49, 51));

            Moments m = moments(points, false);
            double area = contourArea(points);

            CV_Assert( m.m00 == 0 && m.m01 == 0 && m.m10 == 0 && area == 0 );
        }
        catch(...)
        {
            ts->set_failed_test_info(cvtest::TS::FAIL_MISMATCH);
        }
    }
};

TEST(Imgproc_ContourMoment, small) { CV_SmallContourMomentTest test; test.safe_run(); }

TEST(Imgproc_Moments, degenerateContours)
{
    std::vector<cv::Point> c1;
    c1.push_back(cv::Point(10,10));
    cv::Moments m1 = cv::moments(c1, false);
    EXPECT_EQ(m1.m00, 0);

    std::vector<cv::Point> c2;
    c2.push_back(cv::Point(0,0));
    c2.push_back(cv::Point(5,5));
    c2.push_back(cv::Point(10,10));
    cv::Moments m2 = cv::moments(c2, false);
    EXPECT_EQ(m2.m00, 0);
}

// Evaluate the defining polynomials separately from HuMoments' factored form.
static void referenceHuMoments(const Moments& m, double hu[7])
{
    const long double a = m.nu20, b = m.nu11, c = m.nu02;
    const long double d = m.nu30, e = m.nu21, f = m.nu12, g = m.nu03;
    hu[0] = static_cast<double>(a + c);
    hu[1] = static_cast<double>((a - c)*(a - c) + 4*b*b);
    hu[2] = static_cast<double>((d - 3*f)*(d - 3*f) + (3*e - g)*(3*e - g));
    hu[3] = static_cast<double>((d + f)*(d + f) + (e + g)*(e + g));
    hu[4] = static_cast<double>((d - 3*f)*(d + f)*((d + f)*(d + f) - 3*(e + g)*(e + g)) +
                               (3*e - g)*(e + g)*(3*(d + f)*(d + f) - (e + g)*(e + g)));
    hu[5] = static_cast<double>((a - c)*((d + f)*(d + f) - (e + g)*(e + g)) +
                               4*b*(d + f)*(e + g));
    hu[6] = static_cast<double>((3*e - g)*(d + f)*((d + f)*(d + f) - 3*(e + g)*(e + g)) -
                               (d - 3*f)*(e + g)*(3*(d + f)*(d + f) - (e + g)*(e + g)));
}

TEST(Imgproc_HuMoments, accuracy)
{
    // Restore the polynomial accuracy coverage removed with the C API (#24957).
    RNG rng(0x24957);
    for (int sample = 0; sample < 256; ++sample)
    {
        SCOPED_TRACE(sample);
        Moments m;
        double* normalized[] = { &m.nu20, &m.nu11, &m.nu02, &m.nu30,
                                 &m.nu21, &m.nu12, &m.nu03 };
        for (int i = 0; i < 7; ++i)
        {
            // Zero input and individual basis inputs also exercise sparse cases.
            if (sample <= 7)
                *normalized[i] = sample == i + 1 ? 1. : 0.;
            else
                *normalized[i] = rng.uniform(-1., 1.);
        }

        double expected[7], actual[7];
        referenceHuMoments(m, expected);
        HuMoments(m, actual);
        Mat output;
        HuMoments(m, output);
        ASSERT_EQ(Size(1, 7), output.size());
        ASSERT_EQ(CV_64FC1, output.type());
        for (int i = 0; i < 7; ++i)
        {
            SCOPED_TRACE(i);
            const double tolerance = 1e-12 * std::max(1., std::abs(expected[i]));
            EXPECT_NEAR(expected[i], actual[i], tolerance);
            EXPECT_NEAR(expected[i], output.at<double>(i), tolerance);
        }
    }
}

TEST(Imgproc_HuMoments, similarityInvariance)
{
    const Point2f vertices[] = { Point2f(0, 0), Point2f(7, 1), Point2f(6, 5),
                                 Point2f(2, 8), Point2f(-1, 3) };
    const std::vector<Point2f> contour(vertices, vertices + 5);
    double expected[7];
    HuMoments(moments(contour), expected);
    // An asymmetric contour is needed to detect a missing reflection sign.
    ASSERT_GT(std::abs(expected[6]), 1e-12);

    for (int transform = 0; transform < 4; ++transform)
    {
        SCOPED_TRACE(transform);
        std::vector<Point2f> transformed;
        for (size_t i = 0; i < contour.size(); ++i)
        {
            const Point2f& p = contour[i];
            if (transform == 0)
                transformed.push_back(p + Point2f(16, -8));
            else if (transform == 1)
                transformed.push_back(p * 4.f);
            else if (transform == 2)
                transformed.push_back(Point2f(-p.y, p.x));
            else
                transformed.push_back(Point2f(-p.x, p.y));
        }
        double actual[7];
        HuMoments(moments(transformed), actual);
        for (int i = 0; i < 7; ++i)
        {
            SCOPED_TRACE(i);
            const double value = transform == 3 && i == 6 ? -expected[i] : expected[i];
            EXPECT_NEAR(value, actual[i], 1e-9 * std::max(std::abs(value), 1e-15));
        }
    }
}

static Mat makeMomentsInput(Size sz, int depth, RNG& rng)
{
    Mat m(sz, depth);
    if (sz.width <= 0 || sz.height <= 0)
        return m;
    if (depth == CV_Bool)
    {
        Mat tmp(sz, CV_8UC1);
        rng.fill(tmp, RNG::UNIFORM, 0, 2);
        tmp.convertTo(m, depth);
    }
    else if (depth == CV_8S)
    {
        rng.fill(m, RNG::UNIFORM, -20, 20);
    }
    else if (depth == CV_32U || depth == CV_32S || depth == CV_64U || depth == CV_64S)
    {
        Mat tmp(sz, CV_32SC1);
        rng.fill(tmp, RNG::UNIFORM, depth == CV_32U || depth == CV_64U ? 0 : -50, 50);
        tmp.convertTo(m, depth);
    }
    else
    {
        Mat tmp(sz, CV_32FC1);
        rng.fill(tmp, RNG::UNIFORM, -8.0, 8.0);
        tmp.convertTo(m, depth);
    }
    return m;
}

static void checkMomentsEqual(const Moments& ref, const Moments& act, double relTol)
{
    const double refArr[24] = {
        ref.m00, ref.m10, ref.m01, ref.m20, ref.m11, ref.m02, ref.m30, ref.m21, ref.m12, ref.m03,
        ref.mu20, ref.mu11, ref.mu02, ref.mu30, ref.mu21, ref.mu12, ref.mu03,
        ref.nu20, ref.nu11, ref.nu02, ref.nu30, ref.nu21, ref.nu12, ref.nu03
    };
    const double actArr[24] = {
        act.m00, act.m10, act.m01, act.m20, act.m11, act.m02, act.m30, act.m21, act.m12, act.m03,
        act.mu20, act.mu11, act.mu02, act.mu30, act.mu21, act.mu12, act.mu03,
        act.nu20, act.nu11, act.nu02, act.nu30, act.nu21, act.nu12, act.nu03
    };
    for (int i = 0; i < 24; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(refArr[i], actArr[i], relTol * std::max(std::abs(refArr[i]), 1.0));
    }

    double huRef[7], huAct[7];
    HuMoments(ref, huRef);
    HuMoments(act, huAct);
    for (int i = 0; i < 7; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(huRef[i], huAct[i], relTol * std::max(std::abs(huRef[i]), 1.0));
    }
}

typedef testing::TestWithParam<std::tuple<int, bool, Size> > Geometry_Moments_5xDepths;

TEST_P(Geometry_Moments_5xDepths, matches_fp64_reference)
{
    const int depth = std::get<0>(GetParam());
    const bool binary = std::get<1>(GetParam());
    const Size sz = std::get<2>(GetParam());

    RNG rng(100 + depth * 31 + (binary ? 7 : 0));
    Mat src = makeMomentsInput(sz, depth, rng);

    // Ensure non-zero m00 for stable central/normalized moments on non-empty images
    if (sz.width > 0 && sz.height > 0)
    {
        Mat patch(sz, depth, Scalar::all(depth == CV_Bool ? 1 : 5));
        patch.row(0).copyTo(src.row(0));
    }

    Mat src64;
    src.convertTo(src64, CV_64F);

    Moments ref = cv::moments(src64, binary);
    Moments act = cv::moments(src, binary);

    checkMomentsEqual(ref, act, 1e-10);
}

INSTANTIATE_TEST_CASE_P(/**/, Geometry_Moments_5xDepths,
    testing::Combine(
        testing::Values(CV_8S, CV_Bool, CV_16F, CV_16BF, CV_32U, CV_32S, CV_64U, CV_64S, CV_8F_E4M3FN, CV_8F_E4M3FNUZ),
        testing::Bool(),
        testing::Values(Size(0, 0), Size(1, 1), Size(17, 13), Size(37, 41))
    )
);

TEST(Geometry_Moments_5x, large_64bit_int_and_negative_zero)
{
    // Verify 64-bit integer values beyond 32-bit range and negative-zero FP8/16F handling in binary mode
    Mat u64(2, 2, CV_64U);
    u64.at<uint64_t>(0, 0) = 1ULL << 40;
    u64.at<uint64_t>(0, 1) = 1ULL << 40;
    u64.at<uint64_t>(1, 0) = 0;
    u64.at<uint64_t>(1, 1) = 0;

    Moments m = cv::moments(u64, false);
    EXPECT_DOUBLE_EQ(2.0 * (double)(1ULL << 40), m.m00);
    EXPECT_DOUBLE_EQ((double)(1ULL << 40), m.m10);
    EXPECT_DOUBLE_EQ(0.0, m.m01);

    Moments mb = cv::moments(u64, true);
    EXPECT_DOUBLE_EQ(2.0, mb.m00);
    EXPECT_DOUBLE_EQ(1.0, mb.m10);
    EXPECT_DOUBLE_EQ(0.0, mb.m01);

    Mat s64(2, 2, CV_64S);
    s64.at<int64_t>(0, 0) = -(1LL << 40);
    s64.at<int64_t>(0, 1) = (1LL << 40);
    s64.at<int64_t>(1, 0) = 0;
    s64.at<int64_t>(1, 1) = -(1LL << 40);
    Moments ms = cv::moments(s64, false);
    EXPECT_DOUBLE_EQ(-(double)(1LL << 40), ms.m00);
    EXPECT_DOUBLE_EQ(0.0, ms.m10);
    EXPECT_DOUBLE_EQ(-(double)(1LL << 40), ms.m01);

    // Negative zero in FP8 and FP16 must count as 0 in binary mode
    Mat f8(1, 3, CV_8F_E4M3FN);
    f8.ptr<uchar>()[0] = 0x00; // +0.0
    f8.ptr<uchar>()[1] = 0x80; // -0.0
    f8.ptr<uchar>()[2] = 0x38; // 1.0
    Moments mf8 = cv::moments(f8, true);
    EXPECT_DOUBLE_EQ(1.0, mf8.m00);
    EXPECT_DOUBLE_EQ(2.0, mf8.m10);

    Mat f16(1, 3, CV_16F);
    f16.ptr<ushort>()[0] = 0x0000; // +0.0
    f16.ptr<ushort>()[1] = 0x8000; // -0.0
    f16.ptr<ushort>()[2] = 0x3c00; // 1.0
    Moments mf16 = cv::moments(f16, true);
    EXPECT_DOUBLE_EQ(1.0, mf16.m00);
    EXPECT_DOUBLE_EQ(2.0, mf16.m10);
}

TEST(Geometry_Moments_5x, non_continuous_roi_multi_tile)
{
    RNG rng(777);
    for (int depth : { CV_8S, CV_Bool, CV_16F, CV_16BF, CV_32U, CV_32S, CV_64U, CV_64S, CV_8F_E4M3FN, CV_8F_E4M3FNUZ })
    {
        SCOPED_TRACE(depth);
        Mat parent = makeMomentsInput(Size(55, 50), depth, rng);
        Mat roi = parent(Rect(5, 3, 37, 41));
        Mat patch(roi.size(), depth, Scalar::all(depth == CV_Bool ? 1 : 3));
        patch.row(0).copyTo(roi.row(0));

        Mat roi64;
        roi.convertTo(roi64, CV_64F);

        checkMomentsEqual(cv::moments(roi64, false), cv::moments(roi, false), 1e-10);
        checkMomentsEqual(cv::moments(roi64, true), cv::moments(roi, true), 1e-10);
    }
}

TEST(Geometry_Moments_5x, rejects_multichannel_new_depths)
{
    for (int depth : { CV_8S, CV_Bool, CV_16F, CV_16BF, CV_32U, CV_32S, CV_64U, CV_64S, CV_8F_E4M3FN, CV_8F_E4M3FNUZ })
    {
        Mat m(4, 4, CV_MAKETYPE(depth, 3), Scalar::all(0));
        EXPECT_THROW(cv::moments(m, false), cv::Exception);
    }
}

TEST(Geometry_Moments_5x, subnormal_small_floats)
{
    // Smallest positive subnormals for FP16, BF16, FP8_E4M3FN, FP8_E4M3FNUZ
    Mat m16(1, 2, CV_16F);
    m16.ptr<ushort>()[0] = 0x0001;
    m16.ptr<ushort>()[1] = 0x0000;
    Mat m16_64;
    m16.convertTo(m16_64, CV_64F);
    checkMomentsEqual(cv::moments(m16_64, false), cv::moments(m16, false), 1e-12);
    EXPECT_DOUBLE_EQ(1.0, cv::moments(m16, true).m00);

    Mat mbf(1, 2, CV_16BF);
    mbf.ptr<ushort>()[0] = 0x0001;
    mbf.ptr<ushort>()[1] = 0x0000;
    Mat mbf_64;
    mbf.convertTo(mbf_64, CV_64F);
    checkMomentsEqual(cv::moments(mbf_64, false), cv::moments(mbf, false), 1e-12);
    EXPECT_DOUBLE_EQ(1.0, cv::moments(mbf, true).m00);
}

TEST(Geometry_Moments_5x, bool_noncanonical_raw_buffer)
{
    uchar raw[] = { 0, 2, 255, 1 };
    Mat m(2, 2, CV_Bool, raw);
    Moments mNonBin = cv::moments(m, false);
    Moments mBin = cv::moments(m, true);

    EXPECT_DOUBLE_EQ(3.0, mNonBin.m00);
    EXPECT_DOUBLE_EQ(2.0, mNonBin.m10);
    EXPECT_DOUBLE_EQ(2.0, mNonBin.m01);
    checkMomentsEqual(mBin, mNonBin, 1e-12);
}

}} // namespace
