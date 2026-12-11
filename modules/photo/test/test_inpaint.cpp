/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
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
//   * The name of the copyright holders may not be used to endorse or promote products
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

namespace opencv_test { namespace {

class CV_InpaintTest : public cvtest::BaseTest
{
public:
    CV_InpaintTest();
    ~CV_InpaintTest();
protected:
    void run(int);
};

CV_InpaintTest::CV_InpaintTest()
{
}
CV_InpaintTest::~CV_InpaintTest() {}

void CV_InpaintTest::run( int )
{
    string folder = string(ts->get_data_path()) + "inpaint/";
    Mat orig = imread(folder + "orig.png");
    Mat exp1 = imread(folder + "exp1.png");
    Mat exp2 = imread(folder + "exp2.png");
    Mat mask = imread(folder + "mask.png");

    if (orig.empty() || exp1.empty() || exp2.empty() || mask.empty())
    {
        ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_TEST_DATA );
        return;
    }

    Mat inv_mask;
    mask.convertTo(inv_mask, CV_8UC3, -1.0, 255.0);

    Mat mask1ch;
    cv::cvtColor(mask, mask1ch, COLOR_BGR2GRAY);

    Mat test = orig.clone();
    test.setTo(Scalar::all(255), mask1ch);

    Mat res1, res2;
    inpaint( test, mask1ch, res1, 5, INPAINT_NS );
    inpaint( test, mask1ch, res2, 5, INPAINT_TELEA );

    Mat diff1, diff2;
    absdiff( orig, res1, diff1 );
    absdiff( orig, res2, diff2 );

    double n1 = cvtest::norm(diff1.reshape(1), NORM_INF, inv_mask.reshape(1));
    double n2 = cvtest::norm(diff2.reshape(1), NORM_INF, inv_mask.reshape(1));

    if (n1 != 0 || n2 != 0)
    {
        ts->set_failed_test_info( cvtest::TS::FAIL_MISMATCH );
        return;
    }

    absdiff( exp1, res1, diff1 );
    absdiff( exp2, res2, diff2 );

    n1 = cvtest::norm(diff1.reshape(1), NORM_INF, mask.reshape(1));
    n2 = cvtest::norm(diff2.reshape(1), NORM_INF, mask.reshape(1));

    const int jpeg_thres = 3;
    if (n1 > jpeg_thres || n2 > jpeg_thres)
    {
        ts->set_failed_test_info( cvtest::TS::FAIL_BAD_ACCURACY );
        return;
    }

    ts->set_failed_test_info(cvtest::TS::OK);
}

TEST(Photo_Inpaint, regression) { CV_InpaintTest test; test.safe_run(); }

typedef testing::TestWithParam<tuple<perf::MatType> > formats;

TEST_P(formats, basic)
{
    const int type = get<0>(GetParam());
    Mat src(100, 100, type);
    src.setTo(Scalar::all(128));
    Mat ref = src.clone();
    Mat dst, mask = Mat::zeros(src.size(), CV_8U);

    circle(src, Point(50, 50), 5, Scalar::all(200), 6);
    circle(mask, Point(50, 50), 5, Scalar::all(200), 6);
    inpaint(src, mask, dst, 10, INPAINT_NS);

    Mat dst2;
    inpaint(src, mask, dst2, 10, INPAINT_TELEA);

    ASSERT_EQ(cv::norm(dst, ref, NORM_INF), 0.);
    ASSERT_EQ(cv::norm(dst2, ref, NORM_INF), 0.);
}

INSTANTIATE_TEST_CASE_P(Photo_Inpaint, formats, testing::Values(CV_32FC1, CV_16UC1, CV_8UC1, CV_8UC3));

TEST(Photo_InpaintBorders, regression)
{
    Mat img(64, 64, CV_8U);
    img = 128;
    img(Rect(0, 0, 16, 64)) = 0;

    Mat mask(64, 64, CV_8U);
    mask = 0;
    mask(Rect(0, 0, 16, 64)) = 255;

    Mat inpainted;
    inpaint(img, mask, inpainted, 1, INPAINT_TELEA);

    Mat diff;
    cv::absdiff(inpainted, 128*Mat::ones(inpainted.size(), inpainted.type()), diff);
    ASSERT_TRUE(countNonZero(diff) == 0);
}

typedef testing::TestWithParam<tuple<perf::MatType>> Photo_InpaintSmallBorders;

TEST_P(Photo_InpaintSmallBorders, regression)
{
    int type = get<0>(GetParam());
    Mat img(5, 5, type, Scalar::all(128));
    Mat expected = img.clone();

    Mat mask = Mat::zeros(5, 5, CV_8U);
    mask(Rect(1, 1, 3, 3)) = 255;

    img.setTo(Scalar::all(0), mask);

    Mat inpainted, diff;

    inpaint(img, mask, inpainted, 1, INPAINT_TELEA);
    cv::absdiff(inpainted, expected, diff);
    ASSERT_EQ(countNonZero(diff.reshape(1)), 0);

    inpaint(img, mask, inpainted, 1, INPAINT_NS);
    cv::absdiff(inpainted, expected, diff);
    ASSERT_EQ(countNonZero(diff.reshape(1)), 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Photo_InpaintSmallBorders,  Values(CV_8UC1, CV_8UC3));

CV_ENUM(InpaintAlgo, cv::INPAINT_NS, cv::INPAINT_TELEA)

typedef testing::TestWithParam<tuple<perf::MatType, InpaintAlgo>> Photo_InpaintBoolMask;

TEST_P(Photo_InpaintBoolMask, accepts_bool_mask)
{
    const int type = get<0>(GetParam());
    const int flag = get<1>(GetParam());
    Mat img(21, 21, type, Scalar::all(128));

    Mat_<bool> mask_bool(img.size(), false);
    mask_bool(Rect(8, 8, 5, 5)) = true;
    ASSERT_EQ(mask_bool.depth(), CV_Bool);

    Mat mask_uchar(img.size(), CV_8UC1, Scalar::all(0));
    mask_uchar(Rect(8, 8, 5, 5)) = 255;

    img.setTo(Scalar::all(0), mask_uchar);

    Mat inpainted_bool, inpainted_uchar;
    ASSERT_NO_THROW(inpaint(img, mask_bool, inpainted_bool, 3, flag));
    inpaint(img, mask_uchar, inpainted_uchar, 3, flag);

    EXPECT_EQ(inpainted_bool.type(), inpainted_uchar.type());
    Mat diff;
    cv::absdiff(inpainted_bool, inpainted_uchar, diff);
    EXPECT_EQ(countNonZero(diff.reshape(1)), 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Photo_InpaintBoolMask,
                        Combine(Values(CV_8UC1, CV_8UC3), InpaintAlgo::all()));

typedef testing::TestWithParam<tuple<perf::MatType>> Photo_InpaintNonuniform;

TEST_P(Photo_InpaintNonuniform, regression)
{
    const int type = get<0>(GetParam());
    const int size = 16;

    Mat mask = Mat::zeros(size, size, CV_8U);
    circle(mask, Point(size / 2, size / 2), size / 5, Scalar::all(255), -1);
    rectangle(mask, Rect(2, size - 6, 4, 4), Scalar::all(255), -1);

    Mat img(size, size, type);
    if (type == CV_8UC3)
    {
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                img.at<Vec3b>(y, x) = Vec3b(
                    (uchar)((y * 37 + x * 53) % 256),
                    (uchar)((y * 17 + x * 91 + 40) % 256),
                    (uchar)((y * 73 + x * 11 + 90) % 256));
    }
    else
    {
        const double scale = type == CV_8UC1 ? 255.0 : type == CV_16UC1 ? 65535.0 : 1000.0;
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                double v = ((y * 37 + x * 53 + (x * y) % 29) % 211) * scale / 210.0;
                if (type == CV_8UC1) img.at<uchar>(y, x) = (uchar)v;
                else if (type == CV_16UC1) img.at<ushort>(y, x) = (ushort)v;
                else img.at<float>(y, x) = (float)v;
            }
    }

    const int rows[] = {8, 8, 10, 11, 6};
    const int cols[] = {8, 7, 3, 4, 8};

    Mat dst;
    inpaint(img, mask, dst, 3, INPAINT_TELEA);
    switch (type)
    {
    case CV_8UC1:
    {
        const int expected[] = {123, 134, 113, 133, 149};
        for (int k = 0; k < 5; k++) ASSERT_NEAR((int)dst.at<uchar>(rows[k], cols[k]), expected[k], 1);
        break;
    }
    case CV_16UC1:
    {
        const int expected[] = {31891, 34654, 28621, 34077, 38605};
        for (int k = 0; k < 5; k++) ASSERT_NEAR((int)dst.at<ushort>(rows[k], cols[k]), expected[k], 1);
        break;
    }
    case CV_32FC1:
    {
        const float expected[] = {485.2213f, 527.2879f, 438.2543f, 519.2518f, 588.0099f};
        for (int k = 0; k < 5; k++) ASSERT_NEAR(dst.at<float>(rows[k], cols[k]), expected[k], 1e-2);
        break;
    }
    default: // CV_8UC3
    {
        const Vec3b expected[] = {
            Vec3b(148, 135, 127), Vec3b(138, 111, 122), Vec3b(181, 129, 76), Vec3b(150, 95, 104), Vec3b(97, 141, 148)
        };
        for (int k = 0; k < 5; k++) ASSERT_LE(cvtest::norm(dst.at<Vec3b>(rows[k], cols[k]), expected[k], NORM_INF), 1.);
        break;
    }
    }

    inpaint(img, mask, dst, 3, INPAINT_NS);
    switch (type)
    {
    case CV_8UC1:
    {
        const int expected[] = {141, 159, 115, 146, 129};
        for (int k = 0; k < 5; k++) ASSERT_NEAR((int)dst.at<uchar>(rows[k], cols[k]), expected[k], 1);
        break;
    }
    case CV_16UC1:
    {
        const int expected[] = {36271, 41082, 29646, 37694, 33247};
        for (int k = 0; k < 5; k++) ASSERT_NEAR((int)dst.at<ushort>(rows[k], cols[k]), expected[k], 1);
        break;
    }
    case CV_32FC1:
    {
        const float expected[] = {553.4644f, 626.8738f, 452.3825f, 575.1885f, 507.3150f};
        for (int k = 0; k < 5; k++) ASSERT_NEAR(dst.at<float>(rows[k], cols[k]), expected[k], 1e-2);
        break;
    }
    default: // CV_8UC3
    {
        const Vec3b expected[] = {
            Vec3b(118, 123, 112), Vec3b(117, 122, 91), Vec3b(177, 149, 71), Vec3b(151, 102, 101), Vec3b(117, 153, 84)
        };
        for (int k = 0; k < 5; k++) ASSERT_LE(cvtest::norm(dst.at<Vec3b>(rows[k], cols[k]), expected[k], NORM_INF), 1.);
        break;
    }
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Photo_InpaintNonuniform, Values(CV_8UC1, CV_16UC1, CV_32FC1, CV_8UC3));

TEST(Photo_InpaintTelea, tiny_2x2_rounding)
{
    Mat src = Mat_<uchar>({2, 2}, {178, 171, 108, 62});
    Mat mask = Mat_<uchar>({2, 2}, {0, 0, 255, 0});
    Mat dst;
    inpaint(src, mask, dst, 1, INPAINT_TELEA);
    EXPECT_NEAR((int)dst.at<uchar>(1, 0), 120.5, 0.5);
    EXPECT_EQ(178, (int)dst.at<uchar>(0, 0));
    EXPECT_EQ(171, (int)dst.at<uchar>(0, 1));
    EXPECT_EQ(62, (int)dst.at<uchar>(1, 1));

    inpaint(src, mask, dst, 1, INPAINT_NS);
    EXPECT_EQ(120, (int)dst.at<uchar>(1, 0));
    EXPECT_EQ(178, (int)dst.at<uchar>(0, 0));
    EXPECT_EQ(171, (int)dst.at<uchar>(0, 1));
    EXPECT_EQ(62, (int)dst.at<uchar>(1, 1));
}

typedef testing::TestWithParam<tuple<perf::MatType, InpaintAlgo>> Photo_Inpaint1D;

TEST_P(Photo_Inpaint1D, bounds_and_canary_isolation)
{
    const int type = get<0>(GetParam());
    const int flag = get<1>(GetParam());
    const int depth = CV_MAT_DEPTH(type);
    const int cn = CV_MAT_CN(type);

    auto makeRamp = [&](int rows, int cols) {
        Mat m(rows, cols, type);
        for (int r = 0; r < rows; ++r)
        {
            for (int c = 0; c < cols; ++c)
            {
                const int idx = r * cols + c;
                if (depth == CV_8U && cn == 1)
                    m.at<uchar>(r, c) = static_cast<uchar>((idx * 37 + 19) % 256);
                else if (depth == CV_16U)
                    m.at<ushort>(r, c) = static_cast<ushort>((idx * 7919 + 101) % 65536);
                else if (depth == CV_32F)
                    m.at<float>(r, c) = static_cast<float>(idx * 13.5f + 2.25f);
                else
                    m.at<Vec3b>(r, c) = Vec3b(
                        static_cast<uchar>((idx * 37 + 11) % 256),
                        static_cast<uchar>((idx * 53 + 29) % 256),
                        static_cast<uchar>((idx * 97 + 43) % 256));
            }
        }
        return m;
    };

    const Scalar zeroFill = Scalar::all(0);
    const Scalar highFill = depth == CV_32F ? Scalar::all(1000.0)
                          : depth == CV_16U ? Scalar::all(65535.0)
                                            : Scalar::all(255.0);

    const Size shapes[] = { Size(1, 7), Size(7, 1), Size(1, 17), Size(17, 1) };
    const int maskIndices[] = { 0, 3, 6 };

    for (const Size& sz : shapes)
    {
        Mat src = makeRamp(sz.height, sz.width);
        for (int mIdx : maskIndices)
        {
            Mat mask = Mat::zeros(sz, CV_8U);
            if (sz.width == 1)
                mask.at<uchar>(mIdx, 0) = 255;
            else
                mask.at<uchar>(0, mIdx) = 255;

            // Exact-sized destination so ASan/bounds checks catch any OOB access
            Mat dstExact(sz, type);
            inpaint(src, mask, dstExact, 3, flag);

            // Larger backing buffers filled with different sentinel values before/after ROI
            const int len = std::max(sz.width, sz.height);
            Mat backing0(len + 16, 1, type, zeroFill);
            Mat backing1(len + 16, 1, type, highFill);
            Mat roi0 = backing0.rowRange(4, 4 + len).reshape(cn, sz.height);
            Mat roi1 = backing1.rowRange(4, 4 + len).reshape(cn, sz.height);
            inpaint(src, mask, roi0, 3, flag);
            inpaint(src, mask, roi1, 3, flag);

            EXPECT_EQ(0.0, cv::norm(dstExact.reshape(1), roi0.reshape(1), NORM_INF));
            EXPECT_EQ(0.0, cv::norm(roi0.reshape(1), roi1.reshape(1), NORM_INF));

            // Strided 2D submatrix view inside a larger matrix
            const int gridSide = len + 2;
            Mat grid0(gridSide, gridSide, type, zeroFill);
            Mat grid1(gridSide, gridSide, type, highFill);
            Mat sub0 = sz.width == 1 ? grid0(Rect(gridSide / 2, 1, 1, len)) : grid0(Rect(1, gridSide / 2, len, 1));
            Mat sub1 = sz.width == 1 ? grid1(Rect(gridSide / 2, 1, 1, len)) : grid1(Rect(1, gridSide / 2, len, 1));
            inpaint(src, mask, sub0, 3, flag);
            inpaint(src, mask, sub1, 3, flag);
            EXPECT_EQ(0.0, cv::norm(dstExact.reshape(1), sub0.reshape(1), NORM_INF));
            EXPECT_EQ(0.0, cv::norm(sub0.reshape(1), sub1.reshape(1), NORM_INF));
        }

        // Constant image should stay within rounding tolerance when middle pixel is masked
        Mat constSrc(sz, type, Scalar::all(42));
        Mat constMask = Mat::zeros(sz, CV_8U);
        if (sz.width == 1)
            constMask.at<uchar>(3, 0) = 255;
        else
            constMask.at<uchar>(0, 3) = 255;
        Mat constDst;
        inpaint(constSrc, constMask, constDst, 3, flag);
        const double tol = depth == CV_32F ? 1e-4 : 1.0;
        EXPECT_LE(cv::norm(constSrc.reshape(1), constDst.reshape(1), NORM_INF), tol);
    }

    // 1x1 edge cases (unmasked and fully masked)
    Mat src1 = makeRamp(1, 1);
    Mat dst1;
    inpaint(src1, Mat::zeros(1, 1, CV_8U), dst1, 3, flag);
    EXPECT_EQ(0.0, cv::norm(src1.reshape(1), dst1.reshape(1), NORM_INF));
    inpaint(src1, Mat(1, 1, CV_8U, Scalar::all(255)), dst1, 3, flag);
    EXPECT_EQ(0.0, cv::norm(src1.reshape(1), dst1.reshape(1), NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Photo_Inpaint1D,
                        Combine(Values(CV_8UC1, CV_16UC1, CV_32FC1, CV_8UC3), InpaintAlgo::all()));

}} // namespace
