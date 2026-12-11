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

#define CV_DXT_MUL_CONJ 8

namespace opencv_test { namespace {

/// phase correlation
class CV_PhaseCorrelatorTest : public cvtest::ArrayTest
{
public:
    CV_PhaseCorrelatorTest();
protected:
    void run( int );
};

CV_PhaseCorrelatorTest::CV_PhaseCorrelatorTest() {}

void CV_PhaseCorrelatorTest::run( int )
{
    ts->set_failed_test_info(cvtest::TS::OK);

    Mat r1 = Mat::ones(Size(129, 128), CV_64F);
    Mat r2 = Mat::ones(Size(129, 128), CV_64F);

    double expectedShiftX = -10.0;
    double expectedShiftY = -20.0;

    // draw 10x10 rectangles @ (100, 100) and (90, 80) should see ~(-10, -20) shift here...
    cv::rectangle(r1, Point(100, 100), Point(110, 110), Scalar(0, 0, 0), cv::FILLED);
    cv::rectangle(r2, Point(90, 80), Point(100, 90), Scalar(0, 0, 0), cv::FILLED);

    Mat hann;
    createHanningWindow(hann, r1.size(), CV_64F);
    Point2d phaseShift = phaseCorrelate(r1, r2, hann);

    // test accuracy should be less than 1 pixel...
    if(std::abs(expectedShiftX - phaseShift.x) >= 1 || std::abs(expectedShiftY - phaseShift.y) >= 1)
    {
         ts->set_failed_test_info( cvtest::TS::FAIL_BAD_ACCURACY );
    }
}

TEST(Imgproc_PhaseCorrelatorTest, accuracy) { CV_PhaseCorrelatorTest test; test.safe_run(); }

TEST(Imgproc_PhaseCorrelatorTest, accuracy_real_img)
{
    Mat img = imread(cvtest::TS::ptr()->get_data_path() + "shared/airplane.png", IMREAD_GRAYSCALE);
    img.convertTo(img, CV_64FC1);

    const int xLen = 129;
    const int yLen = 129;
    const int xShift = 40;
    const int yShift = 14;

    Mat roi1 = img(Rect(xShift, yShift, xLen, yLen));
    Mat roi2 = img(Rect(0, 0, xLen, yLen));

    Mat hann;
    createHanningWindow(hann, roi1.size(), CV_64F);
    Point2d phaseShift = phaseCorrelate(roi1, roi2, hann);

    ASSERT_NEAR(phaseShift.x, (double)xShift, 1.);
    ASSERT_NEAR(phaseShift.y, (double)yShift, 1.);
}

TEST(Imgproc_PhaseCorrelatorTest, accuracy_1d_odd_fft) {
    Mat r1 = Mat::ones(Size(129, 1), CV_64F)*255; // 129 will be completed to 135 before FFT
    Mat r2 = Mat::ones(Size(129, 1), CV_64F)*255;

    const int xShift = 10;

    for(int i = 6; i < 20; i++)
    {
        r1.at<double>(i) = 1;
        r2.at<double>(i + xShift) = 1;
    }

    Point2d phaseShift = phaseCorrelate(r1, r2);

    ASSERT_NEAR(phaseShift.x, (double)xShift, 1.);
}

// A column vector and its transpose must describe the same 1D shift.
typedef testing::TestWithParam<tuple<int, int> > Imgproc_PhaseCorrelatorTest_Column;

TEST_P(Imgproc_PhaseCorrelatorTest_Column, column_vector_shift)
{
    const int length = get<0>(GetParam());
    const int type = get<1>(GetParam());
    const int shifts[] = {-3, 0, 3};
    for (int expected : shifts)
    {
        SCOPED_TRACE(expected);
        Mat first = Mat::zeros(length, 1, type);
        Mat second = Mat::zeros(length, 1, type);
        first.row(6).setTo(1);
        second.row(6 + expected).setTo(1);
        double columnResponse = 0, rowResponse = 0;
        const Point2d columnShift = phaseCorrelate(first, second, noArray(), &columnResponse);
        const Point2d rowShift = phaseCorrelate(first.t(), second.t(), noArray(), &rowResponse);
        EXPECT_NEAR(0.0, columnShift.x, 1e-5);
        EXPECT_NEAR(static_cast<double>(expected), columnShift.y, 1e-5);
        EXPECT_NEAR(rowShift.x, columnShift.y, 1e-5);
        EXPECT_NEAR(rowShift.y, columnShift.x, 1e-5);
        EXPECT_NEAR(1.0, columnResponse, 1e-5);
        EXPECT_NEAR(rowResponse, columnResponse, 1e-5);

        Mat parent1(length, 3, type, Scalar::all(0));
        Mat parent2(length, 3, type, Scalar::all(0));
        Mat firstColumn = parent1.col(1);
        Mat secondColumn = parent2.col(1);
        ASSERT_FALSE(firstColumn.isContinuous());
        ASSERT_FALSE(secondColumn.isContinuous());
        first.copyTo(firstColumn);
        second.copyTo(secondColumn);
        double stridedResponse = 0;
        const Point2d stridedShift = phaseCorrelate(firstColumn, secondColumn, noArray(), &stridedResponse);
        EXPECT_NEAR(columnShift.x, stridedShift.x, 1e-5);
        EXPECT_NEAR(columnShift.y, stridedShift.y, 1e-5);
        EXPECT_NEAR(columnResponse, stridedResponse, 1e-5);
    }
}

INSTANTIATE_TEST_CASE_P(FFTSize, Imgproc_PhaseCorrelatorTest_Column,
    testing::Combine(testing::Values(15, 16, 17), testing::Values(CV_32F, CV_64F)));

typedef testing::TestWithParam<int> Imgproc_PhaseCorrelatorTest_Types;

TEST_P(Imgproc_PhaseCorrelatorTest_Types, roi_padding_isolated)
{
    const int type = GetParam();
    ASSERT_EQ(18, getOptimalDFTSize(17));
    Mat parent1(40, 40, type, Scalar::all(0));
    Mat parent2(40, 40, type, Scalar::all(1000));
    const Rect rect(2, 2, 17, 17);
    Mat src1 = parent1(rect), src2 = parent2(rect);
    src2.setTo(0);
    src1(Rect(8, 8, 1, 1)).setTo(1);
    src2(Rect(8, 8, 1, 1)).setTo(1);

    double referenceResponse = 0, response = 0;
    Point2d reference = phaseCorrelate(src1.clone(), src2.clone(), noArray(),
                                       &referenceResponse);
    Point2d shift = phaseCorrelate(src1, src2, noArray(), &response);
    EXPECT_NEAR(0.0, reference.x, 1e-5);
    EXPECT_NEAR(0.0, reference.y, 1e-5);
    EXPECT_NEAR(1.0, referenceResponse, 1e-5);
    EXPECT_NEAR(reference.x, shift.x, 1e-5);
    EXPECT_NEAR(reference.y, shift.y, 1e-5);
    EXPECT_NEAR(referenceResponse, response, 1e-5);

    src2.setTo(0);
    src2(Rect(11, 6, 1, 1)).setTo(1);
    shift = phaseCorrelate(src2, src1, noArray(), &response);
    EXPECT_NEAR(-3.0, shift.x, 1e-5);
    EXPECT_NEAR(2.0, shift.y, 1e-5);
    EXPECT_NEAR(1.0, response, 1e-5);

    Mat windowParent(40, 40, type, Scalar::all(0));
    Mat window = windowParent(rect);
    window.setTo(1);
    reference = phaseCorrelate(src1.clone(), src2.clone(), window.clone(),
                               &referenceResponse);
    EXPECT_NEAR(3.0, reference.x, 1e-5);
    EXPECT_NEAR(-2.0, reference.y, 1e-5);
    EXPECT_NEAR(1.0, referenceResponse, 1e-5);
    shift = phaseCorrelate(src1, src2, window, &response);
    EXPECT_NEAR(reference.x, shift.x, 1e-5);
    EXPECT_NEAR(reference.y, shift.y, 1e-5);
    EXPECT_NEAR(referenceResponse, response, 1e-5);

    windowParent.setTo(1000);
    window.setTo(1);
    shift = phaseCorrelate(src1, src2, window, &response);
    EXPECT_NEAR(reference.x, shift.x, 1e-5);
    EXPECT_NEAR(reference.y, shift.y, 1e-5);
    EXPECT_NEAR(referenceResponse, response, 1e-5);
}

INSTANTIATE_TEST_CASE_P(ROI, Imgproc_PhaseCorrelatorTest_Types,
    testing::Values(CV_32F, CV_64F));

typedef testing::TestWithParam<tuple<Size, int> > Imgproc_PhaseCorrelatorTest_Origin;

TEST_P(Imgproc_PhaseCorrelatorTest_Origin, odd_fft_origin)
{
    const Size size = get<0>(GetParam());
    const int type = get<1>(GetParam());
    ASSERT_EQ(15, getOptimalDFTSize(13));
    ASSERT_EQ(18, getOptimalDFTSize(17));
    Mat src1 = Mat::zeros(size, type);
    src1(Rect(7, 7, 1, 1)).setTo(1);

    double response = 0;
    Point2d shift = phaseCorrelate(src1, src1, noArray(), &response);
    EXPECT_NEAR(0.0, shift.x, 1e-5);
    EXPECT_NEAR(0.0, shift.y, 1e-5);
    EXPECT_NEAR(1.0, response, 1e-5);

    Mat src2 = Mat::zeros(size, type);
    src2(Rect(9, 6, 1, 1)).setTo(1);
    shift = phaseCorrelate(src1, src2, noArray(), &response);
    EXPECT_NEAR(2.0, shift.x, 1e-5);
    EXPECT_NEAR(-1.0, shift.y, 1e-5);
    EXPECT_NEAR(1.0, response, 1e-5);
}

INSTANTIATE_TEST_CASE_P(FFTSize, Imgproc_PhaseCorrelatorTest_Origin,
    testing::Combine(testing::Values(Size(15, 15), Size(15, 16), Size(16, 15),
                                     Size(16, 16), Size(13, 13), Size(17, 17)),
                     testing::Values(CV_32F, CV_64F)));

typedef testing::TestWithParam<tuple<int, int, int> > Imgproc_PhaseCorrelatorTest_Inputs;

TEST_P(Imgproc_PhaseCorrelatorTest_Inputs, preserves_inputs)
{
    const int type = get<0>(GetParam());
    const int n = get<1>(GetParam());
    const int layout = get<2>(GetParam());
    ASSERT_EQ(32, getOptimalDFTSize(n));
    const bool roi = layout == 1;
    const bool sameSource = layout == 2;

    const Size parentSize(n + (roi ? 4 : 0), n + (roi ? 4 : 0));
    const Rect rect(roi ? 1 : 0, roi ? 1 : 0, n, n);
    Mat parent1(parentSize, type, Scalar::all(-1));
    Mat parent2(parentSize, type, Scalar::all(-2));
    Mat windowParent(parentSize, type, Scalar::all(-3));
    Mat src1 = parent1(rect);
    Mat src2 = sameSource ? src1 : parent2(rect);
    Mat window = windowParent(rect);
    RNG& rng = theRNG();
    rng.fill(src1, RNG::UNIFORM, 0.0, 1.0);
    if (!sameSource)
        warpAffine(src1, src2, Matx23d(1, 0, 3, 0, 1, -2), src1.size(),
                   INTER_NEAREST, BORDER_WRAP);
    createHanningWindow(window, src1.size(), type);

    const Mat src1Before = src1.clone(), src2Before = src2.clone();
    const Mat parent1Before = parent1.clone(), parent2Before = parent2.clone();
    const Mat windowBefore = windowParent.clone();

    phaseCorrelate(src1, src2);
    EXPECT_EQ(0, cv::norm(parent1Before, parent1, NORM_INF));
    EXPECT_EQ(0, cv::norm(parent2Before, parent2, NORM_INF));

    Mat windowed1, windowed2;
    cv::multiply(window, src1Before, windowed1);
    cv::multiply(window, src2Before, windowed2);
    double referenceResponse = 0, response = 0;
    const Point2d reference = phaseCorrelate(windowed1, windowed2, noArray(),
                                            &referenceResponse);
    const Point2d shift = phaseCorrelate(src1, src2, window, &response);

    EXPECT_EQ(0, cv::norm(src1Before, src1, NORM_INF));
    EXPECT_EQ(0, cv::norm(src2Before, src2, NORM_INF));
    EXPECT_EQ(0, cv::norm(parent1Before, parent1, NORM_INF));
    EXPECT_EQ(0, cv::norm(parent2Before, parent2, NORM_INF));
    EXPECT_EQ(0, cv::norm(windowBefore, windowParent, NORM_INF));
    EXPECT_NEAR(reference.x, shift.x, 1e-5);
    EXPECT_NEAR(reference.y, shift.y, 1e-5);
    EXPECT_NEAR(referenceResponse, response, 1e-5);
    EXPECT_NEAR(sameSource ? 0.0 : 3.0, shift.x, 1.0);
    EXPECT_NEAR(sameSource ? 0.0 : -2.0, shift.y, 1.0);
}

INSTANTIATE_TEST_CASE_P(FullImage, Imgproc_PhaseCorrelatorTest_Inputs,
    testing::Combine(testing::Values(CV_32F, CV_64F), testing::Values(32, 31),
                     testing::Values(0, 2)));

INSTANTIATE_TEST_CASE_P(ROI, Imgproc_PhaseCorrelatorTest_Inputs,
    testing::Combine(testing::Values(CV_32F, CV_64F), testing::Values(32),
                     testing::Values(1)));

typedef testing::TestWithParam<int> Imgproc_PhaseCorrelatorTest_Refinement;

// Sample a continuous periodic polynomial at translated coordinates so the
// input generator is independent of the DFT used by phaseCorrelate.
static Mat phaseCorrelationPattern(int type, int firstX, int lastX, Point2d shift)
{
    const int size = 64;
    Mat horizontal(1, size, CV_64F), vertical(size, 1, CV_64F);
    for (int i = 0; i < size; ++i)
    {
        double x = 0, y = 1;
        for (int k = firstX; k <= lastX; ++k)
            x += std::cos(2 * CV_PI * k * (i - shift.x) / size);
        for (int k = 1; k < size / 2; ++k)
            y += std::cos(2 * CV_PI * k * (i - shift.y) / size);
        horizontal.at<double>(i) = x;
        vertical.at<double>(i) = y;
    }
    Mat image = vertical * horizontal;
    image.convertTo(image, type);
    return image;
}

TEST_P(Imgproc_PhaseCorrelatorTest_Refinement, signed_centroid_stays_local)
{
    const Point2d expected(0.49, 0.31);
    const Mat src = phaseCorrelationPattern(GetParam(), 11, 15, Point2d());
    const Mat dst = phaseCorrelationPattern(GetParam(), 11, 15, expected);
    const Point2d shift = phaseCorrelate(src, dst);
    // The sampled maximum is at zero displacement. Allow an integer fallback.
    EXPECT_LT(cv::norm(shift - expected), 0.75);
}

TEST_P(Imgproc_PhaseCorrelatorTest_Refinement, negative_weight_falls_back_to_peak)
{
    const Point2d expected(3.25, -2);
    const Mat src = phaseCorrelationPattern(GetParam(), 13, 17, Point2d());
    const Mat dst = phaseCorrelationPattern(GetParam(), 13, 17, expected);
    double response = 0;
    const Point2d shift = phaseCorrelate(src, dst, noArray(), &response);
    // The sampled shift is (3, -2). The signed centroid moves away from
    // the true shift by about 1.47 pixels, within the two-pixel radius.
    EXPECT_EQ(Point2d(3, -2), shift);
    EXPECT_NEAR(-0.0986, response, 1e-4);
}

TEST_P(Imgproc_PhaseCorrelatorTest_Refinement, weak_integer_shift)
{
    const int type = GetParam();
    const int size = 64;
    const Point2d expected(3, -2);
    Mat src(size, size, type);
    Mat left = src.colRange(0, size / 2);
    Mat right = src.colRange(size / 2, size);
    const double amplitude = type == CV_32F ? 1e-9 : 1e-11;
    RNG rng(9158);
    rng.fill(left, RNG::UNIFORM, -1., 1.);
    // Antisymmetry makes the DC and x-Nyquist terms exactly zero.
    left.convertTo(right, type, -1);
    Mat shifted;
    warpAffine(src, shifted, Matx23d(1, 0, expected.x, 0, 1, expected.y),
               src.size(), INTER_NEAREST, BORDER_WRAP);

    // The second gain exposes epsilon bias even inside the fallback radius.
    for (double gain : {amplitude, 32 * amplitude})
    {
        SCOPED_TRACE(gain);
        Mat first, second;
        src.convertTo(first, type, gain);
        shifted.convertTo(second, type, gain);
        double response = 0;
        const Point2d shift = phaseCorrelate(first, second, noArray(), &response);
        EXPECT_LT(cv::norm(shift - expected), 1e-3);
        EXPECT_GT(response, 0);
    }
}

TEST_P(Imgproc_PhaseCorrelatorTest_Refinement, ordinary_fractional_shift)
{
    const Point2d expected(5.35, -3.25);
    const Mat src = phaseCorrelationPattern(GetParam(), 0, 31, Point2d());
    const Mat dst = phaseCorrelationPattern(GetParam(), 0, 31, expected);
    double response = 0;
    const Point2d shift = phaseCorrelate(src, dst, noArray(), &response);
    EXPECT_LT(cv::norm(shift - expected), 0.4);
    EXPECT_GT(cv::norm(shift - Point2d(5, -3)), 0.05);
    EXPECT_GT(response, 0.5);
}

TEST_P(Imgproc_PhaseCorrelatorTest_Refinement, zero_signal_response)
{
    const Mat zero = Mat::zeros(64, 64, GetParam());
    double response = 1;
    const Point2d shift = phaseCorrelate(zero, zero, noArray(), &response);
    EXPECT_EQ(0, response);
    // The translation is indeterminate. Preserve the existing finite result.
    EXPECT_EQ(Point2d(32, 32), shift);
}

INSTANTIATE_TEST_CASE_P(Depth, Imgproc_PhaseCorrelatorTest_Refinement,
                        testing::Values(CV_32F, CV_64F));

TEST(Imgproc_PhaseCorrelatorTest, float32_overflow) {
    // load
    Mat im = imread(cvtest::TS::ptr()->get_data_path() + "shared/baboon.png", IMREAD_GRAYSCALE);
    ASSERT_EQ(im.type(), CV_8UC1);

    // convert to 32F, scale values as if original image was 16U
    constexpr auto u8Max = std::numeric_limits<std::uint8_t>::max();
    constexpr auto u16Max = std::numeric_limits<std::uint16_t>::max();
    im.convertTo(im, CV_32FC1, double(u16Max) / double(u8Max));

    // enlarge and create ROIs
    const auto w = im.cols * 5;
    const auto h = im.rows * 5;
    const auto roiW = (w * 2) / 3; // 50% overlap
    Mat imLarge;
    resize(im, imLarge, { w, h });
    const auto roiLeft = imLarge(Rect(0, 0, roiW, h));
    const auto roiRight = imLarge(Rect(w - roiW, 0, roiW, h));

    // correlate
    double response = 0.0;
    Point2d phaseShift = phaseCorrelate(roiLeft, roiRight, cv::noArray(), &response);
    ASSERT_TRUE(std::isnormal(phaseShift.x) || 0.0 == phaseShift.x);
    ASSERT_TRUE(std::isnormal(phaseShift.y) || 0.0 == phaseShift.y);
    ASSERT_TRUE(std::isnormal(response) || 0.0 == response);
    EXPECT_NEAR(std::abs(phaseShift.x), w / 3.0, 1.0);
    EXPECT_NEAR(std::abs(phaseShift.y), 0.0, 1.0);
}

////////////////////// DivSpectrums ////////////////////////
class CV_DivSpectrumsTest : public cvtest::ArrayTest
{
public:
    CV_DivSpectrumsTest();
protected:
    void run_func();
    void get_test_array_types_and_sizes( int, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    void prepare_to_validation( int test_case_idx );
    int flags;
};


CV_DivSpectrumsTest::CV_DivSpectrumsTest() : flags(0)
{
    // Allocate test matrices.
    test_array[INPUT].push_back(NULL);  // first input DFT as a CCS-packed array or complex matrix.
    test_array[INPUT].push_back(NULL);  // second input DFT as a CCS-packed array or complex matrix.
    test_array[OUTPUT].push_back(NULL);  // output DFT as a complex matrix.
    test_array[REF_OUTPUT].push_back(NULL);  // reference output DFT as a complex matrix.
    test_array[TEMP].push_back(NULL);  // first input DFT converted to a complex matrix.
    test_array[TEMP].push_back(NULL);  // second input DFT converted to a complex matrix.
    test_array[TEMP].push_back(NULL);  // output DFT as a CCV-packed array.
}

void CV_DivSpectrumsTest::get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    cvtest::ArrayTest::get_test_array_types_and_sizes(test_case_idx, sizes, types);
    RNG& rng = ts->get_rng();

    // Get the flag of the input.
    const int rand_int_flags = cvtest::randInt(rng);
    flags = rand_int_flags & (CV_DXT_MUL_CONJ | DFT_ROWS);

    // Get input type.
    const int rand_int_type = cvtest::randInt(rng);
    int type;

    if (rand_int_type % 4)
    {
        type = CV_32FC1;
    }
    else if (rand_int_type % 4 == 1)
    {
        type = CV_32FC2;
    }
    else if (rand_int_type % 4 == 2)
    {
        type = CV_64FC1;
    }
    else
    {
        type = CV_64FC2;
    }

    for( size_t i = 0; i < types.size(); i++ )
    {
        for( size_t j = 0; j < types[i].size(); j++ )
        {
            types[i][j] = type;
        }
    }

    // Inputs are CCS-packed arrays.  Prepare outputs and temporary inputs as complex matrices.
    if( type == CV_32FC1 || type == CV_64FC1 )
    {
        types[OUTPUT][0] += 8;
        types[REF_OUTPUT][0] += 8;
        types[TEMP][0] += 8;
        types[TEMP][1] += 8;
    }
}

/// Helper function to convert a ccs array of depth_t into a complex matrix.
template<typename depth_t>
static void convert_from_ccs_helper( const Mat& src0, const Mat& src1, Mat& dst )
{
    const int cn = src0.channels();
    int srcstep = cn;
    int dststep = 1;

    if( !dst.isContinuous() )
        dststep = (int)(dst.step/dst.elemSize());

    if( !src0.isContinuous() )
        srcstep = (int)(src0.step/src0.elemSize1());

    Complex<depth_t> *dst_data = dst.ptr<Complex<depth_t> >();
    const depth_t* src0_data = src0.ptr<depth_t>();
    const depth_t* src1_data = src1.ptr<depth_t>();
    dst_data->re = src0_data[0];
    dst_data->im = 0;
    const int n = dst.cols + dst.rows - 1;
    const int n2 = (n+1) >> 1;

    if( (n & 1) == 0 )
    {
        dst_data[n2*dststep].re = src0_data[(cn == 1 ? n-1 : n2)*srcstep];
        dst_data[n2*dststep].im = 0;
    }

    int delta0 = srcstep;
    int delta1 = delta0 + (cn == 1 ? srcstep : 1);

    if( cn == 1 )
        srcstep *= 2;

    for( int i = 1; i < n2; i++, delta0 += srcstep, delta1 += srcstep )
    {
        depth_t t0 = src0_data[delta0];
        depth_t t1 = src0_data[delta1];

        dst_data[i*dststep].re = t0;
        dst_data[i*dststep].im = t1;

        t0 = src1_data[delta0];
        t1 = -src1_data[delta1];

        dst_data[(n-i)*dststep].re = t0;
        dst_data[(n-i)*dststep].im = t1;
    }
}

/// Helper function to convert a ccs array into a complex matrix.
static void convert_from_ccs( const Mat& src0, const Mat& src1, Mat& dst, const int flags )
{
    if( dst.rows > 1 && (dst.cols > 1 || (flags & DFT_ROWS)) )
    {
        const int count = dst.rows;
        const int len = dst.cols;
        const bool is2d = (flags & DFT_ROWS) == 0;
        for( int i = 0; i < count; i++ )
        {
            const int j = !is2d || i == 0 ? i : count - i;
            const Mat& src0row = src0.row(i);
            const Mat& src1row = src1.row(j);
            Mat dstrow = dst.row(i);
            convert_from_ccs( src0row, src1row, dstrow, 0 );
        }

        if( is2d )
        {
            const Mat& src0row = src0.col(0);
            Mat dstrow = dst.col(0);
            convert_from_ccs( src0row, src0row, dstrow, 0 );

            if( (len & 1) == 0 )
            {
                const Mat& src0row_even = src0.col(src0.cols - 1);
                Mat dstrow_even = dst.col(len/2);
                convert_from_ccs( src0row_even, src0row_even, dstrow_even, 0 );
            }
        }
    }
    else
    {
        if( dst.depth() == CV_32F )
        {
            convert_from_ccs_helper<float>( src0, src1, dst );
        }
        else
        {
            convert_from_ccs_helper<double>( src0, src1, dst );
        }
    }
}

/// Helper function to compute complex number (nu_re + nu_im * i) / (de_re + de_im * i).
static std::pair<double, double> divide_complex_numbers( const double nu_re, const double nu_im,
                                                         const double de_re, const double de_im,
                                                         const bool conj_de )
{
    if ( conj_de )
    {
        return divide_complex_numbers( nu_re, nu_im, de_re, -de_im, false /* conj_de */ );
    }

    const double result_de = de_re * de_re + de_im * de_im + DBL_EPSILON;
    const double result_re = nu_re * de_re + nu_im * de_im;
    const double result_im = nu_re * (-de_im) + nu_im * de_re;
    return std::pair<double, double>(result_re / result_de, result_im / result_de);
}

/// Helper function to divide a DFT in src1 by a DFT in src2 with depths depth_t.  The DFTs are
/// complex matrices.
template <typename depth_t>
static void div_complex_helper( const Mat& src1, const Mat& src2, Mat& dst, int flags )
{
    CV_Assert( src1.size == src2.size && src1.type() == src2.type() );
    dst.create( src1.rows, src1.cols, src1.type() );
    const int cn = src1.channels();
    int cols = src1.cols * cn;

    for( int i = 0; i < dst.rows; i++ )
    {
        const depth_t *src1_data = src1.ptr<depth_t>(i);
        const depth_t *src2_data = src2.ptr<depth_t>(i);
        depth_t *dst_data = dst.ptr<depth_t>(i);
        for( int j = 0; j < cols; j += 2 )
        {
            std::pair<double, double> result =
                    divide_complex_numbers( src1_data[j], src1_data[j + 1],
                                            src2_data[j], src2_data[j + 1],
                                            (flags & CV_DXT_MUL_CONJ) != 0 );
            dst_data[j] = (depth_t)result.first;
            dst_data[j + 1] = (depth_t)result.second;
        }
    }
}

/// Helper function to divide a DFT in src1 by a DFT in src2.  The DFTs are complex matrices.
static void div_complex( const Mat& src1, const Mat& src2, Mat& dst, const int flags )
{
    const int type = src1.type();
    CV_Assert( type == CV_32FC2 || type == CV_64FC2 );

    if ( src1.depth() == CV_32F )
    {
        return div_complex_helper<float>( src1, src2, dst, flags );
    }
    else
    {
        return div_complex_helper<double>( src1, src2, dst, flags );
    }
}

void CV_DivSpectrumsTest::prepare_to_validation( int /* test_case_idx */ )
{
    Mat &src1 = test_mat[INPUT][0];
    Mat &src2 = test_mat[INPUT][1];
    Mat &ref_dst = test_mat[REF_OUTPUT][0];
    const int cn = src1.channels();
    // Inputs are CCS-packed arrays.  Convert them to complex matrices and get the expected output
    // as a complex matrix.
    if( cn == 1 )
    {
        Mat &converted_src1 = test_mat[TEMP][0];
        Mat &converted_src2 = test_mat[TEMP][1];
        convert_from_ccs( src1, src1, converted_src1, flags );
        convert_from_ccs( src2, src2, converted_src2, flags );
        div_complex( converted_src1, converted_src2, ref_dst, flags );
    }
    // Inputs are complex matrices.  Get the expected output as a complex matrix.
    else
    {
        div_complex( src1, src2, ref_dst, flags );
    }
}

void CV_DivSpectrumsTest::run_func()
{
    const Mat &src1 = test_mat[INPUT][0];
    const Mat &src2 = test_mat[INPUT][1];
    const int cn = src1.channels();

    // Inputs are CCS-packed arrays.  Get the output as a CCS-packed array and convert it to a
    // complex matrix.
    if ( cn == 1 )
    {
        Mat &dst = test_mat[TEMP][2];
        cv::divSpectrums( src1, src2, dst, flags, (flags & CV_DXT_MUL_CONJ) != 0 );
        Mat &converted_dst = test_mat[OUTPUT][0];
        convert_from_ccs( dst, dst, converted_dst, flags );
    }
    // Inputs are complex matrices.  Get the output as a complex matrix.
    else
    {
        Mat &dst = test_mat[OUTPUT][0];
        cv::divSpectrums( src1, src2, dst, flags, (flags & CV_DXT_MUL_CONJ) != 0 );
    }
}

TEST(Imgproc_DivSpectrums, accuracy) { CV_DivSpectrumsTest test; test.safe_run(); }

TEST(Imgproc_DivSpectrums, empty_input)
{
    const Mat spec = Mat::ones(4, 4, CV_32FC1);
    Mat dst(2, 2, CV_32FC1);

    // both inputs empty: no work, empty destination
    ASSERT_NO_THROW(divSpectrums(Mat(), Mat(), dst, 0));
    EXPECT_TRUE(dst.empty());
    dst.create(2, 2, CV_32FC1);
    ASSERT_NO_THROW(divSpectrums(Mat(0, 4, CV_32F), Mat(0, 4, CV_32F), dst, 0));
    EXPECT_TRUE(dst.empty());
    dst.create(2, 2, CV_32FC1);
    ASSERT_NO_THROW(divSpectrums(Mat(4, 0, CV_32F), Mat(4, 0, CV_32F), dst, DFT_ROWS));
    EXPECT_TRUE(dst.empty());

    // only one input empty: size mismatch
    EXPECT_THROW(divSpectrums(Mat(), spec, dst, 0), cv::Exception);
    EXPECT_THROW(divSpectrums(spec, Mat(), dst, 0), cv::Exception);
}

}} // namespace
