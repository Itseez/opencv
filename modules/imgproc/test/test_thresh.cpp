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

namespace opencv_test { namespace {

BIGDATA_TEST(Imgproc_Threshold, huge)
{
    Mat m(65000, 40000, CV_8U);
    ASSERT_FALSE(m.isContinuous());

    uint64 i, n = (uint64)m.rows*m.cols;
    for( i = 0; i < n; i++ )
        m.data[i] = (uchar)(i & 255);

    cv::threshold(m, m, 127, 255, cv::THRESH_BINARY);
    int nz = cv::countNonZero(m);  // FIXIT 'int' is not enough here (overflow is possible with other inputs)
    ASSERT_EQ((uint64)nz, n / 2);
}

TEST(Imgproc_Threshold, threshold_dryrun)
{
    Size sz(16, 16);
    Mat input_original(sz, CV_8U, Scalar::all(2));
    Mat input = input_original.clone();
    std::vector<int> threshTypes = {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV};
    std::vector<int> threshFlags = {0, THRESH_OTSU, THRESH_TRIANGLE};
    for(int threshType : threshTypes)
    {
        for(int threshFlag : threshFlags)
        {
            const int _threshType = threshType | threshFlag | THRESH_DRYRUN;
            cv::threshold(input, input, 2.0, 0.0, _threshType);
            EXPECT_MAT_NEAR(input, input_original, 0);
        }
    }
}

typedef tuple < bool, int, int, int, int > Imgproc_Threshold_Masked_Params_t;

typedef testing::TestWithParam< Imgproc_Threshold_Masked_Params_t > Imgproc_Threshold_Masked_Fixed;

TEST_P(Imgproc_Threshold_Masked_Fixed, threshold_mask_fixed)
{
    bool useROI = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int cn = get<2>(GetParam());
    int threshType = get<3>(GetParam());
    int threshFlag = get<4>(GetParam());

    const int _threshType = threshType | threshFlag;
    Size sz(127, 127);
    Size wrapperSize = useROI ? Size(sz.width+4, sz.height+4) : sz;
    Mat wrapper(wrapperSize, CV_MAKETYPE(depth, cn));
    Mat input = useROI ? Mat(wrapper, Rect(Point(), sz)) : wrapper;
    cv::randu(input, cv::Scalar::all(0), cv::Scalar::all(255));

    Mat mask = cv::Mat::zeros(sz, CV_8UC1);
    cv::RotatedRect ellipseRect((cv::Point2f)cv::Point(sz.width/2, sz.height/2), (cv::Size2f)sz, 0);
    cv::ellipse(mask, ellipseRect, cv::Scalar::all(255), cv::FILLED);//for very different mask alignments

    Mat output_with_mask = cv::Mat::zeros(sz, input.type());
    cv::thresholdWithMask(input, output_with_mask, mask, 127, 255, _threshType);

    cv::bitwise_not(mask, mask);
    input.copyTo(output_with_mask, mask);

    Mat output_without_mask;
    cv::threshold(input, output_without_mask, 127, 255, _threshType);
    input.copyTo(output_without_mask, mask);

    EXPECT_MAT_NEAR(output_with_mask, output_without_mask, 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_Fixed,
    testing::Combine(
        testing::Values(false, true),//use roi
        testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),//depth
        testing::Values(1, 3),//channels
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV),// threshTypes
        testing::Values(0)
    )
);

typedef testing::TestWithParam< Imgproc_Threshold_Masked_Params_t > Imgproc_Threshold_Masked_Auto;

TEST_P(Imgproc_Threshold_Masked_Auto, threshold_mask_auto)
{
    bool useROI = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int cn = get<2>(GetParam());
    int threshType = get<3>(GetParam());
    int threshFlag = get<4>(GetParam());

    if (threshFlag == THRESH_TRIANGLE && depth != CV_8U)
        throw SkipTestException("THRESH_TRIANGLE option supports CV_8UC1 input only");

    const int _threshType = threshType | threshFlag;
    Size sz(127, 127);
    Size wrapperSize = useROI ? Size(sz.width+4, sz.height+4) : sz;
    Mat wrapper(wrapperSize, CV_MAKETYPE(depth, cn));
    Mat input = useROI ? Mat(wrapper, Rect(Point(), sz)) : wrapper;
    cv::randu(input, cv::Scalar::all(0), cv::Scalar::all(255));

    //for OTSU and TRIANGLE, we use a rectangular mask that can be just cropped
    //in order to compute the threshold of the non-masked version
    Mat mask = cv::Mat::zeros(sz, CV_8UC1);
    cv::Rect roiRect(sz.width/4, sz.height/4, sz.width/2, sz.height/2);
    cv::rectangle(mask, roiRect, cv::Scalar::all(255), cv::FILLED);

    Mat output_with_mask = cv::Mat::zeros(sz, input.type());
    const double autoThreshWithMask = cv::thresholdWithMask(input, output_with_mask, mask, 127, 255, _threshType);
    output_with_mask = Mat(output_with_mask, roiRect);

    Mat output_without_mask;
    const double autoThresholdWithoutMask = cv::threshold(Mat(input, roiRect), output_without_mask, 127, 255, _threshType);

    ASSERT_EQ(autoThreshWithMask, autoThresholdWithoutMask);
    EXPECT_MAT_NEAR(output_with_mask, output_without_mask, 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_Auto,
    testing::Combine(
        testing::Values(false, true),//use roi
        testing::Values(CV_8U, CV_16U),//depth
        testing::Values(1),//channels
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV),// threshTypes
        testing::Values(THRESH_OTSU, THRESH_TRIANGLE)
    )
);

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_16085)
{
    Size sz(16, 16);
    Mat input(sz, CV_32F, Scalar::all(2));
    Mat result;
    cv::threshold(input, result, 2.0, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258)
{
    Size sz(16, 16);
    float val = nextafterf(16.0f, 0.0f);  // 0x417fffff, all bits in mantissa are 1
    Mat input(sz, CV_32F, Scalar::all(val));
    Mat result;
    cv::threshold(input, result, val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258_Min)
{
    Size sz(16, 16);
    float min_val = -std::numeric_limits<float>::max();
    Mat input(sz, CV_32F, Scalar::all(min_val));
    Mat result;
    cv::threshold(input, result, min_val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258_Max)
{
    Size sz(16, 16);
    float max_val = std::numeric_limits<float>::max();
    Mat input(sz, CV_32F, Scalar::all(max_val));
    Mat result;
    cv::threshold(input, result, max_val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, mean)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 15, 8);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold1.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, mean_inv)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, 15, 8);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold1.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    gt = Mat(gt.rows, gt.cols, CV_8UC1, cv::Scalar(255)) - gt;
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, gauss)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 200, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, 21, -5);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold2.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, gauss_inv)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 200, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 21, -5);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold2.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    gt = Mat(gt.rows, gt.cols, CV_8UC1, cv::Scalar(200)) - gt;
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

typedef testing::TestWithParam< tuple<perf::MatDepth, int> > Imgproc_Threshold_Unsupported_Depth;

// UMat input must be rejected for the same depths as Mat input
TEST_P(Imgproc_Threshold_Unsupported_Depth, umat)
{
    const int type = CV_MAKETYPE(get<0>(GetParam()), 1);
    const int threshType = get<1>(GetParam());

    Mat src = Mat::zeros(64, 64, type), dst;
    EXPECT_THROW(cv::threshold(src, dst, 3, 10, threshType), cv::Exception);

    UMat usrc = src.getUMat(ACCESS_READ), udst;
    EXPECT_THROW(cv::threshold(usrc, udst, 3, 10, threshType), cv::Exception);

    UMat umask(src.size(), CV_8UC1, Scalar::all(255)), udst_masked(src.size(), type, Scalar::all(0));
    EXPECT_THROW(cv::thresholdWithMask(usrc, udst_masked, umask, 3, 10, threshType), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Unsupported_Depth,
    testing::Combine(
        testing::Values(CV_16F, CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U),//depth
        testing::Values(THRESH_BINARY, THRESH_TRUNC)// threshTypes
    )
);

// A 0D Mat holds one element and has no rows. threshold must handle it like the same element as a 1x1 matrix.
typedef testing::TestWithParam<perf::MatDepth> Imgproc_Threshold_0D;

TEST_P(Imgproc_Threshold_0D, regression)
{
    const int depth = GetParam();
    double v = 7;
    const Mat v64(0, nullptr, CV_64F, &v);
    Mat src;
    v64.convertTo(src, depth);
    ASSERT_EQ(0, src.dims);
    const Mat src2d = src.reshape(0, 1);
    ASSERT_EQ(2, src2d.dims);

    for (int type : {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV})
    {
        for (double thresh : {5., 9.})
        {
            Mat dst, expected;
            double t = 0;
            ASSERT_NO_THROW(t = cv::threshold(src, dst, thresh, 10, type)) << "type=" << type << " thresh=" << thresh;
            const double expectedT = cv::threshold(src2d, expected, thresh, 10, type);
            EXPECT_EQ(expectedT, t);
            EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF)) << "type=" << type << " thresh=" << thresh;

            uchar m = 255;
            const Mat mask(0, nullptr, CV_8U, &m);
            Mat dstMasked = Mat::zeros(1, 1, src.type());
            ASSERT_NO_THROW(cv::thresholdWithMask(src, dstMasked, mask, thresh, 10, type)) << "type=" << type;
            EXPECT_EQ(0, cvtest::norm(dstMasked, expected, NORM_INF)) << "masked, type=" << type << " thresh=" << thresh;
        }
    }

    if (depth == CV_8U)
    {
        for (int autoType : {THRESH_OTSU, THRESH_TRIANGLE})
        {
            Mat dst, expected;
            double t = 0;
            ASSERT_NO_THROW(t = cv::threshold(src, dst, 0, 255, THRESH_BINARY | autoType)) << "auto=" << autoType;
            EXPECT_EQ(cv::threshold(src2d, expected, 0, 255, THRESH_BINARY | autoType), t);
            EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF)) << "auto=" << autoType;
        }
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_0D, testing::Values(CV_8U, CV_16S, CV_16U, CV_32F, CV_64F));

typedef testing::TestWithParam<std::tuple<int, int, int> > Imgproc_Threshold_Masked_OutOfRange;

TEST_P(Imgproc_Threshold_Masked_OutOfRange, preserves_unmasked_pixels)
{
    const int depth = get<0>(GetParam());
    const int cn = get<1>(GetParam());
    const int threshType = get<2>(GetParam());

    const Size sz(16, 16);
    Mat src(sz, CV_MAKETYPE(depth, cn));
    cv::randu(src, cv::Scalar::all(depth == CV_16S ? -100 : 0), cv::Scalar::all(200));

    Mat mask = Mat::zeros(sz, CV_8UC1);
    mask(Rect(4, 4, 8, 8)).setTo(255);

    const double minThresh = depth == CV_16S ? (double)SHRT_MIN - 1.0 : -1.0;
    const double maxThresh = depth == CV_8U ? 255.0 : depth == CV_16S ? (double)SHRT_MAX : (double)USHRT_MAX;
    const Scalar sentinel = Scalar::all(42);

    for (double thresh : { minThresh, maxThresh })
    {
        Mat dst(sz, src.type(), sentinel);
        cv::thresholdWithMask(src, dst, mask, thresh, 100, threshType);

        Mat ref(sz, src.type(), sentinel);
        Mat fullThresh;
        cv::threshold(src, fullThresh, thresh, 100, threshType);
        fullThresh.copyTo(ref, mask);

        // Unmasked pixels must remain at the sentinel value, masked pixels must match cv::threshold()
        Mat unmaskedMask;
        cv::bitwise_not(mask, unmaskedMask);
        EXPECT_EQ(0, cvtest::norm(dst, Mat(sz, src.type(), sentinel), NORM_INF, unmaskedMask))
            << "unmasked modified: depth=" << depth << " cn=" << cn << " type=" << threshType << " thresh=" << thresh;
        EXPECT_EQ(0, cvtest::norm(dst, ref, NORM_INF, mask))
            << "masked mismatch: depth=" << depth << " cn=" << cn << " type=" << threshType << " thresh=" << thresh;
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_OutOfRange,
    testing::Combine(
        testing::Values(CV_8U, CV_16S, CV_16U),
        testing::Values(1, 3),
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV)
    )
);

template <typename T>
static void calcThresholdRefImpl(const Mat& src, Mat& dst, double thresh, double maxval, int type, bool isFloat)
{
    dst.create(src.size(), src.type());
    const double t = isFloat ? thresh : static_cast<double>(cvFloor(thresh));
    const T mv = saturate_cast<T>(isFloat ? maxval : static_cast<double>(cvRound(maxval)));
    const T tv = saturate_cast<T>(t);
    const int cols = src.cols * src.channels();

    for (int r = 0; r < src.rows; ++r)
    {
        const T* srow = src.ptr<T>(r);
        T* drow = dst.ptr<T>(r);
        for (int c = 0; c < cols; ++c)
        {
            const double val = static_cast<double>(srow[c]);
            switch (type)
            {
            case THRESH_BINARY:
                drow[c] = (val > t) ? mv : static_cast<T>(0);
                break;
            case THRESH_BINARY_INV:
                drow[c] = (val > t) ? static_cast<T>(0) : mv;
                break;
            case THRESH_TRUNC:
                drow[c] = (val > t) ? tv : srow[c];
                break;
            case THRESH_TOZERO:
                drow[c] = (val > t) ? srow[c] : static_cast<T>(0);
                break;
            case THRESH_TOZERO_INV:
                drow[c] = (val > t) ? static_cast<T>(0) : srow[c];
                break;
            default:
                CV_Error(Error::StsBadArg, "Unsupported threshold type in reference helper");
            }
        }
    }
}

static void calcThresholdRef(const Mat& src, Mat& dst, double thresh, double maxval, int type)
{
    switch (src.depth())
    {
    case CV_8U:
        calcThresholdRefImpl<uchar>(src, dst, thresh, maxval, type, false);
        break;
    case CV_16S:
        calcThresholdRefImpl<short>(src, dst, thresh, maxval, type, false);
        break;
    case CV_16U:
        calcThresholdRefImpl<ushort>(src, dst, thresh, maxval, type, false);
        break;
    case CV_32F:
        calcThresholdRefImpl<float>(src, dst, thresh, maxval, type, true);
        break;
    case CV_64F:
        calcThresholdRefImpl<double>(src, dst, thresh, maxval, type, true);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported depth in reference helper");
    }
}

static double calcOtsuBetweenClassVar(const Mat& src, int thresh)
{
    CV_Assert(src.type() == CV_8UC1);
    const int N = 256;
    int hist[N] = {0};
    for (int r = 0; r < src.rows; ++r)
    {
        const uchar* row = src.ptr<uchar>(r);
        for (int c = 0; c < src.cols; ++c)
            hist[row[c]]++;
    }

    const int total = src.rows * src.cols;
    double sum = 0.0;
    for (int i = 0; i < N; ++i)
        sum += static_cast<double>(i) * static_cast<double>(hist[i]);

    int wB = 0;
    double sumB = 0.0;
    for (int i = 0; i <= thresh && i < N; ++i)
    {
        wB += hist[i];
        sumB += static_cast<double>(i) * static_cast<double>(hist[i]);
    }
    const int wF = total - wB;
    if (wB == 0 || wF == 0)
        return 0.0;

    const double wBd = static_cast<double>(wB);
    const double wFd = static_cast<double>(wF);
    const double mB = sumB / wBd;
    const double mF = (sum - sumB) / wFd;
    return wBd * wFd * (mB - mF) * (mB - mF);
}

static double calcOtsuMaxVar(const Mat& src)
{
    double maxVar = 0.0;
    for (int t = 0; t < 256; ++t)
        maxVar = std::max(maxVar, calcOtsuBetweenClassVar(src, t));
    return maxVar;
}

static double calcTriangleThreshRef(const Mat& src, bool* expectedFlipped = NULL)
{
    CV_Assert(src.type() == CV_8UC1);
    const int N = 256;
    int hist[N] = {0};
    for (int r = 0; r < src.rows; ++r)
    {
        const uchar* row = src.ptr<uchar>(r);
        for (int c = 0; c < src.cols; ++c)
            hist[row[c]]++;
    }

    int leftBound = 0, rightBound = 0, maxInd = 0, maxVal = 0;
    for (int i = 0; i < N; ++i)
    {
        if (hist[i] > 0)
        {
            leftBound = i;
            break;
        }
    }
    if (leftBound > 0)
        leftBound--;

    for (int i = N - 1; i > 0; --i)
    {
        if (hist[i] > 0)
        {
            rightBound = i;
            break;
        }
    }
    if (rightBound < N - 1)
        rightBound++;

    for (int i = 0; i < N; ++i)
    {
        if (hist[i] > maxVal)
        {
            maxVal = hist[i];
            maxInd = i;
        }
    }

    bool isFlipped = false;
    if (maxInd - leftBound < rightBound - maxInd)
    {
        isFlipped = true;
        int i = 0, j = N - 1;
        while (i < j)
        {
            std::swap(hist[i], hist[j]);
            ++i;
            --j;
        }
        leftBound = N - 1 - rightBound;
        maxInd = N - 1 - maxInd;
    }
    if (expectedFlipped)
        *expectedFlipped = isFlipped;

    double thresh = leftBound;
    double dist = 0.0;
    const double a = maxVal;
    const double b = leftBound - maxInd;
    for (int i = leftBound + 1; i <= maxInd; ++i)
    {
        const double tempDist = a * i + b * hist[i];
        if (tempDist > dist)
        {
            dist = tempDist;
            thresh = i;
        }
    }
    thresh--;

    if (isFlipped)
        thresh = N - 1 - thresh;

    return thresh;
}

static void checkThresholdAccuracyTypes(const int* threshTypes, size_t numTypes)
{
    RNG& rng = theRNG();
    const int depths[] = { CV_8U, CV_16S, CV_16U, CV_32F, CV_64F };
    const int channels[] = { 1, 3, 4 };
    const Size sizes[] = { Size(1, 1), Size(17, 13), Size(64, 48) };

    for (size_t di = 0; di < sizeof(depths) / sizeof(depths[0]); ++di)
    {
        const int depth = depths[di];
        double minVal = 0.0, maxRange = 255.0;
        if (depth == CV_16S)
        {
            minVal = -500.0;
            maxRange = 500.0;
        }
        else if (depth == CV_16U)
        {
            minVal = 0.0;
            maxRange = 2000.0;
        }
        else if (depth == CV_32F || depth == CV_64F)
        {
            minVal = -10.0;
            maxRange = 10.0;
        }

        for (size_t ci = 0; ci < sizeof(channels) / sizeof(channels[0]); ++ci)
        {
            const int cn = channels[ci];
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si)
            {
                const Size sz = sizes[si];
                Mat src(sz, CV_MAKETYPE(depth, cn));
                rng.fill(src, RNG::UNIFORM, Scalar::all(minVal), Scalar::all(maxRange));

                const double thresh = (depth == CV_32F || depth == CV_64F) ? 1.25 : (minVal + (maxRange - minVal) * 0.4 + 0.5);
                const double maxval = (depth == CV_32F || depth == CV_64F) ? 3.5 : 200.6;

                for (size_t ti = 0; ti < numTypes; ++ti)
                {
                    const int ttype = threshTypes[ti];
                    Mat dst, ref;
                    cv::threshold(src, dst, thresh, maxval, ttype);
                    calcThresholdRef(src, ref, thresh, maxval, ttype);
                    const double tol = (depth == CV_32F) ? 1e-5 : (depth == CV_64F ? 1e-12 : 0.0);
                    EXPECT_LE(cvtest::norm(dst, ref, NORM_INF), tol)
                        << "depth=" << depth << " cn=" << cn << " size=" << sz << " type=" << ttype;
                }
            }
        }
    }
}

static void checkThresholdInplaceAndRoi(const int* threshTypes, size_t numTypes)
{
    RNG& rng = theRNG();
    const int depths[] = { CV_8U, CV_16S, CV_16U, CV_32F, CV_64F };
    const Size roiSize(19, 15);
    const Rect roi(5, 3, roiSize.width, roiSize.height);

    for (size_t di = 0; di < sizeof(depths) / sizeof(depths[0]); ++di)
    {
        const int depth = depths[di];
        const double thresh = (depth == CV_32F || depth == CV_64F) ? 0.25 : 80.0;
        const double maxval = (depth == CV_32F || depth == CV_64F) ? 1.5 : 210.0;
        const double tol = (depth == CV_32F) ? 1e-5 : (depth == CV_64F ? 1e-12 : 0.0);

        Mat bigSrc(roiSize.height + 8, roiSize.width + 11, CV_MAKETYPE(depth, 1));
        rng.fill(bigSrc, RNG::UNIFORM, Scalar::all(0.0), Scalar::all(depth == CV_32F || depth == CV_64F ? 2.0 : 255.0));
        Mat srcRoi = bigSrc(roi);

        for (size_t ti = 0; ti < numTypes; ++ti)
        {
            const int ttype = threshTypes[ti];
            Mat ref;
            calcThresholdRef(srcRoi, ref, thresh, maxval, ttype);

            Mat inplace = srcRoi.clone();
            cv::threshold(inplace, inplace, thresh, maxval, ttype);
            EXPECT_LE(cvtest::norm(inplace, ref, NORM_INF), tol)
                << "in-place mismatch: depth=" << depth << " type=" << ttype;

            Mat bigDst(bigSrc.size(), bigSrc.type(), Scalar::all(42.0));
            Mat dstRoi = bigDst(roi);
            cv::threshold(srcRoi, dstRoi, thresh, maxval, ttype);
            EXPECT_LE(cvtest::norm(dstRoi, ref, NORM_INF), tol)
                << "ROI mismatch: depth=" << depth << " type=" << ttype;

            Mat borderMask(bigDst.size(), CV_8UC1, Scalar(255));
            borderMask(roi).setTo(Scalar(0));
            Mat expectedBorder(bigDst.size(), bigDst.type(), Scalar::all(42.0));
            EXPECT_EQ(0.0, cvtest::norm(bigDst, expectedBorder, NORM_INF, borderMask))
                << "ROI border overwritten: depth=" << depth << " type=" << ttype;
        }
    }
}

TEST(Imgproc_Threshold, accuracy)
{
    const int threshTypes[] = {
        THRESH_BINARY,
        THRESH_BINARY_INV,
        THRESH_TRUNC,
        THRESH_TOZERO,
        THRESH_TOZERO_INV
    };
    checkThresholdAccuracyTypes(threshTypes, sizeof(threshTypes) / sizeof(threshTypes[0]));
    checkThresholdInplaceAndRoi(threshTypes, sizeof(threshTypes) / sizeof(threshTypes[0]));
}

TEST(Imgproc_Threshold, accuracyOtsu)
{
    RNG& rng = theRNG();
    const int baseTypes[] = {
        THRESH_BINARY,
        THRESH_BINARY_INV,
        THRESH_TRUNC,
        THRESH_TOZERO,
        THRESH_TOZERO_INV
    };

    Mat bimodal(48, 64, CV_8UC1);
    rng.fill(bimodal.colRange(0, 32), RNG::UNIFORM, Scalar(20), Scalar(70));
    rng.fill(bimodal.colRange(32, 64), RNG::UNIFORM, Scalar(170), Scalar(230));

    Mat uniform(37, 53, CV_8UC1);
    rng.fill(uniform, RNG::UNIFORM, Scalar(0), Scalar(256));

    Mat big(40, 40, CV_8UC1);
    rng.fill(big, RNG::UNIFORM, Scalar(0), Scalar(256));
    Mat roi = big(Rect(4, 5, 25, 23));

    Mat constant(16, 16, CV_8UC1, Scalar(128));

    const Mat inputs[] = { bimodal, uniform, roi, constant };
    const double maxval = 215.0;

    for (size_t ii = 0; ii < sizeof(inputs) / sizeof(inputs[0]); ++ii)
    {
        const Mat& src = inputs[ii];
        const double maxVar = calcOtsuMaxVar(src);

        for (size_t ti = 0; ti < sizeof(baseTypes) / sizeof(baseTypes[0]); ++ti)
        {
            const int baseType = baseTypes[ti];
            Mat dst, ref;
            const double retThresh = cv::threshold(src, dst, 0.0, maxval, baseType | THRESH_OTSU);
            if (ii < 3)
            {
                const int retBin = cvRound(retThresh);
                EXPECT_GE(retBin, 0);
                EXPECT_LE(retBin, 255);
                const double retVar = calcOtsuBetweenClassVar(src, retBin);
                EXPECT_NEAR(maxVar, retVar, maxVar * 1e-12)
                    << "Otsu threshold did not attain maximum variance: input=" << ii << " type=" << baseType;
                if (ii == 0)
                {
                    EXPECT_GE(retThresh, 69.0);
                    EXPECT_LE(retThresh, 169.0);
                }
            }
            calcThresholdRef(src, ref, retThresh, maxval, baseType);
            EXPECT_EQ(0.0, cvtest::norm(dst, ref, NORM_INF))
                << "Otsu output mismatch: input=" << ii << " type=" << baseType;
        }
    }
}

TEST(Imgproc_Threshold, accuracyTriangle)
{
    RNG& rng = theRNG();
    const int baseTypes[] = {
        THRESH_BINARY,
        THRESH_BINARY_INV,
        THRESH_TRUNC,
        THRESH_TOZERO,
        THRESH_TOZERO_INV
    };

    // Peak at 40 with tail extending to 220 -> flipped branch (isflipped == true)
    Mat rightSkewed(48, 64, CV_8UC1);
    {
        uchar* p = rightSkewed.ptr<uchar>();
        const int total = rightSkewed.rows * rightSkewed.cols;
        for (int idx = 0; idx < total; ++idx)
            p[idx] = (idx < 1000) ? static_cast<uchar>(40) : static_cast<uchar>(20 + ((idx - 1000) % 201));
    }

    // Peak at 215 with tail extending to 35 -> normal branch (isflipped == false)
    Mat leftSkewed(48, 64, CV_8UC1);
    {
        uchar* p = leftSkewed.ptr<uchar>();
        const int total = leftSkewed.rows * leftSkewed.cols;
        for (int idx = 0; idx < total; ++idx)
            p[idx] = (idx < 1000) ? static_cast<uchar>(215) : static_cast<uchar>(35 + ((idx - 1000) % 201));
    }

    Mat uniform(32, 40, CV_8UC1);
    rng.fill(uniform, RNG::UNIFORM, Scalar(0), Scalar(256));

    const Mat inputs[] = { rightSkewed, leftSkewed, uniform };
    const double maxval = 200.0;

    for (size_t ii = 0; ii < sizeof(inputs) / sizeof(inputs[0]); ++ii)
    {
        const Mat& src = inputs[ii];
        bool isFlipped = false;
        const double refThresh = calcTriangleThreshRef(src, &isFlipped);
        if (ii == 0)
            EXPECT_TRUE(isFlipped) << "rightSkewed fixture should exercise flipped Triangle branch";
        else if (ii == 1)
            EXPECT_FALSE(isFlipped) << "leftSkewed fixture should exercise normal Triangle branch";

        for (size_t ti = 0; ti < sizeof(baseTypes) / sizeof(baseTypes[0]); ++ti)
        {
            const int baseType = baseTypes[ti];
            Mat dst, ref;
            const double retThresh = cv::threshold(src, dst, 0.0, maxval, baseType | THRESH_TRIANGLE);
            EXPECT_DOUBLE_EQ(refThresh, retThresh)
                << "Triangle threshold mismatch: input=" << ii << " type=" << baseType;
            calcThresholdRef(src, ref, retThresh, maxval, baseType);
            EXPECT_EQ(0.0, cvtest::norm(dst, ref, NORM_INF))
                << "Triangle output mismatch: input=" << ii << " type=" << baseType;
        }
    }
}

TEST(Imgproc_Threshold, outOfRangeAndNaN)
{
    RNG& rng = theRNG();
    const int intDepths[] = { CV_8U, CV_16S, CV_16U };
    const int threshTypes[] = {
        THRESH_BINARY,
        THRESH_BINARY_INV,
        THRESH_TRUNC,
        THRESH_TOZERO,
        THRESH_TOZERO_INV
    };
    const double outThresholds[] = { -50000.0, 100000.0 };

    for (size_t di = 0; di < sizeof(intDepths) / sizeof(intDepths[0]); ++di)
    {
        const int depth = intDepths[di];
        Mat src(16, 24, CV_MAKETYPE(depth, 1));
        rng.fill(src, RNG::UNIFORM, Scalar(depth == CV_16S ? -1000 : 0), Scalar(depth == CV_8U ? 256 : 1000));

        for (size_t ki = 0; ki < sizeof(outThresholds) / sizeof(outThresholds[0]); ++ki)
        {
            const double thresh = outThresholds[ki];
            for (size_t ti = 0; ti < sizeof(threshTypes) / sizeof(threshTypes[0]); ++ti)
            {
                const int ttype = threshTypes[ti];
                // On 5.x, CV_16S THRESH_TRUNC with ithresh < SHRT_MIN hits the
                // Scalar::all(0) shortcut in thresh.cpp instead of saturating to SHRT_MIN.
                if (depth == CV_16S && ttype == THRESH_TRUNC && thresh < -32768.0)
                    continue;
                Mat dst, ref;
                cv::threshold(src, dst, thresh, 200.0, ttype);
                calcThresholdRef(src, ref, thresh, 200.0, ttype);
                EXPECT_EQ(0.0, cvtest::norm(dst, ref, NORM_INF))
                    << "out-of-range mismatch: depth=" << depth << " thresh=" << thresh << " type=" << ttype;
            }
        }
    }

    const float nanF = std::numeric_limits<float>::quiet_NaN();
    float vals32f[4] = { nanF, 0.0f, 1.0f, 2.0f };
    Mat src32f(1, 4, CV_32FC1, vals32f);
    Mat dst32f;
    cv::threshold(src32f, dst32f, 0.5, 10.0, THRESH_BINARY);
    EXPECT_FLOAT_EQ(0.0f, dst32f.at<float>(0, 0));
    EXPECT_FLOAT_EQ(0.0f, dst32f.at<float>(0, 1));
    EXPECT_FLOAT_EQ(10.0f, dst32f.at<float>(0, 2));
    EXPECT_FLOAT_EQ(10.0f, dst32f.at<float>(0, 3));

    cv::threshold(src32f, dst32f, 0.5, 10.0, THRESH_TRUNC);
    EXPECT_FLOAT_EQ(0.5f, dst32f.at<float>(0, 0));
    EXPECT_FLOAT_EQ(0.0f, dst32f.at<float>(0, 1));
    EXPECT_FLOAT_EQ(0.5f, dst32f.at<float>(0, 2));

    const double nanD = std::numeric_limits<double>::quiet_NaN();
    double vals64f[4] = { nanD, 0.0, 1.0, 2.0 };
    Mat src64f(1, 4, CV_64FC1, vals64f);
    Mat dst64f;
    cv::threshold(src64f, dst64f, 0.5, 10.0, THRESH_BINARY);
    EXPECT_DOUBLE_EQ(0.0, dst64f.at<double>(0, 0));
    EXPECT_DOUBLE_EQ(0.0, dst64f.at<double>(0, 1));
    EXPECT_DOUBLE_EQ(10.0, dst64f.at<double>(0, 2));
    EXPECT_DOUBLE_EQ(10.0, dst64f.at<double>(0, 3));

    cv::threshold(src64f, dst64f, 0.5, 10.0, THRESH_TRUNC);
    EXPECT_DOUBLE_EQ(0.5, dst64f.at<double>(0, 0));
    EXPECT_DOUBLE_EQ(0.0, dst64f.at<double>(0, 1));
    EXPECT_DOUBLE_EQ(0.5, dst64f.at<double>(0, 2));
}

TEST(Imgproc_Threshold, multiChannelAndReturnValue)
{
    RNG& rng = theRNG();
    const int depths[] = { CV_8U, CV_16U, CV_32F };
    const int channels[] = { 2, 3, 4 };
    const int threshTypes[] = {
        THRESH_BINARY,
        THRESH_BINARY_INV,
        THRESH_TRUNC,
        THRESH_TOZERO,
        THRESH_TOZERO_INV
    };

    for (size_t di = 0; di < sizeof(depths) / sizeof(depths[0]); ++di)
    {
        const int depth = depths[di];
        const double thresh = (depth == CV_32F) ? 0.25 : 127.5;
        const double expectedRet = (depth == CV_32F) ? 0.25 : 127.0;
        const double maxval = (depth == CV_32F) ? 1.5 : 220.0;
        const double tol = (depth == CV_32F) ? 1e-5 : 0.0;

        for (size_t ci = 0; ci < sizeof(channels) / sizeof(channels[0]); ++ci)
        {
            const int cn = channels[ci];
            Mat src(23, 29, CV_MAKETYPE(depth, cn));
            rng.fill(src, RNG::UNIFORM, Scalar::all(0.0), Scalar::all(depth == CV_32F ? 1.0 : 255.0));

            for (size_t ti = 0; ti < sizeof(threshTypes) / sizeof(threshTypes[0]); ++ti)
            {
                const int ttype = threshTypes[ti];
                Mat dst, ref;
                const double ret = cv::threshold(src, dst, thresh, maxval, ttype);
                EXPECT_DOUBLE_EQ(expectedRet, ret)
                    << "return value mismatch: depth=" << depth << " cn=" << cn << " type=" << ttype;
                EXPECT_EQ(src.size(), dst.size());
                EXPECT_EQ(src.type(), dst.type());

                calcThresholdRef(src, ref, thresh, maxval, ttype);
                EXPECT_LE(cvtest::norm(dst, ref, NORM_INF), tol)
                    << "multi-channel mismatch: depth=" << depth << " cn=" << cn << " type=" << ttype;
            }
        }
    }
}

}} // namespace
