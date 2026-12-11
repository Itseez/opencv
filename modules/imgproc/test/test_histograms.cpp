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

TEST(Imgproc_Hist_Calc, calcHist_regression_11544)
{
    cv::Mat1w m = cv::Mat1w::zeros(10, 10);
    int n_images = 1;
    int channels[] = { 0 };
    cv::Mat mask;
    cv::MatND hist1, hist2;
    cv::MatND hist1_opt, hist2_opt;
    int dims = 1;
    int hist_size[] = { 1000 };
    float range1[] = { 0, 900 };
    float range2[] = { 0, 1000 };
    const float* ranges1[] = { range1 };
    const float* ranges2[] = { range2 };

    setUseOptimized(false);
    cv::calcHist(&m, n_images, channels, mask, hist1, dims, hist_size, ranges1);
    cv::calcHist(&m, n_images, channels, mask, hist2, dims, hist_size, ranges2);

    setUseOptimized(true);
    cv::calcHist(&m, n_images, channels, mask, hist1_opt, dims, hist_size, ranges1);
    cv::calcHist(&m, n_images, channels, mask, hist2_opt, dims, hist_size, ranges2);

    for(int i = 0; i < 1000; i++)
    {
        EXPECT_EQ(hist1.at<float>(i), hist1_opt.at<float>(i)) << i;
        EXPECT_EQ(hist2.at<float>(i), hist2_opt.at<float>(i)) << i;
    }
}

TEST(Imgproc_Hist_Calc, badarg)
{
    const int channels[] = {0};
    float range1[] = {0, 10};
    float range2[] = {10, 20};
    const float * ranges[] = {range1, range2};
    Mat img = cv::Mat::zeros(10, 10, CV_8UC1);
    Mat imgInt = cv::Mat::zeros(10, 10, CV_32SC1);
    Mat hist;
    const int hist_size[] = { 100, 100 };
    // base run
    EXPECT_NO_THROW(cv::calcHist(&img, 1, channels, noArray(), hist, 1, hist_size, ranges, true));
    // bad parameters
    EXPECT_THROW(cv::calcHist(NULL, 1, channels, noArray(), hist, 1, hist_size, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&img, 0, channels, noArray(), hist, 1, hist_size, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&img, 1, NULL, noArray(), hist, 2, hist_size, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&img, 1, channels, noArray(), noArray(), 1, hist_size, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&img, 1, channels, noArray(), hist, -1, hist_size, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&img, 1, channels, noArray(), hist, 1, NULL, ranges, true), cv::Exception);
    EXPECT_THROW(cv::calcHist(&imgInt, 1, channels, noArray(), hist, 1, hist_size, NULL, true), cv::Exception);
    // special case
    EXPECT_NO_THROW(cv::calcHist(&img, 1, channels, noArray(), hist, 1, hist_size, NULL, true));

    Mat backProj;
    // base run
    EXPECT_NO_THROW(cv::calcBackProject(&img, 1, channels, hist, backProj, ranges, 1, true));
    // bad parameters
    EXPECT_THROW(cv::calcBackProject(NULL, 1, channels, hist, backProj, ranges, 1, true), cv::Exception);
    EXPECT_THROW(cv::calcBackProject(&img, 0, channels, hist, backProj, ranges, 1, true), cv::Exception);
    EXPECT_THROW(cv::calcBackProject(&img, 1, channels, noArray(), backProj, ranges, 1, true), cv::Exception);
    EXPECT_THROW(cv::calcBackProject(&img, 1, channels, hist, noArray(), ranges, 1, true), cv::Exception);
    EXPECT_THROW(cv::calcBackProject(&imgInt, 1, channels, hist, backProj, NULL, 1, true), cv::Exception);
    // special case
    EXPECT_NO_THROW(cv::calcBackProject(&img, 1, channels, hist, backProj, NULL, 1, true));
}

// A negative number of bins used to crash on 5.x: Mat::create did not reject a negative size, so the histogram
// had no memory behind it and calcHist then wrote into it.
TEST(Imgproc_Hist_Calc, regression_negative_hist_size)
{
    const int channels[] = {0, 1};
    float range[] = {0, 256};
    const float* ranges[] = {range, range};
    Mat img = cv::Mat::zeros(16, 16, CV_8UC1);
    const Mat images[] = {img, img};
    Mat mask(16, 16, CV_8UC1, Scalar(255));
    Mat hist;

    const int bad1d[][1] = { {-1}, {-2}, {-5} };
    for (size_t i = 0; i < sizeof(bad1d) / sizeof(bad1d[0]); i++)
    {
        SCOPED_TRACE(cv::format("1D, %d bins", bad1d[i][0]));
        EXPECT_THROW(cv::calcHist(images, 1, channels, noArray(), hist, 1, bad1d[i], ranges, true), cv::Exception);
        EXPECT_THROW(cv::calcHist(images, 1, channels, mask, hist, 1, bad1d[i], ranges, true), cv::Exception);
    }
    const int bad2d[][2] = { {-1, 8}, {8, -1}, {-3, -3} };
    for (size_t i = 0; i < sizeof(bad2d) / sizeof(bad2d[0]); i++)
    {
        SCOPED_TRACE(cv::format("2D, %d x %d bins", bad2d[i][0], bad2d[i][1]));
        EXPECT_THROW(cv::calcHist(images, 2, channels, noArray(), hist, 2, bad2d[i], ranges, true), cv::Exception);
    }

    // normal calls still work afterwards
    const int good1d[] = {8};
    const int good2d[] = {8, 8};
    EXPECT_NO_THROW(cv::calcHist(images, 1, channels, noArray(), hist, 1, good1d, ranges, true));
    EXPECT_EQ(8, (int)hist.total());
    EXPECT_EQ(256, cvRound(cv::sum(hist)[0]));
    EXPECT_NO_THROW(cv::calcHist(images, 2, channels, noArray(), hist, 2, good2d, ranges, true));
    EXPECT_EQ(2, hist.dims);
    EXPECT_EQ(64, (int)hist.total());
    EXPECT_EQ(256, cvRound(cv::sum(hist)[0]));
}

TEST(Imgproc_Hist_Calc, IPP_ranges_with_equal_exponent_21595)
{
    const int channels[] = { 0 };
    float range1[] = { -0.5f, 1.5f };
    const float* ranges[] = { range1 };
    const int hist_size[] = { 2 };

    uint8_t m[1][6] = { { 0, 1, 0, 1 , 1, 1 } };
    cv::Mat images_u = Mat(1, 6, CV_8UC1, m);
    cv::Mat histogram_u;
    cv::calcHist(&images_u, 1, channels, noArray(), histogram_u, 1, hist_size, ranges);

    ASSERT_EQ(histogram_u.at<float>(0), 2.f) << "0 not counts correctly, res: " << histogram_u.at<float>(0);
    ASSERT_EQ(histogram_u.at<float>(1), 4.f) << "1 not counts correctly, res: " << histogram_u.at<float>(0);
}

TEST(Imgproc_Hist_Calc, IPP_ranges_with_nonequal_exponent_21595)
{
    const int channels[] = { 0 };
    float range1[] = { -1.3f, 1.5f };
    const float* ranges[] = { range1 };
    const int hist_size[] = { 3 };

    uint8_t m[1][6] = { { 0, 1, 0, 1 , 1, 1 } };
    cv::Mat images_u = Mat(1, 6, CV_8UC1, m);
    cv::Mat histogram_u;
    cv::calcHist(&images_u, 1, channels, noArray(), histogram_u, 1, hist_size, ranges);

    ASSERT_EQ(histogram_u.at<float>(0), 0.f) << "not equal to zero, res: " << histogram_u.at<float>(0);
    ASSERT_EQ(histogram_u.at<float>(1), 2.f) << "0 not counts correctly, res: " << histogram_u.at<float>(1);
    ASSERT_EQ(histogram_u.at<float>(2), 4.f) << "1 not counts correctly, res: " << histogram_u.at<float>(2);
}

// Multi-threaded calcHist must match a row-by-row single-threaded baseline.
// The non-contiguous ROI covers row splitting, the contiguous clone covers
// column splitting; the 1D mask keeps IPP/HAL fast paths out of the way.
typedef testing::TestWithParam< testing::tuple<int, int, Size> > Imgproc_Hist_Calc_Parallel;

TEST_P(Imgproc_Hist_Calc_Parallel, consistency)
{
    int type = testing::get<0>(GetParam());
    int dims = testing::get<1>(GetParam());
    Size sz  = testing::get<2>(GetParam());

    int cn = dims;

    Mat buf(Size(sz.width + 1, sz.height), CV_MAKETYPE(type, cn));
    randu(buf, Scalar::all(0), Scalar::all(256));
    Mat src = buf(Rect(0, 0, sz.width, sz.height));

    Mat mask;
    if( dims == 1 )
    {
        mask.create(sz, CV_8UC1);
        randu(mask, Scalar::all(0), Scalar::all(2));
    }

    std::vector<int> ch(dims), hs(dims);
    std::vector<std::vector<float> > rv(dims);
    std::vector<const float*> rp(dims);
    for( int i = 0; i < dims; i++ )
    {
        ch[i] = i;
        hs[i] = (dims == 1) ? 64 : (dims == 2) ? 8 : 4;
        rv[i].assign(2, 0.f);
        rv[i][1] = 256.f;
        rp[i] = &rv[i][0];
    }

    // Row-by-row: every call stays below the parallel threshold.
    Mat baseline;
    for( int y = 0; y < src.rows; y++ )
    {
        Mat row = src.row(y);
        Mat mask_row = (dims == 1) ? mask.row(y) : Mat();
        bool acc = (y > 0);
        calcHist(&row, 1, ch.data(), mask_row, baseline, dims, hs.data(), rp.data(), true, acc);
    }

    setNumThreads(8);
    Mat parallel_result;
    calcHist(&src, 1, ch.data(), mask, parallel_result, dims, hs.data(), rp.data(), true, false);

    // Flattened to one row: column-split path.
    Mat contiguous = src.clone();
    Mat contiguous_result;
    calcHist(&contiguous, 1, ch.data(), mask, contiguous_result, dims, hs.data(), rp.data(), true, false);
    setNumThreads(-1);

    EXPECT_EQ(0.0, cv::norm(baseline, parallel_result, NORM_INF))
        << "row-split, type=" << type << " dims=" << dims << " size=" << sz;
    EXPECT_EQ(0.0, cv::norm(baseline, contiguous_result, NORM_INF))
        << "column-split, type=" << type << " dims=" << dims << " size=" << sz;
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Hist_Calc_Parallel,
    testing::Combine(
        testing::Values(CV_8U, CV_16U, CV_32F),
        testing::Values(1, 2, 3),
        testing::Values(Size(640, 480), Size(1920, 1080), Size(7, 13))
    )
);

TEST(Imgproc_Hist_Calc, boundary_exclusion_1d_32f)
{
    float vals[] = { 0.f, 63.999f, 64.f, 255.999f, 256.f, -0.001f, 1000.f, -1000.f };
    Mat src(1, 8, CV_32FC1, vals);

    int channels[] = {0};
    int histSize[] = {4};
    float range[] = {0.f, 256.f};
    const float* ranges[] = {range};

    Mat hist;
    calcHist(&src, 1, channels, Mat(), hist, 1, histSize, ranges);

    EXPECT_EQ(2.f, hist.at<float>(0)) << hist.t();
    EXPECT_EQ(1.f, hist.at<float>(1)) << hist.t();
    EXPECT_EQ(0.f, hist.at<float>(2)) << hist.t();
    EXPECT_EQ(1.f, hist.at<float>(3)) << hist.t();
}

TEST(Imgproc_Hist_Calc, boundary_exclusion_2d)
{
    // second and third pixels have one in-range and one out-of-range channel:
    // the whole pixel must be excluded, not partially counted.
    float vals[] = { 50.f, 50.f,  256.f, 50.f,  50.f, 256.f };
    Mat src(1, 3, CV_32FC2, vals);

    int channels[] = {0, 1};
    int histSize[] = {4, 4};
    float range[] = {0.f, 256.f};
    const float* ranges[] = {range, range};

    Mat hist;
    calcHist(&src, 1, channels, Mat(), hist, 2, histSize, ranges);

    EXPECT_EQ(1.0, cv::sum(hist)[0]);
    EXPECT_EQ(1.f, hist.at<float>(0, 0));
}

////////////////////////////////////////// equalizeHist() /////////////////////////////////////////

void equalizeHistReference(const Mat& src, Mat& dst)
{
    std::vector<int> hist(256, 0);
    for (int y = 0; y < src.rows; y++)
    {
        const uchar* srow = src.ptr(y);
        for (int x = 0; x < src.cols; x++)
        {
            hist[srow[x]]++;
        }
    }

    int first = 0;
    while (!hist[first]) ++first;

    int total = (int)src.total();
    if (hist[first] == total)
    {
        dst.setTo(first);
        return;
    }

    std::vector<uchar> lut(256);
    lut[first] = 0;
    float scale = (255.f)/(total - hist[first]);

    int sum = 0;
    for (int i = first + 1; i < 256; ++i)
    {
        sum += hist[i];
        lut[i] = saturate_cast<uchar>(sum * scale);
    }

    cv::LUT(src, lut, dst);
}

typedef ::testing::TestWithParam<std::tuple<cv::Size, int>> Imgproc_Equalize_Hist;

TEST_P(Imgproc_Equalize_Hist, accuracy)
{
    auto p = GetParam();
    cv::Size size = std::get<0>(p);
    int idx = std::get<1>(p);

    RNG &rng = cvtest::TS::ptr()->get_rng();
    rng.state += idx;

    cv::Mat src(size, CV_8U);
    cvtest::randUni(rng, src, Scalar::all(0), Scalar::all(255));

    cv::Mat dst, gold;

    equalizeHistReference(src, gold);

    cv::equalizeHist(src, dst);

    ASSERT_EQ(CV_8UC1, dst.type());
    ASSERT_EQ(gold.size(), dst.size());

    EXPECT_MAT_NEAR(dst, gold, 1);
    EXPECT_MAT_N_DIFF(dst, gold, 0.05 * size.area()); // The 5% range could be accomodated to HAL
}

INSTANTIATE_TEST_CASE_P(Imgproc_Hist, Imgproc_Equalize_Hist, ::testing::Combine(
                        ::testing::Values(cv::Size(123, 321), cv::Size(256, 256), cv::Size(1024, 768)),
                        ::testing::Range(0, 10)));

// See https://github.com/opencv/opencv/issues/24757
TEST(Imgproc_Hist_Compare, intersect_regression_24757)
{
    cv::Mat src1 = cv::Mat::zeros(128,1, CV_32FC1);
    cv::Mat src2 = cv::Mat(128,1, CV_32FC1, cv::Scalar(std::numeric_limits<double>::max()));

                                             // Ideal result        Wrong result
    src1.at<float>(32 * 0,0) = +1.0f;        // work = +1.0         +1.0
    src1.at<float>(32 * 1,0) = +55555555.5f; // work = +55555556.5  +55555555.5
    src1.at<float>(32 * 2,0) = -55555555.5f; // work = +1.0         0.0
    src1.at<float>(32 * 3,0) = -1.0f;        // work = 0.0          -1.0

    EXPECT_DOUBLE_EQ(compareHist(src1, src2, cv::HISTCMP_INTERSECT), 0.0);
}

typedef ::testing::TestWithParam<std::tuple<int, bool>> Imgproc_Hist_CompareSparseChiSquare;

TEST_P(Imgproc_Hist_CompareSparseChiSquare, accuracy)
{
    const int dims = std::get<0>(GetParam());
    const bool explicitZeros = std::get<1>(GetParam());
    int sizes[] = {2, 2, 2};
    const float histograms[][2][4] = {
        {{1, 0, 0, 0}, {1, 2, 0, 0}}, // second histogram has an additional bin
        {{1, 0, 0, 0}, {0, 3, 0, 0}}, // disjoint support
        {{1, 2, 0, 0}, {3, 0, 4, 0}}, // partially overlapping support
        {{0, 0, 0, 0}, {1, 3, 0, 0}}, // empty first histogram
        {{0, 0, 0, 0}, {0, 0, 0, 0}}, // both empty
        {{1, 2, 0, 0}, {1, 2, 0, 0}}, // identical histograms
        {{0, 0, 0, 0}, {1e-20f, 0, 0, 0}} // denominator below the comparison threshold
    };
    const double expected[] = {4, 8, 14, 8, 0, 0, 0};

    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i)
    {
        SCOPED_TRACE(i);
        Mat dense1(dims, sizes, CV_32F, Scalar(0));
        Mat dense2(dims, sizes, CV_32F, Scalar(0));
        for (int j = 0; j < 4; ++j)
        {
            dense1.ptr<float>()[j] = histograms[i][0][j];
            dense2.ptr<float>()[j] = histograms[i][1][j];
        }
        SparseMat sparse1(dense1), sparse2(dense2);
        if (explicitZeros)
        {
            for (int j = 0; j < 4; ++j)
            {
                const int idx[] = {0, j / 2, j % 2};
                sparse1.ref<float>(idx + (3 - dims)) = histograms[i][0][j];
                sparse2.ref<float>(idx + (3 - dims)) = histograms[i][1][j];
            }
        }

        const size_t count1 = sparse1.nzcount(), count2 = sparse2.nzcount();

        EXPECT_DOUBLE_EQ(expected[i], compareHist(dense1, dense2, HISTCMP_CHISQR_ALT));
        EXPECT_DOUBLE_EQ(expected[i], compareHist(sparse1, sparse2, HISTCMP_CHISQR_ALT));
        EXPECT_DOUBLE_EQ(expected[i], compareHist(sparse2, sparse1, HISTCMP_CHISQR_ALT));
        EXPECT_DOUBLE_EQ(compareHist(dense1, dense2, HISTCMP_CHISQR),
                         compareHist(sparse1, sparse2, HISTCMP_CHISQR));
        EXPECT_DOUBLE_EQ(compareHist(dense2, dense1, HISTCMP_CHISQR),
                         compareHist(sparse2, sparse1, HISTCMP_CHISQR));
        EXPECT_DOUBLE_EQ(compareHist(dense1, dense2, HISTCMP_KL_DIV),
                         compareHist(sparse1, sparse2, HISTCMP_KL_DIV));
        EXPECT_DOUBLE_EQ(compareHist(dense2, dense1, HISTCMP_KL_DIV),
                         compareHist(sparse2, sparse1, HISTCMP_KL_DIV));
        EXPECT_EQ(count1, sparse1.nzcount());
        EXPECT_EQ(count2, sparse2.nzcount());
    }
}

INSTANTIATE_TEST_CASE_P(Imgproc, Imgproc_Hist_CompareSparseChiSquare,
                       testing::Combine(testing::Values(2, 3), testing::Bool()));

// The numbers of tiles are used as divisors, so a tile grid with a zero in it used to end in a division by zero
// and a crash. A negative size used to be rejected only by accident, when a matrix of negative size was created.
TEST(Imgproc_CLAHE, regression_invalid_tile_grid)
{
    const Size grids[] = {Size(0, 0), Size(0, 8), Size(8, 0), Size(-1, -1), Size(-8, 8), Size(8, -8)};
    const int types[] = {CV_8UC1, CV_16UC1};

    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
    {
        Mat src(64, 64, types[t], Scalar(7)), dst;

        for (size_t g = 0; g < sizeof(grids) / sizeof(grids[0]); g++)
        {
            SCOPED_TRACE(cv::format("type %d, grid %d x %d", types[t], grids[g].width, grids[g].height));

            Ptr<CLAHE> created = cv::createCLAHE(2.0, grids[g]);
            EXPECT_THROW(created->apply(src, dst), cv::Exception);

            Ptr<CLAHE> changed = cv::createCLAHE(2.0, Size(8, 8));
            changed->setTilesGridSize(grids[g]);
            EXPECT_THROW(changed->apply(src, dst), cv::Exception);

            // a valid grid works again
            changed->setTilesGridSize(Size(8, 8));
            EXPECT_NO_THROW(changed->apply(src, dst));
            EXPECT_EQ(src.size(), dst.size());
        }
    }
}

/////////////////////////////////// calcHist() accuracy test ////////////////////////////////////
// Recreated in C++ from the legacy C-API accuracy test removed in 5.x (see #24957).
// The test compares calcHist() against a straightforward per-pixel reference implementation
// on randomly generated images, histogram sizes and bin ranges.

struct HistAccuracyParams
{
    int dims;
    bool uniform;
    std::vector<int> histSize;
    std::vector<std::vector<float> > edges; // uniform: {low, high}; non-uniform: histSize[i] + 1 bin boundaries
    std::vector<const float*> ranges;
};

static void histAccuracyValueRange(int depth, double& lo, double& hi)
{
    if (depth == CV_8U)       { lo = 0;     hi = 256; }
    else if (depth == CV_16U) { lo = 0;     hi = 65536; }
    else                      { lo = -1000; hi = 1000; }
}

static void generateHistAccuracyParams(RNG& rng, int depth, int dims, bool uniform, HistAccuracyParams& p)
{
    static const int maxBins[] = { 0, 300, 40, 12, 6 };
    double vlo, vhi;
    histAccuracyValueRange(depth, vlo, vhi);

    p.dims = dims;
    p.uniform = uniform;
    p.histSize.resize(dims);
    p.edges.resize(dims);
    p.ranges.resize(dims);

    for (int i = 0; i < dims; i++)
    {
        int n = rng.uniform(1, maxBins[dims] + 1);
        p.histSize[i] = n;
        std::vector<float>& e = p.edges[i];
        if (p.uniform)
        {
            // Power-of-two bin widths and integer lower bounds keep the bin index of every value exactly
            // representable, so the reference does not depend on floating-point rounding at bin boundaries.
            // The range is allowed to stick out of the value range to get out-of-range pixels on both sides.
            int minLog = depth == CV_32F ? -2 : 0;
            int maxLog = cvCeil(std::log((vhi - vlo) / n) / std::log(2.0)) + 1;
            double w = std::ldexp(1.0, rng.uniform(minLog, std::max(minLog, maxLog) + 1));
            double span = w * n;
            int low = cvFloor(rng.uniform(vlo - span * 0.25, std::max(vlo - span * 0.25, vhi - span * 0.75) + 1));
            e.resize(2);
            e[0] = (float)low;
            e[1] = (float)(low + span);
        }
        else
        {
            // n + 1 strictly increasing boundaries, some of them outside of the value range.
            // Integer images get integer boundaries, so that pixel values can hit them exactly.
            double margin = (vhi - vlo) * 0.1;
            e.resize(n + 1);
            for (int j = 0; j <= n; j++)
            {
                double v = rng.uniform(vlo - margin, vhi + margin);
                e[j] = (float)(depth == CV_32F ? v : cvRound(v));
            }
            std::sort(e.begin(), e.end());
            for (int j = 1; j <= n; j++)
                if (e[j] <= e[j - 1])
                    e[j] = depth == CV_32F ? std::nextafter(e[j - 1], FLT_MAX) : e[j - 1] + 1;
        }
        p.ranges[i] = &e[0];
    }
}

static Mat generateHistAccuracyImage(int depth, int cn, Size sz, bool roi)
{
    double vlo, vhi;
    histAccuracyValueRange(depth, vlo, vhi);
    if (depth == CV_32F)
    {
        vlo -= 100;
        vhi += 100;
    }

    Mat img;
    if (roi)
    {
        // non-continuous ROI
        Mat big(sz.height + 2, sz.width + 3, CV_MAKETYPE(depth, cn));
        img = big(Rect(1, 1, sz.width, sz.height));
    }
    else
        img.create(sz, CV_MAKETYPE(depth, cn));
    randu(img, Scalar::all(vlo), Scalar::all(vhi));
    return img;
}

// Sets some pixel values exactly to bin boundaries (including the lower and the upper range bound)
// to check that every bin includes its lower boundary and excludes its upper boundary.
static void injectHistBoundaryValues(RNG& rng, Mat& img, const std::vector<int>& channels, const HistAccuracyParams& p)
{
    double vlo, vhi;
    histAccuracyValueRange(img.depth(), vlo, vhi);
    const int cn = img.channels();
    Mat img32f;
    img.convertTo(img32f, CV_32F);
    for (int y = 0; y < img.rows; y++)
    {
        float* row = img32f.ptr<float>(y);
        for (int x = 0; x < img.cols; x++)
        {
            if (rng.uniform(0, 10) != 0)
                continue;
            for (int i = 0; i < p.dims; i++)
            {
                if (rng.uniform(0, 2) == 0)
                    continue;
                const std::vector<float>& e = p.edges[i];
                int n = p.histSize[i], k = rng.uniform(0, n + 1);
                double v = p.uniform ? e[0] + ((double)e[1] - e[0]) * k / n : e[k];
                if (img.depth() != CV_32F && (v < vlo || v >= vhi))
                    continue; // not representable
                row[x * cn + channels[i]] = (float)v;
            }
        }
    }
    img32f.convertTo(img, img.depth()); // in place, keeps the ROI; injected values are exact integers for 8U/16U
}

// Returns the index of the bin that contains v, or -1 if v is out of the histogram range.
// Bins are closed on the left and open on the right: [low, high) for uniform histograms,
// [edges[j], edges[j+1]) for non-uniform ones.
static int refHistBinIndex(const HistAccuracyParams& p, int i, float v)
{
    const std::vector<float>& e = p.edges[i];
    int n = p.histSize[i];
    if (p.uniform)
    {
        if (v < e[0] || v >= e[1])
            return -1;
        double w = ((double)e[1] - e[0]) / n;
        return std::min(cvFloor(((double)v - e[0]) / w), n - 1);
    }
    if (v < e[0] || v >= e[n])
        return -1;
    return (int)(std::upper_bound(e.begin(), e.end(), v) - e.begin()) - 1;
}

// Linear (row-major) offset of the bin that contains the pixel, or -1 if the pixel is out of range
static int refHistBinOffset(const HistAccuracyParams& p, const float* pixel, const std::vector<int>& channels)
{
    int ofs = 0;
    for (int i = 0; i < p.dims; i++)
    {
        int idx = refHistBinIndex(p, i, pixel[channels[i]]);
        if (idx < 0)
            return -1;
        ofs = ofs * p.histSize[i] + idx;
    }
    return ofs;
}

static Mat refCalcHist(const Mat& img, const std::vector<int>& channels, const Mat& mask, const HistAccuracyParams& p)
{
    Mat hist(p.dims, &p.histSize[0], CV_32F, Scalar(0));
    float* h = hist.ptr<float>();
    Mat img32f; // 8U and 16U values are exactly representable as float
    img.convertTo(img32f, CV_32F);
    const int cn = img.channels();
    for (int y = 0; y < img.rows; y++)
    {
        const float* row = img32f.ptr<float>(y);
        for (int x = 0; x < img.cols; x++)
        {
            if (!mask.empty() && !mask.at<uchar>(y, x))
                continue;
            int ofs = refHistBinOffset(p, row + x * cn, channels);
            if (ofs >= 0)
                h[ofs]++;
        }
    }
    return hist;
}

static std::vector<int> randomHistChannels(RNG& rng, int cn, int dims)
{
    std::vector<int> channels(cn);
    for (int i = 0; i < cn; i++)
        channels[i] = i;
    randShuffle(channels, 1., &rng);
    channels.resize(dims);
    return channels;
}

// Parameters: depth, number of histogram dimensions, uniform bins, mask
typedef testing::TestWithParam< testing::tuple<perf::MatDepth, int, bool, bool> > Imgproc_Hist_Calc_Accuracy;

TEST_P(Imgproc_Hist_Calc_Accuracy, accuracy)
{
    const int depth = testing::get<0>(GetParam());
    const int dims = testing::get<1>(GetParam());
    const bool uniform = testing::get<2>(GetParam());
    const bool useMask = testing::get<3>(GetParam());
    RNG& rng = cvtest::TS::ptr()->get_rng();

    // The image layouts are not random, so that every run covers the same code paths,
    // e.g. the SIMD path of 1D uniform histograms for single-channel 16U images without mask:
    // even iterations use dims channels, odd iterations one extra channel; iterations 2, 3 use a
    // non-continuous ROI. Iterations 0-3 are wide enough for any SIMD width, 4-5 can be tiny.
    for (int iter = 0; iter < 6; iter++)
    {
        const int cn = std::min(dims + (iter & 1), 4);
        const bool roi = iter == 2 || iter == 3;
        const int minSize = iter < 4 ? 64 : 1;
        const Size sz(rng.uniform(minSize, 200), rng.uniform(minSize, 200));

        HistAccuracyParams p;
        generateHistAccuracyParams(rng, depth, dims, uniform, p);
        Mat img = generateHistAccuracyImage(depth, cn, sz, roi);
        std::vector<int> channels = randomHistChannels(rng, cn, dims);
        injectHistBoundaryValues(rng, img, channels, p);
        Mat mask;
        if (useMask)
        {
            mask.create(img.size(), CV_8U);
            randu(mask, Scalar::all(0), Scalar::all(2)); // ~50% of pixels are masked out
        }
        SCOPED_TRACE(cv::format("iter=%d cn=%d size=%dx%d roi=%d", iter, cn, img.cols, img.rows, (int)roi));

        Mat ref = refCalcHist(img, channels, mask, p);

        Mat hist;
        calcHist(&img, 1, &channels[0], mask, hist, dims, &p.histSize[0], &p.ranges[0], uniform, false);
        EXPECT_EQ(0., cvtest::norm(ref, hist, NORM_INF)) << "dense";

        // accumulate=true adds to the existing histogram
        calcHist(&img, 1, &channels[0], mask, hist, dims, &p.histSize[0], &p.ranges[0], uniform, true);
        EXPECT_EQ(0., cvtest::norm(ref * 2, hist, NORM_INF)) << "dense, accumulated";

        SparseMat shist;
        calcHist(&img, 1, &channels[0], mask, shist, dims, &p.histSize[0], &p.ranges[0], uniform, false);
        ASSERT_EQ(dims, shist.dims());
        Mat shistDense;
        shist.convertTo(shistDense, CV_32F);
        EXPECT_EQ(0., cvtest::norm(ref, shistDense, NORM_INF)) << "sparse";

        // The same pixels passed as several single-channel images: with explicit channels, the channel
        // indices count through all the images; with channels == NULL, image i provides dimension i.
        std::vector<Mat> planes;
        split(img, planes);
        calcHist(&planes[0], cn, &channels[0], mask, hist, dims, &p.histSize[0], &p.ranges[0], uniform, false);
        EXPECT_EQ(0., cvtest::norm(ref, hist, NORM_INF)) << "multiple images";

        std::vector<Mat> selected(dims);
        for (int i = 0; i < dims; i++)
            selected[i] = planes[channels[i]];
        calcHist(&selected[0], dims, NULL, mask, hist, dims, &p.histSize[0], &p.ranges[0], uniform, false);
        EXPECT_EQ(0., cvtest::norm(ref, hist, NORM_INF)) << "multiple images, channels == NULL";
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Hist_Calc_Accuracy,
    testing::Combine(
        testing::Values(CV_8U, CV_16U, CV_32F),
        testing::Values(1, 2, 3, 4),
        testing::Bool(),  // uniform
        testing::Bool()   // mask
    )
);

}} // namespace
/* End Of File */
