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
#include <numeric>

namespace opencv_test { namespace {

class CV_DisTransTest : public cvtest::ArrayTest
{
public:
    CV_DisTransTest();

protected:
    void get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types ) CV_OVERRIDE;
    double get_success_error_level( int test_case_idx, int i, int j ) CV_OVERRIDE;
    void run_func() CV_OVERRIDE;
    void prepare_to_validation( int ) CV_OVERRIDE;

    void get_minmax_bounds( int i, int j, int type, Scalar& low, Scalar& high ) CV_OVERRIDE;
    int prepare_test_case( int test_case_idx ) CV_OVERRIDE;

    int mask_size;
    int dist_type;
};


CV_DisTransTest::CV_DisTransTest()
{
    test_array[INPUT].push_back(NULL);
    test_array[OUTPUT].push_back(NULL);
    test_array[REF_OUTPUT].push_back(NULL);
    optional_mask = false;
    element_wise_relative_error = true;
}


void CV_DisTransTest::get_test_array_types_and_sizes( int test_case_idx,
                                                vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    RNG& rng = ts->get_rng();
    cvtest::ArrayTest::get_test_array_types_and_sizes( test_case_idx, sizes, types );

    types[INPUT][0] = CV_8UC1;
    types[OUTPUT][0] = types[REF_OUTPUT][0] = CV_32FC1;

    mask_size = (cvtest::randInt(rng) & 1) ? DIST_MASK_3 : DIST_MASK_5;

    int dist_idx = cvtest::randInt(rng) % 3;
    dist_type = dist_idx == 0 ? DIST_C : dist_idx == 1 ? DIST_L1 : DIST_L2;
}


double CV_DisTransTest::get_success_error_level( int /*test_case_idx*/, int /*i*/, int /*j*/ )
{
    Size sz = test_mat[INPUT][0].size();
    return dist_type == DIST_C || dist_type == DIST_L1 ? 0 : 0.01 * std::max(sz.width, sz.height);
}


void CV_DisTransTest::get_minmax_bounds( int i, int j, int type, Scalar& low, Scalar& high )
{
    cvtest::ArrayTest::get_minmax_bounds( i, j, type, low, high );
    if( i == INPUT && CV_MAT_DEPTH(type) == CV_8U )
    {
        low = Scalar::all(0);
        high = Scalar::all(10);
    }
}

int CV_DisTransTest::prepare_test_case( int test_case_idx )
{
    int code = cvtest::ArrayTest::prepare_test_case( test_case_idx );
    if( code > 0 )
    {
        // the function's response to an "all-nonzeros" image is not determined,
        // so put at least one zero point
        Mat& mat = test_mat[INPUT][0];
        RNG& rng = ts->get_rng();
        int i = cvtest::randInt(rng) % mat.rows;
        int j = cvtest::randInt(rng) % mat.cols;
        mat.at<uchar>(i, j) = 0;
    }

    return code;
}


void CV_DisTransTest::run_func()
{
    cv::distanceTransform( test_mat[INPUT][0], test_mat[OUTPUT][0], dist_type, mask_size );
}


static void refDistTransform( const Mat& src, Mat& dst, int dist_type, int mask_size )
{
    const int width = src.cols, height = src.rows;
    const float init_val = 1e6f;
    float mask[3] = {0};
    int ofs[16] = {0};
    float delta[16] = {0};
    int count = 0;

    CV_Assert( mask_size == 3 || mask_size == 5 );

    if( dist_type == DIST_C )
    {
        mask_size = 3;
        mask[0] = mask[1] = 1.f;
    }
    else if( dist_type == DIST_L1 )
    {
        mask_size = 3;
        mask[0] = 1.f;
        mask[1] = 2.f;
    }
    else if( mask_size == 3 )
    {
        mask[0] = 0.955f;
        mask[1] = 1.3693f;
    }
    else
    {
        mask[0] = 1.0f;
        mask[1] = 1.4f;
        mask[2] = 2.1969f;
    }

    Mat temp( height + mask_size - 1, width + mask_size - 1, CV_32FC1 );
    const int tstep = static_cast<int>(temp.step / sizeof(float));

    if( mask_size == 3 )
    {
        count = 4;
        ofs[0] = -1;          delta[0] = mask[0];
        ofs[1] = -tstep - 1;  delta[1] = mask[1];
        ofs[2] = -tstep;      delta[2] = mask[0];
        ofs[3] = -tstep + 1;  delta[3] = mask[1];
    }
    else
    {
        count = 8;
        ofs[0] = -1;              delta[0] = mask[0];
        ofs[1] = -tstep - 2;      delta[1] = mask[2];
        ofs[2] = -tstep - 1;      delta[2] = mask[1];
        ofs[3] = -tstep;          delta[3] = mask[0];
        ofs[4] = -tstep + 1;      delta[4] = mask[1];
        ofs[5] = -tstep + 2;      delta[5] = mask[2];
        ofs[6] = -tstep * 2 - 1;  delta[6] = mask[2];
        ofs[7] = -tstep * 2 + 1;  delta[7] = mask[2];
    }

    for( int i = 0; i < mask_size / 2; i++ )
    {
        float* t0 = temp.ptr<float>(i);
        float* t1 = temp.ptr<float>(temp.rows - i - 1);

        for( int j = 0; j < width + mask_size - 1; j++ )
            t0[j] = t1[j] = init_val;
    }

    for( int i = 0; i < height; i++ )
    {
        const uchar* s = src.ptr<uchar>(i);
        float* tmp = temp.ptr<float>(i + mask_size / 2) + (mask_size / 2);

        for( int j = 0; j < mask_size / 2; j++ )
            tmp[-j - 1] = tmp[j + width] = init_val;

        for( int j = 0; j < width; j++ )
        {
            if( s[j] == 0 )
                tmp[j] = 0.f;
            else
            {
                float min_dist = init_val;
                for( int k = 0; k < count; k++ )
                {
                    float t = tmp[j + ofs[k]] + delta[k];
                    if( min_dist > t )
                        min_dist = t;
                }
                tmp[j] = min_dist;
            }
        }
    }

    for( int i = height - 1; i >= 0; i-- )
    {
        float* d = dst.ptr<float>(i);
        float* tmp = temp.ptr<float>(i + mask_size / 2) + (mask_size / 2);

        for( int j = width - 1; j >= 0; j-- )
        {
            float min_dist = tmp[j];
            if( min_dist > mask[0] )
            {
                for( int k = 0; k < count; k++ )
                {
                    float t = tmp[j - ofs[k]] + delta[k];
                    if( min_dist > t )
                        min_dist = t;
                }
                tmp[j] = min_dist;
            }
            d[j] = min_dist;
        }
    }
}


void CV_DisTransTest::prepare_to_validation( int /*test_case_idx*/ )
{
    refDistTransform( test_mat[INPUT][0], test_mat[REF_OUTPUT][0], dist_type, mask_size );
}


TEST(Imgproc_DistanceTransform, accuracy) { CV_DisTransTest test; test.safe_run(); }

BIGDATA_TEST(Imgproc_DistanceTransform, large_image_12218)
{
    const int lls_maxcnt = 79992000;   // labels's maximum count
    const int lls_mincnt = 1;          // labels's minimum count
    int i, j, nz;
    Mat src(8000, 20000, CV_8UC1), dst, labels;
    for( i = 0; i < src.rows; i++ )
        for( j = 0; j < src.cols; j++ )
            src.at<uchar>(i, j) = (j > (src.cols / 2)) ? 0 : 255;

    distanceTransform(src, dst, labels, cv::DIST_L2, cv::DIST_MASK_3, DIST_LABEL_PIXEL);

    double scale = (double)lls_mincnt / (double)lls_maxcnt;
    labels.convertTo(labels, CV_32SC1, scale);
    Size size = labels.size();
    nz = cv::countNonZero(labels);
    EXPECT_EQ(nz, (size.height*size.width / 2));
}

TEST(Imgproc_DistanceTransform, wide_image_22732)
{
    Mat src = Mat::zeros(1, 4099, CV_8U); // 4099 or larger used to be bad
    Mat dist(src.rows, src.cols, CV_32F);
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE, CV_32F);
    int nz = countNonZero(dist);
    EXPECT_EQ(nz, 0);
}

TEST(Imgproc_DistanceTransform, large_square_22732)
{
    Mat src = Mat::zeros(8000, 8005, CV_8U), dist;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE, CV_32F);
    int nz = countNonZero(dist);
    EXPECT_EQ(dist.size(), src.size());
    EXPECT_EQ(dist.type(), CV_32F);
    EXPECT_EQ(nz, 0);

    Point p0(src.cols-1, src.rows-1);
    src.setTo(1);
    src.at<uchar>(p0) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE, CV_32F);
    EXPECT_EQ(dist.size(), src.size());
    EXPECT_EQ(dist.type(), CV_32F);
    bool first = true;
    int nerrs = 0;
    for (int y = 0; y < dist.rows; y++)
        for (int x = 0; x < dist.cols; x++) {
            float d = dist.at<float>(y, x);
            double dx = (double)(x - p0.x), dy = (double)(y - p0.y);
            float d0 = (float)sqrt(dx*dx + dy*dy);
            if (std::abs(d0 - d) > 1) {
                if (first) {
                    printf("y=%d, x=%d. dist_ref=%.2f, dist=%.2f\n", y, x, d0, d);
                    first = false;
                }
                nerrs++;
            }
        }
    EXPECT_EQ(0, nerrs) << "reference distance map is different from computed one at " << nerrs << " pixels\n";
}

BIGDATA_TEST(Imgproc_DistanceTransform, issue_23895_3x3)
{
    Mat src = Mat::zeros(50000, 50000, CV_8U), dist;
    distanceTransform(src.col(0), dist, DIST_L2, DIST_MASK_3);
    int nz = countNonZero(dist);
    EXPECT_EQ(nz, 0);
}

BIGDATA_TEST(Imgproc_DistanceTransform, issue_23895_5x5)
{
    Mat src = Mat::zeros(50000, 50000, CV_8U), dist;
    distanceTransform(src.col(0), dist, DIST_L2, DIST_MASK_5);
    int nz = countNonZero(dist);
    EXPECT_EQ(nz, 0);
}

BIGDATA_TEST(Imgproc_DistanceTransform, issue_23895_5x5_labels)
{
    Mat src = Mat::zeros(50000, 50000, CV_8U), dist, labels;
    distanceTransform(src.col(0), dist, labels, DIST_L2, DIST_MASK_5);
    int nz = countNonZero(dist);
    EXPECT_EQ(nz, 0);
}

TEST(Imgproc_DistanceTransform, max_distance_3x3)
{
    Mat src = Mat::ones(1, 70000, CV_8U), dist;
    src.at<uint8_t>(0, 0) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_3);

    double minVal, maxVal;
    minMaxLoc(dist, &minVal, &maxVal);
    EXPECT_GE(maxVal, 65533);
}

TEST(Imgproc_DistanceTransform, max_distance_5x5)
{
    Mat src = Mat::ones(1, 70000, CV_8U), dist;
    src.at<uint8_t>(0, 0) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_5);

    double minVal, maxVal;
    minMaxLoc(dist, &minVal, &maxVal);
    EXPECT_GE(maxVal, 65533);
}

TEST(Imgproc_DistanceTransform, max_distance_5x5_labels)
{
    Mat src = Mat::ones(1, 70000, CV_8U), dist, labels;
    src.at<uint8_t>(0, 0) = 0;
    distanceTransform(src, dist, labels, DIST_L2, DIST_MASK_5);

    double minVal, maxVal;
    minMaxLoc(dist, &minVal, &maxVal);
    EXPECT_GE(maxVal, 65533);
}

TEST(Imgproc_DistanceTransform, precise_long_dist)
{
    static const int maxDist = 1 << 16;
    Mat src = Mat::ones(1, 70000, CV_8U), dist;
    src.at<uint8_t>(0, 0) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE, CV_32F);

    Mat expected(src.size(), CV_32F);
    std::iota(expected.begin<float>(), expected.end<float>(), 0.f);
    expected.colRange(maxDist, expected.cols).setTo(maxDist);

    EXPECT_EQ(cv::norm(expected, dist, NORM_INF), 0);
}

TEST(Imgproc_DistanceTransform, ipp_deterministic_corner)
{
    setNumThreads(1);

    Mat src(1, 4096, CV_8U, Scalar(255)), dist;
    src.at<uint8_t>(0, 0) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE);
    for (int i = 0; i < src.cols; ++i)
    {
        float expected = static_cast<float>(i);
        ASSERT_EQ(expected, dist.at<float>(0, i)) << cv::format("diff: %e", expected - dist.at<float>(0, i));
    }
}

TEST(Imgproc_DistanceTransform, ipp_deterministic)
{
    setNumThreads(1);
    RNG& rng = TS::ptr()->get_rng();
    Mat src(1, 800, CV_8U, Scalar(255)), dist;
    int p1 = cvtest::randInt(rng) % src.cols;
    int p2 = cvtest::randInt(rng) % src.cols;
    int p3 = cvtest::randInt(rng) % src.cols;
    src.at<uint8_t>(0, p1) = 0;
    src.at<uint8_t>(0, p2) = 0;
    src.at<uint8_t>(0, p3) = 0;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE);
    for (int i = 0; i < src.cols; ++i)
    {
        float expected = static_cast<float>(min(min(abs(i - p1), abs(i - p2)), abs(i - p3)));
        ASSERT_EQ(expected, dist.at<float>(0, i)) << cv::format("diff: %e", expected - dist.at<float>(0, i));
    }
}

// See https://github.com/opencv/opencv/issues/29596
// cv::Mat_<bool>::depth() returns CV_Bool in 5.0, where it was CV_8U in 4.x, so
// distanceTransform started rejecting boolean masks. CV_Bool is a 1-byte type
// whose values are only ever zero-tested here, so the result must match the one
// produced by an equivalent CV_8UC1 mask.
TEST(Imgproc_DistanceTransform, bool_mask_29596)
{
    Mat_<bool> mask(7, 7, true);
    mask(3, 3) = false;
    mask(0, 6) = false;

    Mat_<uchar> ref(7, 7, (uchar)255);
    ref(3, 3) = 0;
    ref(0, 6) = 0;

    ASSERT_EQ(mask.depth(), CV_Bool);

    // CV_32F output: 3x3 and 5x5 kernels, plus the precise (trueDistTrans) path
    const int maskSizes[] = { DIST_MASK_3, DIST_MASK_5, DIST_MASK_PRECISE };
    for (size_t i = 0; i < sizeof(maskSizes)/sizeof(maskSizes[0]); i++)
    {
        Mat dist_bool, dist_ref;
        ASSERT_NO_THROW(distanceTransform(mask, dist_bool, DIST_L2, maskSizes[i]));
        distanceTransform(ref, dist_ref, DIST_L2, maskSizes[i]);
        EXPECT_EQ(cv::norm(dist_bool, dist_ref, NORM_INF), 0) << "maskSize = " << maskSizes[i];
    }

    // CV_8U output path (distanceTransform_L1_8U -> distanceATS_L1_8u)
    {
        Mat dist_bool, dist_ref;
        ASSERT_NO_THROW(distanceTransform(mask, dist_bool, DIST_L1, DIST_MASK_3, CV_8U));
        distanceTransform(ref, dist_ref, DIST_L1, DIST_MASK_3, CV_8U);
        EXPECT_EQ(cv::norm(dist_bool, dist_ref, NORM_INF), 0);
    }

    // labels overload
    {
        Mat dist_bool, labels_bool, dist_ref, labels_ref;
        ASSERT_NO_THROW(distanceTransform(mask, dist_bool, labels_bool, DIST_L2, DIST_MASK_5));
        distanceTransform(ref, dist_ref, labels_ref, DIST_L2, DIST_MASK_5);
        EXPECT_EQ(cv::norm(dist_bool, dist_ref, NORM_INF), 0);
        EXPECT_EQ(cv::norm(labels_bool, labels_ref, NORM_INF), 0);
    }
}

static Mat makeTwoComponentSrc()
{
    Mat src(32, 32, CV_8UC1, Scalar(255));
    // Two separate zero components: a 2x2 block at (x=5..6, y=4..5) and a single pixel at (x=22, y=25)
    src(Rect(5, 4, 2, 2)) = 0;
    src.at<uchar>(25, 22) = 0;
    return src;
}

TEST(Imgproc_DistanceTransform, precise)
{
    const Mat src = makeTwoComponentSrc();
    Mat dist;
    distanceTransform(src, dist, DIST_L2, DIST_MASK_PRECISE);
    ASSERT_EQ(CV_32FC1, dist.type());

    std::vector<Point> zeros;
    cv::findNonZero(src == 0, zeros);

    int mismatches = 0;
    double max_err = 0.0;
    for (int y = 0; y < src.rows; ++y)
    {
        for (int x = 0; x < src.cols; ++x)
        {
            double min_d2 = 1e12;
            for (size_t k = 0; k < zeros.size(); ++k)
            {
                const double dx = x - zeros[k].x;
                const double dy = y - zeros[k].y;
                min_d2 = std::min(min_d2, dx * dx + dy * dy);
            }
            const double err = std::abs(std::sqrt(min_d2) - dist.at<float>(y, x));
            max_err = std::max(max_err, err);
            if (err > 1e-4)
                ++mismatches;
        }
    }
    EXPECT_EQ(0, mismatches) << "max_err=" << max_err;
}

TEST(Imgproc_DistanceTransform, output_8u)
{
    const Mat src = makeTwoComponentSrc();
    Mat ref(src.size(), CV_32FC1), expected_8u, dist_8u;
    refDistTransform(src, ref, DIST_L1, DIST_MASK_3);
    ref.convertTo(expected_8u, CV_8U);

    distanceTransform(src, dist_8u, DIST_L1, DIST_MASK_3, CV_8U);
    ASSERT_EQ(CV_8UC1, dist_8u.type());
    EXPECT_EQ(0.0, cv::norm(dist_8u, expected_8u, NORM_INF));
}

TEST(Imgproc_DistanceTransform, label_ccomp)
{
    const Mat src = makeTwoComponentSrc();
    Mat dist, labels;
    distanceTransform(src, dist, labels, DIST_L2, DIST_MASK_5, DIST_LABEL_CCOMP);
    ASSERT_EQ(CV_32SC1, labels.type());

    const int block_label = labels.at<int>(4, 5);
    const int isolated_label = labels.at<int>(25, 22);
    EXPECT_GT(block_label, 0);
    EXPECT_GT(isolated_label, 0);
    EXPECT_NE(block_label, isolated_label);
    EXPECT_EQ(block_label, labels.at<int>(4, 6));
    EXPECT_EQ(block_label, labels.at<int>(5, 5));
    EXPECT_EQ(block_label, labels.at<int>(5, 6));

    int invalid_labels = 0, wrong_block = 0, wrong_isolated = 0;
    int block_assigned = 0, isolated_assigned = 0;
    for (int y = 0; y < src.rows; ++y)
    {
        for (int x = 0; x < src.cols; ++x)
        {
            const int lbl = labels.at<int>(y, x);
            if (lbl != block_label && lbl != isolated_label)
                ++invalid_labels;

            if (src.at<uchar>(y, x) != 0)
            {
                double d_block = 1e12;
                for (int by = 4; by <= 5; ++by)
                {
                    for (int bx = 5; bx <= 6; ++bx)
                    {
                        const double dx = x - bx, dy = y - by;
                        d_block = std::min(d_block, std::sqrt(dx * dx + dy * dy));
                    }
                }
                const double dx_iso = x - 22, dy_iso = y - 25;
                const double d_iso = std::sqrt(dx_iso * dx_iso + dy_iso * dy_iso);

                if (d_block + 3.0 < d_iso)
                {
                    if (lbl != block_label)
                        ++wrong_block;
                    ++block_assigned;
                }
                else if (d_iso + 3.0 < d_block)
                {
                    if (lbl != isolated_label)
                        ++wrong_isolated;
                    ++isolated_assigned;
                }
            }
        }
    }
    EXPECT_EQ(0, invalid_labels);
    EXPECT_EQ(0, wrong_block);
    EXPECT_EQ(0, wrong_isolated);
    EXPECT_GT(block_assigned, 0);
    EXPECT_GT(isolated_assigned, 0);
}

TEST(Imgproc_DistanceTransform, label_pixel)
{
    Mat src(32, 32, CV_8UC1, Scalar(255));
    const Point seeds[] = { Point(5, 4), Point(24, 4), Point(5, 25), Point(24, 25) };
    const size_t num_seeds = sizeof(seeds) / sizeof(seeds[0]);
    for (size_t k = 0; k < num_seeds; ++k)
        src.at<uchar>(seeds[k]) = 0;

    Mat dist, labels;
    distanceTransform(src, dist, labels, DIST_L2, DIST_MASK_5, DIST_LABEL_PIXEL);
    ASSERT_EQ(CV_32SC1, labels.type());

    std::vector<int> seed_labels(num_seeds, 0);
    for (size_t k = 0; k < num_seeds; ++k)
    {
        seed_labels[k] = labels.at<int>(seeds[k]);
        EXPECT_GT(seed_labels[k], 0);
    }
    std::vector<int> sorted_labels = seed_labels;
    std::sort(sorted_labels.begin(), sorted_labels.end());
    EXPECT_EQ(sorted_labels.end(), std::unique(sorted_labels.begin(), sorted_labels.end()));

    int invalid_labels = 0, wrong_nearest = 0;
    std::vector<int> assigned(num_seeds, 0);
    for (int y = 0; y < src.rows; ++y)
    {
        for (int x = 0; x < src.cols; ++x)
        {
            const int lbl = labels.at<int>(y, x);
            if (!std::binary_search(sorted_labels.begin(), sorted_labels.end(), lbl))
                ++invalid_labels;

            if (src.at<uchar>(y, x) != 0)
            {
                double min_d = 1e12, second_d = 1e12;
                size_t best_k = 0;
                for (size_t k = 0; k < num_seeds; ++k)
                {
                    const double dx = x - seeds[k].x, dy = y - seeds[k].y;
                    const double d = std::sqrt(dx * dx + dy * dy);
                    if (d < min_d)
                    {
                        second_d = min_d;
                        min_d = d;
                        best_k = k;
                    }
                    else if (d < second_d)
                    {
                        second_d = d;
                    }
                }
                if (min_d + 2.0 < second_d)
                {
                    if (lbl != seed_labels[best_k])
                        ++wrong_nearest;
                    ++assigned[best_k];
                }
            }
        }
    }
    EXPECT_EQ(0, invalid_labels);
    EXPECT_EQ(0, wrong_nearest);
    for (size_t k = 0; k < num_seeds; ++k)
        EXPECT_GT(assigned[k], 0) << "seed=" << k;
}

}} // namespace
