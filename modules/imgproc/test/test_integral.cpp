// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

static void refIntegral(const Mat& src64, Mat& refSum, Mat& refSqsum, Mat& refTilted)
{
    const int H = src64.rows, W = src64.cols, cn = src64.channels();
    refSum = Mat::zeros(H + 1, W + 1, CV_64FC(cn));
    refSqsum = Mat::zeros(H + 1, W + 1, CV_64FC(cn));
    refTilted = Mat::zeros(H + 1, W + 1, CV_64FC(cn));

    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x < W; ++x)
        {
            for (int c = 0; c < cn; ++c)
            {
                const double v = src64.ptr<double>(y)[x * cn + c];
                refSum.ptr<double>(y + 1)[(x + 1) * cn + c] =
                    v + refSum.ptr<double>(y)[(x + 1) * cn + c]
                      + refSum.ptr<double>(y + 1)[x * cn + c]
                      - refSum.ptr<double>(y)[x * cn + c];
                refSqsum.ptr<double>(y + 1)[(x + 1) * cn + c] =
                    v * v + refSqsum.ptr<double>(y)[(x + 1) * cn + c]
                          + refSqsum.ptr<double>(y + 1)[x * cn + c]
                          - refSqsum.ptr<double>(y)[x * cn + c];
            }
        }
    }

    // Exact tilted integral recurrence matching OpenCV definition:
    // Tilted(0, :) = 0, Tilted(:, 0) = Tilted(y-1, 0) + 0
    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x <= W; ++x)
        {
            for (int c = 0; c < cn; ++c)
            {
                double t = 0.0;
                for (int ty = 0; ty <= y; ++ty)
                {
                    const int dy = y - ty;
                    const int x0 = std::max(0, x - 1 - dy);
                    const int x1 = std::min(W - 1, x + dy - 1);
                    for (int tx = x0; tx <= x1; ++tx)
                    {
                        if (ty < y || tx == x - 1)
                            t += src64.ptr<double>(ty)[tx * cn + c];
                    }
                }
                refTilted.ptr<double>(y + 1)[x * cn + c] = t;
            }
        }
    }
}

static Mat makeTestInput(Size sz, int depth, int cn, RNG& rng)
{
    Mat m(sz, CV_MAKETYPE(depth, cn));
    if (depth == CV_Bool)
    {
        Mat tmp(sz, CV_8UC(cn));
        rng.fill(tmp, RNG::UNIFORM, 0, 2);
        tmp.convertTo(m, depth);
    }
    else if (depth == CV_8S)
    {
        rng.fill(m, RNG::UNIFORM, -20, 20);
    }
    else if (depth == CV_64U || depth == CV_64S || depth == CV_32U || depth == CV_32S)
    {
        Mat tmp(sz, CV_32SC(cn));
        rng.fill(tmp, RNG::UNIFORM, depth == CV_32U || depth == CV_64U ? 0 : -50, 50);
        tmp.convertTo(m, depth);
    }
    else
    {
        Mat tmp(sz, CV_32FC(cn));
        rng.fill(tmp, RNG::UNIFORM, -4.0, 4.0);
        tmp.convertTo(m, depth);
    }
    return m;
}

typedef testing::TestWithParam<std::tuple<int, int, Size> > Imgproc_Integral_Depths;

TEST_P(Imgproc_Integral_Depths, sum_sqsum_tilted_default_depths)
{
    const int depth = std::get<0>(GetParam());
    const int cn = std::get<1>(GetParam());
    const Size sz = std::get<2>(GetParam());

    Mat src = makeTestInput(sz, depth, cn, theRNG());

    Mat src64, refSum, refSqsum, refTilted;
    src.convertTo(src64, CV_64F);
    refIntegral(src64, refSum, refSqsum, refTilted);

    const int expectedSdepth = (depth == CV_8U || depth == CV_8S || depth == CV_Bool) ? CV_32S : CV_64F;

    Mat sum, sqsum, tilted;
    cv::integral(src, sum, sqsum, tilted);

    ASSERT_EQ(CV_MAKETYPE(expectedSdepth, cn), sum.type());
    ASSERT_EQ(CV_MAKETYPE(CV_64F, cn), sqsum.type());
    ASSERT_EQ(CV_MAKETYPE(expectedSdepth, cn), tilted.type());
    ASSERT_EQ(Size(sz.width + 1, sz.height + 1), sum.size());

    Mat sum64, sqsum64, tilted64;
    sum.convertTo(sum64, CV_64F);
    sqsum.convertTo(sqsum64, CV_64F);
    tilted.convertTo(tilted64, CV_64F);

    const double tol = 1e-4;
    EXPECT_LE(cvtest::norm(sum64, refSum, NORM_INF), tol);
    EXPECT_LE(cvtest::norm(sqsum64, refSqsum, NORM_INF), tol);
    EXPECT_LE(cvtest::norm(tilted64, refTilted, NORM_INF), tol);

    // Also verify 1-output and 2-output overloads
    Mat sumOnly, sum2, sqsum2;
    cv::integral(src, sumOnly);
    cv::integral(src, sum2, sqsum2);
    EXPECT_EQ(0, cvtest::norm(sum, sumOnly, NORM_INF));
    EXPECT_EQ(0, cvtest::norm(sum, sum2, NORM_INF));
    EXPECT_EQ(0, cvtest::norm(sqsum, sqsum2, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_Integral_Depths,
    testing::Combine(
        testing::Values(CV_8S, CV_Bool, CV_16F, CV_16BF, CV_32U, CV_32S, CV_64U, CV_64S, CV_8F_E4M3FN, CV_8F_E4M3FNUZ),
        testing::Values(1, 2, 3, 4),
        testing::Values(Size(1, 1), Size(7, 5), Size(1, 9), Size(9, 1))
    )
);

static void checkExplicitSdepthSqdepthCombos(int depth, int cn, const std::vector<std::pair<int, int>>& combos)
{
    const Size sz(11, 9);
    Mat src = makeTestInput(sz, depth, cn, theRNG());
    Mat src64, refSum, refSqsum, refTilted;
    src.convertTo(src64, CV_64F);
    refIntegral(src64, refSum, refSqsum, refTilted);

    for (const auto& c : combos)
    {
        Mat sum, sqsum, tilted, s64, sq64, t64;
        cv::integral(src, sum, sqsum, tilted, c.first, c.second);
        ASSERT_EQ(CV_MAKETYPE(c.first, cn), sum.type());
        ASSERT_EQ(CV_MAKETYPE(c.second, cn), sqsum.type());
        sum.convertTo(s64, CV_64F);
        sqsum.convertTo(sq64, CV_64F);
        tilted.convertTo(t64, CV_64F);
        EXPECT_LE(cvtest::norm(s64, refSum, NORM_INF), 1e-3);
        EXPECT_LE(cvtest::norm(sq64, refSqsum, NORM_INF), 1e-2);
        EXPECT_LE(cvtest::norm(t64, refTilted, NORM_INF), 1e-3);
    }
}

TEST(Imgproc_Integral, explicit_sdepth_sqdepth_int_bool)
{
    const std::vector<std::pair<int, int>> combos = {
        { CV_32S, CV_32S }, { CV_32S, CV_32F }, { CV_32S, CV_64F },
        { CV_32F, CV_32F }, { CV_32F, CV_64F }, { CV_64F, CV_64F }
    };
    for (int depth : { CV_8S, CV_Bool })
    {
        checkExplicitSdepthSqdepthCombos(depth, 3, combos);
    }
}

TEST(Imgproc_Integral, explicit_sdepth_sqdepth_floats)
{
    const std::vector<std::pair<int, int>> combos = {
        { CV_32F, CV_32F }, { CV_32F, CV_64F }, { CV_64F, CV_64F }
    };
    for (int depth : { CV_16F, CV_16BF, CV_8F_E4M3FN, CV_8F_E4M3FNUZ })
    {
        checkExplicitSdepthSqdepthCombos(depth, 2, combos);
    }
}

typedef testing::TestWithParam<MatDepth> Imgproc_Integral_Empty;

TEST_P(Imgproc_Integral_Empty, new_depths)
{
    const int depth = GetParam();
    Mat src(0, 0, CV_MAKETYPE(depth, 2));
    Mat sum, sqsum, tilted;
    cv::integral(src, sum, sqsum, tilted);
    EXPECT_EQ(Size(1, 1), sum.size());
    EXPECT_EQ(Size(1, 1), sqsum.size());
    EXPECT_EQ(Size(1, 1), tilted.size());
    EXPECT_EQ(0.0, cv::norm(sum, NORM_INF));
    EXPECT_EQ(0.0, cv::norm(sqsum, NORM_INF));
    EXPECT_EQ(0.0, cv::norm(tilted, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(Imgproc_Integral, Imgproc_Integral_Empty,
    testing::Values(CV_8S, CV_Bool, CV_16F, CV_16BF, CV_32U, CV_32S, CV_64U, CV_64S, CV_8F_E4M3FN, CV_8F_E4M3FNUZ));

TEST(Imgproc_Integral, bool_noncanonical_raw_buffer)
{
    uchar raw[] = { 0, 2, 255, 1 };
    Mat src(2, 2, CV_Bool, raw);

    Mat sum, sqsum, tilted;
    cv::integral(src, sum, sqsum, tilted);

    Mat expectedSum = Mat_<int>({3, 3}, {
        0, 0, 0,
        0, 0, 1,
        0, 1, 3});
    Mat expectedSqsum = Mat_<double>({3, 3}, {
        0, 0, 0,
        0, 0, 1,
        0, 1, 3});
    Mat expectedTilted = Mat_<int>({3, 3}, {
        0, 0, 0,
        0, 0, 1,
        0, 2, 2});

    EXPECT_EQ(0.0, cv::norm(sum, expectedSum, NORM_INF));
    EXPECT_EQ(0.0, cv::norm(sqsum, expectedSqsum, NORM_INF));
    EXPECT_EQ(0.0, cv::norm(tilted, expectedTilted, NORM_INF));
}

}} // namespace
