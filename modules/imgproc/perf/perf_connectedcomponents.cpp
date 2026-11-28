// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

enum { CCL_CLUSTERED, CCL_SCATTERED, CCL_DENSE, CCL_EMPTY };
CV_ENUM(ConnectedComponentsMask, CCL_CLUSTERED, CCL_SCATTERED, CCL_DENSE, CCL_EMPTY)

typedef TestBaseWithParam<tuple<Size, ConnectedComponentsMask> > ConnectedComponents;

static Mat makeConnectedComponentsMask(Size size, int pattern)
{
    Mat mask = Mat::zeros(size, CV_8U);
    RNG rng(56051);
    if (pattern == CCL_CLUSTERED)
    {
        // One 12x4 rectangle per 40x40 tile gives 3% foreground in long runs.
        for (int y = 0; y + 40 <= size.height; y += 40)
        {
            for (int x = 0; x + 40 <= size.width; x += 40)
            {
                const int left = x + rng.uniform(0, 29);
                const int top = y + rng.uniform(0, 37);
                mask(Rect(left, top, 12, 4)).setTo(255);
            }
        }
    }
    else if (pattern != CCL_EMPTY)
    {
        const unsigned threshold = pattern == CCL_SCATTERED ? 7 : 128;
        for (int y = 0; y < size.height; ++y)
        {
            uchar* row = mask.ptr<uchar>(y);
            for (int x = 0; x < size.width; ++x)
                row[x] = (rng.next() >> 24) < threshold ? 255 : 0;
        }
    }
    return mask;
}

PERF_TEST_P(ConnectedComponents, connectedComponents_8u,
            Combine(Values(szVGA, sz1080p), ConnectedComponentsMask::all()))
{
    const Mat mask = makeConnectedComponentsMask(get<0>(GetParam()), get<1>(GetParam()));
    Mat labels;

    TEST_CYCLE() connectedComponents(mask, labels, 8, CV_32S, CCL_DEFAULT);

    EXPECT_EQ(countNonZero(mask), countNonZero(labels));
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(ConnectedComponents, connectedComponents_8u_with_stats,
            Combine(Values(szVGA, sz1080p), ConnectedComponentsMask::all()))
{
    const Mat mask = makeConnectedComponentsMask(get<0>(GetParam()), get<1>(GetParam()));
    Mat labels, stats, centroids;
    int nLabels = 0;

    TEST_CYCLE() nLabels = connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S, CCL_DEFAULT);

    ASSERT_GT(nLabels, 0);
    ASSERT_EQ(nLabels, stats.rows);
    EXPECT_EQ(nLabels, centroids.rows);
    const int foreground = countNonZero(mask);
    EXPECT_EQ(foreground, countNonZero(labels));
    EXPECT_EQ(static_cast<int>(mask.total()) - foreground, stats.at<int>(0, CC_STAT_AREA));
    SANITY_CHECK_NOTHING();
}

enum { CCL_SCATTERED_86400, CCL_NEAR_CAP, CCL_NOISE_LATE, CCL_NOISE_INTERIOR,
       CCL_VGA_RUNS_19201, CCL_VGA_ABOVE_PROBE_TARGET, CCL_VGA_EXACT_CAP, CCL_VGA_EXACT_CAP_PLUS_ONE,
       CCL_VGA_EARLY_REJECT, CCL_VGA_RANDOM_85, CCL_VGA_RANDOM_90, CCL_VGA_RANDOM_95,
       CCL_VGA_COHERENT_90, CCL_VGA_DENSE_STRIPES_19201, CCL_VGA_DENSE_STRIPES_PERIOD_12,
       CCL_RANDOM_90_BELOW_CUTOFF, CCL_RANDOM_90_AT_CUTOFF };
CV_ENUM(ConnectedComponentsRunBudget, CCL_SCATTERED_86400, CCL_NEAR_CAP, CCL_NOISE_LATE, CCL_NOISE_INTERIOR,
        CCL_VGA_RUNS_19201, CCL_VGA_ABOVE_PROBE_TARGET, CCL_VGA_EXACT_CAP, CCL_VGA_EXACT_CAP_PLUS_ONE,
        CCL_VGA_EARLY_REJECT, CCL_VGA_RANDOM_85, CCL_VGA_RANDOM_90, CCL_VGA_RANDOM_95,
        CCL_VGA_COHERENT_90, CCL_VGA_DENSE_STRIPES_19201, CCL_VGA_DENSE_STRIPES_PERIOD_12,
        CCL_RANDOM_90_BELOW_CUTOFF, CCL_RANDOM_90_AT_CUTOFF)

typedef TestBaseWithParam<ConnectedComponentsRunBudget> ConnectedComponentsBudget;

PERF_TEST_P(ConnectedComponentsBudget, connectedComponents_8u_with_stats_run_budget,
            ConnectedComponentsRunBudget::all())
{
    const int pattern = GetParam();
    const bool noise = pattern == CCL_NOISE_LATE || pattern == CCL_NOISE_INTERIOR;
    const bool smallBoundary = pattern == CCL_VGA_EXACT_CAP || pattern == CCL_VGA_EXACT_CAP_PLUS_ONE;
    const bool cutoff = pattern == CCL_RANDOM_90_BELOW_CUTOFF || pattern == CCL_RANDOM_90_AT_CUTOFF;
    const bool randomDense = cutoff || pattern == CCL_VGA_RANDOM_85 || pattern == CCL_VGA_RANDOM_90 ||
                             pattern == CCL_VGA_RANDOM_95;
    const bool coherentDense = pattern == CCL_VGA_COHERENT_90;
    const bool denseStripes = pattern == CCL_VGA_DENSE_STRIPES_19201 || pattern == CCL_VGA_DENSE_STRIPES_PERIOD_12;
    const bool small = smallBoundary || pattern == CCL_VGA_RUNS_19201 ||
                       pattern == CCL_VGA_ABOVE_PROBE_TARGET || pattern == CCL_VGA_EARLY_REJECT ||
                       randomDense || coherentDense || denseStripes;
    Size size = small ? szVGA : (noise ? sz2160p : sz1080p);
    if (cutoff)
    {
        // The 255-row mask is a prefix of the 256-row mask.
        size = Size(512, pattern == CCL_RANDOM_90_BELOW_CUTOFF ? 255 : 256);
    }
    Mat mask = Mat::zeros(size, CV_8U);
    if (randomDense)
    {
        const unsigned threshold = pattern == CCL_VGA_RANDOM_85 ? 218 : (pattern == CCL_VGA_RANDOM_95 ? 243 : 230);
        RNG rng(56051);
        for (int y = 0; y < mask.rows; ++y)
        {
            uchar* row = mask.ptr<uchar>(y);
            for (int x = 0; x < mask.cols; ++x)
                row[x] = (rng.next() >> 24) < threshold ? 255 : 0;
        }
    }
    else if (coherentDense)
    {
        mask.setTo(255);
        mask.colRange(288, 352).setTo(0);
    }
    else if (denseStripes)
    {
        const int period = pattern == CCL_VGA_DENSE_STRIPES_PERIOD_12 ? 12 : 16;
        for (int x = 0; x < mask.cols; x += period)
            mask.colRange(x, std::min(x + period - 2, mask.cols)).setTo(37);
        if (pattern == CCL_VGA_DENSE_STRIPES_19201)
            mask.at<uchar>(0, 3) = 0;
    }
    else if (smallBoundary)
    {
        // 160 rows give exactly 51,200 runs, with four band rows in the probe.
        for (int y = 64; y < 224; ++y)
        {
            uchar* row = mask.ptr<uchar>(y);
            for (int x = y % 2; x < mask.cols; x += 2)
                row[x] = 255;
        }
        if (pattern == CCL_VGA_EXACT_CAP_PLUS_ONE)
            mask.at<uchar>(mask.rows - 1, 0) = 255;
    }
    else if (small)
    {
        // Shift stripes on alternating rows. Splitting a stripe in the last row adds one run.
        const int spacing = pattern == CCL_VGA_RUNS_19201 ? 16 : (pattern == CCL_VGA_ABOVE_PROBE_TARGET ? 8 : 4);
        for (int y = 0; y < mask.rows; ++y)
        {
            uchar* row = mask.ptr<uchar>(y);
            for (int x = 2 * (y % 2); x < mask.cols; x += spacing)
                std::fill(row + x, row + x + spacing / 2, 255);
        }
        if (pattern != CCL_VGA_EARLY_REJECT)
            mask.at<uchar>(mask.rows - 1, 3) = 0;
    }
    else if (pattern == CCL_SCATTERED_86400)
    {
        // Select 80 distinct pixels of the same parity per row, for exactly 86,400 runs.
        RNG rng(29789);
        for (int y = 0; y < mask.rows; ++y)
        {
            uchar* row = mask.ptr<uchar>(y);
            const int parity = rng.uniform(0, 2);
            int count = 0;
            while (count < 80)
            {
                const int x = 2 * rng.uniform(0, mask.cols / 2) + parity;
                if (row[x] == 0)
                {
                    row[x] = 255;
                    ++count;
                }
            }
        }
    }
    else if (pattern == CCL_NEAR_CAP)
    {
        // 60 runs per row, or 64,800 runs overall, with 50% foreground.
        for (int x = 0; x < mask.cols; x += 32)
            mask.colRange(x, x + 16).setTo(255);
    }
    else
    {
        // Translate the same 100 rows of noise between the bottom and interior.
        const int end = pattern == CCL_NOISE_LATE ? mask.rows : 5 * mask.rows / 6;
        Mat band = mask.rowRange(end - 100, end);
        RNG rng(0);
        rng.fill(band, RNG::UNIFORM, 0, 256);
        cv::compare(band, 128, band, CMP_LT);
    }

    struct ThreadScope
    {
        const int previous = getNumThreads();
        ~ThreadScope() { setNumThreads(previous); }
    } threadScope;
    setNumThreads(1);
    Mat labels, stats, centroids;
    int nLabels = 0;
    TEST_CYCLE() nLabels = connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S, CCL_DEFAULT);

    ASSERT_GT(nLabels, 0);
    EXPECT_EQ(nLabels, stats.rows);
    EXPECT_EQ(nLabels, centroids.rows);
    const int foreground = countNonZero(mask);
    EXPECT_EQ(foreground, countNonZero(labels));
    EXPECT_EQ(static_cast<int>(mask.total()) - foreground, stats.at<int>(0, CC_STAT_AREA));
    SANITY_CHECK_NOTHING();
}

}} // namespace
