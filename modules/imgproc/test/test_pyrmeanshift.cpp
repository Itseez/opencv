// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

static cv::Mat makeMeanShiftInput()
{
    const cv::Vec3b colors[] = {
        cv::Vec3b(25, 38, 52), cv::Vec3b(200, 203, 215),
        cv::Vec3b(90, 48, 142), cv::Vec3b(137, 174, 36)
    };
    cv::Mat image(61, 127, CV_8UC3);
    for (int y = 0; y < image.rows; ++y)
    {
        cv::Vec3b* row = image.ptr<cv::Vec3b>(y);
        for (int x = 0; x < image.cols; ++x)
        {
            const cv::Vec3b base = colors[(x / 19 + y / 11) % 4];
            row[x] = cv::Vec3b(
                static_cast<uchar>(base[0] + (x + 2 * y) % 19),
                static_cast<uchar>(base[1] + (2 * x + y) % 17),
                static_cast<uchar>(base[2] + (x + y) % 13));
        }
    }
    return image;
}

// Adapted from the level-zero scalar path in modules/imgproc/src/segmentation.cpp
// at OpenCV commit 7b8011cda0496982d4f7c79c7c4bcef2f9aa11f4, before vectorization.
static cv::Mat meanShiftScalarLevelZero(const cv::Mat& src, double sp0, double sr,
                                       const cv::TermCriteria& termcrit)
{
    const float sp = std::max(static_cast<float>(sp0), 1.f);
    const int isr2 = cvRound(sr * sr);
    int tab[768];
    for (int i = 0; i < 768; ++i)
        tab[i] = (i - 255) * (i - 255);

    cv::Mat dst(src.size(), src.type());
    for (int py = 0; py < src.rows; ++py)
    {
        const uchar* psptr = src.ptr<uchar>(py);
        uchar* pdptr = dst.ptr<uchar>(py);
        for (int px = 0; px < src.cols; ++px, psptr += 3, pdptr += 3)
        {
            int x0 = px, y0 = py;
            int c0 = psptr[0], c1 = psptr[1], c2 = psptr[2];

            for (int iter = 0; iter < termcrit.maxCount; ++iter)
            {
                const int minx = std::max(cvRound(x0 - sp), 0);
                const int miny = std::max(cvRound(y0 - sp), 0);
                const int maxx = std::min(cvRound(x0 + sp), src.cols - 1);
                const int maxy = std::min(cvRound(y0 + sp), src.rows - 1);
                int s0 = 0, s1 = 0, s2 = 0, sx = 0, sy = 0;
                int count = 0;

                for (int y = miny; y <= maxy; ++y)
                {
                    int row_count = 0;
                    const uchar* ptr = src.ptr<uchar>(y) + minx * 3;
                    for (int x = minx; x <= maxx; ++x, ptr += 3)
                    {
                        const int t0 = ptr[0], t1 = ptr[1], t2 = ptr[2];
                        if (tab[t0 - c0 + 255] + tab[t1 - c1 + 255] + tab[t2 - c2 + 255] <= isr2)
                        {
                            s0 += t0;
                            s1 += t1;
                            s2 += t2;
                            sx += x;
                            ++row_count;
                        }
                    }
                    count += row_count;
                    sy += y * row_count;
                }

                if (count == 0)
                    break;

                const double icount = 1.0 / count;
                const int x1 = cvRound(sx * icount);
                const int y1 = cvRound(sy * icount);
                s0 = cvRound(s0 * icount);
                s1 = cvRound(s1 * icount);
                s2 = cvRound(s2 * icount);

                const bool stop_flag = (x0 == x1 && y0 == y1)
                    || std::abs(x1 - x0) + std::abs(y1 - y0) + tab[s0 - c0 + 255]
                        + tab[s1 - c1 + 255] + tab[s2 - c2 + 255] <= termcrit.epsilon;
                x0 = x1;
                y0 = y1;
                c0 = s0;
                c1 = s1;
                c2 = s2;

                if (stop_flag)
                    break;
            }

            pdptr[0] = static_cast<uchar>(c0);
            pdptr[1] = static_cast<uchar>(c1);
            pdptr[2] = static_cast<uchar>(c2);
        }
    }
    return dst;
}

typedef testing::TestWithParam<std::tuple<int, int> > Imgproc_PyrMeanShift;

TEST_P(Imgproc_PyrMeanShift, matchesScalarReferenceLevelZero)
{
    const int sp = std::get<0>(GetParam());
    const int sr = std::get<1>(GetParam());
    SCOPED_TRACE(testing::Message() << "sp=" << sp << ", sr=" << sr);
    const cv::Mat src = makeMeanShiftInput();
    const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 5, 1.0);

    const cv::Mat expected = meanShiftScalarLevelZero(src, sp, sr, criteria);
    cv::Mat actual;
    cv::pyrMeanShiftFiltering(src, actual, sp, sr, 0, criteria);

    ASSERT_EQ(expected.size(), actual.size());
    ASSERT_EQ(expected.type(), actual.type());
    EXPECT_EQ(0.0, cv::norm(expected, actual, cv::NORM_INF));
}

INSTANTIATE_TEST_CASE_P(WindowRadii, Imgproc_PyrMeanShift,
                        testing::Combine(testing::Values(8, 10, 20), testing::Values(20, 40, 255, 256)));

}} // namespace
