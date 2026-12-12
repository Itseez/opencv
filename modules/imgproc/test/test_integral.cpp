// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

template <typename SrcT, typename SumT, typename SqSumT>
static void calcIntegralSumSqImpl(const Mat& src, Mat& sum, Mat& sqsum)
{
    const int rows = src.rows;
    const int cols = src.cols;
    const int cn = src.channels();

    sum.create(rows + 1, cols + 1, CV_MAKETYPE(DataType<SumT>::depth, cn));
    sqsum.create(rows + 1, cols + 1, CV_MAKETYPE(DataType<SqSumT>::depth, cn));
    sum.setTo(Scalar::all(0));
    sqsum.setTo(Scalar::all(0));

    for (int r = 1; r <= rows; ++r)
    {
        const SrcT* srow = src.ptr<SrcT>(r - 1);
        SumT* sumCur = sum.ptr<SumT>(r);
        const SumT* sumPrev = sum.ptr<SumT>(r - 1);
        SqSumT* sqCur = sqsum.ptr<SqSumT>(r);
        const SqSumT* sqPrev = sqsum.ptr<SqSumT>(r - 1);

        for (int c = 1; c <= cols; ++c)
        {
            for (int ch = 0; ch < cn; ++ch)
            {
                const int idx = c * cn + ch;
                const int leftIdx = (c - 1) * cn + ch;
                const double val = static_cast<double>(srow[leftIdx]);
                sumCur[idx] = static_cast<SumT>(
                    val + static_cast<double>(sumCur[leftIdx]) + static_cast<double>(sumPrev[idx]) - static_cast<double>(sumPrev[leftIdx]));
                sqCur[idx] = static_cast<SqSumT>(
                    val * val + static_cast<double>(sqCur[leftIdx]) + static_cast<double>(sqPrev[idx]) - static_cast<double>(sqPrev[leftIdx]));
            }
        }
    }
}

template <typename SrcT, typename SumT>
static void dispatchSqDepth(const Mat& src, Mat& sum, Mat& sqsum, int sqdepth)
{
    switch (sqdepth)
    {
    case CV_32S:
        calcIntegralSumSqImpl<SrcT, SumT, int>(src, sum, sqsum);
        break;
    case CV_32F:
        calcIntegralSumSqImpl<SrcT, SumT, float>(src, sum, sqsum);
        break;
    case CV_64F:
        calcIntegralSumSqImpl<SrcT, SumT, double>(src, sum, sqsum);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported sqdepth in test helper");
    }
}

template <typename SrcT>
static void dispatchSumDepth(const Mat& src, Mat& sum, Mat& sqsum, int sdepth, int sqdepth)
{
    switch (sdepth)
    {
    case CV_32S:
        dispatchSqDepth<SrcT, int>(src, sum, sqsum, sqdepth);
        break;
    case CV_32F:
        dispatchSqDepth<SrcT, float>(src, sum, sqsum, sqdepth);
        break;
    case CV_64F:
        dispatchSqDepth<SrcT, double>(src, sum, sqsum, sqdepth);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported sdepth in test helper");
    }
}

static void calcIntegralRef(const Mat& src, Mat& sum, Mat& sqsum, int sdepth, int sqdepth)
{
    switch (src.depth())
    {
    case CV_8U:
        dispatchSumDepth<uchar>(src, sum, sqsum, sdepth, sqdepth);
        break;
    case CV_16U:
        dispatchSumDepth<ushort>(src, sum, sqsum, sdepth, sqdepth);
        break;
    case CV_16S:
        dispatchSumDepth<short>(src, sum, sqsum, sdepth, sqdepth);
        break;
    case CV_32F:
        dispatchSumDepth<float>(src, sum, sqsum, sdepth, sqdepth);
        break;
    case CV_64F:
        dispatchSumDepth<double>(src, sum, sqsum, sdepth, sqdepth);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported src depth in test helper");
    }
}

TEST(Imgproc_Integral, accuracy)
{
    struct DepthCombo
    {
        int depth;
        int sdepth;
        int sqdepth;
    };
    const DepthCombo combos[] = {
        { CV_8U,  CV_32S, CV_64F },
        { CV_8U,  CV_32S, CV_32F },
        { CV_8U,  CV_32S, CV_32S },
        { CV_8U,  CV_32F, CV_64F },
        { CV_8U,  CV_32F, CV_32F },
        { CV_8U,  CV_64F, CV_64F },
        { CV_16U, CV_64F, CV_64F },
        { CV_16S, CV_64F, CV_64F },
        { CV_32F, CV_32F, CV_64F },
        { CV_32F, CV_32F, CV_32F },
        { CV_32F, CV_64F, CV_64F },
        { CV_64F, CV_64F, CV_64F }
    };

    RNG& rng = theRNG();
    const int channels[] = { 1, 2, 3, 4 };
    const Size sizes[] = { Size(1, 1), Size(7, 5), Size(19, 13), Size(131, 17) };

    for (size_t di = 0; di < sizeof(combos) / sizeof(combos[0]); ++di)
    {
        const int depth = combos[di].depth;
        const int sdepth = combos[di].sdepth;
        const int sqdepth = combos[di].sqdepth;

        double minVal = 0.0;
        double maxVal = 256.0;
        if (depth == CV_16S)
        {
            minVal = -32768.0;
            maxVal = 32768.0;
        }
        else if (depth == CV_16U)
        {
            minVal = 0.0;
            maxVal = 65536.0;
        }
        else if (depth == CV_32F || depth == CV_64F)
        {
            minVal = -5.0;
            maxVal = 5.0;
        }

        for (size_t ci = 0; ci < sizeof(channels) / sizeof(channels[0]); ++ci)
        {
            const int cn = channels[ci];
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si)
            {
                const Size sz = sizes[si];
                Mat parent(sz.height + 4, sz.width + 6, CV_MAKETYPE(depth, cn));
                rng.fill(parent, RNG::UNIFORM, Scalar::all(minVal), Scalar::all(maxVal));

                Mat src = (si >= 2) ? parent(Rect(3, 2, sz.width, sz.height)) : parent(Rect(0, 0, sz.width, sz.height)).clone();
                Mat refSum, refSq;
                calcIntegralRef(src, refSum, refSq, sdepth, sqdepth);

                const double tolSum = (sdepth == CV_32F && depth >= CV_32F)
                    ? std::max(5e-4, cvtest::norm(refSum, NORM_INF) * 1e-5)
                    : ((sdepth == CV_64F && depth >= CV_32F) ? std::max(1e-11, cvtest::norm(refSum, NORM_INF) * 1e-12) : 0.0);
                const double tolSq = (sqdepth == CV_32F)
                    ? std::max(2e-3, cvtest::norm(refSq, NORM_INF) * 1e-5)
                    : ((sqdepth == CV_64F && depth >= CV_32F) ? std::max(1e-10, cvtest::norm(refSq, NORM_INF) * 1e-12) : 0.0);

                Mat sum1;
                cv::integral(src, sum1, sdepth);
                EXPECT_LE(cvtest::norm(sum1, refSum, NORM_INF), tolSum)
                    << "1-arg integral mismatch: depth=" << depth << " sdepth=" << sdepth << " cn=" << cn << " size=" << sz;

                Mat sum2, sq2;
                cv::integral(src, sum2, sq2, sdepth, sqdepth);
                EXPECT_LE(cvtest::norm(sum2, refSum, NORM_INF), tolSum)
                    << "2-arg sum mismatch: depth=" << depth << " sdepth=" << sdepth << " cn=" << cn << " size=" << sz;
                EXPECT_LE(cvtest::norm(sq2, refSq, NORM_INF), tolSq)
                    << "2-arg sqsum mismatch: depth=" << depth << " sqdepth=" << sqdepth << " cn=" << cn << " size=" << sz;
            }
        }
    }
}

template <typename SrcT, typename SumT>
static void calcTiltedRefImpl(const Mat& src, Mat& tilted)
{
    const int rows = src.rows;
    const int cols = src.cols;
    const int cn = src.channels();

    tilted.create(rows + 1, cols + 1, CV_MAKETYPE(DataType<SumT>::depth, cn));
    tilted.setTo(Scalar::all(0));

    for (int y = 1; y <= rows; ++y)
    {
        SumT* trow = tilted.ptr<SumT>(y);
        for (int x = 0; x <= cols; ++x)
        {
            for (int ch = 0; ch < cn; ++ch)
            {
                double acc = 0.0;
                for (int r = 0; r < y; ++r)
                {
                    const int d = y - r;
                    const int c0 = std::max(0, x - d);
                    const int c1 = std::min(cols, x + d - 1);
                    const SrcT* srow = src.ptr<SrcT>(r);
                    for (int c = c0; c < c1; ++c)
                        acc += static_cast<double>(srow[c * cn + ch]);
                }
                trow[x * cn + ch] = static_cast<SumT>(acc);
            }
        }
    }
}

template <typename SrcT>
static void dispatchTiltedSumDepth(const Mat& src, Mat& tilted, int sdepth)
{
    switch (sdepth)
    {
    case CV_32S:
        calcTiltedRefImpl<SrcT, int>(src, tilted);
        break;
    case CV_32F:
        calcTiltedRefImpl<SrcT, float>(src, tilted);
        break;
    case CV_64F:
        calcTiltedRefImpl<SrcT, double>(src, tilted);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported tilted sdepth in test helper");
    }
}

static void calcTiltedRef(const Mat& src, Mat& tilted, int sdepth)
{
    switch (src.depth())
    {
    case CV_8U:
        dispatchTiltedSumDepth<uchar>(src, tilted, sdepth);
        break;
    case CV_16U:
        dispatchTiltedSumDepth<ushort>(src, tilted, sdepth);
        break;
    case CV_16S:
        dispatchTiltedSumDepth<short>(src, tilted, sdepth);
        break;
    case CV_32F:
        dispatchTiltedSumDepth<float>(src, tilted, sdepth);
        break;
    case CV_64F:
        dispatchTiltedSumDepth<double>(src, tilted, sdepth);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "Unsupported src depth in tilted helper");
    }
}

TEST(Imgproc_Integral, tilted)
{
    struct TiltedCase
    {
        int depth;
        int sdepth;
        int sqdepth;
    };
    const TiltedCase cases[] = {
        { CV_8U,  CV_32S, CV_64F },
        { CV_8U,  CV_32F, CV_32F },
        { CV_8U,  CV_64F, CV_64F },
        { CV_16U, CV_64F, CV_64F },
        { CV_16S, CV_64F, CV_64F },
        { CV_32F, CV_32F, CV_32F },
        { CV_32F, CV_64F, CV_64F },
        { CV_64F, CV_64F, CV_64F }
    };

    RNG& rng = theRNG();
    const int channels[] = { 1, 3 };
    const Size sizes[] = { Size(1, 1), Size(7, 5), Size(15, 11) };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci)
    {
        const int depth = cases[ci].depth;
        const int sdepth = cases[ci].sdepth;
        const int sqdepth = cases[ci].sqdepth;

        double minVal = 0.0;
        double maxVal = 100.0;
        if (depth == CV_16S)
        {
            minVal = -100.0;
            maxVal = 100.0;
        }
        else if (depth == CV_32F || depth == CV_64F)
        {
            minVal = -4.0;
            maxVal = 4.0;
        }

        const double tolSum = (sdepth == CV_32F && depth >= CV_32F) ? 5e-4 : ((sdepth == CV_64F && depth >= CV_32F) ? 1e-11 : 0.0);
        const double tolSq = (sqdepth == CV_32F && depth >= CV_32F) ? 2e-3 : ((sqdepth == CV_64F && depth >= CV_32F) ? 1e-10 : 0.0);

        for (size_t chi = 0; chi < sizeof(channels) / sizeof(channels[0]); ++chi)
        {
            const int cn = channels[chi];
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si)
            {
                const Size sz = sizes[si];
                Mat src(sz, CV_MAKETYPE(depth, cn));
                rng.fill(src, RNG::UNIFORM, Scalar::all(minVal), Scalar::all(maxVal));

                Mat refSum, refSq, refTilted;
                calcIntegralRef(src, refSum, refSq, sdepth, sqdepth);
                calcTiltedRef(src, refTilted, sdepth);

                Mat sum, sqsum, tilted;
                cv::integral(src, sum, sqsum, tilted, sdepth, sqdepth);
                EXPECT_LE(cvtest::norm(sum, refSum, NORM_INF), tolSum)
                    << "tilted sum mismatch: depth=" << depth << " sdepth=" << sdepth << " cn=" << cn << " size=" << sz;
                EXPECT_LE(cvtest::norm(sqsum, refSq, NORM_INF), tolSq)
                    << "tilted sqsum mismatch: depth=" << depth << " sqdepth=" << sqdepth << " cn=" << cn << " size=" << sz;
                EXPECT_LE(cvtest::norm(tilted, refTilted, NORM_INF), tolSum)
                    << "tilted mismatch: depth=" << depth << " sdepth=" << sdepth << " cn=" << cn << " size=" << sz;
            }
        }
    }
}

TEST(Imgproc_Integral, edgeCases)
{
    Mat emptySrc;
    Mat emptySum, emptySq, emptyTilted;
    cv::integral(emptySrc, emptySum, emptySq, emptyTilted, CV_32S, CV_64F);
    EXPECT_EQ(Size(1, 1), emptySum.size());
    EXPECT_EQ(Size(1, 1), emptySq.size());
    EXPECT_EQ(Size(1, 1), emptyTilted.size());
    EXPECT_EQ(0.0, cvtest::norm(emptySum, NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(emptySq, NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(emptyTilted, NORM_INF));

    const Size thinSizes[] = { Size(1, 8), Size(8, 1) };
    RNG& rng = theRNG();
    for (size_t si = 0; si < sizeof(thinSizes) / sizeof(thinSizes[0]); ++si)
    {
        Mat src(thinSizes[si], CV_8UC3);
        rng.fill(src, RNG::UNIFORM, Scalar::all(0), Scalar::all(255));

        Mat refSum, refSq, refTilted;
        calcIntegralRef(src, refSum, refSq, CV_32S, CV_64F);
        calcTiltedRef(src, refTilted, CV_32S);

        Mat sum, sqsum, tilted;
        cv::integral(src, sum, sqsum, tilted, CV_32S, CV_64F);
        EXPECT_EQ(0.0, cvtest::norm(sum, refSum, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(sqsum, refSq, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(tilted, refTilted, NORM_INF));
    }
}

}} // namespace
