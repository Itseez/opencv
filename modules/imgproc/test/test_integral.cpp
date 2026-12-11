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
    const int channels[] = { 1, 3, 4 };
    const Size sizes[] = { Size(1, 1), Size(7, 5), Size(19, 13) };

    for (size_t di = 0; di < sizeof(combos) / sizeof(combos[0]); ++di)
    {
        const int depth = combos[di].depth;
        const int sdepth = combos[di].sdepth;
        const int sqdepth = combos[di].sqdepth;

        double minVal = 0.0;
        double maxVal = 200.0;
        if (depth == CV_16S)
        {
            minVal = -200.0;
            maxVal = 200.0;
        }
        else if (depth == CV_16U)
        {
            minVal = 0.0;
            maxVal = 500.0;
        }
        else if (depth == CV_32F || depth == CV_64F)
        {
            minVal = -5.0;
            maxVal = 5.0;
        }

        const double tolSum = (sdepth == CV_32F && depth >= CV_32F) ? 5e-4 : ((sdepth == CV_64F && depth >= CV_32F) ? 1e-11 : 0.0);
        const double tolSq = (sqdepth == CV_32F && depth >= CV_32F) ? 2e-3 : ((sqdepth == CV_64F && depth >= CV_32F) ? 1e-10 : 0.0);

        for (size_t ci = 0; ci < sizeof(channels) / sizeof(channels[0]); ++ci)
        {
            const int cn = channels[ci];
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si)
            {
                const Size sz = sizes[si];
                Mat parent(sz.height + 4, sz.width + 6, CV_MAKETYPE(depth, cn));
                rng.fill(parent, RNG::UNIFORM, Scalar::all(minVal), Scalar::all(maxVal));

                Mat src = (si == 2) ? parent(Rect(3, 2, sz.width, sz.height)) : parent(Rect(0, 0, sz.width, sz.height)).clone();
                Mat refSum, refSq;
                calcIntegralRef(src, refSum, refSq, sdepth, sqdepth);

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

}} // namespace
