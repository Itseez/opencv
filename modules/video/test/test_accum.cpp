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

typedef testing::TestWithParam<tuple<Size, int, int> > Video_Acc_Cn4;

TEST_P(Video_Acc_Cn4, accuracy)
{
    const Size size = get<0>(GetParam());
    const int pattern = get<1>(GetParam());
    const int srcType = get<2>(GetParam());

    RNG& rng = theRNG();

    Mat src(size, srcType);
    Mat dst(size, CV_32FC4);
    Mat mask(size, CV_8UC1);

    if (srcType == CV_8UC4)
        rng.fill(src, RNG::UNIFORM, Scalar::all(0), Scalar::all(256));
    else
        rng.fill(src, RNG::UNIFORM, Scalar::all(-10.0), Scalar::all(10.0));

    rng.fill(dst, RNG::UNIFORM, Scalar::all(-1000.0), Scalar::all(1000.0));

    for (int y = 0; y < mask.rows; ++y)
    {
        uchar* row = mask.ptr<uchar>(y);

        for (int x = 0; x < mask.cols; ++x)
        {
            switch (pattern)
            {
            case 0:
                row[x] = 0;
                break;
            case 1:
                row[x] = 255;
                break;
            case 2:
                row[x] = ((x + y) % 2) ? 255 : 0;
                break;
            case 3:
                row[x] = ((x * 13 + y * 7) % 5) ? 255 : 0;
                break;
            default:
                row[x] = ((x * 17 + y * 11) % 3) ? 255 : 0;
                break;
            }
        }
    }

    Mat dstRef = dst.clone();

    if (srcType == CV_32FC4)
    {
        for (int y = 0; y < src.rows; ++y)
        {
            const Vec4f* srcRow = src.ptr<Vec4f>(y);
            Vec4f* dstRefRow = dstRef.ptr<Vec4f>(y);
            const uchar* maskRow = mask.ptr<uchar>(y);

            for (int x = 0; x < src.cols; ++x)
            {
                if (maskRow[x])
                {
                    for (int c = 0; c < 4; ++c)
                        dstRefRow[x][c] += srcRow[x][c];
                }
            }
        }
    }
    else
    {
        CV_Assert(srcType == CV_8UC4);

        for (int y = 0; y < src.rows; ++y)
        {
            const Vec4b* srcRow = src.ptr<Vec4b>(y);
            Vec4f* dstRefRow = dstRef.ptr<Vec4f>(y);
            const uchar* maskRow = mask.ptr<uchar>(y);

            for (int x = 0; x < src.cols; ++x)
            {
                if (maskRow[x])
                {
                    for (int c = 0; c < 4; ++c)
                        dstRefRow[x][c] += static_cast<float>(srcRow[x][c]);
                }
            }
        }
    }

    cv::accumulate(src, dst, mask);

    const double err = cv::norm(dst, dstRef, NORM_INF);

    EXPECT_EQ(0.0, err)
        << "size=" << size
        << ", pattern=" << pattern
        << ", srcType=" << srcType;
}

INSTANTIATE_TEST_CASE_P(Accumulate,
    Video_Acc_Cn4,
    testing::Combine(
        testing::Values(Size(1, 1),
                        Size(3, 5),
                        Size(17, 7),
                        Size(37, 19),
                        Size(128, 16),
                        Size(641, 37)),
        testing::Values(0, 1, 2, 3, 4),
        testing::Values(CV_32FC4, CV_8UC4)));

// Size, (source depth, accumulator depth), channels, use mask, use ROI
typedef tuple<Size, tuple<int, int>, int, bool, bool> AccParams;

// Position of the ROI inside its parent matrix
static const Point roiOffset(1, 2);

// Random matrix. With useRoi it is a non-continuous view into a larger one.
static Mat randomMat(Size size, int type, double low, double high, bool useRoi)
{
    const Size parentSize = useRoi ? Size(size.width + 3, size.height + 4) : size;

    Mat parent(parentSize, type);
    theRNG().fill(parent, RNG::UNIFORM, Scalar::all(low), Scalar::all(high));
    return useRoi ? parent(Rect(roiOffset, size)) : parent;
}

static Mat randomSource(Size size, int type, bool useRoi)
{
    const int depth = CV_MAT_DEPTH(type);
    const double low = depth == CV_8U || depth == CV_16U ? 0 : -10;
    const double high = depth == CV_8U ? 256 : depth == CV_16U ? 65536 : 10;

    return randomMat(size, type, low, high, useRoi);
}

class AccumulateBase : public testing::TestWithParam<AccParams>
{
protected:
    void SetUp() CV_OVERRIDE
    {
        size = get<0>(GetParam());
        srcType = CV_MAKETYPE(get<0>(get<1>(GetParam())), get<2>(GetParam()));
        dstType = CV_MAKETYPE(get<1>(get<1>(GetParam())), get<2>(GetParam()));

        useRoi = get<4>(GetParam());

        dst = randomMat(size, dstType, -1000, 1000, useRoi);
        dst.copyTo(dstBefore);

        // keep the whole parent matrix, to detect writes outside of the ROI
        Size wholeSize;
        Point offset;
        dst.locateROI(wholeSize, offset);
        dstParent = dst;
        dstParent.adjustROI(offset.y, wholeSize.height - offset.y - size.height,
                            offset.x, wholeSize.width - offset.x - size.width);
        dstParent.copyTo(dstParentBefore);

        if (get<3>(GetParam()))
            mask = randomMat(size, CV_8UC1, 0, 2, useRoi);
    }

    // Selected pixels must become keep * dstBefore + term, others must not change.
    // term is a CV_64F matrix with the same size and channels as dst.
    void check(double keep, const Mat& term) const
    {
        Mat before, after;
        dstBefore.convertTo(before, CV_64F);
        dst.convertTo(after, CV_64F);

        const double eps = CV_MAT_DEPTH(dstType) == CV_32F ? 1e-6 : 1e-12;
        const int cn = dst.channels();

        for (int y = 0; y < size.height; ++y)
        {
            for (int x = 0; x < size.width; ++x)
            {
                const bool selected = mask.empty() || mask.at<uchar>(y, x) != 0;

                for (int c = 0; c < cn; ++c)
                {
                    const double old = before.ptr<double>(y)[x * cn + c];
                    const double t = term.ptr<double>(y)[x * cn + c];
                    const double expected = selected ? keep * old + t : old;
                    // rounding scales with the old value, even when keep is 0
                    const double tolerance =
                        selected ? eps * (std::abs(old) + std::abs(t)) : 0;

                    ASSERT_NEAR(expected, after.ptr<double>(y)[x * cn + c], tolerance)
                        << "y=" << y << ", x=" << x << ", channel=" << c;
                }
            }
        }

        if (useRoi)
        {
            // with the old ROI content restored, the parent must be unchanged
            Mat outside = dstParent.clone();
            dstBefore.copyTo(outside(Rect(roiOffset, size)));
            ASSERT_EQ(0.0, cv::norm(outside, dstParentBefore, NORM_INF));
        }
    }

    Size size;
    int srcType, dstType;
    bool useRoi;
    Mat dst, dstBefore, dstParent, dstParentBefore, mask;
};

typedef AccumulateBase Video_Acc;
typedef AccumulateBase Video_AccSquared;
typedef AccumulateBase Video_AccProduct;
typedef AccumulateBase Video_RunningAvg;

TEST_P(Video_Acc, accuracy)
{
    const Mat src = randomSource(size, srcType, useRoi);

    cv::accumulate(src, dst, mask);

    Mat term;
    src.convertTo(term, CV_64F);
    check(1.0, term);
}

TEST_P(Video_AccSquared, accuracy)
{
    const Mat src = randomSource(size, srcType, useRoi);

    cv::accumulateSquare(src, dst, mask);

    Mat src64, term;
    src.convertTo(src64, CV_64F);
    cv::multiply(src64, src64, term);
    check(1.0, term);
}

TEST_P(Video_AccProduct, accuracy)
{
    const Mat src1 = randomSource(size, srcType, useRoi);
    const Mat src2 = randomSource(size, srcType, useRoi);

    cv::accumulateProduct(src1, src2, dst, mask);

    Mat src1_64, src2_64, term;
    src1.convertTo(src1_64, CV_64F);
    src2.convertTo(src2_64, CV_64F);
    cv::multiply(src1_64, src2_64, term);
    check(1.0, term);
}

TEST_P(Video_RunningAvg, accuracy)
{
    const Mat src = randomSource(size, srcType, useRoi);
    // exactly representable, so float and double kernels use the same weight
    const double alphas[] = { 0.0, 0.25, 1.0 };

    for (double alpha : alphas)
    {
        SCOPED_TRACE(cv::format("alpha=%g", alpha));
        dstBefore.copyTo(dst);

        cv::accumulateWeighted(src, dst, alpha, mask);

        Mat term;
        src.convertTo(term, CV_64F, alpha);
        check(1.0 - alpha, term);
    }
}

static const auto accumulateParams = testing::Combine(
    testing::Values(Size(1, 1), Size(3, 5), Size(17, 7), Size(128, 16), Size(641, 37)),
    testing::Values(make_tuple((int)CV_8U, (int)CV_32F),
                    make_tuple((int)CV_8U, (int)CV_64F),
                    make_tuple((int)CV_16U, (int)CV_32F),
                    make_tuple((int)CV_16U, (int)CV_64F),
                    make_tuple((int)CV_32F, (int)CV_32F),
                    make_tuple((int)CV_32F, (int)CV_64F),
                    make_tuple((int)CV_64F, (int)CV_64F)),
    testing::Values(1, 3, 4),
    testing::Bool(),
    testing::Bool());

INSTANTIATE_TEST_CASE_P(Accumulate, Video_Acc, accumulateParams);
INSTANTIATE_TEST_CASE_P(Accumulate, Video_AccSquared, accumulateParams);
INSTANTIATE_TEST_CASE_P(Accumulate, Video_AccProduct, accumulateParams);
INSTANTIATE_TEST_CASE_P(Accumulate, Video_RunningAvg, accumulateParams);

}} // namespace
