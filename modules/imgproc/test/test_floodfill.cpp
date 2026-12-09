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

const int floodFillTypes[] = {
    CV_8UC1, CV_8UC3, CV_32SC1, CV_32SC3, CV_32FC1, CV_32FC3
};

static Mat makeFloodFillImage(const Mat& pixels, int type)
{
    Mat plane;
    pixels.convertTo(plane, CV_MAT_DEPTH(type));
    if (CV_MAT_CN(type) == 1)
        return plane;

    const Mat channels[] = {plane, plane, plane};
    Mat image;
    merge(channels, 3, image);
    return image;
}

TEST(Imgproc_FloodFill, accuracy)
{
    const Mat pixels = Mat_<uchar>({4, 5}, {
          0, 255, 255, 255, 255,
          0, 255,   0, 255, 255,
        255,   0,   0, 255, 255,
        255, 255, 255, 255,   0
    });

    const Scalar fillValue(17, 23, 31);
    for (int type : floodFillTypes)
    {
        SCOPED_TRACE(typeToString(type));
        const Mat src = makeFloodFillImage(pixels, type);
        for (int connectivity : {4, 8})
        {
            SCOPED_TRACE(connectivity);
            Mat expected = src.clone();
            expected(Rect(0, 0, 1, 2)).setTo(fillValue);
            if (connectivity == 8)
            {
                // The second component is reachable only across a diagonal.
                expected(Rect(2, 1, 1, 1)).setTo(fillValue);
                expected(Rect(1, 2, 2, 1)).setTo(fillValue);
            }

            Mat actual = src.clone();
            Rect bounds;
            const int area = floodFill(actual, Point(0, 0), fillValue, &bounds,
                                       Scalar(), Scalar(), connectivity);
            EXPECT_EQ(connectivity == 4 ? 2 : 5, area);
            EXPECT_EQ(connectivity == 4 ? Rect(0, 0, 1, 2) : Rect(0, 0, 3, 3), bounds);
            EXPECT_MAT_NEAR(expected, actual, 0);
        }
    }
}

TEST(Imgproc_FloodFill, mask_only_range_accuracy)
{
    const Mat pixels = Mat_<uchar>({2, 5}, {
        10, 11, 12, 13, 40,
        90, 90, 90, 90, 90
    });
    const Rect interior(1, 1, pixels.cols, pixels.rows);
    const int maskValue = 9;

    for (int type : floodFillTypes)
    {
        SCOPED_TRACE(typeToString(type));
        const Mat src = makeFloodFillImage(pixels, type);
        for (bool fixedRange : {false, true})
        {
            SCOPED_TRACE(fixedRange);
            // A floating range follows the ramp until the existing mask blocks it.
            // A fixed range compares every candidate to the seed value of 10.
            const int expectedArea = fixedRange ? 2 : 3;
            Mat mask = Mat::zeros(src.rows + 2, src.cols + 2, CV_8UC1);
            mask.at<uchar>(1, 4) = 7;
            Mat expected(mask.size(), mask.type(), Scalar(1));
            expected(interior).setTo(0);
            expected(Rect(1, 1, expectedArea, 1)).setTo(maskValue);
            expected.at<uchar>(1, 4) = 7;

            Mat actual = src.clone();
            Rect bounds;
            const int flags = 4 | (maskValue << 8) | FLOODFILL_MASK_ONLY |
                              (fixedRange ? FLOODFILL_FIXED_RANGE : 0);
            const int area = floodFill(actual, mask, Point(0, 0), Scalar(17), &bounds,
                                       Scalar::all(1), Scalar::all(1), flags);
            EXPECT_EQ(expectedArea, area);
            EXPECT_EQ(Rect(0, 0, expectedArea, 1), bounds);
            EXPECT_MAT_NEAR(expected, mask, 0);
            EXPECT_MAT_NEAR(src, actual, 0);
        }
    }
}

TEST(Imgproc_FloodFill, maskValue)
{
    const int n = 50;
    Mat img = Mat::zeros(n, n, CV_8U);
    Mat mask;

    circle(img, Point(n/2, n/2), 20, Scalar(100), 4);

    int flags = 4 + FLOODFILL_MASK_ONLY;
    floodFill(img, mask, Point(n/2 + 13, n/2), Scalar(100), NULL, Scalar(),  Scalar(), flags);

    ASSERT_EQ(1, cvtest::norm(mask.rowRange(1, n-1).colRange(1, n-1), NORM_INF));
}

}} // namespace
/* End of file. */
