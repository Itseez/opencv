/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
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
//   * The name of the copyright holders may not be used to endorse or promote products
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

#include <limits>

namespace opencv_test { namespace {

// Seeds are eroded copies of the stored reference regions, so watershed has to re-grow the
// boundaries. The neighbouring watershed/comp.xml is not used: it is an
// "opencv-sequence-tree" holding CvSeq contours and needs the removed C API to read.
TEST(Imgproc_Watershed, regression)
{
    const string folder = string(cvtest::TS::ptr()->get_data_path());
    const string expPath = folder + "watershed/wshed_exp.png";

    Mat image = imread(folder + "inpaint/orig.png", IMREAD_COLOR);
    Mat expLabels8 = imread(expPath, IMREAD_GRAYSCALE);
    ASSERT_FALSE(image.empty()) << "Could not read " << folder << "inpaint/orig.png";
    ASSERT_FALSE(expLabels8.empty()) << "Could not read " << expPath;
    ASSERT_EQ(image.size(), expLabels8.size());

    // wshed_exp.png stores the expected labels offset by +1, so that the -1 used for
    // watershed boundaries survives being written to an 8-bit PNG.
    Mat expected;
    expLabels8.convertTo(expected, CV_32S);
    expected -= 1;                       // -1 = boundary, 1..nLabels = regions

    double maxLabel = 0;
    minMaxLoc(expected, 0, &maxLabel);
    const int nLabels = cvRound(maxLabel);
    ASSERT_GT(nLabels, 1) << "reference image does not contain several regions";

    Mat markers = Mat::zeros(expected.size(), CV_32S);
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(15, 15));
    for (int label = 1; label <= nLabels; label++)
    {
        Mat seed;
        erode(expected == label, seed, kernel);
        ASSERT_GT(countNonZero(seed), 0) << "region " << label << " vanished when eroded";
        markers.setTo(label, seed);
    }

    Mat result = markers.clone();
    watershed(image, result);

    ASSERT_EQ(expected.size(), result.size());
    ASSERT_EQ(CV_32S, result.type());

    EXPECT_EQ(0, countNonZero(result == 0)) << "watershed left pixels unlabelled";

    double minVal = 0, maxVal = 0;
    minMaxLoc(result, &minVal, &maxVal);
    EXPECT_GE(minVal, -1);
    EXPECT_LE(maxVal, nLabels) << "watershed produced a label that was never seeded";

    // Measured: ~99.6% for a correct implementation, ~78.7% if watershed does nothing.
    Mat interior = expected > 0;
    const int totalPx = countNonZero(interior);
    ASSERT_GT(totalPx, 0);
    Mat agreeMask;
    bitwise_and(result == expected, interior, agreeMask);
    const double agreement = (double)countNonZero(agreeMask) / totalPx;
    EXPECT_GT(agreement, 0.95)
        << "only " << agreement * 100 << "% of interior pixels match " << expPath;

    Mat again = markers.clone();
    watershed(image, again);
    EXPECT_EQ(0, countNonZero(again != result)) << "watershed is not deterministic";
}

static Mat watershedFaceOffsets3D()
{
    return Mat_<int>({6, 3}, {-1, 0, 0, 1, 0, 0, 0, -1, 0,
                             0, 1, 0, 0, 0, -1, 0, 0, 1});
}

TEST(Imgproc_WatershedND, masked_detour_and_unseeded_component)
{
    const int sizes[] = {2, 2, 5};
    uchar heights[] = {0, 0, 0, 2, 0, 4, 4, 4, 0, 0,
                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uchar domain[] = {1, 0, 1, 1, 1, 1, 1, 1, 0, 0,
                      0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    int seeds[] = {11, 99, 0, 0, 22, 0, 0, 0, 0, 0,
                    0,  0, 0, 0,  0, 0, 0, 0, 0, 0};
    const int expected[] = {11, 0, 22, 22, 22, 11, 11, 22, 0, 0,
                             0, 0,  0,  0,  0,  0,  0,  0, 0, 0};
    const Mat topography(3, sizes, CV_8U, heights);
    const Mat markers(3, sizes, CV_32S, seeds);
    const Mat mask(3, sizes, CV_8U, domain);
    Mat result;
    watershedND(topography, markers, mask, watershedFaceOffsets3D(), result);

    ASSERT_EQ(CV_32S, result.type());
    ASSERT_TRUE(topography.size == result.size);
    for (size_t i = 0; i < result.total(); ++i)
        EXPECT_EQ(expected[i], result.ptr<int>()[i]) << i;
    EXPECT_EQ(0, markers.at<int>(0, 0, 2));
}

TEST(Imgproc_WatershedND, boolean_mask_and_diagonal_connectivity)
{
    const int sizes[] = {2, 2, 2};
    const Mat topography(3, sizes, CV_32F, Scalar::all(0));
    Mat markers(3, sizes, CV_32S, Scalar::all(0));
    Mat mask(3, sizes, CV_Bool, Scalar::all(0));
    markers.at<int>(0, 0, 0) = 7;
    mask.at<bool>(0, 0, 0) = true;
    mask.at<bool>(1, 1, 1) = true;

    Mat result;
    watershedND(topography, markers, mask, watershedFaceOffsets3D(), result);
    EXPECT_EQ(0, result.at<int>(1, 1, 1));

    const Mat diagonals = Mat_<int>({2, 3}, {-1, -1, -1, 1, 1, 1});
    watershedND(topography, markers, mask, diagonals, result);
    EXPECT_EQ(7, result.at<int>(1, 1, 1));
    EXPECT_EQ(0, result.at<int>(0, 1, 0));
}

TEST(Imgproc_WatershedND, flat_four_dimensional_roi)
{
    const int sizes[] = {2, 1, 1, 5};
    const Mat topography(4, sizes, CV_64F, Scalar::all(0));
    const Mat mask(4, sizes, CV_8U, Scalar::all(255));
    Mat markers(4, sizes, CV_32S, Scalar::all(0));
    Mat output(4, sizes, CV_32S, Scalar::all(123));
    const Range ranges[] = {Range::all(), Range::all(), Range::all(), Range(1, 4)};
    markers.ptr<int>()[1] = 9;
    markers.ptr<int>()[3] = 2;
    Mat outputRoi = output(ranges);
    ASSERT_FALSE(outputRoi.isContinuous());
    const Mat offsets = Mat_<int>({4, 4}, {-1, 0, 0, 0, 1, 0, 0, 0,
                                           0, 0, 0, -1, 0, 0, 0, 1});
    watershedND(topography(ranges), markers(ranges), mask(ranges), offsets, outputRoi);
    const int expected[] = {123, 9, 9, 2, 123, 123, 9, 9, 2, 123};
    for (size_t i = 0; i < output.total(); ++i)
        EXPECT_EQ(expected[i], output.ptr<int>()[i]) << i;

    UMat umatOutput(4, sizes, CV_32S);
    umatOutput.getMat(ACCESS_WRITE).setTo(123);
    UMat umatOutputRoi = umatOutput(ranges);
    watershedND(topography(ranges), markers(ranges), mask(ranges), offsets, umatOutputRoi);
    const Mat mapped = umatOutput.getMat(ACCESS_READ);
    for (size_t i = 0; i < mapped.total(); ++i)
        EXPECT_EQ(expected[i], mapped.ptr<int>()[i]) << i;
}

TEST(Imgproc_WatershedND, invalid_inputs)
{
    const int sizes[] = {2, 2, 2};
    Mat topography(3, sizes, CV_32F, Scalar::all(0));
    Mat markers(3, sizes, CV_32S, Scalar::all(0));
    const Mat mask(3, sizes, CV_8U, Scalar::all(1));
    const Mat offsets = watershedFaceOffsets3D();
    Mat result;

    EXPECT_THROW(watershedND(topography, markers, mask, offsets.row(0), result), cv::Exception);
    EXPECT_THROW(watershedND(topography, markers, Mat::ones(2, 4, CV_8U), offsets, result),
                 cv::Exception);
    for (float value : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity()})
    {
        topography.at<float>(0, 0, 0) = value;
        EXPECT_THROW(watershedND(topography, markers, mask, offsets, result), cv::Exception);
    }
    topography.at<float>(0, 0, 0) = 0;
    markers.at<int>(0, 0, 0) = -1;
    EXPECT_THROW(watershedND(topography, markers, mask, offsets, result), cv::Exception);
}


TEST(Imgproc_WatershedND, rejects_fixed_output_with_wrong_depth)
{
    const int sizes[] = {2, 2, 2};
    const Mat topography(3, sizes, CV_8U, Scalar::all(0));
    Mat markers(3, sizes, CV_32S, Scalar::all(0));
    const Mat mask(3, sizes, CV_8U, Scalar::all(255));
    Mat_<uchar> labels;
    markers.at<int>(0, 0, 0) = 1000;
    EXPECT_THROW(watershedND(topography, markers, mask, watershedFaceOffsets3D(), labels),
                 cv::Exception);
}


TEST(Imgproc_WatershedND, one_dimensional_path_priority_and_output_shape)
{
    const Mat topography = Mat_<float>({6}, {0, 2, 0, 0, 2, 0});
    const Mat markers = Mat_<int>({6}, {11, 0, 0, 0, 0, 22});
    const Mat mask({6}, CV_8U, Scalar::all(255));
    const Mat offsets = Mat_<int>({2, 1}, {-1, 1});
    Mat labels(6, 1, CV_32S);

    watershedND(topography, markers, mask, offsets, labels);
    EXPECT_EQ(1, labels.dims);
    ASSERT_EQ(6u, labels.total());
    const int expected[] = {11, 11, 11, 22, 22, 22};
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(expected[i], labels.ptr<int>()[i]) << i;
}


TEST(Imgproc_WatershedND, rejects_output_with_wrong_shape)
{
    const Mat topography(6, 1, CV_8U, Scalar::all(0));
    const Mat markers = Mat_<int>({6, 1}, {7, 0, 0, 0, 0, 0});
    const Mat mask(6, 1, CV_8U, Scalar::all(255));
    const Mat offsets = Mat_<int>({2, 2}, {-1, 0, 1, 0});

    Matx<int, 1, 6> transposed;
    EXPECT_THROW(watershedND(topography, markers, mask, offsets, transposed), cv::Exception);
    std::vector<int> vector;
    EXPECT_THROW(watershedND(topography, markers, mask, offsets, vector), cv::Exception);

    Matx<int, 6, 1> sameShape;
    watershedND(topography, markers, mask, offsets, sameShape);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(7, sameShape(i, 0));

    const Mat offsets1D = Mat_<int>({2, 1}, {-1, 1});
    watershedND(topography.reshape(1, {6}), markers.reshape(1, {6}),
                mask.reshape(1, {6}), offsets1D, vector);
    EXPECT_EQ(std::vector<int>(6, 7), vector);
}

TEST(Imgproc_WatershedND, umat_inputs_can_be_output)
{
    const Mat topography(2, 3, CV_8U, Scalar::all(0));
    const Mat mask(2, 3, CV_8U, Scalar::all(255));
    const Mat offsets = Mat_<int>({4, 2}, {-1, 0, 0, -1, 0, 1, 1, 0});
    const Mat seeds = Mat_<int>({2, 3}, {1000, 0, 0, 0, 0, 0});
    UMat markers;
    seeds.copyTo(markers);

    watershedND(topography, markers, mask, offsets, markers);
    EXPECT_EQ(0, countNonZero(markers.getMat(ACCESS_READ) != 1000));

    UMat aliasedTopography;
    topography.copyTo(aliasedTopography);
    watershedND(aliasedTopography, seeds, mask, offsets, aliasedTopography);
    ASSERT_EQ(CV_32S, aliasedTopography.type());
    EXPECT_EQ(0, countNonZero(aliasedTopography.getMat(ACCESS_READ) != 1000));
}

}} // namespace
