// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/video/background_segm.hpp"

namespace opencv_test { namespace {

using namespace cv;

///////////////////////// MOG2 //////////////////////////////
TEST(BackgroundSubtractorMOG2, KnownForegroundMaskShadowsTrue)
{
    Ptr<BackgroundSubtractorMOG2> mog2 = createBackgroundSubtractorMOG2(500, 16, true);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), -1);

    Mat output;
    mog2->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorMOG2, KnownForegroundMaskShadowsFalse)
{
    Ptr<BackgroundSubtractorMOG2> mog2 = createBackgroundSubtractorMOG2(500, 16, false);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    mog2->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

///////////////////////// KNN //////////////////////////////

TEST(BackgroundSubtractorKNN, KnownForegroundMaskShadowsTrue)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(500, 400.0, true);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    knn->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorKNN, KnownForegroundMaskShadowsFalse)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(500, 400.0, false);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    knn->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorKNN, freezeModelZeroLearningRateAndGrayscaleBg)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(10, 400.0, false);

    Mat bg(32, 32, CV_8UC1, Scalar(50));
    Mat fg(32, 32, CV_8UC1, Scalar(200));
    Mat fgmask;

    // Train background on CV_8UC1
    for (int i = 0; i < 10; i++)
        knn->apply(bg, fgmask);

    // Freeze model with learningRate == 0.0 (previously caused log(1-0)=0 division by zero / UB)
    for (int i = 0; i < 20; i++)
        knn->apply(fg, fgmask, 0.0);

    // Foreground should still be detected because the model was frozen
    EXPECT_EQ(32 * 32, countNonZero(fgmask));

    // getBackgroundImage on CV_8UC1 (previously read 3 bytes via Vec3b(mean_m) past bgmodel)
    Mat bgImage;
    knn->getBackgroundImage(bgImage);
    EXPECT_EQ(CV_8UC1, bgImage.type());
    EXPECT_EQ(50, bgImage.at<uchar>(31, 31));
}

TEST(BackgroundSubtractorKNN, shadowDetectionSkipsZeroSample)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(10, 400.0, true);
    knn->setkNNSamples(1);
    knn->setShadowValue(127);

    Mat black(16, 16, CV_8UC3, Scalar(0, 0, 0));
    Mat bright(16, 16, CV_8UC3, Scalar(200, 200, 200));
    Mat shadow(16, 16, CV_8UC3, Scalar(120, 120, 120));
    Mat fgmask;

    // Populate model with a zero sample at slot 0, followed by bright samples
    knn->apply(black, fgmask);
    knn->apply(bright, fgmask);
    knn->apply(bright, fgmask);

    // Shadow of bright should be detected (127), not aborted at the zero sample (255)
    knn->apply(shadow, fgmask, 0.0);
    EXPECT_EQ(127, fgmask.at<uchar>(0, 0));
}

}} // namespace
/* End of file. */
