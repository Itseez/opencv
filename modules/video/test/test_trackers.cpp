// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

//#define DEBUG_TEST
#ifdef DEBUG_TEST
#include <opencv2/highgui.hpp>
#endif

namespace opencv_test { namespace {
//using namespace cv::tracking;

#define TESTSET_NAMES testing::Values("david", "dudek", "faceocc2")

const string TRACKING_DIR = "tracking";
const string FOLDER_IMG = "data";
const string FOLDER_OMIT_INIT = "initOmit";

#include "test_trackers.impl.hpp"

//[TESTDATA]
PARAM_TEST_CASE(DistanceAndOverlap, string, int)
{
    string dataset;
    int numFramesLimit;
    virtual void SetUp()
    {
        dataset = GET_PARAM(0);
        numFramesLimit = GET_PARAM(1);
    }
};

TEST_P(DistanceAndOverlap, MIL)
{
    TrackerTest<Tracker, Rect> test(TrackerMIL::create(), dataset, 30, .65f, NoTransform);
    test.run(numFramesLimit);
}

TEST_P(DistanceAndOverlap, Shifted_Data_MIL)
{
    TrackerTest<Tracker, Rect> test(TrackerMIL::create(), dataset, 30, .6f, CenterShiftLeft);
    test.run(numFramesLimit);
}

/***************************************************************************************/
//Tests with scaled initial window

TEST_P(DistanceAndOverlap, Scaled_Data_MIL)
{
    TrackerTest<Tracker, Rect> test(TrackerMIL::create(), dataset, 30, .65f, Scale_1_1);
    test.run(numFramesLimit);
}

TEST_P(DistanceAndOverlap, GOTURN)
{
    std::string model = cvtest::findDataFile("dnn/gsoc2016-goturn/goturn.prototxt");
    std::string weights = cvtest::findDataFile("dnn/gsoc2016-goturn/goturn.caffemodel", false);
    cv::TrackerGOTURN::Params params;
    params.modelTxt = model;
    params.modelBin = weights;
    TrackerTest<Tracker, Rect> test(TrackerGOTURN::create(params), dataset, 35, .35f, NoTransform);
    test.run(numFramesLimit);
}

INSTANTIATE_TEST_CASE_P(Tracking, DistanceAndOverlap,
    testing::Combine(
        TESTSET_NAMES,
        testing::Values(0)
    )
);

INSTANTIATE_TEST_CASE_P(Tracking5Frames, DistanceAndOverlap,
    testing::Combine(
        TESTSET_NAMES,
        testing::Values(5)
    )
);


static bool checkIOU(const Rect& r0, const Rect& r1, double threshold)
{
    int interArea = (r0 & r1).area();
    double iouVal = (interArea * 1.0 )/ (r0.area() + r1.area() - interArea);;

    if (iouVal > threshold)
        return true;
    else
    {
        std::cout <<"Unmatched IOU:  expect IOU val ("<<iouVal <<") > the IOU threadhold ("<<threshold<<")! Box 0 is "
                                << r0 <<", and Box 1 is "<<r1<< std::endl;
        return false;
    }
}

static void checkTrackingAccuracy(cv::Ptr<Tracker>& tracker, double iouThreshold = 0.7)
{
    // Template image
    Mat img0 = imread(findDataFile("tracking/bag/00000001.jpg"), 1);

    // Tracking image sequence.
    std::vector<Mat> imgs;
    imgs.push_back(imread(findDataFile("tracking/bag/00000002.jpg"), 1));
    imgs.push_back(imread(findDataFile("tracking/bag/00000003.jpg"), 1));
    imgs.push_back(imread(findDataFile("tracking/bag/00000004.jpg"), 1));
    imgs.push_back(imread(findDataFile("tracking/bag/00000005.jpg"), 1));
    imgs.push_back(imread(findDataFile("tracking/bag/00000006.jpg"), 1));

    cv::Rect roi(325, 164, 100, 100);
    std::vector<Rect> targetRois;
    targetRois.push_back(cv::Rect(278, 133, 99, 104));
    targetRois.push_back(cv::Rect(293, 88, 93, 110));
    targetRois.push_back(cv::Rect(287, 76, 89, 116));
    targetRois.push_back(cv::Rect(297, 74, 82, 122));
    targetRois.push_back(cv::Rect(311, 83, 78, 125));

    tracker->init(img0, roi);
    CV_Assert(targetRois.size() == imgs.size());

    for (int i = 0; i < (int)imgs.size(); i++)
    {
        bool res = tracker->update(imgs[i], roi);
        ASSERT_TRUE(res);
        ASSERT_TRUE(checkIOU(roi, targetRois[i], iouThreshold)) << cv::format("Fail at img %d.",i);
    }
}

TEST(GOTURN, accuracy)
{
    std::string model = cvtest::findDataFile("dnn/gsoc2016-goturn/goturn.prototxt");
    std::string weights = cvtest::findDataFile("dnn/gsoc2016-goturn/goturn.caffemodel", false);
    cv::TrackerGOTURN::Params params;
    params.modelTxt = model;
    params.modelBin = weights;
    cv::Ptr<Tracker> tracker = TrackerGOTURN::create(params);
    // TODO! GOTURN have low accuracy. Try to remove this api at 5.x.
    checkTrackingAccuracy(tracker, 0.08);
}

TEST(DaSiamRPN, accuracy)
{
    std::string model = cvtest::findDataFile("dnn/onnx/models/dasiamrpn_model.onnx", false);
    std::string kernel_r1 = cvtest::findDataFile("dnn/onnx/models/dasiamrpn_kernel_r1.onnx", false);
    std::string kernel_cls1 = cvtest::findDataFile("dnn/onnx/models/dasiamrpn_kernel_cls1.onnx", false);
    cv::TrackerDaSiamRPN::Params params;
    params.model = model;
    params.kernel_r1 = kernel_r1;
    params.kernel_cls1 = kernel_cls1;
    cv::Ptr<Tracker> tracker = TrackerDaSiamRPN::create(params);
    checkTrackingAccuracy(tracker, 0.7);
}

TEST(NanoTrack, accuracy_NanoTrack_V1)
{
    std::string backbonePath = cvtest::findDataFile("dnn/onnx/models/nanotrack_backbone_sim.onnx", false);
    std::string neckheadPath = cvtest::findDataFile("dnn/onnx/models/nanotrack_head_sim.onnx", false);

    cv::TrackerNano::Params params;
    params.backbone = backbonePath;
    params.neckhead = neckheadPath;
    cv::Ptr<Tracker> tracker = TrackerNano::create(params);
    checkTrackingAccuracy(tracker);
}

TEST(NanoTrack, accuracy_NanoTrack_V2)
{
    std::string backbonePath = cvtest::findDataFile("dnn/onnx/models/nanotrack_backbone_sim_v2.onnx", false);
    std::string neckheadPath = cvtest::findDataFile("dnn/onnx/models/nanotrack_head_sim_v2.onnx", false);

    cv::TrackerNano::Params params;
    params.backbone = backbonePath;
    params.neckhead = neckheadPath;
    cv::Ptr<Tracker> tracker = TrackerNano::create(params);
    checkTrackingAccuracy(tracker, 0.69);
}

TEST(vittrack, accuracy_vittrack)
{
    std::string model = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    cv::TrackerVit::Params params;
    params.net = model;
    cv::Ptr<Tracker> tracker = TrackerVit::create(params);
    checkTrackingAccuracy(tracker, 0.64);
}

TEST(vittrack, bbox_inside_image)
{
    std::string model = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    cv::TrackerVit::Params params;
    params.net = model;
    cv::Ptr<Tracker> tracker = TrackerVit::create(params);

    Mat img0 = imread(findDataFile("tracking/bag/00000001.jpg"), 1);
    cv::Rect imgRect(0, 0, img0.cols, img0.rows);
    cv::Rect roi = imgRect;
    tracker->init(img0, roi);

    for (int i = 2; i <= 6; i++)
    {
        Mat img = imread(findDataFile(cv::format("tracking/bag/%08d.jpg", i)), 1);
        bool res = tracker->update(img, roi);
        ASSERT_TRUE(res);
        ASSERT_EQ(roi & imgRect, roi) << cv::format("Fail at img %d.", i);
    }
}

TEST(vittrack, bbox_inside_tiny_image)
{
    std::string model = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    cv::TrackerVit::Params params;
    params.net = model;
    params.tracking_score_threshold = 0.f;
    cv::Ptr<Tracker> tracker = TrackerVit::create(params);

    Mat img;
    resize(imread(findDataFile("tracking/bag/00000001.jpg"), 1), img, Size(5, 5));
    cv::Rect imgRect(0, 0, img.cols, img.rows);
    cv::Rect roi = imgRect;
    tracker->init(img, roi);

    bool res = tracker->update(img, roi);
    ASSERT_TRUE(res);
    ASSERT_EQ(roi & imgRect, roi);
}

TEST(vittrack, roi_image_matches_clone)
{
    std::string model = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    cv::TrackerVit::Params params;
    params.net = model;
    params.tracking_score_threshold = 0.f;

    Mat parent(160, 160, CV_8UC3, Scalar(255, 0, 0));
    Mat image = parent(Rect(16, 16, 128, 128));
    image.setTo(Scalar::all(0));
    Mat clone = image.clone();
    Rect initial(100, 100, 20, 20);

    Ptr<TrackerVit> roiTracker = TrackerVit::create(params);
    Ptr<TrackerVit> cloneTracker = TrackerVit::create(params);
    roiTracker->init(image, initial);
    cloneTracker->init(clone, initial);

    Rect roiResult, cloneResult;
    ASSERT_TRUE(roiTracker->update(image, roiResult));
    ASSERT_TRUE(cloneTracker->update(clone, cloneResult));
    EXPECT_EQ(roiResult, cloneResult);
    EXPECT_NEAR(roiTracker->getTrackingScore(), cloneTracker->getTrackingScore(), 1e-6f);
}

#ifdef HAVE_OPENCV_DNN
TEST(vittrack, score_before_first_update)
{
    TrackerVit::Params params;
    params.net = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    params.tracking_score_threshold = 0.f;
    Ptr<TrackerVit> tracker = TrackerVit::create(params);
    EXPECT_EQ(-1.f, tracker->getTrackingScore());

    Mat frame = imread(findDataFile("tracking/bag/00000001.jpg"));
    ASSERT_FALSE(frame.empty());
    Rect roi(325, 164, 100, 100), result;
    tracker->init(frame, roi);
    EXPECT_EQ(-1.f, tracker->getTrackingScore());
    ASSERT_TRUE(tracker->update(frame, result));
    EXPECT_GE(tracker->getTrackingScore(), 0.f);
    tracker->init(frame, Rect(32, 32, 64, 64));
    EXPECT_EQ(-1.f, tracker->getTrackingScore());
}

TEST(vittrack, alternating_trackers_with_shared_net)
{
    TrackerVit::Params params;
    params.net = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    params.tracking_score_threshold = 0.f;
    dnn::Net net = dnn::readNet(params.net);
    Mat frame = imread(findDataFile("tracking/bag/00000001.jpg"));
    ASSERT_FALSE(frame.empty());
    const Rect initial[] = { Rect(325, 164, 100, 100), Rect(32, 32, 64, 64) };
    Ptr<TrackerVit> shared[2], independent[2];
    for (int i = 0; i < 2; ++i)
    {
        shared[i] = TrackerVit::create(net, params.meanvalue, params.stdvalue, 0.f);
        independent[i] = TrackerVit::create(params);
        shared[i]->init(frame, initial[i]);
        independent[i]->init(frame, initial[i]);
    }
    for (int frameIndex = 1; frameIndex <= 2; ++frameIndex)
    {
        if (frameIndex == 2)
            frame = imread(findDataFile("tracking/bag/00000002.jpg"));
        ASSERT_FALSE(frame.empty());
        for (int i = 0; i < 2; ++i)
        {
            SCOPED_TRACE(cv::format("Frame %d, tracker %d", frameIndex, i));
            Rect actual, expected;
            ASSERT_TRUE(independent[i]->update(frame, expected));
            ASSERT_TRUE(shared[i]->update(frame, actual));
            EXPECT_EQ(expected, actual);
            EXPECT_NEAR(independent[i]->getTrackingScore(), shared[i]->getTrackingScore(), 1e-6f);
        }
    }
}

TEST(vittrack, reject_invalid_crop_dimensions)
{
    TrackerVit::Params params;
    params.net = cvtest::findDataFile("dnn/onnx/models/vitTracker.onnx");
    Ptr<TrackerVit> tracker = TrackerVit::create(params);
    Mat frame(16, 16, CV_8UC3, Scalar::all(0));
    CV_TEST_EXPECT_EXCEPTION_MESSAGE(tracker->init(frame, Rect(0, 0, 0, 8)), "width must be positive");
    CV_TEST_EXPECT_EXCEPTION_MESSAGE(tracker->init(frame, Rect(0, 0, 8, -1)), "height must be positive");
    CV_TEST_EXPECT_EXCEPTION_MESSAGE(tracker->init(frame, Rect(0, 0, 46341, 46341)), "width exceeds image width");
    CV_TEST_EXPECT_EXCEPTION_MESSAGE(tracker->init(frame, Rect(0, 0, 46340, 46340)), "width exceeds image width");
    CV_TEST_EXPECT_EXCEPTION_MESSAGE(tracker->init(frame, Rect(0, 0, 8, 17)), "height exceeds image height");
    EXPECT_THROW(tracker->init(frame, Rect(16, 0, 8, 8)), cv::Exception);
    EXPECT_THROW(tracker->init(frame, Rect(-8, 0, 8, 8)), cv::Exception);
    EXPECT_NO_THROW(tracker->init(frame, Rect(0, 0, 8, 8)));
}
#endif

}}  // namespace opencv_test::
