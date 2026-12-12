// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include "npy_blob.hpp"

namespace opencv_test { namespace {

TEST(NMS, Accuracy)
{
    //reference results obtained using tf.image.non_max_suppression with iou_threshold=0.5
    std::string dataPath = findDataFile("dnn/nms_reference.yml");
    FileStorage fs(dataPath, FileStorage::READ);

    std::vector<Rect> bboxes;
    std::vector<float> scores;
    std::vector<int> ref_indices;

    fs["boxes"] >> bboxes;
    fs["probs"] >> scores;
    fs["output"] >> ref_indices;

    const float nms_thresh = .5f;
    const float score_thresh = .01f;
    std::vector<int> indices;
    cv::dnn::NMSBoxes(bboxes, scores, score_thresh, nms_thresh, indices);

    ASSERT_EQ(ref_indices.size(), indices.size());

    std::sort(indices.begin(), indices.end());
    std::sort(ref_indices.begin(), ref_indices.end());

    for(size_t i = 0; i < indices.size(); i++)
        ASSERT_EQ(indices[i], ref_indices[i]);
}

TEST(BatchedNMS, Accuracy)
{
    //reference results obtained using tf.image.non_max_suppression with iou_threshold=0.5
    std::string dataPath = findDataFile("dnn/batched_nms_reference.yml");
    FileStorage fs(dataPath, FileStorage::READ);

    std::vector<Rect> bboxes;
    std::vector<float> scores;
    std::vector<int> idxs;
    std::vector<int> ref_indices;

    fs["boxes"] >> bboxes;
    fs["probs"] >> scores;
    fs["idxs"] >> idxs;
    fs["output"] >> ref_indices;

    const float nms_thresh = .5f;
    const float score_thresh = .05f;
    std::vector<int> indices;
    cv::dnn::NMSBoxesBatched(bboxes, scores, idxs, score_thresh, nms_thresh, indices);

    ASSERT_EQ(ref_indices.size(), indices.size());

    std::sort(indices.begin(), indices.end());
    std::sort(ref_indices.begin(), ref_indices.end());

    for(size_t i = 0; i < indices.size(); i++)
        ASSERT_EQ(indices[i], ref_indices[i]);
}

TEST(BatchedNMS, NegativeCoordinates)
{
    // boxes of different classes that only touch at one corner
    std::vector<Rect2d> bboxes = { Rect2d(0, 0, 10, 10), Rect2d(-10, -10, 10, 10) };
    std::vector<float> scores = { 0.9f, 0.8f };
    std::vector<int> class_ids = { 0, 1 };
    std::vector<int> indices;

    cv::dnn::NMSBoxesBatched(bboxes, scores, class_ids, 0.5f, 0.5f, indices);

    ASSERT_EQ(2u, indices.size());

    // all coordinates negative, int Rect overload
    std::vector<Rect> int_bboxes = { Rect(-12, -12, 10, 10), Rect(-12, -12, 10, 10) };
    indices.clear();

    cv::dnn::NMSBoxesBatched(int_bboxes, scores, class_ids, 0.5f, 0.5f, indices);

    ASSERT_EQ(2u, indices.size());
}

TEST(SoftNMS, Accuracy)
{
    //reference results are obtained using TF v2.7 tf.image.non_max_suppression_with_scores
    std::string dataPath = findDataFile("dnn/soft_nms_reference.yml");
    FileStorage fs(dataPath, FileStorage::READ);

    std::vector<Rect> bboxes;
    std::vector<float> scores;
    std::vector<int> ref_indices;
    std::vector<float> ref_updated_scores;

    fs["boxes"] >> bboxes;
    fs["probs"] >> scores;
    fs["indices"] >> ref_indices;
    fs["updated_scores"] >> ref_updated_scores;

    std::vector<float> updated_scores;
    const float score_thresh = .01f;
    const float nms_thresh = .5f;
    std::vector<int> indices;
    const size_t top_k = 0;
    const float sigma = 1.; // sigma in TF is being multiplied by 2, so 0.5 should be passed there
    cv::dnn::softNMSBoxes(bboxes, scores, updated_scores, score_thresh, nms_thresh, indices, top_k, sigma);

    ASSERT_EQ(ref_indices.size(), indices.size());
    for(size_t i = 0; i < indices.size(); i++)
    {
        ASSERT_EQ(indices[i], ref_indices[i]);
    }

    ASSERT_EQ(ref_updated_scores.size(), updated_scores.size());
    for(size_t i = 0; i < updated_scores.size(); i++)
    {
        EXPECT_NEAR(updated_scores[i], ref_updated_scores[i], 1e-7);
    }
}

TEST(SoftNMS, DeferredUpdatesAndTies)
{
    std::vector<Rect> boxes;
    for (int i = 0; i < 128; ++i)
        boxes.emplace_back(16 * i, 0, 8, 8);
    boxes[1] = boxes[2] = boxes[0];

    std::vector<float> scores(boxes.size(), 0.0625f);
    scores[0] = scores[1] = scores[2] = scores[3] = 1.f;
    scores[4] = 0.5f;
    std::vector<int> indices;
    std::vector<float> updated;

    // The second duplicate must be decayed twice, with the earlier index winning ties.
    cv::dnn::softNMSBoxes(boxes, scores, updated, 0.0625f, 0.5f, indices, 5, 1.f,
                          cv::dnn::SoftNMSMethod::SOFTNMS_GAUSSIAN);
    const std::vector<int> expected = {0, 3, 4, 1, 2};
    ASSERT_EQ(expected, indices);
    ASSERT_EQ(expected.size(), updated.size());
    const float decay = std::exp(-1.f);
    EXPECT_FLOAT_EQ(1.f, updated[0]);
    EXPECT_FLOAT_EQ(1.f, updated[1]);
    EXPECT_FLOAT_EQ(0.5f, updated[2]);
    EXPECT_FLOAT_EQ(decay, updated[3]);
    EXPECT_FLOAT_EQ(decay * decay, updated[4]);

    // Linear suppression eliminates both duplicates. Scores equal to the cutoff survive.
    cv::dnn::softNMSBoxes(boxes, scores, updated, 0.0625f, 0.5f, indices, 0, 0.5f,
                          cv::dnn::SoftNMSMethod::SOFTNMS_LINEAR);
    ASSERT_EQ(boxes.size() - 2, indices.size());
    ASSERT_EQ(indices.size(), updated.size());
    EXPECT_EQ(0, indices[0]);
    for (size_t i = 1; i < indices.size(); ++i)
    {
        EXPECT_EQ(static_cast<int>(i) + 2, indices[i]);
        EXPECT_EQ(scores[indices[i]], updated[i]);
    }
}

TEST(SoftNMS, TiedMaximumAndBulkSuppression)
{
    std::vector<Rect> boxes(64, Rect(0, 0, 8, 8));
    std::vector<float> scores(64, 1.f);
    for (int i = 64; i < 128; ++i)
    {
        boxes.emplace_back(16 * i, 0, 8, 8);
        scores.push_back(0.5f);
    }
    std::vector<int> indices;
    std::vector<float> updated;
    cv::dnn::softNMSBoxes(boxes, scores, updated, 1.f, 0.5f, indices, 1);
    EXPECT_EQ(std::vector<int>(1, 0), indices);
    EXPECT_EQ(std::vector<float>(1, 1.f), updated);

    // Suppressing all tied maxima except the first promotes the lower scores.
    cv::dnn::softNMSBoxes(boxes, scores, updated, 0.5f, 0.5f, indices, 3, 0.5f,
                          cv::dnn::SoftNMSMethod::SOFTNMS_LINEAR);
    const std::vector<int> expected = {0, 64, 65};
    const std::vector<float> expectedScores = {1.f, 0.5f, 0.5f};
    EXPECT_EQ(expected, indices);
    EXPECT_EQ(expectedScores, updated);
}

TEST(SoftNMS, RepeatedGaussianDecay)
{
    // Every selection lowers the scores of all remaining duplicates together.
    std::vector<Rect> boxes(96, Rect(0, 0, 8, 8));
    std::vector<float> scores(96, 1.f);
    for (int i = 96; i < 128; ++i)
    {
        boxes.emplace_back(16 * i, 0, 8, 8);
        scores.push_back(0.5f);
    }

    for (size_t cap : {5u, 0u})
    {
        std::vector<int> indices;
        std::vector<float> updated;
        cv::dnn::softNMSBoxes(boxes, scores, updated, 0.f, 0.5f, indices, cap, 1000.f,
                              cv::dnn::SoftNMSMethod::SOFTNMS_GAUSSIAN);
        ASSERT_EQ(cap ? cap : boxes.size(), indices.size());
        ASSERT_EQ(indices.size(), updated.size());
        float score = 1.f;
        for (size_t i = 0; i < indices.size(); ++i)
        {
            EXPECT_EQ(static_cast<int>(i), indices[i]);
            EXPECT_FLOAT_EQ(i < 96 ? score : 0.5f, updated[i]);
            score *= std::exp(-1.f / 1000.f);
        }
    }
}

TEST(SoftNMS, FullySuppressedTail)
{
    std::vector<Rect> boxes(128, Rect(0, 0, 8, 8));
    std::vector<float> scores(boxes.size(), 0.75f);
    scores[1] = -0.f;
    scores[17] = 1.f;
    for (size_t cap : {7u, 0u})
    {
        std::vector<int> indices;
        std::vector<float> updated;
        cv::dnn::softNMSBoxes(boxes, scores, updated, 0.f, 0.5f, indices, cap, 0.5f,
                              cv::dnn::SoftNMSMethod::SOFTNMS_LINEAR);
        ASSERT_EQ(cap ? cap : boxes.size(), indices.size());
        ASSERT_EQ(indices.size(), updated.size());
        EXPECT_EQ(17, indices[0]);
        EXPECT_EQ(1.f, updated[0]);
        for (size_t i = 1; i < indices.size(); ++i)
        {
            EXPECT_EQ(static_cast<int>(i <= 17 ? i - 1 : i), indices[i]);
            EXPECT_EQ(0.f, updated[i]);
            EXPECT_EQ(i == 2, std::signbit(updated[i]));
        }
    }
}

TEST(SoftNMS, EmptyRectanglesAndScoreCutoff)
{
    std::vector<Rect> boxes;
    for (int i = 0; i < 128; ++i)
        boxes.emplace_back(16 * i, 0, 8, 8);
    boxes[0] = Rect(0, 0, 0, 8);
    boxes[1] = Rect(1000, 1000, 8, 0);
    boxes[2] = Rect(0, 0, 8, 8);
    boxes[3] = Rect(0, 0, 4, 8);
    std::vector<float> scores(boxes.size(), 0.f);
    scores[0] = scores[1] = scores[2] = scores[3] = 1.f;
    std::vector<int> indices;
    std::vector<float> updated;
    cv::dnn::softNMSBoxes(boxes, scores, updated, 0.5f, 0.5f, indices, 0, 0.5f,
                          cv::dnn::SoftNMSMethod::SOFTNMS_LINEAR);
    // Two empty rectangles have Jaccard distance zero. IoU equal to the threshold is retained.
    const std::vector<int> expected = {0, 2, 3};
    EXPECT_EQ(expected, indices);
    EXPECT_EQ(std::vector<float>(3, 1.f), updated);
}

// Test NMS -> Reshape with zero detections using ONNX model.
// NMS with dynamic output shapes is only supported by the new engine.
TEST(NMS, ZeroDetections_Reshape)
{

    std::string onnxmodel = findDataFile("dnn/onnx/models/nms_reshape_empty.onnx");
    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnxmodel);
    ASSERT_FALSE(net.empty());

    Mat boxes = blobFromNPY(findDataFile("dnn/onnx/data/input_nms_reshape_empty_0.npy"));
    Mat scores = blobFromNPY(findDataFile("dnn/onnx/data/input_nms_reshape_empty_1.npy"));
    net.setInput(boxes, "boxes");
    net.setInput(scores, "scores");

    std::vector<Mat> outs;
    net.forward(outs, std::vector<String>{"output"});
    ASSERT_EQ(outs.size(), (size_t)1);
    Mat ref = blobFromNPY(findDataFile("dnn/onnx/data/output_nms_reshape_empty.npy"));
    normAssert(ref, outs[0], "NMS_ZeroDetections_Reshape");
}

}} // namespace
