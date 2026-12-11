// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test { namespace {

TEST(Layer_Test_PReLU, scale_blob_validation_and_bounds)
{
    // Direct ChannelsPReLULayer::create precondition checks:
    // 1. Blob count must be 1.
    {
        LayerParams lp;
        lp.name = "prelu_no_blobs";
        lp.type = "PReLU";
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);

        lp.blobs.push_back(Mat(1, 1, CV_32F, Scalar(0.25f)));
        lp.blobs.push_back(Mat(1, 1, CV_32F, Scalar(0.25f)));
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);
    }

    // 2. Empty scale blobs (default Mat and zero-dimension CV_32F Mat).
    {
        LayerParams lp;
        lp.name = "prelu_empty";
        lp.type = "PReLU";
        lp.blobs.push_back(Mat());
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);

        lp.blobs[0] = Mat(0, 4, CV_32F);
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);
    }

    // 3. Non-CV_32F scale blobs (1-byte heap-backed CV_8S/CV_8U, 2-byte CV_16F/CV_16S,
    //    CV_32S, CV_64F, and multi-channel CV_32FC3).
    {
        std::vector<int8_t> one_s8(1, 1);
        std::vector<uint8_t> one_u8(1, 1);
        std::vector<hfloat> one_f16(1, hfloat(0.25f));
        const std::vector<Mat> bad_types = {
            Mat(1, 1, CV_8S, one_s8.data()),
            Mat(1, 1, CV_8U, one_u8.data()),
            Mat(1, 1, CV_16F, one_f16.data()),
            Mat(1, 1, CV_16S, Scalar(1)),
            Mat(1, 1, CV_32S, Scalar(1)),
            Mat(1, 1, CV_64F, Scalar(0.25)),
            Mat(1, 1, CV_32FC3, Scalar(0.1f, 0.2f, 0.3f)),
        };
        for (const Mat& bad : bad_types)
        {
            LayerParams lp;
            lp.name = "prelu_bad_type";
            lp.type = "PReLU";
            lp.blobs.push_back(bad);
            EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);
        }
    }

    // 4. Non-continuous CV_32F scale blobs (both constant and varying values).
    {
        Mat backing_const(4, 4, CV_32F, Scalar(0.25f));
        Mat roi_const = backing_const(Rect(0, 0, 2, 2));
        ASSERT_FALSE(roi_const.isContinuous());
        LayerParams lp;
        lp.name = "prelu_non_continuous_const";
        lp.type = "PReLU";
        lp.blobs.push_back(roi_const);
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);

        Mat backing_var(4, 4, CV_32F);
        for (int i = 0; i < 16; ++i)
            backing_var.ptr<float>()[i] = 0.1f * static_cast<float>(i + 1);
        Mat roi_var = backing_var(Rect(0, 0, 2, 2));
        ASSERT_FALSE(roi_var.isContinuous());
        lp.blobs[0] = roi_var;
        EXPECT_THROW(ChannelsPReLULayer::create(lp), cv::Exception);
    }

    // 5. Benign control: constant multi-element CV_32F scale collapses to ReLULayer.
    {
        LayerParams lp;
        lp.name = "prelu_const_multi";
        lp.type = "PReLU";
        lp.blobs.push_back(Mat(std::vector<int>{1, 3, 1, 1}, CV_32F, Scalar(0.25f)));
        Ptr<Layer> layer = ChannelsPReLULayer::create(lp);
        ASSERT_FALSE(layer.empty());
        Mat inp(std::vector<int>{1, 3, 2, 2}, CV_32F);
        Mat expected(std::vector<int>{1, 3, 2, 2}, CV_32F);
        for (int i = 0; i < static_cast<int>(inp.total()); ++i)
        {
            float v = static_cast<float>(i - 6);
            inp.ptr<float>()[i] = v;
            expected.ptr<float>()[i] = v >= 0.f ? v : 0.25f * v;
        }
        Mat out(std::vector<int>{1, 3, 2, 2}, CV_32F);
        std::vector<Mat> inps = {inp};
        std::vector<Mat> outs = {out};
        std::vector<Mat> internals;
        layer->forward(inps, outs, internals);
        normAssert(expected, outs[0], "prelu_const_multi", 1e-6, 1e-6);
    }

    // 6. Channel-wise ChannelsPReLUFunctor: valid control and under-sized scale rejection.
    {
        LayerParams lp;
        lp.name = "prelu_channels";
        lp.type = "PReLU";
        Mat scale(std::vector<int>{1, 3, 1, 1}, CV_32F);
        scale.ptr<float>()[0] = 0.1f;
        scale.ptr<float>()[1] = 0.25f;
        scale.ptr<float>()[2] = 0.5f;
        lp.blobs.push_back(scale);
        Ptr<Layer> layer = ChannelsPReLULayer::create(lp);
        ASSERT_FALSE(layer.empty());

        Mat inp(std::vector<int>{1, 3, 2, 2}, CV_32F);
        Mat expected(std::vector<int>{1, 3, 2, 2}, CV_32F);
        for (int c = 0; c < 3; ++c)
        {
            float s = scale.ptr<float>()[c];
            for (int p = 0; p < 4; ++p)
            {
                int idx = c * 4 + p;
                float v = static_cast<float>(p - 2);
                inp.ptr<float>()[idx] = v;
                expected.ptr<float>()[idx] = v >= 0.f ? v : s * v;
            }
        }
        Mat out(std::vector<int>{1, 3, 2, 2}, CV_32F);
        std::vector<Mat> inps = {inp};
        std::vector<Mat> outs = {out};
        std::vector<Mat> internals;
        layer->forward(inps, outs, internals);
        normAssert(expected, outs[0], "prelu_channels_valid", 1e-6, 1e-6);

        // Input has 4 channels > 3 slopes: must throw cv::Exception.
        Mat inp_too_many_cn(std::vector<int>{1, 4, 2, 2}, CV_32F, Scalar(-1.f));
        Mat out_too_many_cn(std::vector<int>{1, 4, 2, 2}, CV_32F);
        std::vector<Mat> bad_inps = {inp_too_many_cn};
        std::vector<Mat> bad_outs = {out_too_many_cn};
        EXPECT_THROW(layer->forward(bad_inps, bad_outs, internals), cv::Exception);
    }

    // 7. Spatial PReLUFunctor: valid single-threaded and multi-threaded (nstripes > planeSize)
    //    controls, plus rejection of under-sized spatial scale blobs.
    {
        struct NumThreadsGuard
        {
            int prev;
            NumThreadsGuard() : prev(cv::getNumThreads()) {}
            ~NumThreadsGuard() { cv::setNumThreads(prev); }
        } threads_guard;

        LayerParams lp;
        lp.name = "prelu_spatial_valid";
        lp.type = "PReLU";
        Mat scale(std::vector<int>{2, 2, 2}, CV_32F);
        for (int i = 0; i < 8; ++i)
            scale.ptr<float>()[i] = 0.1f * static_cast<float>(i + 1);
        lp.blobs.push_back(scale);
        Ptr<Layer> layer = ChannelsPReLULayer::create(lp);
        ASSERT_FALSE(layer.empty());

        Mat inp(std::vector<int>{1, 2, 2, 2}, CV_32F);
        Mat expected(std::vector<int>{1, 2, 2, 2}, CV_32F);
        for (int i = 0; i < 8; ++i)
        {
            float v = (i % 2 == 0) ? -static_cast<float>(i + 1) : static_cast<float>(i + 1);
            inp.ptr<float>()[i] = v;
            expected.ptr<float>()[i] = v >= 0.f ? v : scale.ptr<float>()[i] * v;
        }

        for (int nthreads : {1, 8})
        {
            cv::setNumThreads(nthreads);
            Mat out(std::vector<int>{1, 2, 2, 2}, CV_32F);
            std::vector<Mat> inps = {inp};
            std::vector<Mat> outs = {out};
            std::vector<Mat> internals;
            layer->forward(inps, outs, internals);
            normAssert(expected, outs[0],
                       nthreads == 1 ? "prelu_spatial_1thread" : "prelu_spatial_8threads",
                       1e-6, 1e-6);
        }

        // Spatial scale [2, 2] (4 elements, 2 non-unit dims -> PReLUFunctor) vs input [1, 2, 4, 4]
        // (needs 32 elements): previously read 28 floats past end of scale.
        cv::setNumThreads(1);
        LayerParams lp_small;
        lp_small.name = "prelu_spatial_small";
        lp_small.type = "PReLU";
        Mat scale_small(std::vector<int>{2, 2}, CV_32F);
        scale_small.ptr<float>()[0] = 0.1f;
        scale_small.ptr<float>()[1] = 0.2f;
        scale_small.ptr<float>()[2] = 0.3f;
        scale_small.ptr<float>()[3] = 0.4f;
        lp_small.blobs.push_back(scale_small);
        Ptr<Layer> small_layer = ChannelsPReLULayer::create(lp_small);
        ASSERT_FALSE(small_layer.empty());

        Mat inp_large(std::vector<int>{1, 2, 4, 4}, CV_32F, Scalar(-2.f));
        Mat out_large(std::vector<int>{1, 2, 4, 4}, CV_32F);
        std::vector<Mat> inps_large = {inp_large};
        std::vector<Mat> outs_large = {out_large};
        std::vector<Mat> internals;
        EXPECT_THROW(small_layer->forward(inps_large, outs_large, internals), cv::Exception);

        // Tight boundary: spatial scale [2, 3] (6 elements) vs input [1, 2, 2, 2] (needs 8 elements).
        LayerParams lp_short;
        lp_short.name = "prelu_spatial_short";
        lp_short.type = "PReLU";
        Mat scale_short(std::vector<int>{2, 3}, CV_32F);
        for (int i = 0; i < 6; ++i)
            scale_short.ptr<float>()[i] = 0.1f * static_cast<float>(i + 1);
        lp_short.blobs.push_back(scale_short);
        Ptr<Layer> short_layer = ChannelsPReLULayer::create(lp_short);
        ASSERT_FALSE(short_layer.empty());

        Mat inp_tight(std::vector<int>{1, 2, 2, 2}, CV_32F, Scalar(-1.f));
        Mat out_tight(std::vector<int>{1, 2, 2, 2}, CV_32F);
        std::vector<Mat> inps_tight = {inp_tight};
        std::vector<Mat> outs_tight = {out_tight};
        EXPECT_THROW(short_layer->forward(inps_tight, outs_tight, internals), cv::Exception);
    }
}

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_Test_PReLU_spatial;
TEST_P(Layer_Test_PReLU_spatial, batch_shares_slopes)
{
    // Spatial slopes of shape [C, H, W] are shared by every sample of an [N, C, H, W] input.
    const int backendId = get<0>(GetParam());
    const int targetId = get<1>(GetParam());
    const int N = 3, C = 2, H = 3, W = 4;
    const int sampleSize = C * H * W;

    Mat scale(std::vector<int>{C, H, W}, CV_32F);
    for (int i = 0; i < sampleSize; ++i)
        scale.ptr<float>()[i] = 0.05f * static_cast<float>(i + 1);

    Mat inp(std::vector<int>{N, C, H, W}, CV_32F);
    Mat ref(std::vector<int>{N, C, H, W}, CV_32F);
    for (int i = 0; i < static_cast<int>(inp.total()); ++i)
    {
        float v = 0.125f * static_cast<float>(i % 11 - 7);
        inp.ptr<float>()[i] = v;
        ref.ptr<float>()[i] = v >= 0.f ? v : scale.ptr<float>()[i % sampleSize] * v;
    }

    LayerParams lp;
    lp.type = "PReLU";
    lp.name = "prelu_spatial_batch";
    lp.blobs.push_back(scale);

    Net net;
    net.addLayerToPrev(lp.name, lp.type, lp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    net.setInput(inp);
    Mat out = net.forward();

    double l1, lInf;
    DNNTestLayer::getDefaultThresholds(backendId, targetId, &l1, &lInf);
    normAssert(ref, out, "", l1, lInf);

    if (backendId != DNN_BACKEND_OPENCV)
        return;

    // A spatial slope tensor smaller than one input sample must be rejected.
    Net netSmall;
    netSmall.addLayerToPrev(lp.name, lp.type, lp);
    netSmall.setPreferableBackend(backendId);
    netSmall.setPreferableTarget(targetId);
    netSmall.setInput(Mat(std::vector<int>{N, C, H, W + 1}, CV_32F, Scalar(-1.f)));
    EXPECT_THROW(netSmall.forward(), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_PReLU_spatial, dnnBackendsAndTargets());

}} // namespace
