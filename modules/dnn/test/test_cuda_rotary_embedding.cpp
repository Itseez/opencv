// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_CUDA

TEST(Layer_RotaryEmbeddingCUDA, ModesPartialAndOutOfRange)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto checkCpuVsGpu = [&](const std::string& modelPath, const std::vector<Mat>& ins,
                             const std::vector<std::string>& names) {
        Net cpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV);
        cpu.setPreferableTarget(DNN_TARGET_CPU);
        for (size_t i = 0; i < ins.size(); ++i)
            cpu.setInput(ins[i], names[i]);
        Mat ref = cpu.forward().clone();

        for (Target target : targets) {
            SCOPED_TRACE(testing::Message() << "target=" << static_cast<int>(target));
            Net gpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA);
            gpu.setPreferableTarget(target);
            for (size_t i = 0; i < ins.size(); ++i)
                gpu.setInput(ins[i], names[i]);
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16)
                normAssert(ref, out, "", 2e-3, 5e-3);
            else
                normAssert(ref, out, "", 1e-5, 1e-5);
        }
    };

    // Exercises all 8 kernel instantiations: (3D, 4D) x (half-split, interleaved) x (no-pos, with-pos),
    // including partial rotary (rotary_embedding_dim < dim_head) on both half-split and interleaved.
    const int B = 2, H = 4, S = 11, D = 32, Smax = 32;
    for (bool is4d : {false, true}) {
        for (int interleaved : {0, 1}) {
            for (bool hasPos : {false, true}) {
                const int rdim = (hasPos && (is4d || interleaved)) ? 16 : 0;
                const int effRdim = (rdim > 0) ? rdim : D;
                const std::string modelRel = cv::format(
                    "dnn/onnx/models/rotary_embedding_%s_%s_%s%s.onnx",
                    is4d ? "4d" : "3d",
                    interleaved ? "interleaved" : "half",
                    hasPos ? "pos" : "nopos",
                    rdim > 0 ? "_partial" : "");
                SCOPED_TRACE(modelRel);
                const std::string modelPath = findDataFile(modelRel, true);

                Mat X(is4d ? MatShape{B, H, S, D} : MatShape{B, S, H * D}, CV_32F);
                Mat C(hasPos ? MatShape{Smax, effRdim / 2} : MatShape{B, S, effRdim / 2}, CV_32F);
                Mat Sn(hasPos ? MatShape{Smax, effRdim / 2} : MatShape{B, S, effRdim / 2}, CV_32F);
                theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
                theRNG().fill(C, RNG::UNIFORM, -1.f, 1.f);
                theRNG().fill(Sn, RNG::UNIFORM, -1.f, 1.f);

                if (hasPos) {
                    Mat Pos(MatShape{B, S}, CV_64S);
                    for (int b = 0; b < B; ++b)
                        for (int s = 0; s < S; ++s)
                            Pos.at<int64_t>(b, s) = (b * 7 + s * 3) % Smax;
                    checkCpuVsGpu(modelPath, {X, C, Sn, Pos}, {"X", "COS", "SIN", "POS"});
                } else {
                    checkCpuVsGpu(modelPath, {X, C, Sn}, {"X", "COS", "SIN"});
                }
            }
        }
    }

    // Out-of-range position_ids (-1 and seq_len_max) must raise cv::Error::StsOutOfRange.
    {
        const std::string modelPath = findDataFile("dnn/onnx/models/rotary_embedding_4d_half_pos.onnx", true);
        Mat X(MatShape{B, H, S, D}, CV_32F), C(MatShape{Smax, D / 2}, CV_32F), Sn(MatShape{Smax, D / 2}, CV_32F);
        Mat Pos(MatShape{B, S}, CV_64S, Scalar(0));
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(C, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(Sn, RNG::UNIFORM, -1.f, 1.f);

        for (int64_t badPos : {int64_t(-1), int64_t(Smax)}) {
            Mat badPosMat = Pos.clone();
            badPosMat.at<int64_t>(1, 3) = badPos;
            for (Target target : targets) {
                SCOPED_TRACE(testing::Message() << "badPos=" << badPos << " target=" << static_cast<int>(target));
                Net gpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
                gpu.setPreferableBackend(DNN_BACKEND_CUDA);
                gpu.setPreferableTarget(target);
                gpu.setInput(X, "X");
                gpu.setInput(C, "COS");
                gpu.setInput(Sn, "SIN");
                gpu.setInput(badPosMat, "POS");
                bool caughtOutOfRange = false;
                try {
                    gpu.forward();
                } catch (const cv::Exception& e) {
                    EXPECT_EQ(e.code, cv::Error::StsOutOfRange);
                    EXPECT_EQ(e.err, "DNN/CUDA: some of indices are outside of range");
                    caughtOutOfRange = true;
                }
                EXPECT_TRUE(caughtOutOfRange);
            }
        }
    }

    // Odd rotary_dim on 3D input (num_heads=4, dim_head=5) must be rejected before CUDA launch.
    {
        const std::string modelPath = findDataFile("dnn/onnx/models/rotary_embedding_3d_half_nopos.onnx", true);
        Mat X(MatShape{B, S, H * 5}, CV_32F, Scalar(1.f));
        Mat C(MatShape{B, S, 2}, CV_32F, Scalar(1.f));
        Mat Sn(MatShape{B, S, 2}, CV_32F, Scalar(0.f));
        for (Target target : targets) {
            SCOPED_TRACE(testing::Message() << "odd rotary_dim target=" << static_cast<int>(target));
            Net gpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA);
            gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            gpu.setInput(C, "COS");
            gpu.setInput(Sn, "SIN");
            EXPECT_THROW(gpu.forward(), cv::Exception);
        }
    }
}
#endif

}} // namespace
