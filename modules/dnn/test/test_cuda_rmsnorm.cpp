// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_CUDA

TEST(Layer_RMSNormCUDA, AccuracyAllPathsAndSimplified)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto checkModel = [&](const std::string& modelRelPath, const Mat& X, const Mat& S) {
        const std::string modelPath = findDataFile(modelRelPath, true);
        Net cpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV);
        cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X");
        cpu.setInput(S, "S");
        Mat ref = cpu.forward().clone();

        for (Target target : targets) {
            SCOPED_TRACE(testing::Message() << modelRelPath << " target=" << static_cast<int>(target));
            Net gpu = readNetFromONNX(modelPath, ENGINE_OPENCV);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA);
            gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            gpu.setInput(S, "S");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16)
                normAssert(ref, out, "", 2e-3, 1e-2);
            else
                normAssert(ref, out, "", 1e-4, 5e-4);
        }
    };

    // Covers norm_size=1, reg-cached vectorized MAX_VECS=1 (768), scalar unaligned (771),
    // FP32-vec / FP16-scalar split (772), FP32 MAX_VECS=4 / FP16 MAX_VECS=1 (2048),
    // FP32 MAX_VECS=4 / FP16 MAX_VECS=2 (4096), and 2-pass streaming >4096 (5120).
    for (int C : {1, 768, 771, 772, 2048, 4096, 5120}) {
        SCOPED_TRACE(testing::Message() << "RMSNormalization C=" << C);
        Mat X(MatShape{2, 8, C}, CV_32F), S(MatShape{C}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        checkModel("dnn/onnx/models/rms_norm_3d_last_axis.onnx", X, S);
    }

    // Odd loops (3 rows) with 16-byte-aligned row width.
    {
        Mat X(MatShape{3, 1, 768}, CV_32F), S(MatShape{768}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        checkModel("dnn/onnx/models/rms_norm_3d_last_axis.onnx", X, S);
    }

    // Grid-stride multi-row execution (loops = 66000 > 65535 gridDim.x cap).
    {
        Mat X(MatShape{66000, 16}, CV_32F), S(MatShape{16}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        checkModel("dnn/onnx/models/rms_norm_2d_last_axis.onnx", X, S);
    }

    // Non-last axis (axis=1 on 3D [2, 8, 128]) and com.microsoft::SimplifiedLayerNormalization.
    {
        Mat X(MatShape{2, 8, 128}, CV_32F), S(MatShape{8, 128}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        checkModel("dnn/onnx/models/rms_norm_3d_axis1.onnx", X, S);
    }
    {
        Mat X(MatShape{2, 8, 768}, CV_32F), S(MatShape{768}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        checkModel("dnn/onnx/models/rms_norm_simplified.onnx", X, S);
    }
}
#endif

}} // namespace
