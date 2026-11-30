// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>

namespace opencv_test {

#ifdef HAVE_CUDA

typedef tuple<int, int, int, Target> RMSNormPerfParams;
typedef TestBaseWithParam<RMSNormPerfParams> Layer_RMSNormCUDA_Perf;

PERF_TEST_P_(Layer_RMSNormCUDA_Perf, Chain)
{
    const int B = get<0>(GetParam());
    const int S = get<1>(GetParam());
    const int C = get<2>(GetParam());
    const Target target = get<3>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    const std::string modelPath = findDataFile("dnn/onnx/models/rms_norm_chain_16.onnx", true);
    Mat X(MatShape{B, S, C}, CV_32F), scale(MatShape{C}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(scale, 0.5f, 1.5f);

    Net net = readNetFromONNX(modelPath);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X");
    net.setInput(scale, "S");
    net.forward(); // warmup

    TEST_CYCLE()
    {
        net.setInput(X, "X");
        net.setInput(scale, "S");
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_RMSNormCUDA_Perf, testing::Values(
    make_tuple(4, 512, 768, Target(DNN_TARGET_CUDA)),
    make_tuple(4, 512, 768, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(2, 512, 4096, Target(DNN_TARGET_CUDA)),
    make_tuple(2, 512, 4096, Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
