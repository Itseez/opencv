// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static Net makePermuteChainNet(const std::vector<int>& order, int depth)
{
    Net net;
    for (int i = 0; i < depth; ++i) {
        LayerParams lp;
        lp.name = cv::format("perm%d", i);
        lp.type = "Permute";
        lp.set("order", DictValue::arrayInt<const int*>(order.data(), order.size()));
        net.addLayerToPrev(lp.name, lp.type, lp);

        LayerParams rp;
        rp.name = cv::format("relu%d", i);
        rp.type = "ReLU";
        net.addLayerToPrev(rp.name, rp.type, rp);
    }
    return net;
}

static Net makeBroadcastAddChainNet(int depth)
{
    Net net;
    for (int i = 0; i < depth; ++i) {
        LayerParams lp;
        lp.name = cv::format("add%d", i);
        lp.type = "NaryEltwise";
        lp.set("operation", "sum");
        int id = net.addLayerToPrev(lp.name, lp.type, lp);
        net.connect(0, 1, id, 1);
    }
    net.setInputsNames({"X", "B"});
    return net;
}

static Net makeSliceChainNet(int B, int S, int C_out, int depth)
{
    const int C_in = C_out + depth * 8;
    Net net;
    for (int i = 0; i < depth; ++i) {
        int begin[] = {0, 0, 8};
        int end[] = {B, S, C_in - i * 8};
        LayerParams lp;
        lp.name = cv::format("sl%d", i);
        lp.type = "Slice";
        lp.set("begin", DictValue::arrayInt<int*>(begin, 3));
        lp.set("end", DictValue::arrayInt<int*>(end, 3));
        net.addLayerToPrev(lp.name, lp.type, lp);
    }
    return net;
}

} // anonymous namespace

typedef TestBaseWithParam<Target> Layer_VectorizedCUDA_Perf;

static void requireCudaTargetV(Target target)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, Transpose4DChain)
{
    requireCudaTargetV(GetParam());
    Mat X(MatShape{8, 512, 12, 64}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = makePermuteChainNet({0, 2, 1, 3}, 40);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X);
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, Transpose3DBatchedChain)
{
    requireCudaTargetV(GetParam());
    Mat X(MatShape{48, 256, 256}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = makePermuteChainNet({0, 2, 1}, 40);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X);
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, BroadcastAdd3DChain)
{
    requireCudaTargetV(GetParam());
    Mat X(MatShape{8, 512, 768}, CV_32F), B(MatShape{1, 1, 768}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(B, -0.1f, 0.1f);
    Net net = makeBroadcastAddChainNet(60);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X, "X");
    net.setInput(B, "B");
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, Slice3DChain)
{
    requireCudaTargetV(GetParam());
    Mat X(MatShape{8, 512, 512 + 40 * 8}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = makeSliceChainNet(8, 512, 512, 40);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X);
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_VectorizedCUDA_Perf, testing::Values(
    Target(DNN_TARGET_CUDA),
    Target(DNN_TARGET_CUDA_FP16)
));
#endif

} // namespace opencv_test
