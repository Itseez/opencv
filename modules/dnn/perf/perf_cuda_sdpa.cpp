// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static void pbVarintSP(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagSP(std::vector<uchar>& out, int field, int wt) { pbVarintSP(out, (uint64_t(field) << 3) | wt); }
static void pbBytesSP(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagSP(out, field, 2); pbVarintSP(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrSP(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagSP(out, field, 2); pbVarintSP(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64SP(std::vector<uchar>& out, int field, int64_t v) { pbTagSP(out, field, 0); pbVarintSP(out, static_cast<uint64_t>(v)); }
static void pbFloatSP(std::vector<uchar>& out, int field, float v)
{
    pbTagSP(out, field, 5); uchar raw[4]; std::memcpy(raw, &v, 4); out.insert(out.end(), raw, raw + 4);
}
static std::vector<uchar> buildSdpaPerfOnnx(int B, int H, int S, int D)
{
    auto vi = [](const std::string& nm, std::initializer_list<int64_t> dims) {
        std::vector<uchar> sp, tt, tp, v;
        for (int64_t d : dims) { std::vector<uchar> dp; pbInt64SP(dp, 1, d); pbBytesSP(sp, 1, dp); }
        pbInt64SP(tt, 1, 1); pbBytesSP(tt, 2, sp); pbBytesSP(tp, 1, tt);
        pbStrSP(v, 1, nm); pbBytesSP(v, 2, tp);
        return v;
    };
    std::vector<uchar> aScale, node, graph, model, op1;
    pbStrSP(aScale, 1, "scale"); pbFloatSP(aScale, 2, std::sqrt(float(D))); pbInt64SP(aScale, 20, 1);
    pbStrSP(node, 1, "Q"); pbStrSP(node, 1, "KT"); pbStrSP(node, 1, "V");
    pbStrSP(node, 2, "Y"); pbStrSP(node, 3, "sdpa0"); pbStrSP(node, 4, "SDPA");
    pbBytesSP(node, 5, aScale);
    pbBytesSP(graph, 1, node); pbStrSP(graph, 2, "sdpa_perf");
    pbBytesSP(graph, 11, vi("Q", {B, H, S, D}));
    pbBytesSP(graph, 11, vi("KT", {B, H, D, S}));
    pbBytesSP(graph, 11, vi("V", {B, H, S, D}));
    pbBytesSP(graph, 12, vi("Y", {B, S, H * D}));
    pbInt64SP(model, 1, 8); pbStrSP(model, 2, "perf"); pbBytesSP(model, 7, graph);
    pbStrSP(op1, 1, ""); pbInt64SP(op1, 2, 13); pbBytesSP(model, 8, op1);
    return model;
}

} // anonymous namespace

typedef tuple<int, int, int, Target> SDPAPerfParams;
typedef TestBaseWithParam<SDPAPerfParams> Layer_SDPACUDA_Perf;

PERF_TEST_P_(Layer_SDPACUDA_Perf, SelfAttention)
{
    const int H = get<0>(GetParam());
    const int S = get<1>(GetParam());
    const int D = get<2>(GetParam());
    const Target target = get<3>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    auto onnx = buildSdpaPerfOnnx(1, H, S, D);
    Mat Q(MatShape{1, H, S, D}, CV_32F), KT(MatShape{1, H, D, S}, CV_32F), V(MatShape{1, H, S, D}, CV_32F);
    randu(Q, -1.f, 1.f); randu(KT, -1.f, 1.f); randu(V, -1.f, 1.f);

    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(Q, "Q"); net.setInput(KT, "KT"); net.setInput(V, "V");
    net.forward();

    TEST_CYCLE()
    {
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_SDPACUDA_Perf, testing::Values(
    make_tuple(12, 512,  64, Target(DNN_TARGET_CUDA)),
    make_tuple(12, 512,  64, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(12, 1024, 64, Target(DNN_TARGET_CUDA)),
    make_tuple(12, 1024, 64, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(12, 2048, 64, Target(DNN_TARGET_CUDA)),
    make_tuple(12, 2048, 64, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(12, 4096, 64, Target(DNN_TARGET_CUDA)),
    make_tuple(12, 4096, 64, Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
