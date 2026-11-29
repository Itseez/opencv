// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>
#include <cstring>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static void pbVarintLP(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagLP(std::vector<uchar>& out, int field, int wt) { pbVarintLP(out, (uint64_t(field) << 3) | wt); }
static void pbBytesLP(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagLP(out, field, 2); pbVarintLP(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrLP(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagLP(out, field, 2); pbVarintLP(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64LP(std::vector<uchar>& out, int field, int64_t v) { pbTagLP(out, field, 0); pbVarintLP(out, static_cast<uint64_t>(v)); }
static std::vector<uchar> buildGemmChainOnnx(int M, int C, int depth, bool useGelu)
{
    Mat W(MatShape{C, C}, CV_32F), B(MatShape{C}, CV_32F);
    randu(W, -0.05f, 0.05f); randu(B, -0.05f, 0.05f);
    auto mkT = [](const std::string& nm, std::initializer_list<int64_t> dims, const Mat& m) {
        std::vector<uchar> b;
        for (int64_t d : dims) pbInt64LP(b, 1, d);
        pbInt64LP(b, 2, 1); pbStrLP(b, 8, nm);
        std::vector<uchar> raw(m.data, m.data + m.total() * m.elemSize());
        pbBytesLP(b, 9, raw);
        return b;
    };
    auto vi = [](const std::string& nm, std::initializer_list<int64_t> dims) {
        std::vector<uchar> sp, tt, tp, v;
        for (int64_t d : dims) { std::vector<uchar> dp; pbInt64LP(dp, 1, d); pbBytesLP(sp, 1, dp); }
        pbInt64LP(tt, 1, 1); pbBytesLP(tt, 2, sp); pbBytesLP(tp, 1, tt);
        pbStrLP(v, 1, nm); pbBytesLP(v, 2, tp);
        return v;
    };
    std::vector<uchar> attrApprox;
    pbStrLP(attrApprox, 1, "approximate"); pbStrLP(attrApprox, 4, "tanh"); pbInt64LP(attrApprox, 20, 3);

    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string mid = cv::format("g%d", i);
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("a%d", i);
        std::vector<uchar> n1, n2;
        pbStrLP(n1, 1, cur); pbStrLP(n1, 1, "W"); pbStrLP(n1, 1, "B"); pbStrLP(n1, 2, mid);
        pbStrLP(n1, 3, mid); pbStrLP(n1, 4, "Gemm");
        pbStrLP(n2, 1, mid); pbStrLP(n2, 2, nxt); pbStrLP(n2, 3, nxt);
        if (useGelu) { pbStrLP(n2, 4, "Gelu"); pbBytesLP(n2, 5, attrApprox); }
        else { pbStrLP(n2, 4, "Relu"); }
        pbBytesLP(g, 1, n1); pbBytesLP(g, 1, n2);
        cur = nxt;
    }
    pbStrLP(g, 2, "gemm_lt_perf");
    pbBytesLP(g, 5, mkT("W", {C, C}, W));
    pbBytesLP(g, 5, mkT("B", {C}, B));
    pbBytesLP(g, 11, vi("X", {M, C}));
    pbBytesLP(g, 12, vi("Y", {M, C}));
    std::vector<uchar> m, op;
    pbInt64LP(m, 1, 8); pbStrLP(m, 2, "perf"); pbBytesLP(m, 7, g);
    pbStrLP(op, 1, ""); pbInt64LP(op, 2, useGelu ? 20 : 13); pbBytesLP(m, 8, op);
    return m;
}

} // anonymous namespace

typedef tuple<int, int, bool, Target> CublasLtPerfParams;
typedef TestBaseWithParam<CublasLtPerfParams> Layer_CublasLtCUDA_Perf;

PERF_TEST_P_(Layer_CublasLtCUDA_Perf, GemmBiasActChain)
{
    const int M = get<0>(GetParam());
    const int C = get<1>(GetParam());
    const bool useGelu = get<2>(GetParam());
    const Target target = get<3>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    auto onnx = buildGemmChainOnnx(M, C, 40, useGelu);
    Mat X(MatShape{M, C}, CV_32F);
    randu(X, -1.f, 1.f);

    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X");
    net.forward();

    TEST_CYCLE()
    {
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_CublasLtCUDA_Perf, testing::Values(
    make_tuple(512, 1024, false, Target(DNN_TARGET_CUDA)),
    make_tuple(512, 1024, false, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(512, 1024, true,  Target(DNN_TARGET_CUDA)),
    make_tuple(512, 1024, true,  Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
