// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static void pbVarintRo(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagRo(std::vector<uchar>& out, int field, int wt) { pbVarintRo(out, (uint64_t(field) << 3) | wt); }
static void pbBytesRo(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagRo(out, field, 2); pbVarintRo(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrRo(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagRo(out, field, 2); pbVarintRo(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64Ro(std::vector<uchar>& out, int field, int64_t v) { pbTagRo(out, field, 0); pbVarintRo(out, static_cast<uint64_t>(v)); }
static std::vector<uchar> buildRotaryChainOnnx(int B, int H, int S, int D, int Smax, int depth)
{
    auto vi = [](const std::string& nm, std::initializer_list<int64_t> dims, int et = 1) {
        std::vector<uchar> sp, tt, tp, v;
        for (int64_t d : dims) { std::vector<uchar> dp; pbInt64Ro(dp, 1, d); pbBytesRo(sp, 1, dp); }
        pbInt64Ro(tt, 1, et); pbBytesRo(tt, 2, sp); pbBytesRo(tp, 1, tt);
        pbStrRo(v, 1, nm); pbBytesRo(v, 2, tp);
        return v;
    };
    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("h%d", i);
        std::vector<uchar> n;
        pbStrRo(n, 1, cur); pbStrRo(n, 1, "COS"); pbStrRo(n, 1, "SIN"); pbStrRo(n, 1, "POS");
        pbStrRo(n, 2, nxt); pbStrRo(n, 3, cv::format("rope%d", i)); pbStrRo(n, 4, "RotaryEmbedding");
        pbBytesRo(g, 1, n);
        cur = nxt;
    }
    pbStrRo(g, 2, "rope_perf");
    pbBytesRo(g, 11, vi("X", {B, H, S, D}));
    pbBytesRo(g, 11, vi("COS", {Smax, D / 2}));
    pbBytesRo(g, 11, vi("SIN", {Smax, D / 2}));
    pbBytesRo(g, 11, vi("POS", {B, S}, 7));
    pbBytesRo(g, 12, vi("Y", {B, H, S, D}));
    std::vector<uchar> m, op1;
    pbInt64Ro(m, 1, 10); pbStrRo(m, 2, "perf"); pbBytesRo(m, 7, g);
    pbStrRo(op1, 1, ""); pbInt64Ro(op1, 2, 23); pbBytesRo(m, 8, op1);
    return m;
}

} // anonymous namespace

typedef tuple<int, int, int, int, int, Target> RotaryPerfParams;
typedef TestBaseWithParam<RotaryPerfParams> Layer_RotaryEmbeddingCUDA_Perf;

PERF_TEST_P_(Layer_RotaryEmbeddingCUDA_Perf, Chain4DWithPosIds)
{
    const int B = get<0>(GetParam());
    const int H = get<1>(GetParam());
    const int S = get<2>(GetParam());
    const int D = get<3>(GetParam());
    const int depth = get<4>(GetParam());
    const Target target = get<5>(GetParam());
    const int Smax = S;

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    auto onnx = buildRotaryChainOnnx(B, H, S, D, Smax, depth);
    Mat X(MatShape{B, H, S, D}, CV_32F), C(MatShape{Smax, D / 2}, CV_32F), Sn(MatShape{Smax, D / 2}, CV_32F);
    Mat Pos(MatShape{B, S}, CV_64S);
    randu(X, -1.f, 1.f); randu(C, -1.f, 1.f); randu(Sn, -1.f, 1.f);
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < S; ++s)
            Pos.at<int64_t>(b, s) = s;

    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X"); net.setInput(C, "COS"); net.setInput(Sn, "SIN"); net.setInput(Pos, "POS");
    net.forward();

    TEST_CYCLE()
    {
        net.setInput(X, "X"); net.setInput(C, "COS"); net.setInput(Sn, "SIN"); net.setInput(Pos, "POS");
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_RotaryEmbeddingCUDA_Perf, testing::Values(
    make_tuple(2, 16, 512, 64, 16, Target(DNN_TARGET_CUDA)),
    make_tuple(2, 16, 512, 64, 16, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(4, 16, 1024, 64, 16, Target(DNN_TARGET_CUDA)),
    make_tuple(4, 16, 1024, 64, 16, Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
