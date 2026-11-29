// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>
#include <cstring>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static void pbVarintP(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagP(std::vector<uchar>& out, int field, int wt) { pbVarintP(out, (uint64_t(field) << 3) | wt); }
static void pbBytesP(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagP(out, field, 2); pbVarintP(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrP(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagP(out, field, 2); pbVarintP(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64P(std::vector<uchar>& out, int field, int64_t v) { pbTagP(out, field, 0); pbVarintP(out, static_cast<uint64_t>(v)); }
static void pbFloatP(std::vector<uchar>& out, int field, float v)
{
    pbTagP(out, field, 5); uchar raw[4]; std::memcpy(raw, &v, 4); out.insert(out.end(), raw, raw + 4);
}
static std::vector<uchar> buildRmsNormChainOnnx(int B, int S, int C, int depth)
{
    Mat scale(MatShape{C}, CV_32F);
    randu(scale, 0.5f, 1.5f);
    std::vector<uchar> tS;
    pbInt64P(tS, 1, C); pbInt64P(tS, 2, 1); pbStrP(tS, 8, "S");
    std::vector<uchar> rawS(scale.data, scale.data + scale.total() * scale.elemSize());
    pbBytesP(tS, 9, rawS);

    std::vector<uchar> aAxis, aEps, g;
    pbStrP(aAxis, 1, "axis"); pbInt64P(aAxis, 3, -1); pbInt64P(aAxis, 20, 2);
    pbStrP(aEps, 1, "epsilon"); pbFloatP(aEps, 2, 1e-5f); pbInt64P(aEps, 20, 1);

    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("h%d", i);
        std::vector<uchar> n;
        pbStrP(n, 1, cur); pbStrP(n, 1, "S"); pbStrP(n, 2, nxt);
        pbStrP(n, 3, cv::format("rms%d", i)); pbStrP(n, 4, "RMSNormalization");
        pbBytesP(n, 5, aAxis); pbBytesP(n, 5, aEps);
        pbBytesP(g, 1, n);
        cur = nxt;
    }
    pbStrP(g, 2, "rms_perf");
    pbBytesP(g, 5, tS);
    auto vi = [](const std::string& nm, std::initializer_list<int64_t> dims) {
        std::vector<uchar> sp, tt, tp, v;
        for (int64_t d : dims) { std::vector<uchar> dp; pbInt64P(dp, 1, d); pbBytesP(sp, 1, dp); }
        pbInt64P(tt, 1, 1); pbBytesP(tt, 2, sp); pbBytesP(tp, 1, tt);
        pbStrP(v, 1, nm); pbBytesP(v, 2, tp);
        return v;
    };
    pbBytesP(g, 11, vi("X", {B, S, C}));
    pbBytesP(g, 12, vi("Y", {B, S, C}));
    std::vector<uchar> m, op1;
    pbInt64P(m, 1, 10); pbStrP(m, 2, "perf"); pbBytesP(m, 7, g);
    pbStrP(op1, 1, ""); pbInt64P(op1, 2, 23); pbBytesP(m, 8, op1);
    return m;
}

} // anonymous namespace

typedef tuple<int, int, int, int, Target> RMSNormPerfParams;
typedef TestBaseWithParam<RMSNormPerfParams> Layer_RMSNormCUDA_Perf;

PERF_TEST_P_(Layer_RMSNormCUDA_Perf, Chain)
{
    const int B = get<0>(GetParam());
    const int S = get<1>(GetParam());
    const int C = get<2>(GetParam());
    const int depth = get<3>(GetParam());
    const Target target = get<4>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    auto onnx = buildRmsNormChainOnnx(B, S, C, depth);
    Mat X(MatShape{B, S, C}, CV_32F);
    randu(X, -1.f, 1.f);

    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X");
    net.forward(); // warmup

    TEST_CYCLE()
    {
        net.setInput(X, "X");
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_RMSNormCUDA_Perf, testing::Values(
    make_tuple(4, 512, 768, 16, Target(DNN_TARGET_CUDA)),
    make_tuple(4, 512, 768, 16, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(2, 512, 4096, 16, Target(DNN_TARGET_CUDA)),
    make_tuple(2, 512, 4096, 16, Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
