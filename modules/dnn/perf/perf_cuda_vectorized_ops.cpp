// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>
#include <cstring>

namespace opencv_test {

#ifdef HAVE_CUDA
namespace {

static void pbVarintVP(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagVP(std::vector<uchar>& out, int field, int wt) { pbVarintVP(out, (uint64_t(field) << 3) | wt); }
static void pbBytesVP(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagVP(out, field, 2); pbVarintVP(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrVP(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagVP(out, field, 2); pbVarintVP(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64VP(std::vector<uchar>& out, int field, int64_t v) { pbTagVP(out, field, 0); pbVarintVP(out, static_cast<uint64_t>(v)); }
static std::vector<uchar> pbValueInfoVP(const std::string& name, std::initializer_list<int64_t> dims)
{
    std::vector<uchar> sp, tt, tp, vi;
    for (int64_t d : dims) { std::vector<uchar> dp; pbInt64VP(dp, 1, d); pbBytesVP(sp, 1, dp); }
    pbInt64VP(tt, 1, 1); pbBytesVP(tt, 2, sp); pbBytesVP(tp, 1, tt);
    pbStrVP(vi, 1, name); pbBytesVP(vi, 2, tp);
    return vi;
}
static std::vector<uchar> pbTensorI64VP(const std::string& name, std::initializer_list<int64_t> vals)
{
    std::vector<uchar> b;
    pbInt64VP(b, 1, static_cast<int64_t>(vals.size()));
    pbInt64VP(b, 2, 7); pbStrVP(b, 8, name);
    std::vector<int64_t> v(vals);
    std::vector<uchar> raw(v.size() * sizeof(int64_t));
    std::memcpy(raw.data(), v.data(), raw.size());
    pbBytesVP(b, 9, raw);
    return b;
}
static std::vector<uchar> makeTrans4DChainOnnx(int B, int S, int H, int D, int depth)
{
    std::vector<uchar> aPerm;
    pbStrVP(aPerm, 1, "perm");
    pbInt64VP(aPerm, 8, 0); pbInt64VP(aPerm, 8, 2); pbInt64VP(aPerm, 8, 1); pbInt64VP(aPerm, 8, 3);
    pbInt64VP(aPerm, 20, 7);

    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string t = cv::format("t%d", i);
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("r%d", i);
        std::vector<uchar> n1, n2;
        pbStrVP(n1, 1, cur); pbStrVP(n1, 2, t); pbStrVP(n1, 3, t); pbStrVP(n1, 4, "Transpose"); pbBytesVP(n1, 5, aPerm);
        pbStrVP(n2, 1, t); pbStrVP(n2, 2, nxt); pbStrVP(n2, 3, nxt); pbStrVP(n2, 4, "Relu");
        pbBytesVP(g, 1, n1); pbBytesVP(g, 1, n2);
        cur = nxt;
    }
    pbStrVP(g, 2, "trans4d_perf");
    pbBytesVP(g, 11, pbValueInfoVP("X", {B, S, H, D}));
    pbBytesVP(g, 12, pbValueInfoVP("Y", {B, (depth % 2) ? H : S, (depth % 2) ? S : H, D}));
    std::vector<uchar> m, op;
    pbInt64VP(m, 1, 8); pbStrVP(m, 2, "perf"); pbBytesVP(m, 7, g);
    pbStrVP(op, 1, ""); pbInt64VP(op, 2, 13); pbBytesVP(m, 8, op);
    return m;
}
static std::vector<uchar> makeTrans3DBatchedChainOnnx(int B, int M, int N, int depth)
{
    std::vector<uchar> aPerm;
    pbStrVP(aPerm, 1, "perm");
    pbInt64VP(aPerm, 8, 0); pbInt64VP(aPerm, 8, 2); pbInt64VP(aPerm, 8, 1);
    pbInt64VP(aPerm, 20, 7);

    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string t = cv::format("t%d", i);
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("r%d", i);
        std::vector<uchar> n1, n2;
        pbStrVP(n1, 1, cur); pbStrVP(n1, 2, t); pbStrVP(n1, 3, t); pbStrVP(n1, 4, "Transpose"); pbBytesVP(n1, 5, aPerm);
        pbStrVP(n2, 1, t); pbStrVP(n2, 2, nxt); pbStrVP(n2, 3, nxt); pbStrVP(n2, 4, "Relu");
        pbBytesVP(g, 1, n1); pbBytesVP(g, 1, n2);
        cur = nxt;
    }
    pbStrVP(g, 2, "trans3d_perf");
    pbBytesVP(g, 11, pbValueInfoVP("X", {B, M, N}));
    pbBytesVP(g, 12, pbValueInfoVP("Y", {B, (depth % 2) ? N : M, (depth % 2) ? M : N}));
    std::vector<uchar> m, op;
    pbInt64VP(m, 1, 8); pbStrVP(m, 2, "perf"); pbBytesVP(m, 7, g);
    pbStrVP(op, 1, ""); pbInt64VP(op, 2, 13); pbBytesVP(m, 8, op);
    return m;
}
static std::vector<uchar> makeAddBcastChainOnnx(int B, int S, int C, int depth)
{
    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("a%d", i);
        std::vector<uchar> n;
        pbStrVP(n, 1, cur); pbStrVP(n, 1, "B"); pbStrVP(n, 2, nxt);
        pbStrVP(n, 3, cv::format("add%d", i)); pbStrVP(n, 4, "Add");
        pbBytesVP(g, 1, n);
        cur = nxt;
    }
    pbStrVP(g, 2, "add_bcast_perf");
    pbBytesVP(g, 11, pbValueInfoVP("X", {B, S, C}));
    pbBytesVP(g, 11, pbValueInfoVP("B", {1, 1, C}));
    pbBytesVP(g, 12, pbValueInfoVP("Y", {B, S, C}));
    std::vector<uchar> m, op;
    pbInt64VP(m, 1, 8); pbStrVP(m, 2, "perf"); pbBytesVP(m, 7, g);
    pbStrVP(op, 1, ""); pbInt64VP(op, 2, 13); pbBytesVP(m, 8, op);
    return m;
}
static std::vector<uchar> makeSliceChainOnnx(int B, int S, int C_out, int depth)
{
    const int C_in = C_out + depth * 8;
    std::vector<uchar> g;
    std::string cur = "X";
    for (int i = 0; i < depth; ++i) {
        std::string nxt = (i + 1 == depth) ? "Y" : cv::format("s%d", i);
        std::string en_nm = cv::format("en%d", i);
        std::vector<uchar> n;
        pbStrVP(n, 1, cur); pbStrVP(n, 1, "st"); pbStrVP(n, 1, en_nm); pbStrVP(n, 1, "ax"); pbStrVP(n, 1, "sp");
        pbStrVP(n, 2, nxt); pbStrVP(n, 3, cv::format("sl%d", i)); pbStrVP(n, 4, "Slice");
        pbBytesVP(g, 1, n);
        cur = nxt;
    }
    pbStrVP(g, 2, "slice_perf");
    pbBytesVP(g, 5, pbTensorI64VP("st", {0, 0, 8}));
    for (int i = 0; i < depth; ++i)
        pbBytesVP(g, 5, pbTensorI64VP(cv::format("en%d", i), {B, S, C_in - i * 8}));
    pbBytesVP(g, 5, pbTensorI64VP("ax", {0, 1, 2}));
    pbBytesVP(g, 5, pbTensorI64VP("sp", {1, 1, 1}));
    pbBytesVP(g, 11, pbValueInfoVP("X", {B, S, C_in}));
    pbBytesVP(g, 12, pbValueInfoVP("Y", {B, S, C_out}));
    std::vector<uchar> m, op;
    pbInt64VP(m, 1, 8); pbStrVP(m, 2, "perf"); pbBytesVP(m, 7, g);
    pbStrVP(op, 1, ""); pbInt64VP(op, 2, 13); pbBytesVP(m, 8, op);
    return m;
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
    auto onnx = makeTrans4DChainOnnx(8, 512, 12, 64, 40);
    Mat X(MatShape{8, 512, 12, 64}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X, "X");
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, Transpose3DBatchedChain)
{
    requireCudaTargetV(GetParam());
    auto onnx = makeTrans3DBatchedChainOnnx(48, 256, 256, 40);
    Mat X(MatShape{48, 256, 256}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X, "X");
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, BroadcastAdd3DChain)
{
    requireCudaTargetV(GetParam());
    auto onnx = makeAddBcastChainOnnx(8, 512, 768, 60);
    Mat X(MatShape{8, 512, 768}, CV_32F), B(MatShape{1, 1, 768}, CV_32F);
    randu(X, -1.f, 1.f); randu(B, -0.1f, 0.1f);
    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X, "X"); net.setInput(B, "B");
    net.forward();
    TEST_CYCLE() { Mat out = net.forward(); }
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P_(Layer_VectorizedCUDA_Perf, Slice3DChain)
{
    requireCudaTargetV(GetParam());
    auto onnx = makeSliceChainOnnx(8, 512, 512, 40);
    Mat X(MatShape{8, 512, 512 + 40 * 8}, CV_32F);
    randu(X, -1.f, 1.f);
    Net net = readNetFromONNX(onnx);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(GetParam());
    net.setInput(X, "X");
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
