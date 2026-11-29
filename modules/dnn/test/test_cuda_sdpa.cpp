// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
static void pbVarintS(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagS(std::vector<uchar>& out, int field, int wt) { pbVarintS(out, (uint64_t(field) << 3) | wt); }
static void pbBytesS(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagS(out, field, 2); pbVarintS(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrS(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagS(out, field, 2); pbVarintS(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64S(std::vector<uchar>& out, int field, int64_t v) { pbTagS(out, field, 0); pbVarintS(out, static_cast<uint64_t>(v)); }
static void pbFloatS(std::vector<uchar>& out, int field, float v)
{
    pbTagS(out, field, 5); uchar raw[4]; std::memcpy(raw, &v, 4); out.insert(out.end(), raw, raw + 4);
}
static std::vector<uchar> pbValueInfoS(const std::string& name, const std::vector<int64_t>& dims)
{
    std::vector<uchar> sp;
    for (int64_t d : dims) { std::vector<uchar> dp; pbInt64S(dp, 1, d); pbBytesS(sp, 1, dp); }
    std::vector<uchar> tt, tp, vi;
    pbInt64S(tt, 1, 1); pbBytesS(tt, 2, sp); pbBytesS(tp, 1, tt);
    pbStrS(vi, 1, name); pbBytesS(vi, 2, tp);
    return vi;
}
static std::vector<uchar> buildSdpaOnnx(int B, int H, int Sq, int Skv, int D, int Dv, float scale)
{
    std::vector<uchar> aScale, node, graph, model, op1;
    pbStrS(aScale, 1, "scale"); pbFloatS(aScale, 2, scale); pbInt64S(aScale, 20, 1);
    pbStrS(node, 1, "Q"); pbStrS(node, 1, "KT"); pbStrS(node, 1, "V");
    pbStrS(node, 2, "Y"); pbStrS(node, 3, "sdpa0"); pbStrS(node, 4, "SDPA");
    pbBytesS(node, 5, aScale);
    pbBytesS(graph, 1, node); pbStrS(graph, 2, "sdpa_graph");
    pbBytesS(graph, 11, pbValueInfoS("Q", {B, H, Sq, D}));
    pbBytesS(graph, 11, pbValueInfoS("KT", {B, H, D, Skv}));
    pbBytesS(graph, 11, pbValueInfoS("V", {B, H, Skv, Dv}));
    pbBytesS(graph, 12, pbValueInfoS("Y", {B, Sq, H * Dv}));
    pbInt64S(model, 1, 8); pbStrS(model, 2, "test"); pbBytesS(model, 7, graph);
    pbStrS(op1, 1, ""); pbInt64S(op1, 2, 13); pbBytesS(model, 8, op1);
    return model;
}

TEST(Layer_SDPACUDA, SelfCrossAndFallbackAccuracy)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    struct Case { int B, H, Sq, Skv, D, Dv; float scale; };
    const std::vector<Case> cases = {
        {1, 4, 300,  300,  32, 32, std::sqrt(32.f)}, // self-attention crossing q_tile=256 (cuDNN FlashAttention FP16)
        {1, 4, 1100, 1100, 64, 64, std::sqrt(64.f)}, // Skv in (1024, 2048] -> 256-thread smem softmax on FP32 + FlashAttention FP16
        {1, 2, 4,    2100, 16, 16, std::sqrt(16.f)}, // Skv in (2048, 8192] -> 512-thread (16-warp) smem softmax
        {1, 1, 2,    8200, 8,  8,  std::sqrt(8.f)},  // Skv > 8192 -> online two-pass softmax kernel
        {2, 4, 270,  310,  16, 24, std::sqrt(16.f)}, // asymmetric cross-attention: Sq != Skv and D != Dv
        {1, 2, 128,  128,  12, 12, std::sqrt(12.f)}, // D % 8 != 0 -> Q-tiled fallback on both FP32 and FP16
        {1, 2, 8,    16,   12, 13, std::sqrt(12.f)}, // Dv % 4 != 0 -> scalar scatter kernel
        {1, 2, 16,   16,   16, 16, 1.0f},            // unit scale (hasScale == false in cuDNN SDPAGraph)
        {1, 2, 16,   16,   16, 16, 0.0f},            // non-positive scale -> effective scale 1.0f
    };

    for (const auto& c : cases) {
        SCOPED_TRACE(testing::Message() << "B=" << c.B << " H=" << c.H << " Sq=" << c.Sq
                                        << " Skv=" << c.Skv << " D=" << c.D << " Dv=" << c.Dv
                                        << " scale=" << c.scale);
        Mat Q(MatShape{c.B, c.H, c.Sq, c.D}, CV_32F);
        Mat KT(MatShape{c.B, c.H, c.D, c.Skv}, CV_32F);
        Mat V(MatShape{c.B, c.H, c.Skv, c.Dv}, CV_32F);
        theRNG().fill(Q, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(KT, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(V, RNG::UNIFORM, -1.f, 1.f);

        auto onnx = buildSdpaOnnx(c.B, c.H, c.Sq, c.Skv, c.D, c.Dv, c.scale);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(Q, "Q"); cpu.setInput(KT, "KT"); cpu.setInput(V, "V");
        Mat ref = cpu.forward().clone();

        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(Q, "Q"); gpu.setInput(KT, "KT"); gpu.setInput(V, "V");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            const double l1 = (target == DNN_TARGET_CUDA_FP16) ? 1e-3 : 1e-4;
            const double linf = (target == DNN_TARGET_CUDA_FP16) ? 5e-3 : 5e-4;
            normAssert(ref, out, "", l1, linf);

            // Second forward with fresh data exercises cached variantPack / CUDA graph replay.
            if (c.Sq == 300) {
                Mat Q2 = Q.clone(), KT2 = KT.clone(), V2 = V.clone();
                theRNG().fill(Q2, RNG::UNIFORM, -1.f, 1.f);
                theRNG().fill(KT2, RNG::UNIFORM, -1.f, 1.f);
                theRNG().fill(V2, RNG::UNIFORM, -1.f, 1.f);
                cpu.setInput(Q2, "Q"); cpu.setInput(KT2, "KT"); cpu.setInput(V2, "V");
                Mat ref2 = cpu.forward().clone();
                gpu.setInput(Q2, "Q"); gpu.setInput(KT2, "KT"); gpu.setInput(V2, "V");
                Mat out2 = gpu.forward().clone();
                ASSERT_TRUE(cv::checkRange(out2));
                normAssert(ref2, out2, "replay", l1, linf);
            }
        }
    }

    // Empty query sequence (Sq == 0) must produce empty output [B, 0, H*Dv] cleanly.
    {
        auto onnx = buildSdpaOnnx(1, 2, 0, 16, 8, 8, std::sqrt(8.f));
        Mat Q(MatShape{1, 2, 0, 8}, CV_32F);
        Mat KT(MatShape{1, 2, 8, 16}, CV_32F);
        Mat V(MatShape{1, 2, 16, 8}, CV_32F);
        theRNG().fill(KT, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(V, RNG::UNIFORM, -1.f, 1.f);
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(Q, "Q"); gpu.setInput(KT, "KT"); gpu.setInput(V, "V");
            Mat out = gpu.forward().clone();
            EXPECT_EQ(out.dims, 3);
            EXPECT_EQ(out.size[0], 1);
            EXPECT_EQ(out.size[1], 0);
            EXPECT_EQ(out.size[2], 16);
        }
    }
}
#endif

}} // namespace
