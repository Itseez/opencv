// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
static void pbVarintR(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagR(std::vector<uchar>& out, int field, int wt) { pbVarintR(out, (uint64_t(field) << 3) | wt); }
static void pbBytesR(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagR(out, field, 2); pbVarintR(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrR(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagR(out, field, 2); pbVarintR(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64R(std::vector<uchar>& out, int field, int64_t v) { pbTagR(out, field, 0); pbVarintR(out, static_cast<uint64_t>(v)); }
static std::vector<uchar> pbAttrIntR(const std::string& name, int64_t val)
{
    std::vector<uchar> a;
    pbStrR(a, 1, name); pbInt64R(a, 3, val); pbInt64R(a, 20, 2);
    return a;
}
static std::vector<uchar> pbValueInfoR(const std::string& name, const std::vector<int64_t>& dims, int elemType = 1)
{
    std::vector<uchar> sp;
    for (int64_t d : dims) { std::vector<uchar> dp; pbInt64R(dp, 1, d); pbBytesR(sp, 1, dp); }
    std::vector<uchar> tt, tp, vi;
    pbInt64R(tt, 1, elemType); pbBytesR(tt, 2, sp); pbBytesR(tp, 1, tt);
    pbStrR(vi, 1, name); pbBytesR(vi, 2, tp);
    return vi;
}
static std::vector<uchar> buildRotaryOnnx(
    const std::vector<int64_t>& xShape, const std::vector<int64_t>& cShape,
    bool hasPosIds, const std::vector<int64_t>& posShape,
    int numHeads, int interleaved, int rotaryDim)
{
    std::vector<uchar> n, g, m, op1;
    pbStrR(n, 1, "X"); pbStrR(n, 1, "COS"); pbStrR(n, 1, "SIN");
    if (hasPosIds) pbStrR(n, 1, "POS");
    pbStrR(n, 2, "Y"); pbStrR(n, 3, "rope0"); pbStrR(n, 4, "RotaryEmbedding");
    if (numHeads > 0) pbBytesR(n, 5, pbAttrIntR("num_heads", numHeads));
    if (interleaved != 0) pbBytesR(n, 5, pbAttrIntR("interleaved", interleaved));
    if (rotaryDim > 0) pbBytesR(n, 5, pbAttrIntR("rotary_embedding_dim", rotaryDim));
    pbBytesR(g, 1, n); pbStrR(g, 2, "rope");
    pbBytesR(g, 11, pbValueInfoR("X", xShape));
    pbBytesR(g, 11, pbValueInfoR("COS", cShape));
    pbBytesR(g, 11, pbValueInfoR("SIN", cShape));
    if (hasPosIds) pbBytesR(g, 11, pbValueInfoR("POS", posShape, 7));
    pbBytesR(g, 12, pbValueInfoR("Y", xShape));
    pbInt64R(m, 1, 10); pbStrR(m, 2, "test"); pbBytesR(m, 7, g);
    pbStrR(op1, 1, ""); pbInt64R(op1, 2, 23); pbBytesR(m, 8, op1);
    return m;
}

TEST(Layer_RotaryEmbeddingCUDA, ModesPartialAndOutOfRange)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto checkCpuVsGpu = [&](const std::vector<uchar>& onnx, const std::vector<Mat>& ins,
                             const std::vector<std::string>& names) {
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        for (size_t i = 0; i < ins.size(); ++i) cpu.setInput(ins[i], names[i]);
        Mat ref = cpu.forward().clone();
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            for (size_t i = 0; i < ins.size(); ++i) gpu.setInput(ins[i], names[i]);
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 2e-3, 5e-3);
            else normAssert(ref, out, "", 1e-5, 1e-5);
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
                SCOPED_TRACE(testing::Message() << "is4d=" << is4d << " interleaved=" << interleaved
                                                << " hasPos=" << hasPos << " rdim=" << rdim);
                const std::vector<int64_t> xShape = is4d ? std::vector<int64_t>{B, H, S, D}
                                                         : std::vector<int64_t>{B, S, H * D};
                const std::vector<int64_t> cShape = hasPos ? std::vector<int64_t>{Smax, effRdim / 2}
                                                           : std::vector<int64_t>{B, S, effRdim / 2};
                auto onnx = buildRotaryOnnx(xShape, cShape, hasPos, {B, S}, is4d ? 0 : H, interleaved, rdim);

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
                    checkCpuVsGpu(onnx, {X, C, Sn, Pos}, {"X", "COS", "SIN", "POS"});
                } else {
                    checkCpuVsGpu(onnx, {X, C, Sn}, {"X", "COS", "SIN"});
                }
            }
        }
    }

    // Out-of-range position_ids (-1 and seq_len_max) must raise cv::Error::StsOutOfRange.
    {
        auto onnx = buildRotaryOnnx({B, H, S, D}, {Smax, D / 2}, true, {B, S}, 0, 0, 0);
        Mat X(MatShape{B, H, S, D}, CV_32F), C(MatShape{Smax, D / 2}, CV_32F), Sn(MatShape{Smax, D / 2}, CV_32F);
        Mat Pos(MatShape{B, S}, CV_64S, Scalar(0));
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(C, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(Sn, RNG::UNIFORM, -1.f, 1.f);

        for (int64_t badPos : {int64_t(-1), int64_t(Smax)}) {
            Mat badPosMat = Pos.clone();
            badPosMat.at<int64_t>(1, 3) = badPos;
            for (Target target : targets) {
                Net gpu = readNetFromONNX(onnx);
                gpu.setPreferableBackend(DNN_BACKEND_CUDA);
                gpu.setPreferableTarget(target);
                gpu.setInput(X, "X"); gpu.setInput(C, "COS"); gpu.setInput(Sn, "SIN"); gpu.setInput(badPosMat, "POS");
                bool caughtOutOfRange = false;
                try {
                    gpu.forward();
                } catch (const cv::Exception& e) {
                    EXPECT_EQ(e.code, cv::Error::StsOutOfRange);
                    caughtOutOfRange = true;
                }
                EXPECT_TRUE(caughtOutOfRange);
            }
        }
    }
}
#endif

}} // namespace
