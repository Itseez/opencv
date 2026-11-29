// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <cstring>

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
static void pbVarint(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTag(std::vector<uchar>& out, int field, int wt) { pbVarint(out, (uint64_t(field) << 3) | wt); }
static void pbBytes(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTag(out, field, 2); pbVarint(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStr(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTag(out, field, 2); pbVarint(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64(std::vector<uchar>& out, int field, int64_t v) { pbTag(out, field, 0); pbVarint(out, static_cast<uint64_t>(v)); }
static void pbFloat(std::vector<uchar>& out, int field, float v)
{
    pbTag(out, field, 5); uchar raw[4]; std::memcpy(raw, &v, 4); out.insert(out.end(), raw, raw + 4);
}
static std::vector<uchar> pbTensor(const std::string& name, const std::vector<int64_t>& dims, const Mat& m)
{
    std::vector<uchar> b;
    for (int64_t d : dims) pbInt64(b, 1, d);
    pbInt64(b, 2, 1); pbStr(b, 8, name);
    Mat c = m.isContinuous() ? m : m.clone();
    std::vector<uchar> raw(c.data, c.data + c.total() * c.elemSize());
    pbBytes(b, 9, raw);
    return b;
}
static std::vector<uchar> pbValueInfo(const std::string& name, const std::vector<int64_t>& dims)
{
    std::vector<uchar> shapePb;
    for (int64_t d : dims) { std::vector<uchar> dimPb; pbInt64(dimPb, 1, d); pbBytes(shapePb, 1, dimPb); }
    std::vector<uchar> tensorT, typeP, vi;
    pbInt64(tensorT, 1, 1); pbBytes(tensorT, 2, shapePb);
    pbBytes(typeP, 1, tensorT);
    pbStr(vi, 1, name); pbBytes(vi, 2, typeP);
    return vi;
}
static std::vector<uchar> buildRmsNormOnnx(const std::string& op, const std::string& domain,
                                           const std::vector<int64_t>& xShape,
                                           const std::vector<int64_t>& sShape,
                                           const Mat& scale, int64_t axis, float eps)
{
    std::vector<uchar> aAxis, aEps, n, g, m, op1;
    pbStr(aAxis, 1, "axis"); pbInt64(aAxis, 3, axis); pbInt64(aAxis, 20, 2);
    pbStr(aEps, 1, "epsilon"); pbFloat(aEps, 2, eps); pbInt64(aEps, 20, 1);
    pbStr(n, 1, "X"); pbStr(n, 1, "S"); pbStr(n, 2, "Y");
    pbStr(n, 3, "rms0"); pbStr(n, 4, op);
    pbBytes(n, 5, aAxis); pbBytes(n, 5, aEps);
    if (!domain.empty()) pbStr(n, 7, domain);
    pbBytes(g, 1, n); pbStr(g, 2, "rms_graph");
    pbBytes(g, 5, pbTensor("S", sShape, scale));
    pbBytes(g, 11, pbValueInfo("X", xShape));
    pbBytes(g, 12, pbValueInfo("Y", xShape));
    pbInt64(m, 1, 10); pbStr(m, 2, "test"); pbBytes(m, 7, g);
    pbStr(op1, 1, ""); pbInt64(op1, 2, 23); pbBytes(m, 8, op1);
    if (!domain.empty()) {
        std::vector<uchar> op2;
        pbStr(op2, 1, domain); pbInt64(op2, 2, 1); pbBytes(m, 8, op2);
    }
    return m;
}

TEST(Layer_RMSNormCUDA, AccuracyAllPathsAndSimplified)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    // Covers norm_size=1, reg-cached vectorized MAX_VECS=1 (768), scalar unaligned (771),
    // FP32 MAX_VECS=4 / FP16 MAX_VECS=1 (2048), FP32 MAX_VECS=4 / FP16 MAX_VECS=2 (4096),
    // and 2-pass streaming >4096 (5120).
    for (int C : {1, 768, 771, 2048, 4096, 5120}) {
        SCOPED_TRACE(testing::Message() << "RMSNormalization C=" << C);
        Mat X(MatShape{2, 8, C}, CV_32F), S(MatShape{C}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);

        auto onnx = buildRmsNormOnnx("RMSNormalization", "", {2, 8, C}, {C}, S, -1, 1e-5f);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X");
        Mat ref = cpu.forward().clone();

        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 2e-3, 1e-2);
            else normAssert(ref, out, "", 1e-4, 5e-4);
        }
    }

    // Grid-stride multi-row execution (loops = 66000 > 65535 gridDim.x cap).
    {
        Mat X(MatShape{66000, 16}, CV_32F), S(MatShape{16}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        auto onnx = buildRmsNormOnnx("RMSNormalization", "", {66000, 16}, {16}, S, -1, 1e-5f);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X");
        Mat ref = cpu.forward().clone();
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 2e-3, 1e-2);
            else normAssert(ref, out, "", 1e-4, 5e-4);
        }
    }

    // Non-last axis (axis=1 on 3D [2, 8, 128]) and com.microsoft::SimplifiedLayerNormalization.
    {
        Mat X(MatShape{2, 8, 128}, CV_32F), S(MatShape{8, 128}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        auto onnx = buildRmsNormOnnx("RMSNormalization", "", {2, 8, 128}, {8, 128}, S, 1, 1e-5f);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X");
        Mat ref = cpu.forward().clone();
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 2e-3, 1e-2);
            else normAssert(ref, out, "", 1e-4, 5e-4);
        }
    }
    {
        Mat X(MatShape{2, 8, 768}, CV_32F), S(MatShape{768}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        auto onnx = buildRmsNormOnnx("SimplifiedLayerNormalization", "com.microsoft", {2, 8, 768}, {768}, S, -1, 1e-5f);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X");
        Mat ref = cpu.forward().clone();
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(X, "X");
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 2e-3, 1e-2);
            else normAssert(ref, out, "", 1e-4, 5e-4);
        }
    }
}
#endif

}} // namespace
