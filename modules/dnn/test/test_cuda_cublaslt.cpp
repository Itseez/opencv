// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <cstring>

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
static void pbVarintLt(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagLt(std::vector<uchar>& out, int field, int wt) { pbVarintLt(out, (uint64_t(field) << 3) | wt); }
static void pbBytesLt(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagLt(out, field, 2); pbVarintLt(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrLt(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagLt(out, field, 2); pbVarintLt(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64Lt(std::vector<uchar>& out, int field, int64_t v) { pbTagLt(out, field, 0); pbVarintLt(out, static_cast<uint64_t>(v)); }
static void pbFloatLt(std::vector<uchar>& out, int field, float v)
{
    pbTagLt(out, field, 5); uchar raw[4]; std::memcpy(raw, &v, 4); out.insert(out.end(), raw, raw + 4);
}
static std::vector<uchar> pbTensorLt(const std::string& name, const std::vector<int64_t>& dims, const Mat& m)
{
    std::vector<uchar> b;
    for (int64_t d : dims) pbInt64Lt(b, 1, d);
    pbInt64Lt(b, 2, 1); pbStrLt(b, 8, name);
    Mat c = m.isContinuous() ? m : m.clone();
    std::vector<uchar> raw(c.data, c.data + c.total() * c.elemSize());
    pbBytesLt(b, 9, raw);
    return b;
}
static std::vector<uchar> pbValueInfoLt(const std::string& name, const std::vector<int64_t>& dims)
{
    std::vector<uchar> sp;
    for (int64_t d : dims) { std::vector<uchar> dp; pbInt64Lt(dp, 1, d); pbBytesLt(sp, 1, dp); }
    std::vector<uchar> tt, tp, vi;
    pbInt64Lt(tt, 1, 1); pbBytesLt(tt, 2, sp); pbBytesLt(tp, 1, tt);
    pbStrLt(vi, 1, name); pbBytesLt(vi, 2, tp);
    return vi;
}
static std::vector<uchar> makeNodeLt(const std::string& op, const std::vector<std::string>& ins,
                                     const std::vector<std::string>& outs,
                                     const std::vector<std::vector<uchar>>& attrs, const std::string& nm)
{
    std::vector<uchar> n;
    for (const auto& i : ins) pbStrLt(n, 1, i);
    for (const auto& o : outs) pbStrLt(n, 2, o);
    pbStrLt(n, 3, nm); pbStrLt(n, 4, op);
    for (const auto& a : attrs) pbBytesLt(n, 5, a);
    return n;
}
static std::vector<uchar> makeModelLt(const std::vector<uchar>& g, int64_t opset)
{
    std::vector<uchar> m, op;
    pbInt64Lt(m, 1, 8); pbStrLt(m, 2, "test"); pbBytesLt(m, 7, g);
    pbStrLt(op, 1, ""); pbInt64Lt(op, 2, opset); pbBytesLt(m, 8, op);
    return m;
}

TEST(Layer_CublasLtCUDA, GemmBiasReluAndGeluEpilogueFusion)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto checkOnnx = [&](const std::vector<uchar>& onnx, const Mat& X) {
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
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", 1e-3, 3e-3);
            else normAssert(ref, out, "", 2e-4, 1e-3);
        }
    };

    const int M = 64, K = 64, N = 128;
    Mat W(MatShape{K, N}, CV_32F), B(MatShape{N}, CV_32F), X(MatShape{M, K}, CV_32F);
    theRNG().fill(W, RNG::UNIFORM, -0.2f, 0.2f);
    theRNG().fill(B, RNG::UNIFORM, -0.2f, 0.2f);
    theRNG().fill(X, RNG::UNIFORM, -1.f, 1.f);
    auto wPb = pbTensorLt("W", {K, N}, W);
    auto bPb = pbTensorLt("B", {N}, B);

    std::vector<uchar> attrApproxTanh, attrApproxNone, attrTransB, attrLeaky;
    pbStrLt(attrApproxTanh, 1, "approximate"); pbStrLt(attrApproxTanh, 4, "tanh"); pbInt64Lt(attrApproxTanh, 20, 3);
    pbStrLt(attrApproxNone, 1, "approximate"); pbStrLt(attrApproxNone, 4, "none"); pbInt64Lt(attrApproxNone, 20, 3);
    pbStrLt(attrTransB, 1, "transB"); pbInt64Lt(attrTransB, 3, 1); pbInt64Lt(attrTransB, 20, 2);
    pbStrLt(attrLeaky, 1, "alpha"); pbFloatLt(attrLeaky, 2, 0.1f); pbInt64Lt(attrLeaky, 20, 1);

    // 1. Gemm + Bias (CUBLASLT_EPILOGUE_BIAS)
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"Y"}, {}, "g0"));
        pbStrLt(g, 2, "gemm_bias"); pbBytesLt(g, 5, wPb); pbBytesLt(g, 5, bPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 13), X);
    }

    // 2. Gemm + Bias + ReLU (CUBLASLT_EPILOGUE_RELU_BIAS)
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Relu", {"G"}, {"Y"}, {}, "r0"));
        pbStrLt(g, 2, "gemm_relu_bias"); pbBytesLt(g, 5, wPb); pbBytesLt(g, 5, bPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 13), X);
    }

    // 3. Gemm + ReLU without bias (CUBLASLT_EPILOGUE_RELU)
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Relu", {"G"}, {"Y"}, {}, "r0"));
        pbStrLt(g, 2, "gemm_relu"); pbBytesLt(g, 5, wPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 13), X);
    }

    // 4. Gemm + Bias + Gelu(tanh) (CUBLASLT_EPILOGUE_GELU_BIAS) + dynamic batch size rebuild
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Gelu", {"G"}, {"Y"}, {attrApproxTanh}, "ge0"));
        pbStrLt(g, 2, "gemm_gelu_bias"); pbBytesLt(g, 5, wPb); pbBytesLt(g, 5, bPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        auto onnx = makeModelLt(g, 20);
        checkOnnx(onnx, X);

        // Dynamic batch change (M=64 -> M=19) on the same Net exercises runtime plan rebuild / fallback.
        Mat X2(MatShape{19, K}, CV_32F);
        theRNG().fill(X2, RNG::UNIFORM, -1.f, 1.f);
        Net cpu = readNetFromONNX(onnx);
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV); cpu.setPreferableTarget(DNN_TARGET_CPU);
        cpu.setInput(X, "X"); cpu.forward();
        cpu.setInput(X2, "X"); Mat ref2 = cpu.forward().clone();
        for (Target target : targets) {
            Net gpu = readNetFromONNX(onnx);
            gpu.setPreferableBackend(DNN_BACKEND_CUDA); gpu.setPreferableTarget(target);
            gpu.setInput(X, "X"); gpu.forward();
            gpu.setInput(X2, "X"); Mat out2 = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out2));
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref2, out2, "dyn_batch", 1e-3, 3e-3);
            else normAssert(ref2, out2, "dyn_batch", 2e-4, 1e-3);
        }
    }

    // 5. Gemm + Gelu(tanh) without bias (CUBLASLT_EPILOGUE_GELU)
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Gelu", {"G"}, {"Y"}, {attrApproxTanh}, "ge0"));
        pbStrLt(g, 2, "gemm_gelu"); pbBytesLt(g, 5, wPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 20), X);
    }

    // 6. Unaligned/odd dimensions (M=1, K=35, N=67) + transB=1
    {
        const int uM = 1, uK = 35, uN = 67;
        Mat uW(MatShape{uN, uK}, CV_32F), uB(MatShape{uN}, CV_32F), uX(MatShape{uM, uK}, CV_32F);
        theRNG().fill(uW, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(uB, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(uX, RNG::UNIFORM, -1.f, 1.f);
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"G"}, {attrTransB}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Gelu", {"G"}, {"Y"}, {attrApproxTanh}, "ge0"));
        pbStrLt(g, 2, "gemm_odd_transb");
        pbBytesLt(g, 5, pbTensorLt("W", {uN, uK}, uW));
        pbBytesLt(g, 5, pbTensorLt("B", {uN}, uB));
        pbBytesLt(g, 11, pbValueInfoLt("X", {uM, uK}));
        pbBytesLt(g, 12, pbValueInfoLt("Y", {uM, uN}));
        checkOnnx(makeModelLt(g, 20), uX);
    }

    // 7. Non-absorbable activations: LeakyRelu (slope != 0) and exact Gelu(approximate="none")
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("LeakyRelu", {"G"}, {"Y"}, {attrLeaky}, "lr0"));
        pbStrLt(g, 2, "gemm_leaky"); pbBytesLt(g, 5, wPb); pbBytesLt(g, 5, bPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 13), X);
    }
    {
        std::vector<uchar> g;
        pbBytesLt(g, 1, makeNodeLt("Gemm", {"X", "W", "B"}, {"G"}, {}, "g0"));
        pbBytesLt(g, 1, makeNodeLt("Gelu", {"G"}, {"Y"}, {attrApproxNone}, "ge_exact"));
        pbStrLt(g, 2, "gemm_gelu_exact"); pbBytesLt(g, 5, wPb); pbBytesLt(g, 5, bPb);
        pbBytesLt(g, 11, pbValueInfoLt("X", {M, K})); pbBytesLt(g, 12, pbValueInfoLt("Y", {M, N}));
        checkOnnx(makeModelLt(g, 20), X);
    }
}
#endif

}} // namespace
