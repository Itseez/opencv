// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <cstring>

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
static void pbVarintV(std::vector<uchar>& out, uint64_t v)
{
    do {
        uchar b = static_cast<uchar>(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        out.push_back(b);
    } while (v);
}
static void pbTagV(std::vector<uchar>& out, int field, int wt) { pbVarintV(out, (uint64_t(field) << 3) | wt); }
static void pbBytesV(std::vector<uchar>& out, int field, const std::vector<uchar>& data)
{
    pbTagV(out, field, 2); pbVarintV(out, data.size()); out.insert(out.end(), data.begin(), data.end());
}
static void pbStrV(std::vector<uchar>& out, int field, const std::string& s)
{
    pbTagV(out, field, 2); pbVarintV(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
static void pbInt64V(std::vector<uchar>& out, int field, int64_t v) { pbTagV(out, field, 0); pbVarintV(out, static_cast<uint64_t>(v)); }
static std::vector<uchar> pbValueInfoV(const std::string& name, const std::vector<int64_t>& dims)
{
    std::vector<uchar> sp;
    for (int64_t d : dims) { std::vector<uchar> dp; pbInt64V(dp, 1, d); pbBytesV(sp, 1, dp); }
    std::vector<uchar> tt, tp, vi;
    pbInt64V(tt, 1, 1); pbBytesV(tt, 2, sp); pbBytesV(tp, 1, tt);
    pbStrV(vi, 1, name); pbBytesV(vi, 2, tp);
    return vi;
}
static std::vector<uchar> pbTensorI64V(const std::string& name, const std::vector<int64_t>& vals)
{
    std::vector<uchar> b;
    pbInt64V(b, 1, static_cast<int64_t>(vals.size()));
    pbInt64V(b, 2, 7); pbStrV(b, 8, name);
    std::vector<uchar> raw(vals.size() * sizeof(int64_t));
    std::memcpy(raw.data(), vals.data(), raw.size());
    pbBytesV(b, 9, raw);
    return b;
}
static std::vector<uchar> pbTensorF32V(const std::string& name, const std::vector<int64_t>& dims, const Mat& m)
{
    std::vector<uchar> b;
    for (int64_t d : dims) pbInt64V(b, 1, d);
    pbInt64V(b, 2, 1); pbStrV(b, 8, name);
    Mat c = m.isContinuous() ? m : m.clone();
    std::vector<uchar> raw(c.data, c.data + c.total() * c.elemSize());
    pbBytesV(b, 9, raw);
    return b;
}
static std::vector<uchar> makeModelV(const std::vector<uchar>& g, int64_t opset = 13)
{
    std::vector<uchar> m, op;
    pbInt64V(m, 1, 8); pbStrV(m, 2, "test"); pbBytesV(m, 7, g);
    pbStrV(op, 1, ""); pbInt64V(op, 2, opset); pbBytesV(m, 8, op);
    return m;
}

TEST(Layer_VectorizedCUDA, PermuteSliceBroadcastAddAndBias1D)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto makeNode = [](const std::string& op, const std::vector<std::string>& ins,
                       const std::vector<std::string>& outs,
                       const std::vector<std::vector<uchar>>& attrs, const std::string& nm) {
        std::vector<uchar> n;
        for (const auto& i : ins) pbStrV(n, 1, i);
        for (const auto& o : outs) pbStrV(n, 2, o);
        pbStrV(n, 3, nm); pbStrV(n, 4, op);
        for (const auto& a : attrs) pbBytesV(n, 5, a);
        return n;
    };
    auto checkOnnx = [&](const std::vector<uchar>& onnx, const std::vector<Mat>& ins,
                         const std::vector<std::string>& names,
                         double l1_32, double linf_32, double l1_16, double linf_16) {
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
            if (target == DNN_TARGET_CUDA_FP16) normAssert(ref, out, "", l1_16, linf_16);
            else normAssert(ref, out, "", l1_32, linf_32);
        }
    };

    // 1. 4D Transpose: aligned last-axis (permute_vec_last) and odd last-axis (permute_fast)
    {
        std::vector<uchar> aPerm4;
        pbStrV(aPerm4, 1, "perm");
        pbInt64V(aPerm4, 8, 0); pbInt64V(aPerm4, 8, 2); pbInt64V(aPerm4, 8, 1); pbInt64V(aPerm4, 8, 3);
        pbInt64V(aPerm4, 20, 7);
        for (auto shp : std::vector<std::vector<int64_t>>{{2, 32, 4, 64}, {2, 13, 3, 7}}) {
            std::vector<uchar> g;
            pbBytesV(g, 1, makeNode("Transpose", {"X"}, {"Y"}, {aPerm4}, "t4"));
            pbStrV(g, 2, "t4");
            pbBytesV(g, 11, pbValueInfoV("X", shp));
            pbBytesV(g, 12, pbValueInfoV("Y", {shp[0], shp[2], shp[1], shp[3]}));
            Mat X(MatShape{(int)shp[0], (int)shp[1], (int)shp[2], (int)shp[3]}, CV_32F);
            theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
            checkOnnx(makeModelV(g), {X}, {"X"}, 1e-6, 1e-6, 2e-3, 3e-3);
        }
    }

    // 2. 3D batched Transpose (0, 2, 1) -> 32x32 shared-memory tiled kernel (non-multiples of 32)
    {
        std::vector<uchar> aPerm3;
        pbStrV(aPerm3, 1, "perm");
        pbInt64V(aPerm3, 8, 0); pbInt64V(aPerm3, 8, 2); pbInt64V(aPerm3, 8, 1);
        pbInt64V(aPerm3, 20, 7);
        std::vector<uchar> g;
        pbBytesV(g, 1, makeNode("Transpose", {"X"}, {"Y"}, {aPerm3}, "t3"));
        pbStrV(g, 2, "t3");
        pbBytesV(g, 11, pbValueInfoV("X", {12, 65, 37}));
        pbBytesV(g, 12, pbValueInfoV("Y", {12, 37, 65}));
        Mat X(MatShape{12, 65, 37}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkOnnx(makeModelV(g), {X}, {"X"}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 3. 3D Slice: aligned step=1 (slice_vec_fast), unaligned step=1 (slice_fast), strided step=2 (slice_strided_fast)
    struct SliceCase { int64_t s2, e2, step; };
    for (const auto& sc : std::vector<SliceCase>{{8, 72, 1}, {3, 68, 1}, {8, 72, 2}}) {
        std::vector<uchar> g;
        pbBytesV(g, 1, makeNode("Slice", {"X", "st", "en", "ax", "sp"}, {"Y"}, {}, "sl0"));
        pbStrV(g, 2, "sl");
        pbBytesV(g, 5, pbTensorI64V("st", {1, 4, sc.s2}));
        pbBytesV(g, 5, pbTensorI64V("en", {3, 20, sc.e2}));
        pbBytesV(g, 5, pbTensorI64V("ax", {0, 1, 2}));
        pbBytesV(g, 5, pbTensorI64V("sp", {1, 1, sc.step}));
        pbBytesV(g, 11, pbValueInfoV("X", {4, 24, 96}));
        pbBytesV(g, 12, pbValueInfoV("Y", {2, 16, (sc.e2 - sc.s2 + sc.step - 1) / sc.step}));
        Mat X(MatShape{4, 24, 96}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkOnnx(makeModelV(g), {X}, {"X"}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 4. Broadcast Add 3D: (!xb && !yb), (!xb && yb), (xb && !yb), and unaligned last axis (eltwise_op_bcast_fast)
    struct AddCase { std::vector<int64_t> a, b, y; };
    const std::vector<AddCase> addCases = {
        {{2, 17, 64}, {1, 1, 64},  {2, 17, 64}},
        {{2, 17, 64}, {2, 17, 1},  {2, 17, 64}},
        {{2, 17, 1},  {2, 17, 64}, {2, 17, 64}},
        {{2, 17, 63}, {1, 1, 63},  {2, 17, 63}},
    };
    for (const auto& ac : addCases) {
        std::vector<uchar> g;
        pbBytesV(g, 1, makeNode("Add", {"X", "B"}, {"Y"}, {}, "add0"));
        pbStrV(g, 2, "add_bc");
        pbBytesV(g, 11, pbValueInfoV("X", ac.a));
        pbBytesV(g, 11, pbValueInfoV("B", ac.b));
        pbBytesV(g, 12, pbValueInfoV("Y", ac.y));
        Mat X(MatShape{(int)ac.a[0], (int)ac.a[1], (int)ac.a[2]}, CV_32F);
        Mat BV(MatShape{(int)ac.b[0], (int)ac.b[1], (int)ac.b[2]}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(BV, RNG::UNIFORM, -1.f, 1.f);
        checkOnnx(makeModelV(g), {X, BV}, {"X", "B"}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 5. Gemm with 1D bias across channel widths covering biasN_inner1_vec (V16, 4, 2, 1) and small-C fallback
    for (int N : {256, 132, 66, 35, 12}) {
        const int M = 16, K = 32;
        Mat W(MatShape{K, N}, CV_32F), B(MatShape{N}, CV_32F), X(MatShape{M, K}, CV_32F);
        theRNG().fill(W, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(B, RNG::UNIFORM, -0.5f, 0.5f);
        theRNG().fill(X, RNG::UNIFORM, -1.f, 1.f);
        std::vector<uchar> g;
        pbBytesV(g, 1, makeNode("Gemm", {"X", "W", "B"}, {"Y"}, {}, "g0"));
        pbStrV(g, 2, "gemm_bias");
        pbBytesV(g, 5, pbTensorF32V("W", {K, N}, W));
        pbBytesV(g, 5, pbTensorF32V("B", {N}, B));
        pbBytesV(g, 11, pbValueInfoV("X", {M, K}));
        pbBytesV(g, 12, pbValueInfoV("Y", {M, N}));
        checkOnnx(makeModelV(g), {X}, {"X"}, 2e-4, 1e-3, 2e-3, 5e-3);
    }

    // 6. BatchNormalization (exercises scaleN_with_biasN with inner_size == 1 and inner_size > 1)
    for (const auto& bnShp : std::vector<std::vector<int64_t>>{{4, 256}, {2, 32, 8, 8}}) {
        const int C = static_cast<int>(bnShp[1]);
        Mat S(MatShape{C}, CV_32F), B(MatShape{C}, CV_32F), Mean(MatShape{C}, CV_32F), Var(MatShape{C}, CV_32F);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        theRNG().fill(B, RNG::UNIFORM, -0.5f, 0.5f);
        theRNG().fill(Mean, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(Var, RNG::UNIFORM, 0.5f, 2.0f);
        std::vector<uchar> g;
        pbBytesV(g, 1, makeNode("BatchNormalization", {"X", "S", "B", "M", "V"}, {"Y"}, {}, "bn0"));
        pbStrV(g, 2, "bn");
        pbBytesV(g, 5, pbTensorF32V("S", {C}, S));
        pbBytesV(g, 5, pbTensorF32V("B", {C}, B));
        pbBytesV(g, 5, pbTensorF32V("M", {C}, Mean));
        pbBytesV(g, 5, pbTensorF32V("V", {C}, Var));
        pbBytesV(g, 11, pbValueInfoV("X", bnShp));
        pbBytesV(g, 12, pbValueInfoV("Y", bnShp));
        MatShape ms;
        for (int64_t d : bnShp) ms.push_back(static_cast<int>(d));
        Mat X(ms, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkOnnx(makeModelV(g), {X}, {"X"}, 1e-4, 5e-4, 3e-3, 1e-2);
    }
}
#endif

}} // namespace
