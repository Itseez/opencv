// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_CUDA

TEST(Layer_VectorizedCUDA, PermuteSliceBroadcastAddAndBias1D)
{
    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (targets.empty())
        throw SkipTestException("CUDA DNN backend not available");

    auto checkNet = [&](const std::function<Net()>& buildNet,
                        const std::vector<Mat>& ins,
                        const std::vector<std::string>& names,
                        double l1_32, double linf_32, double l1_16, double linf_16) {
        Net cpu = buildNet();
        cpu.setPreferableBackend(DNN_BACKEND_OPENCV);
        cpu.setPreferableTarget(DNN_TARGET_CPU);
        for (size_t i = 0; i < ins.size(); ++i)
            cpu.setInput(ins[i], names[i]);
        Mat ref = cpu.forward().clone();

        for (Target target : targets) {
            Net gpu = buildNet();
            gpu.setPreferableBackend(DNN_BACKEND_CUDA);
            gpu.setPreferableTarget(target);
            for (size_t i = 0; i < ins.size(); ++i)
                gpu.setInput(ins[i], names[i]);
            Mat out = gpu.forward().clone();
            ASSERT_TRUE(cv::checkRange(out));
            if (target == DNN_TARGET_CUDA_FP16)
                normAssert(ref, out, "", l1_16, linf_16);
            else
                normAssert(ref, out, "", l1_32, linf_32);
        }
    };

    // 1. 4D Permute: aligned last-axis (permute_vec_last) and odd last-axis (permute)
    for (const MatShape& shp : std::vector<MatShape>{MatShape{2, 32, 4, 64}, MatShape{2, 13, 3, 7}}) {
        Mat X(shp, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkNet([]() {
            Net net;
            int order[] = {0, 2, 1, 3};
            LayerParams lp;
            lp.type = "Permute";
            lp.name = "perm4";
            lp.set("order", DictValue::arrayInt<int*>(order, 4));
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X}, {""}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 2. 2D and batched 3D Permute -> unified 32x32 shared-memory tiled transpose (non-multiples of 32)
    {
        Mat X2(MatShape{65, 37}, CV_32F);
        theRNG().fill(X2, RNG::UNIFORM, -2.f, 2.f);
        checkNet([]() {
            Net net;
            int order[] = {1, 0};
            LayerParams lp;
            lp.type = "Permute";
            lp.name = "perm2";
            lp.set("order", DictValue::arrayInt<int*>(order, 2));
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X2}, {""}, 1e-6, 1e-6, 2e-3, 3e-3);

        Mat X3(MatShape{12, 65, 37}, CV_32F);
        theRNG().fill(X3, RNG::UNIFORM, -2.f, 2.f);
        checkNet([]() {
            Net net;
            int order[] = {0, 2, 1};
            LayerParams lp;
            lp.type = "Permute";
            lp.name = "perm3";
            lp.set("order", DictValue::arrayInt<int*>(order, 3));
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X3}, {""}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 3. 3D Slice: aligned step=1 (slice_vec_fast), unaligned step=1 (slice), strided step=2 (slice_strided)
    struct SliceCase { int s2, e2, step; };
    for (const auto& sc : std::vector<SliceCase>{{8, 72, 1}, {3, 68, 1}, {8, 72, 2}}) {
        Mat X(MatShape{4, 24, 96}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkNet([sc]() {
            Net net;
            int begin[] = {1, 4, sc.s2};
            int end[] = {3, 20, sc.e2};
            int steps[] = {1, 1, sc.step};
            LayerParams lp;
            lp.type = "Slice";
            lp.name = "sl0";
            lp.set("begin", DictValue::arrayInt<int*>(begin, 3));
            lp.set("end", DictValue::arrayInt<int*>(end, 3));
            if (sc.step != 1)
                lp.set("steps", DictValue::arrayInt<int*>(steps, 3));
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X}, {""}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 4. Broadcast Add 3D: (!xb && !yb), (!xb && yb), (xb && !yb), and unaligned last axis
    struct AddCase { MatShape a, b; };
    const std::vector<AddCase> addCases = {
        {MatShape{2, 17, 64}, MatShape{1, 1, 64}},
        {MatShape{2, 17, 64}, MatShape{2, 17, 1}},
        {MatShape{2, 17, 1},  MatShape{2, 17, 64}},
        {MatShape{2, 17, 63}, MatShape{1, 1, 63}},
    };
    for (const auto& ac : addCases) {
        Mat X(ac.a, CV_32F), BV(ac.b, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(BV, RNG::UNIFORM, -1.f, 1.f);
        checkNet([]() {
            Net net;
            LayerParams lp;
            lp.type = "NaryEltwise";
            lp.name = "add0";
            lp.set("operation", "sum");
            int id = net.addLayerToPrev(lp.name, lp.type, lp);
            net.connect(0, 1, id, 1);
            net.setInputsNames({"X", "B"});
            return net;
        }, {X, BV}, {"X", "B"}, 1e-6, 1e-6, 2e-3, 3e-3);
    }

    // 5. InnerProduct with 1D bias across channel widths covering inner1 (V16, 4, 2, 1) and small-C fallback
    for (int N : {256, 132, 66, 35, 12}) {
        const int M = 16, K = 32;
        Mat W(MatShape{N, K}, CV_32F), B(MatShape{1, N}, CV_32F), X(MatShape{M, K}, CV_32F);
        theRNG().fill(W, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(B, RNG::UNIFORM, -0.5f, 0.5f);
        theRNG().fill(X, RNG::UNIFORM, -1.f, 1.f);
        checkNet([N, W, B]() {
            Net net;
            LayerParams lp;
            lp.type = "InnerProduct";
            lp.name = "fc0";
            lp.set("num_output", N);
            lp.set("bias_term", true);
            lp.blobs = {W.clone(), B.clone()};
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X}, {""}, 2e-4, 1e-3, 2e-3, 5e-3);
    }

    // 6. Scale (scale-only, bias-only, and scale+bias) for inner_size == 1 (V16/4/2/1 + small-C) and inner_size > 1
    for (const MatShape& shp : std::vector<MatShape>{MatShape{4, 256}, MatShape{4, 132}, MatShape{4, 66}, MatShape{4, 35}, MatShape{4, 12}, MatShape{2, 32, 8, 8}}) {
        const int C = shp[1];
        Mat X(shp, CV_32F), W(MatShape{C}, CV_32F), B(MatShape{C}, CV_32F);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        theRNG().fill(W, RNG::UNIFORM, 0.5f, 1.5f);
        theRNG().fill(B, RNG::UNIFORM, -0.5f, 0.5f);

        for (int mode = 0; mode < 3; ++mode) {
            checkNet([mode, W, B]() {
                Net net;
                LayerParams lp;
                lp.type = "Scale";
                lp.name = "sc0";
                lp.set("axis", 1);
                if (mode == 0) {
                    lp.set("bias_term", false);
                    lp.blobs = {W.clone()};
                } else if (mode == 1) {
                    lp.set("bias_term", true);
                    lp.blobs = {B.clone()};
                } else {
                    lp.set("bias_term", true);
                    lp.blobs = {W.clone(), B.clone()};
                }
                net.addLayerToPrev(lp.name, lp.type, lp);
                return net;
            }, {X}, {""}, 1e-5, 5e-5, 3e-3, 1e-2);
        }
    }

    // 7. BatchNorm (exercises scaleN_with_biasN with inner_size == 1 and inner_size > 1)
    for (const MatShape& bnShp : std::vector<MatShape>{MatShape{4, 256}, MatShape{2, 32, 8, 8}}) {
        const int C = bnShp[1];
        Mat Mean(MatShape{C}, CV_32F), Var(MatShape{C}, CV_32F), S(MatShape{C}, CV_32F), B(MatShape{C}, CV_32F);
        Mat X(bnShp, CV_32F);
        theRNG().fill(Mean, RNG::UNIFORM, -0.2f, 0.2f);
        theRNG().fill(Var, RNG::UNIFORM, 0.5f, 2.0f);
        theRNG().fill(S, RNG::UNIFORM, 0.5f, 1.5f);
        theRNG().fill(B, RNG::UNIFORM, -0.5f, 0.5f);
        theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
        checkNet([Mean, Var, S, B]() {
            Net net;
            LayerParams lp;
            lp.type = "BatchNorm";
            lp.name = "bn0";
            lp.set("has_weight", true);
            lp.set("has_bias", true);
            lp.blobs = {Mean.clone(), Var.clone(), S.clone(), B.clone()};
            net.addLayerToPrev(lp.name, lp.type, lp);
            return net;
        }, {X}, {""}, 1e-4, 5e-4, 3e-3, 1e-2);
    }
}
#endif

}} // namespace
