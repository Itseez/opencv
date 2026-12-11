// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include "npy_blob.hpp"
#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test { namespace {

static void runGQAModel(const std::string& basename, const std::vector<std::string>& inputNames,
                         std::vector<Mat>& outs)
{
    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/" + basename + ".onnx", true));
    ASSERT_FALSE(net.empty());

    for (size_t i = 0; i < inputNames.size(); ++i)
        net.setInput(blobFromNPY(findDataFile(format("dnn/onnx/data/input_%s_%d.npy", basename.c_str(), (int)i))),
                     inputNames[i]);

    net.forward(outs, std::vector<String>{"output", "present_key", "present_value"});
}

static void checkGQAOutputs(const std::string& basename, const std::vector<Mat>& outs)
{
    ASSERT_EQ(outs.size(), (size_t)3);
    Mat refOutput = blobFromNPY(findDataFile("dnn/onnx/data/output_" + basename + "_0.npy"));
    Mat refPresentKey = blobFromNPY(findDataFile("dnn/onnx/data/output_" + basename + "_1.npy"));
    Mat refPresentValue = blobFromNPY(findDataFile("dnn/onnx/data/output_" + basename + "_2.npy"));

    normAssert(refOutput, outs[0], "output", 1e-4, 1e-3);
    normAssert(refPresentKey, outs[1], "present_key", 1e-4, 1e-3);
    normAssert(refPresentValue, outs[2], "present_value", 1e-4, 1e-3);
}

// cos_cache / sin_cache exist only on a node that sets do_rotary, as in real exports,
// so the non-rotary models stop at total_sequence_length.
static const std::vector<std::string> GQA_INPUT_NAMES = {
    "query", "key", "value", "past_key", "past_value",
    "seqlens_k", "total_sequence_length"
};

static const std::vector<std::string> GQA_ROTARY_INPUT_NAMES = {
    "query", "key", "value", "past_key", "past_value",
    "seqlens_k", "total_sequence_length", "cos_cache", "sin_cache"
};

// (model basename, whether the node sets do_rotary and so carries cos_cache/sin_cache)
typedef std::tuple<std::string, bool> GQAModelParam;
typedef testing::TestWithParam<GQAModelParam> Test_GQA_Model;

TEST_P(Test_GQA_Model, Accuracy)
{
    const std::string basename = std::get<0>(GetParam());
    const bool rotary = std::get<1>(GetParam());
    SCOPED_TRACE(basename);

    std::vector<Mat> outs;
    runGQAModel(basename, rotary ? GQA_ROTARY_INPUT_NAMES : GQA_INPUT_NAMES, outs);
    checkGQAOutputs(basename, outs);
}

// A GroupQueryAttention node must reach exactly one AttentionOnnxAi layer and no layer of
// the old standalone type. Naming that type here is deliberate: if the forked lowering ever
// comes back, this fails instead of passing quietly.
TEST_P(Test_GQA_Model, LowersToOneAttentionLayer)
{
    const std::string basename = std::get<0>(GetParam());
    SCOPED_TRACE(basename);

    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/" + basename + ".onnx", true));
    ASSERT_FALSE(net.empty());

    int unified = 0, forked = 0;
    const std::vector<String> names = net.getLayerNames();
    for (size_t i = 0; i < names.size(); ++i)
    {
        const String type = net.getLayer(net.getLayerId(names[i]))->type;
        if (type == "AttentionOnnxAi")
            unified++;
        else if (type == "GroupQueryAttention")
            forked++;
    }
    EXPECT_EQ(unified, 1);
    EXPECT_EQ(forked, 0);
}

INSTANTIATE_TEST_CASE_P(/**/, Test_GQA_Model, testing::Values(
    GQAModelParam("group_query_attention_causal",        false),  // causal self-attention, no cache
    GQAModelParam("group_query_attention_grouped_heads", false),  // grouped heads map to the right KV head
    GQAModelParam("group_query_attention_past_kv",       false),  // present = past concatenated with new
    GQAModelParam("group_query_attention_local_window",  false),  // sliding window restricts the range
    GQAModelParam("group_query_attention_softcap",       false),  // softcap clamps the scores
    GQAModelParam("group_query_attention_rotary",        true)    // rotary applies to the new token only
));

// ---- guards on the GroupQueryAttention path ----
// Built through LayerParams with the flags the importer sets, so these are the same code
// paths a real export takes without needing a malformed model on disk.

static const int GQA_NUM_HEADS = 4, GQA_KV_NUM_HEADS = 2, GQA_HEAD_SIZE = 8;

static Net makeGQANet()
{
    LayerParams lp;
    lp.type = "AttentionOnnxAi";
    lp.name = "gqa";
    lp.set("q_num_heads", GQA_NUM_HEADS);
    lp.set("kv_num_heads", GQA_KV_NUM_HEADS);
    lp.set("is_causal", true);
    lp.set("has_attn_mask", 0);
    lp.set("has_past", 1);
    lp.set("has_seqlens_k", 1);
    lp.set("has_rotary_cache", 0);

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    for (int i = 0; i < 6; ++i)
        net.connect(0, i, id, i);
    net.setInputsNames(std::vector<String>{"query", "key", "value",
                                           "past_key", "past_value", "seqlens_k"});
    return net;
}

// The fed blob shapes, not any declared shape, are what the layer infers from, so a
// malformed case has to be malformed here.
static void feedGQANet(Net& net, int S, int keyS, int pastLen, int pastHeads, int pastD,
                       int seqlens)
{
    const int B = 1, D = GQA_HEAD_SIZE;
    net.setInput(Mat(std::vector<int>{B, S, GQA_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "query");
    net.setInput(Mat(std::vector<int>{B, keyS, GQA_KV_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "key");
    net.setInput(Mat(std::vector<int>{B, keyS, GQA_KV_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "value");
    net.setInput(Mat(std::vector<int>{B, pastHeads, pastLen, pastD}, CV_32F, Scalar(0.1f)), "past_key");
    net.setInput(Mat(std::vector<int>{B, pastHeads, pastLen, pastD}, CV_32F, Scalar(0.1f)), "past_value");
    net.setInput(Mat(std::vector<int>{B}, CV_32S, Scalar(seqlens)), "seqlens_k");
}

// Control: an over-strict guard would fail here rather than in the rejection tests below.
TEST(GroupQueryAttentionLayer, Guard_AcceptsWellFormedNode)
{
    Net net = makeGQANet();
    feedGQANet(net, /*S*/4, /*keyS*/4, /*pastLen*/2, /*pastHeads*/GQA_KV_NUM_HEADS,
               /*pastD*/GQA_HEAD_SIZE, /*seqlens*/5);
    EXPECT_NO_THROW(net.forward());
}

// A shorter key is an out-of-bounds read, not just a wrong answer: the shared-buffer write
// and the rotary pass both step through key/value a query length at a time.
TEST(GroupQueryAttentionLayer, Guard_RejectsKeyShorterThanQuery)
{
    Net net = makeGQANet();
    feedGQANet(net, /*S*/4, /*keyS*/2, /*pastLen*/2, /*pastHeads*/GQA_KV_NUM_HEADS,
               /*pastD*/GQA_HEAD_SIZE, /*seqlens*/5);
    EXPECT_ANY_THROW(net.forward());
}

TEST(GroupQueryAttentionLayer, Guard_RejectsWrongPastHeadCount)
{
    Net net = makeGQANet();
    feedGQANet(net, /*S*/4, /*keyS*/4, /*pastLen*/2, /*pastHeads*/GQA_KV_NUM_HEADS + 1,
               /*pastD*/GQA_HEAD_SIZE, /*seqlens*/5);
    EXPECT_ANY_THROW(net.forward());
}

TEST(GroupQueryAttentionLayer, Guard_RejectsWrongPastHeadSize)
{
    Net net = makeGQANet();
    feedGQANet(net, /*S*/4, /*keyS*/4, /*pastLen*/2, /*pastHeads*/GQA_KV_NUM_HEADS,
               /*pastD*/GQA_HEAD_SIZE * 2, /*seqlens*/5);
    EXPECT_ANY_THROW(net.forward());
}

TEST(GroupQueryAttentionLayer, Guard_RejectsSeqlensSmallerThanQuery)
{
    Net net = makeGQANet();
    feedGQANet(net, /*S*/4, /*keyS*/4, /*pastLen*/2, /*pastHeads*/GQA_KV_NUM_HEADS,
               /*pastD*/GQA_HEAD_SIZE, /*seqlens*/1);
    EXPECT_ANY_THROW(net.forward());
}

// ---- guard on the shared attn_mask broadcast check (AttentionOnnxAi::getMemoryShapes) ----
// Same pattern as the GQA guards above: this check is shared by every AttentionOnnxAi caller
// (ONNX Attention, GroupQueryAttention, MultiHeadAttention), so it's tested directly rather
// than only through one importer's models.

static const int ATTN_NUM_HEADS = 2, ATTN_HEAD_SIZE = 8;

static Net makeMaskedAttentionNet()
{
    LayerParams lp;
    lp.type = "AttentionOnnxAi";
    lp.name = "attn";
    lp.set("q_num_heads", ATTN_NUM_HEADS);
    lp.set("kv_num_heads", ATTN_NUM_HEADS);
    lp.set("has_attn_mask", 1);
    lp.set("has_past", 0);

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    for (int i = 0; i < 4; ++i)
        net.connect(0, i, id, i);
    net.setInputsNames(std::vector<String>{"query", "key", "value", "attn_mask"});
    return net;
}

static void feedMaskedAttentionNet(Net& net, int S, const std::vector<int>& maskShape)
{
    const int B = 1, D = ATTN_HEAD_SIZE;
    net.setInput(Mat(std::vector<int>{B, S, ATTN_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "query");
    net.setInput(Mat(std::vector<int>{B, S, ATTN_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "key");
    net.setInput(Mat(std::vector<int>{B, S, ATTN_NUM_HEADS * D}, CV_32F, Scalar(0.1f)), "value");
    net.setInput(Mat(maskShape, CV_32F, Scalar(0.f)), "attn_mask");
}

// Control: an over-strict guard would fail here rather than in the rejection test below.
TEST(AttentionOnnxAiLayer, Guard_AcceptsBroadcastableMask)
{
    const int S = 4, B = 1;
    Net net = makeMaskedAttentionNet();
    feedMaskedAttentionNet(net, S, {B, 1, 1, S});
    EXPECT_NO_THROW(net.forward());
}

// A last dim that's neither 1 nor total_kv_seq is a legal-but-unsupported ONNX form (a
// last dim shorter than total_kv_seq, meant to be -inf padded) - see attention_onnxai_layer.cpp.
TEST(AttentionOnnxAiLayer, Guard_RejectsNonBroadcastableMask)
{
    const int S = 4, B = 1;
    Net net = makeMaskedAttentionNet();
    feedMaskedAttentionNet(net, S, {B, 1, 1, S - 1});
    EXPECT_ANY_THROW(net.forward());
}

static Net makeNonpadAttentionNet(int qHeads, int kvHeads, bool hasMask, bool isCausal,
                                    bool withPast = false, int presentOutIdx = -1,
                                    int hasPresent = -1, int qkMatmulMode = 0)
{
    LayerParams lp;
    lp.type = "AttentionOnnxAi";
    lp.name = "attn_nonpad";
    lp.set("q_num_heads", qHeads);
    lp.set("kv_num_heads", kvHeads);
    lp.set("has_attn_mask", hasMask ? 1 : 0);
    lp.set("has_past", withPast ? 1 : 0);
    if (hasPresent >= 0)
        lp.set("has_present", hasPresent);
    if (qkMatmulMode > 0)
        lp.set("qk_matmul_output_mode", qkMatmulMode);
    lp.set("has_nonpad_kv_seqlen", 1);
    if (isCausal)
        lp.set("is_causal", true);

    std::vector<String> names{"query", "key", "value"};
    if (hasMask) names.push_back("attn_mask");
    if (withPast) { names.push_back("past_key"); names.push_back("past_value"); }
    names.push_back("nonpad_kv_seqlen");

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    for (size_t i = 0; i < names.size(); ++i)
        net.connect(0, (int)i, id, (int)i);
    if (presentOutIdx >= 0)
    {
        for (int p = 0; p <= presentOutIdx; ++p)
        {
            LayerParams sinkLp;
            sinkLp.type = "Identity";
            sinkLp.name = cv::format("present_sink_%d", p);
            int sid = net.addLayer(sinkLp.name, sinkLp.type, sinkLp);
            net.connect(id, p, sid, 0);
        }
    }
    net.setInputsNames(names);
    return net;
}

TEST(AttentionOnnxAiLayer, Guard_AcceptsShortMaskAndMasksPaddedKV)
{
    // Float short mask, zero nonpad_kv_seqlen, and bottom-right causal alignment.
    {
        const int B = 2, nh = 2, Sq = 4, Skv = 6, maskKv = 4, D = 8;
        Mat Q(std::vector<int>{B, nh, Sq, D}, CV_32F);
        Mat K(std::vector<int>{B, nh, Skv, D}, CV_32F);
        Mat V(std::vector<int>{B, nh, Skv, D}, CV_32F);
        Mat mask(std::vector<int>{B, nh, Sq, maskKv}, CV_32F);
        theRNG().fill(Q, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(K, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(V, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(mask, RNG::UNIFORM, -2.f, 0.f);

        // Poison padded KV positions; nonpad_kv_seqlen must ignore them completely.
        K(std::vector<Range>{Range(0, 1), Range::all(), Range(3, Skv), Range::all()}).setTo(Scalar(1e4f));
        V(std::vector<Range>{Range(0, 1), Range::all(), Range(3, Skv), Range::all()}).setTo(Scalar(1e4f));
        K(std::vector<Range>{Range(1, 2), Range::all(), Range(4, Skv), Range::all()}).setTo(Scalar(1e4f));
        V(std::vector<Range>{Range(1, 2), Range::all(), Range(4, Skv), Range::all()}).setTo(Scalar(1e4f));

        Mat nonpad(std::vector<int>{B}, CV_64S);
        nonpad.ptr<int64_t>()[0] = 3;
        nonpad.ptr<int64_t>()[1] = 4;

        Net net = makeNonpadAttentionNet(nh, nh, /*hasMask=*/true, /*isCausal=*/false);
        net.setInput(Q, "query");
        net.setInput(K, "key");
        net.setInput(V, "value");
        net.setInput(mask, "attn_mask");
        net.setInput(nonpad, "nonpad_kv_seqlen");
        Mat out = net.forward().clone();

        for (int b = 0; b < B; ++b)
        {
            const int vlen = (int)nonpad.at<int64_t>(b);
            Net rnet = makeMaskedAttentionNet();
            rnet.setInput(Q.rowRange(b, b + 1).clone(), "query");
            rnet.setInput(K(std::vector<Range>{Range(b, b + 1), Range::all(), Range(0, vlen), Range::all()}).clone(), "key");
            rnet.setInput(V(std::vector<Range>{Range(b, b + 1), Range::all(), Range(0, vlen), Range::all()}).clone(), "value");
            rnet.setInput(mask(std::vector<Range>{Range(b, b + 1), Range::all(), Range::all(), Range(0, vlen)}).clone(), "attn_mask");
            Mat refOut = rnet.forward();
            normAssert(refOut, out.rowRange(b, b + 1), format("batch_%d", b).c_str(), 1e-5, 1e-5);
        }

        // Zero nonpad_kv_seqlen in batch 0 and causal alignment when nonpad < Sq.
        Mat nonpadZeroCausal(std::vector<int>{B}, CV_64S);
        nonpadZeroCausal.ptr<int64_t>()[0] = 0;
        nonpadZeroCausal.ptr<int64_t>()[1] = 3;
        Net causalNet = makeNonpadAttentionNet(nh, nh, /*hasMask=*/false, /*isCausal=*/true);
        causalNet.setInput(Q, "query");
        causalNet.setInput(K, "key");
        causalNet.setInput(V, "value");
        causalNet.setInput(nonpadZeroCausal, "nonpad_kv_seqlen");
        Mat causalOut = causalNet.forward();
        normAssert(Mat(std::vector<int>{1, nh, Sq, D}, CV_32F, Scalar(0.f)), causalOut.rowRange(0, 1), "zero_nonpad", 0, 0);

        const int causalLen = (int)nonpadZeroCausal.ptr<int64_t>()[1];
        Mat brMask(std::vector<int>{1, 1, Sq, causalLen}, CV_32F, Scalar(-std::numeric_limits<float>::infinity()));
        for (int i = 0; i < Sq; ++i)
            for (int j = 0; j < causalLen && j <= i + causalLen - Sq; ++j)
                brMask.ptr<float>(0, 0, i)[j] = 0.f;
        Net crnet = makeMaskedAttentionNet();
        crnet.setInput(Q.rowRange(1, 2).clone(), "query");
        crnet.setInput(K(std::vector<Range>{Range(1, 2), Range::all(), Range(0, causalLen), Range::all()}).clone(), "key");
        crnet.setInput(V(std::vector<Range>{Range(1, 2), Range::all(), Range(0, causalLen), Range::all()}).clone(), "value");
        crnet.setInput(brMask, "attn_mask");
        Mat refCausal = crnet.forward();
        normAssert(refCausal, causalOut.rowRange(1, 2), "causal_nonpad_lt_sq", 1e-5, 1e-5);
    }

    // Boolean short mask.
    {
        const int B = 2, nh = 2, Sq = 2, Skv = 5, maskKv = 3, D = 4;
        Mat Q(std::vector<int>{B, nh, Sq, D}, CV_32F);
        Mat K(std::vector<int>{B, nh, Skv, D}, CV_32F);
        Mat V(std::vector<int>{B, nh, Skv, D}, CV_32F);
        theRNG().fill(Q, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(K, RNG::UNIFORM, -1.f, 1.f);
        theRNG().fill(V, RNG::UNIFORM, -1.f, 1.f);
        K(std::vector<Range>{Range(0, 1), Range::all(), Range(2, Skv), Range::all()}).setTo(Scalar(1e4f));
        V(std::vector<Range>{Range(0, 1), Range::all(), Range(2, Skv), Range::all()}).setTo(Scalar(99.f));
        K(std::vector<Range>{Range(1, 2), Range::all(), Range(3, Skv), Range::all()}).setTo(Scalar(1e4f));
        V(std::vector<Range>{Range(1, 2), Range::all(), Range(3, Skv), Range::all()}).setTo(Scalar(99.f));

        Mat boolMask(std::vector<int>{B, 1, Sq, maskKv}, CV_Bool, Scalar(1));
        // Mask one valid key per batch so dropped columns or ignored false entries fail comparison.
        boolMask.ptr<uchar>(0, 0, 0)[1] = 0;
        boolMask.ptr<uchar>(1, 0, 1)[2] = 0;
        Mat nonpad(std::vector<int>{B}, CV_64S);
        nonpad.ptr<int64_t>()[0] = 2;
        nonpad.ptr<int64_t>()[1] = 3;

        Net net = makeNonpadAttentionNet(nh, nh, /*hasMask=*/true, /*isCausal=*/false);
        net.setInput(Q, "query");
        net.setInput(K, "key");
        net.setInput(V, "value");
        net.setInput(boolMask, "attn_mask");
        net.setInput(nonpad, "nonpad_kv_seqlen");
        Mat out = net.forward().clone();

        for (int b = 0; b < B; ++b)
        {
            const int vlen = (int)nonpad.at<int64_t>(b);
            Net rnet = makeMaskedAttentionNet();
            rnet.setInput(Q.rowRange(b, b + 1).clone(), "query");
            rnet.setInput(K(std::vector<Range>{Range(b, b + 1), Range::all(), Range(0, vlen), Range::all()}).clone(), "key");
            rnet.setInput(V(std::vector<Range>{Range(b, b + 1), Range::all(), Range(0, vlen), Range::all()}).clone(), "value");
            rnet.setInput(boolMask(std::vector<Range>{Range(b, b + 1), Range::all(), Range::all(), Range(0, vlen)}).clone(), "attn_mask");
            Mat refOut = rnet.forward();
            normAssert(refOut, out.rowRange(b, b + 1), format("bool_batch_%d", b).c_str(), 1e-5, 1e-5);
        }
    }
}

// Control matching ["Y", "", "", "qk_matmul_output"] with present outputs omitted.
TEST(AttentionOnnxAiLayer, Guard_AcceptsQkMatmulOutputWithoutPresent)
{
    const int B = 2, nh = 2, Sq = 2, Skv = 5, D = 4;
    Mat Q(std::vector<int>{B, nh, Sq, D}, CV_32F);
    Mat K(std::vector<int>{B, nh, Skv, D}, CV_32F);
    Mat V(std::vector<int>{B, nh, Skv, D}, CV_32F);
    theRNG().fill(Q, RNG::UNIFORM, -1.f, 1.f);
    theRNG().fill(K, RNG::UNIFORM, -1.f, 1.f);
    theRNG().fill(V, RNG::UNIFORM, -1.f, 1.f);

    Mat nonpad(std::vector<int>{B}, CV_64S);
    nonpad.ptr<int64_t>()[0] = 2;
    nonpad.ptr<int64_t>()[1] = 3;

    Net net = makeNonpadAttentionNet(nh, nh, /*hasMask=*/false, /*isCausal=*/false,
                                     /*withPast=*/false, /*presentOutIdx=*/3,
                                     /*hasPresent=*/0, /*qkMatmulMode=*/2);
    net.setInput(Q, "query");
    net.setInput(K, "key");
    net.setInput(V, "value");
    net.setInput(nonpad, "nonpad_kv_seqlen");

    std::vector<Mat> outs;
    net.forward(outs, std::vector<String>{"present_sink_0", "present_sink_3"});
    ASSERT_EQ(outs.size(), (size_t)2);
    const Mat& qk = outs[1];
    ASSERT_EQ(qk.dims, 4);
    ASSERT_EQ(qk.size[0], B);
    ASSERT_EQ(qk.size[1], nh);
    ASSERT_EQ(qk.size[2], Sq);
    ASSERT_EQ(qk.size[3], Skv);
    for (int b = 0; b < B; ++b)
    {
        const int valid = (int)nonpad.at<int64_t>(b);
        for (int h = 0; h < nh; ++h)
        {
            for (int i = 0; i < Sq; ++i)
            {
                const float* row = qk.ptr<float>(b, h, i);
                for (int j = 0; j < Skv; ++j)
                {
                    if (j < valid)
                        EXPECT_TRUE(std::isfinite(row[j])) << b << "," << h << "," << i << "," << j;
                    else
                        EXPECT_EQ(row[j], -std::numeric_limits<float>::infinity()) << b << "," << h << "," << i << "," << j;
                }
            }
        }
    }
}

struct NonpadGuardCase {
    const char* name;
    int npType;
    std::vector<int> npShape;
    std::vector<int64_t> npVals;
    int maskKv;
    bool withPast;
    int presentOutIdx;
    const char* expectedErr;
};

static std::ostream& operator<<(std::ostream& os, const NonpadGuardCase& c) { return os << c.name; }
typedef testing::TestWithParam<NonpadGuardCase> AttentionOnnxAi_NonpadGuard;

TEST_P(AttentionOnnxAi_NonpadGuard, RejectsInvalidConfig)
{
    const NonpadGuardCase& c = GetParam();
    const int B = 2, nh = 2, Sq = 3, Skv = 5, D = 4;
    Net net = makeNonpadAttentionNet(nh, nh, /*hasMask=*/!c.withPast, /*isCausal=*/false,
                                     c.withPast, c.presentOutIdx);
    net.setInput(Mat(std::vector<int>{B, nh, Sq, D}, CV_32F, Scalar(0.1f)), "query");
    net.setInput(Mat(std::vector<int>{B, nh, Skv, D}, CV_32F, Scalar(0.1f)), "key");
    net.setInput(Mat(std::vector<int>{B, nh, Skv, D}, CV_32F, Scalar(0.1f)), "value");
    if (c.withPast)
    {
        net.setInput(Mat(std::vector<int>{B, nh, 1, D}, CV_32F, Scalar(0.1f)), "past_key");
        net.setInput(Mat(std::vector<int>{B, nh, 1, D}, CV_32F, Scalar(0.1f)), "past_value");
    }
    else
    {
        net.setInput(Mat(std::vector<int>{B, 1, Sq, c.maskKv}, CV_32F, Scalar(0.f)), "attn_mask");
    }
    Mat np(c.npShape, c.npType);
    if (c.npType == CV_64S)
        for (size_t i = 0; i < c.npVals.size(); ++i)
            np.ptr<int64_t>()[i] = c.npVals[i];
    else
        np.setTo(Scalar(2));
    net.setInput(np, "nonpad_kv_seqlen");
    try
    {
        net.forward();
        FAIL() << "Expected cv::Exception containing: " << c.expectedErr;
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(c.expectedErr), std::string::npos) << e.what();
    }
}

INSTANTIATE_TEST_CASE_P(/**/, AttentionOnnxAi_NonpadGuard, testing::Values(
    NonpadGuardCase{"wrong_dtype_int32", CV_32S, {2}, {2, 3}, 5, false, -1, "nonpad_kv_seqlen must be int64"},
    NonpadGuardCase{"wrong_rank_2d", CV_64S, {1, 2}, {2, 3}, 5, false, -1, "nonpad_kv_seqlen must be 1D [batch]"},
    NonpadGuardCase{"wrong_batch_len", CV_64S, {3}, {2, 3, 4}, 5, false, -1, "nonpad_kv_seqlen length must match query batch"},
    NonpadGuardCase{"negative_len", CV_64S, {2}, {-1, 3}, 5, false, -1, "nonpad_kv_seqlen is outside [0, total_kv_seq]"},
    NonpadGuardCase{"exceeds_kv_len", CV_64S, {2}, {2, 6}, 5, false, -1, "nonpad_kv_seqlen is outside [0, total_kv_seq]"},
    NonpadGuardCase{"short_mask_below_max_nonpad", CV_64S, {2}, {2, 4}, 3, false, -1, "attn_mask last dimension must be >= max(nonpad_kv_seqlen)"},
    NonpadGuardCase{"past_combined_with_nonpad", CV_64S, {2}, {2, 3}, 5, true, -1, "past_key/past_value cannot be combined with nonpad_kv_seqlen"},
    NonpadGuardCase{"present_key_combined_with_nonpad", CV_64S, {2}, {2, 3}, 5, false, 1, "present_key/present_value cannot be combined with nonpad_kv_seqlen"},
    NonpadGuardCase{"present_value_combined_with_nonpad", CV_64S, {2}, {2, 3}, 5, false, 2, "present_key/present_value cannot be combined with nonpad_kv_seqlen"},
    NonpadGuardCase{"present_and_qk_combined_with_nonpad", CV_64S, {2}, {2, 3}, 5, false, 3, "present_key/present_value cannot be combined with nonpad_kv_seqlen"}
));

}} // namespace opencv_test::(anonymous)
