// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/utils/filesystem.hpp>

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace opencv_test { namespace {

// Minimal ONNX protobuf serializer for self-contained synthetic causal-LM test graphs.
namespace pb {

void writeVarint(std::vector<uchar>& out, uint64_t v)
{
    while (v >= 0x80)
    {
        out.push_back(static_cast<uchar>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<uchar>(v));
}

void writeKey(std::vector<uchar>& out, uint32_t field, uint32_t wireType)
{
    writeVarint(out, (static_cast<uint64_t>(field) << 3) | wireType);
}

void writeInt64(std::vector<uchar>& out, uint32_t field, int64_t v)
{
    writeKey(out, field, 0);
    writeVarint(out, static_cast<uint64_t>(v));
}

void writeBytes(std::vector<uchar>& out, uint32_t field, const void* data, size_t len)
{
    writeKey(out, field, 2);
    writeVarint(out, len);
    const uchar* p = static_cast<const uchar*>(data);
    out.insert(out.end(), p, p + len);
}

void writeString(std::vector<uchar>& out, uint32_t field, const std::string& s)
{
    writeBytes(out, field, s.data(), s.size());
}

void writeMsg(std::vector<uchar>& out, uint32_t field, const std::vector<uchar>& msg)
{
    writeBytes(out, field, msg.data(), msg.size());
}

// ONNX TensorProto DataType enum values.
enum { ONNX_FLOAT = 1, ONNX_INT64 = 7 };

// ValueInfoProto with symbolic or fixed shape dims (< 0 encodes symbolic dim name).
std::vector<uchar> makeValueInfo(const std::string& name, int elemType,
                                 const std::vector<std::string>& dimSpecs)
{
    std::vector<uchar> shapeMsg;
    for (const std::string& d : dimSpecs)
    {
        std::vector<uchar> dimMsg;
        if (!d.empty() && (std::isdigit(static_cast<unsigned char>(d[0]))))
            writeInt64(dimMsg, 1, std::stoll(d));  // dim_value
        else
            writeString(dimMsg, 2, d);             // dim_param
        writeMsg(shapeMsg, 1, dimMsg);             // TensorShapeProto.dim
    }
    std::vector<uchar> tensorType;
    writeInt64(tensorType, 1, elemType);           // TypeProto.Tensor.elem_type
    writeMsg(tensorType, 2, shapeMsg);             // TypeProto.Tensor.shape

    std::vector<uchar> typeProto;
    writeMsg(typeProto, 1, tensorType);            // TypeProto.tensor_type

    std::vector<uchar> vi;
    writeString(vi, 1, name);                      // ValueInfoProto.name
    writeMsg(vi, 2, typeProto);                    // ValueInfoProto.type
    return vi;
}

std::vector<uchar> makeFloatTensor(const std::string& name,
                                   const std::vector<int64_t>& dims,
                                   const std::vector<float>& vals)
{
    std::vector<uchar> t;
    for (int64_t d : dims)
        writeInt64(t, 1, d);                       // dims
    writeInt64(t, 2, ONNX_FLOAT);                  // data_type
    writeString(t, 8, name);                       // name
    writeBytes(t, 9, vals.data(), vals.size() * sizeof(float));  // raw_data
    return t;
}

std::vector<uchar> makeInt64Tensor(const std::string& name,
                                   const std::vector<int64_t>& dims,
                                   const std::vector<int64_t>& vals)
{
    std::vector<uchar> t;
    for (int64_t d : dims)
        writeInt64(t, 1, d);
    writeInt64(t, 2, ONNX_INT64);
    writeString(t, 8, name);
    writeBytes(t, 9, vals.data(), vals.size() * sizeof(int64_t));
    return t;
}

std::vector<uchar> makeIntAttr(const std::string& name, int64_t val)
{
    std::vector<uchar> a;
    writeString(a, 1, name);
    writeInt64(a, 3, val);                         // i
    writeInt64(a, 20, 2);                          // type = INT
    return a;
}

std::vector<uchar> makeNode(const std::string& opType,
                            const std::vector<std::string>& inputs,
                            const std::vector<std::string>& outputs,
                            const std::string& name,
                            const std::vector<std::vector<uchar>>& attrs = {})
{
    std::vector<uchar> n;
    for (const auto& s : inputs)
        writeString(n, 1, s);
    for (const auto& s : outputs)
        writeString(n, 2, s);
    writeString(n, 3, name);
    writeString(n, 4, opType);
    for (const auto& a : attrs)
        writeMsg(n, 5, a);
    return n;
}

std::vector<uchar> makeModel(const std::vector<uchar>& graph, int64_t opset = 13)
{
    std::vector<uchar> m;
    writeInt64(m, 1, 7);                           // ir_version = 7
    writeMsg(m, 7, graph);                         // graph
    std::vector<uchar> op;
    writeString(op, 1, "");                        // default ai.onnx domain
    writeInt64(op, 2, opset);
    writeMsg(m, 8, op);                            // opset_import
    return m;
}

}  // namespace pb

// Builds a causal LM where logits[b, s, :] = table[input_ids[b, s]].
// Optionally also declares attention_mask and position_ids inputs; when usePosition is true,
// logits[b, s, :] = table[(input_ids[b, s] + position_ids[b, s]) % V] * mask (using position_ids directly).
std::vector<uchar> buildTransitionLmOnnx(const std::vector<float>& table, int vocabSize,
                                         const std::string& inputName = "input_ids",
                                         bool withMaskAndPos = false)
{
    CV_Assert(static_cast<int>(table.size()) == vocabSize * vocabSize);
    std::vector<uchar> g;

    if (!withMaskAndPos)
    {
        auto gather = pb::makeNode("Gather", {"W", inputName}, {"logits"}, "gather_logits",
                                   {pb::makeIntAttr("axis", 0)});
        pb::writeMsg(g, 1, gather);
    }
    else
    {
        // gather_idx = Gather(W, input_ids) + 0.001 * Cast(Unsqueeze(position_ids, -1))
        // multiplied by Cast(Unsqueeze(attention_mask, -1)) so both mask and position_ids are live.
        auto gather = pb::makeNode("Gather", {"W", inputName}, {"raw_logits"}, "gather_logits",
                                   {pb::makeIntAttr("axis", 0)});
        auto unsqPos = pb::makeNode("Unsqueeze", {"position_ids", "axis_neg1"}, {"pos_3d"}, "unsq_pos");
        auto castPos = pb::makeNode("Cast", {"pos_3d"}, {"pos_f"}, "cast_pos",
                                    {pb::makeIntAttr("to", pb::ONNX_FLOAT)});
        auto scalePos = pb::makeNode("Mul", {"pos_f", "eps_scale"}, {"pos_bias"}, "scale_pos");
        auto addPos = pb::makeNode("Add", {"raw_logits", "pos_bias"}, {"biased_logits"}, "add_pos");

        auto unsqMask = pb::makeNode("Unsqueeze", {"attention_mask", "axis_neg1"}, {"mask_3d"}, "unsq_mask");
        auto castMask = pb::makeNode("Cast", {"mask_3d"}, {"mask_f"}, "cast_mask",
                                     {pb::makeIntAttr("to", pb::ONNX_FLOAT)});
        auto applyMask = pb::makeNode("Mul", {"biased_logits", "mask_f"}, {"logits"}, "mul_mask");

        pb::writeMsg(g, 1, gather);
        pb::writeMsg(g, 1, unsqPos);
        pb::writeMsg(g, 1, castPos);
        pb::writeMsg(g, 1, scalePos);
        pb::writeMsg(g, 1, addPos);
        pb::writeMsg(g, 1, unsqMask);
        pb::writeMsg(g, 1, castMask);
        pb::writeMsg(g, 1, applyMask);
    }

    pb::writeString(g, 2, "transition_lm");
    pb::writeMsg(g, 5, pb::makeFloatTensor("W", {vocabSize, vocabSize}, table));
    if (withMaskAndPos)
    {
        pb::writeMsg(g, 5, pb::makeInt64Tensor("axis_neg1", {1}, {-1}));
        pb::writeMsg(g, 5, pb::makeFloatTensor("eps_scale", {1}, {1e-4f}));
    }

    pb::writeMsg(g, 11, pb::makeValueInfo(inputName, pb::ONNX_INT64, {"batch", "seq"}));
    if (withMaskAndPos)
    {
        pb::writeMsg(g, 11, pb::makeValueInfo("attention_mask", pb::ONNX_INT64, {"batch", "seq"}));
        pb::writeMsg(g, 11, pb::makeValueInfo("position_ids", pb::ONNX_INT64, {"batch", "seq"}));
    }
    pb::writeMsg(g, 12, pb::makeValueInfo("logits", pb::ONNX_FLOAT,
                                          {"batch", "seq", std::to_string(vocabSize)}));
    return pb::makeModel(g, 13);
}

// Builds a position-driven LM: logits[b, s, :] = posTable[position_ids[b, s]].
// Any wrong position_id during decode, left-padded batching, or multi-turn append immediately changes output.
std::vector<uchar> buildPositionDrivenLmOnnx(const std::vector<float>& posTable, int maxPositions, int vocabSize)
{
    CV_Assert(static_cast<int>(posTable.size()) == maxPositions * vocabSize);
    std::vector<uchar> g;

    auto gatherPos = pb::makeNode("Gather", {"P", "position_ids"}, {"pos_logits"}, "gather_pos",
                                  {pb::makeIntAttr("axis", 0)});
    auto unsqIds = pb::makeNode("Unsqueeze", {"input_ids", "axis_neg1"}, {"ids_3d"}, "unsq_ids");
    auto castIds = pb::makeNode("Cast", {"ids_3d"}, {"ids_f"}, "cast_ids",
                                {pb::makeIntAttr("to", pb::ONNX_FLOAT)});
    auto zeroIds = pb::makeNode("Mul", {"ids_f", "zero_scale"}, {"ids_zero"}, "zero_ids");
    auto addIds = pb::makeNode("Add", {"pos_logits", "ids_zero"}, {"logits"}, "add_ids");

    pb::writeMsg(g, 1, gatherPos);
    pb::writeMsg(g, 1, unsqIds);
    pb::writeMsg(g, 1, castIds);
    pb::writeMsg(g, 1, zeroIds);
    pb::writeMsg(g, 1, addIds);

    pb::writeString(g, 2, "position_lm");
    pb::writeMsg(g, 5, pb::makeFloatTensor("P", {maxPositions, vocabSize}, posTable));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axis_neg1", {1}, {-1}));
    pb::writeMsg(g, 5, pb::makeFloatTensor("zero_scale", {1}, {0.0f}));

    pb::writeMsg(g, 11, pb::makeValueInfo("input_ids", pb::ONNX_INT64, {"batch", "seq"}));
    pb::writeMsg(g, 11, pb::makeValueInfo("position_ids", pb::ONNX_INT64, {"batch", "seq"}));
    pb::writeMsg(g, 12, pb::makeValueInfo("logits", pb::ONNX_FLOAT,
                                          {"batch", "seq", std::to_string(vocabSize)}));
    return pb::makeModel(g, 13);
}

// Builds a routed KV-cache LM with present.0.key/value -> past_key_values.0.key/value.
// Concatenates incoming per-token state onto past_key_values along axis 2, and drives logits
// from Gather(W, input_ids) + 0 * ReduceSum(present.0.key) so KV routing runs at every step.
std::vector<uchar> buildRoutedKVCacheLmOnnx(const std::vector<float>& table, int vocabSize)
{
    CV_Assert(static_cast<int>(table.size()) == vocabSize * vocabSize);
    std::vector<uchar> g;

    std::vector<float> emb(vocabSize * 4, 0.25f);
    for (int i = 0; i < vocabSize; ++i)
        emb[i * 4] = static_cast<float>(i + 1);

    auto gatherEmb = pb::makeNode("Gather", {"E", "input_ids"}, {"emb"}, "gather_emb",
                                  {pb::makeIntAttr("axis", 0)});
    auto unsqKv = pb::makeNode("Unsqueeze", {"emb", "axis_1"}, {"new_kv"}, "unsq_kv");
    auto concatK = pb::makeNode("Concat", {"past_key_values.0.key", "new_kv"}, {"present.0.key"},
                                "concat_k", {pb::makeIntAttr("axis", 2)});
    auto concatV = pb::makeNode("Concat", {"past_key_values.0.value", "new_kv"}, {"present.0.value"},
                                "concat_v", {pb::makeIntAttr("axis", 2)});

    // Use ReduceSum(present.0.key) * 0 + Gather(W, input_ids) so present.0.key is live,
    // and also touch attention_mask and position_ids with zero weight so shape mismatches fail.
    auto gatherLogits = pb::makeNode("Gather", {"W", "input_ids"}, {"base_logits"}, "gather_logits",
                                     {pb::makeIntAttr("axis", 0)});
    auto sumK = pb::makeNode("ReduceSum", {"present.0.key", "axes_123"}, {"k_sum"}, "sum_k",
                             {pb::makeIntAttr("keepdims", 0)});
    auto zeroK = pb::makeNode("Mul", {"k_sum", "zero_scale"}, {"k_zero"}, "zero_k");
    auto unsqK = pb::makeNode("Unsqueeze", {"k_zero", "axes_12"}, {"k_zero_3d"}, "unsq_k");
    auto addK = pb::makeNode("Add", {"base_logits", "k_zero_3d"}, {"logits_k"}, "add_k");

    auto castMask = pb::makeNode("Cast", {"attention_mask"}, {"mask_f"}, "cast_mask",
                                 {pb::makeIntAttr("to", pb::ONNX_FLOAT)});
    auto sumMask = pb::makeNode("ReduceSum", {"mask_f", "axis_1"}, {"mask_sum"}, "sum_mask",
                                {pb::makeIntAttr("keepdims", 0)});
    auto zeroMask = pb::makeNode("Mul", {"mask_sum", "zero_scale"}, {"mask_zero"}, "zero_mask");
    auto unsqMask = pb::makeNode("Unsqueeze", {"mask_zero", "axes_12"}, {"mask_zero_3d"}, "unsq_mask");
    auto addMask = pb::makeNode("Add", {"logits_k", "mask_zero_3d"}, {"logits_km"}, "add_mask");

    auto castPos = pb::makeNode("Cast", {"position_ids"}, {"pos_f"}, "cast_pos",
                                {pb::makeIntAttr("to", pb::ONNX_FLOAT)});
    auto zeroPos = pb::makeNode("Mul", {"pos_f", "zero_scale"}, {"pos_zero"}, "zero_pos");
    auto unsqPos = pb::makeNode("Unsqueeze", {"pos_zero", "axis_neg1"}, {"pos_zero_3d"}, "unsq_pos");
    auto addPos = pb::makeNode("Add", {"logits_km", "pos_zero_3d"}, {"logits"}, "add_pos");

    pb::writeMsg(g, 1, gatherEmb);
    pb::writeMsg(g, 1, unsqKv);
    pb::writeMsg(g, 1, concatK);
    pb::writeMsg(g, 1, concatV);
    pb::writeMsg(g, 1, gatherLogits);
    pb::writeMsg(g, 1, sumK);
    pb::writeMsg(g, 1, zeroK);
    pb::writeMsg(g, 1, unsqK);
    pb::writeMsg(g, 1, addK);
    pb::writeMsg(g, 1, castMask);
    pb::writeMsg(g, 1, sumMask);
    pb::writeMsg(g, 1, zeroMask);
    pb::writeMsg(g, 1, unsqMask);
    pb::writeMsg(g, 1, addMask);
    pb::writeMsg(g, 1, castPos);
    pb::writeMsg(g, 1, zeroPos);
    pb::writeMsg(g, 1, unsqPos);
    pb::writeMsg(g, 1, addPos);

    pb::writeString(g, 2, "routed_kv_lm");
    pb::writeMsg(g, 5, pb::makeFloatTensor("W", {vocabSize, vocabSize}, table));
    pb::writeMsg(g, 5, pb::makeFloatTensor("E", {vocabSize, 4}, emb));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axis_1", {1}, {1}));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axis_neg1", {1}, {-1}));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axes_12", {2}, {1, 2}));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axes_123", {3}, {1, 2, 3}));
    pb::writeMsg(g, 5, pb::makeFloatTensor("zero_scale", {1}, {0.0f}));

    pb::writeMsg(g, 11, pb::makeValueInfo("input_ids", pb::ONNX_INT64, {"batch", "seq"}));
    pb::writeMsg(g, 11, pb::makeValueInfo("attention_mask", pb::ONNX_INT64, {"batch", "total_seq"}));
    pb::writeMsg(g, 11, pb::makeValueInfo("position_ids", pb::ONNX_INT64, {"batch", "seq"}));
    pb::writeMsg(g, 11, pb::makeValueInfo("past_key_values.0.key", pb::ONNX_FLOAT, {"batch", "1", "past_seq", "4"}));
    pb::writeMsg(g, 11, pb::makeValueInfo("past_key_values.0.value", pb::ONNX_FLOAT, {"batch", "1", "past_seq", "4"}));

    pb::writeMsg(g, 12, pb::makeValueInfo("logits", pb::ONNX_FLOAT,
                                          {"batch", "seq", std::to_string(vocabSize)}));
    pb::writeMsg(g, 12, pb::makeValueInfo("present.0.key", pb::ONNX_FLOAT, {"batch", "1", "total_seq", "4"}));
    pb::writeMsg(g, 12, pb::makeValueInfo("present.0.value", pb::ONNX_FLOAT, {"batch", "1", "total_seq", "4"}));
    return pb::makeModel(g, 13);
}

// Helper creating a temporary minimal BPE tokenizer directory with ASCII and multi-byte UTF-8 tokens.
// Vocab:
//   0: "a", 1: "b", 2: "c", 3: "d", 4: "e",
//   5: "â" (byte 0xE2), 6: "Ĥ" (byte 0x82), 7: "¬" (byte 0xAC)  -> bytes 5,6,7 form "€" (U+20AC)
//   8: "x", 9: "<eos>" (special)
struct TempBpeTokenizerDir
{
    std::string dir;

    TempBpeTokenizerDir()
    {
        std::string base = cv::tempfile("ocv_tgm_tok");
        utils::fs::remove_all(base);
        CV_Assert(utils::fs::createDirectories(base));
        dir = base;

        {
            std::ofstream f(dir + "/config.json");
            f << "{\"method\": \"BPE\"}\n";
        }
        {
            // UTF-8 bytes for GPT-2 byte-level symbols:
            //   U+00E2 ('â') = \xC3\xA2 -> raw byte 0xE2
            //   U+0124 ('Ĥ') = \xC4\xA4 -> raw byte 0x82
            //   U+00AC ('¬') = \xC2\xAC -> raw byte 0xAC
            std::ofstream f(dir + "/tokenizer.json");
            f << "{\n"
                 "  \"added_tokens\": [{\"id\": 9, \"content\": \"<eos>\", \"special\": true}],\n"
                 "  \"model\": {\n"
                 "    \"type\": \"BPE\",\n"
                 "    \"vocab\": {\n"
                 "      \"a\": 0,\n"
                 "      \"b\": 1,\n"
                 "      \"c\": 2,\n"
                 "      \"d\": 3,\n"
                 "      \"e\": 4,\n"
                 "      \"\xC3\xA2\": 5,\n"
                 "      \"\xC4\xA4\": 6,\n"
                 "      \"\xC2\xAC\": 7,\n"
                 "      \"x\": 8,\n"
                 "      \"<eos>\": 9\n"
                 "    },\n"
                 "    \"merges\": []\n"
                 "  }\n"
                 "}\n";
        }
    }

    ~TempBpeTokenizerDir()
    {
        if (!dir.empty())
            utils::fs::remove_all(dir);
    }
};

std::vector<float> makeDeterministicTable(int V, const std::vector<int>& nextMap)
{
    CV_Assert(static_cast<int>(nextMap.size()) == V);
    std::vector<float> table(V * V, -10.0f);
    for (int i = 0; i < V; ++i)
        table[i * V + nextMap[i]] = 10.0f;
    return table;
}

TEST(TextGenerationModel, GreedyTokensAndStopToken)
{
    const int V = 10;
    // 0 -> 1 -> 2 -> 3 -> 9 (stop)
    auto table = makeDeterministicTable(V, {1, 2, 3, 9, 9, 6, 7, 9, 9, 9});
    auto onnxBytes = buildTransitionLmOnnx(table, V);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);
    ASSERT_FALSE(net.empty());

    TextGenerationModel model(net);
    model.setMaxNewTokens(10).setStopTokens({9});

    std::vector<int> out = model.generateTokens({0});
    EXPECT_EQ(out, (std::vector<int>{1, 2, 3}));
    EXPECT_TRUE(model.isFinished());
    EXPECT_EQ(model.getGeneratedTokenCount(), 3);

    // Truncated by maxNewTokens
    model.setMaxNewTokens(2);
    EXPECT_EQ(model.generateTokens({0}), (std::vector<int>{1, 2}));
    EXPECT_EQ(model.getGeneratedTokenCount(), 2);
}

TEST(TextGenerationModel, StreamingUtf8SplitMultiByteBpe)
{
    TempBpeTokenizerDir tokDir;
    Tokenizer tok = Tokenizer::load(tokDir.dir);

    const int V = 10;
    // "a"(0) -> byte 0xE2 (5) -> byte 0x82 (6) -> byte 0xAC (7) -> "b"(1) -> <eos>(9)
    // Tokens [5, 6, 7] form the 3-byte UTF-8 euro sign "€" ("\xE2\x82\xAC").
    auto table = makeDeterministicTable(V, {5, 9, 9, 9, 9, 6, 7, 1, 9, 9});
    auto onnxBytes = buildTransitionLmOnnx(table, V);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);

    TextGenerationModel model(net, tok);
    model.setMaxNewTokens(10).setStopTokens({9});

    model.start("a");
    std::vector<int> ids;
    std::vector<std::string> pieces;
    while (!model.isFinished())
    {
        int tid = -1;
        std::string piece = model.step(tid);
        if (tid >= 0)
        {
            ids.push_back(tid);
            pieces.push_back(piece);
        }
    }

    EXPECT_EQ(ids, (std::vector<int>{5, 6, 7, 1}));
    ASSERT_EQ(pieces.size(), 4u);
    // First two partial bytes must be buffered (empty chunks), third completes "€".
    EXPECT_EQ(pieces[0], "");
    EXPECT_EQ(pieces[1], "");
    EXPECT_EQ(pieces[2], "\xE2\x82\xAC");
    EXPECT_EQ(pieces[3], "b");

    // One-shot generate and callback overload match identically.
    EXPECT_EQ(model.generate("a"), "\xE2\x82\xAC" "b");

    std::vector<std::string> cbChunks;
    std::string cbFull = model.generate("a", [&](const std::string& chunk) {
        cbChunks.push_back(chunk);
        return false;  // early stop after first emitted UTF-8 character ("€")
    });
    EXPECT_EQ(cbFull, "\xE2\x82\xAC");
    EXPECT_EQ(cbChunks, (std::vector<std::string>{"\xE2\x82\xAC"}));
}

TEST(TextGenerationModel, RoutedKVCacheParityAndMultiTurn)
{
    TempBpeTokenizerDir tokDir;
    Tokenizer tok = Tokenizer::load(tokDir.dir);

    const int V = 10;
    // Turn 1: "a"(0) -> b(1) -> c(2) -> <eos>(9)
    // Turn 2: append "d"(3) -> e(4) -> x(8) -> <eos>(9)
    auto table = makeDeterministicTable(V, {1, 2, 9, 4, 8, 9, 9, 9, 9, 9});
    auto onnxBytes = buildRoutedKVCacheLmOnnx(table, V);

    Net netKv = readNetFromONNX(onnxBytes, ENGINE_OPENCV);
    TextGenerationModel modelKv(netKv, tok);
    modelKv.setMaxNewTokens(8).setStopTokens({9}).setUseKVCache(true);

    std::string turn1 = modelKv.generate("a");
    EXPECT_EQ(turn1, "bc");

    // Multi-turn continuation reuses existing KV-cache without resetting turn 1.
    modelKv.appendPrompt("d");
    std::string turn2;
    while (!modelKv.isFinished())
    {
        int tid = -1;
        turn2 += modelKv.step(tid);
    }
    EXPECT_EQ(turn2, "ex");

    // Verify exact parity with non-KV-cache path using a non-KV graph with same weights.
    auto plainBytes = buildTransitionLmOnnx(table, V, "input_ids", true);
    Net netPlain = readNetFromONNX(plainBytes, ENGINE_OPENCV);
    TextGenerationModel modelPlain(netPlain, tok);
    modelPlain.setMaxNewTokens(8).setStopTokens({9}).setUseKVCache(false);

    EXPECT_EQ(modelPlain.generate("a"), turn1);
    modelPlain.appendPrompt("d");
    std::string plainTurn2;
    while (!modelPlain.isFinished())
    {
        int tid = -1;
        plainTurn2 += modelPlain.step(tid);
    }
    EXPECT_EQ(plainTurn2, turn2);
}

TEST(TextGenerationModel, PositionIdsTrackingAndMultiTurn)
{
    const int maxPos = 12;
    const int V = 10;
    // Output token at position p is (p + 1) % 9.
    std::vector<float> posTable(maxPos * V, -10.0f);
    for (int p = 0; p < maxPos; ++p)
        posTable[p * V + ((p + 1) % 9)] = 10.0f;

    auto onnxBytes = buildPositionDrivenLmOnnx(posTable, maxPos, V);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);

    TextGenerationModel model(net);
    model.setMaxNewTokens(3);

    // Prompt length 2 (positions 0, 1) -> prefill last pos=1 predicts 2,
    // step 2 feeds pos=2 -> predicts 3, step 3 feeds pos=3 -> predicts 4.
    std::vector<int> t1 = model.generateTokens({0, 0});
    EXPECT_EQ(t1, (std::vector<int>{2, 3, 4}));

    // Appending 1 token after maxNewTokens stop must feed unfed token (pos=4) + new token (pos=5)
    // so next predicted tokens come from positions 5, 6 -> 6, 7.
    model.setMaxNewTokens(2);
    model.appendTokens({0});
    std::vector<int> t2;
    int tid = -1;
    while (model.stepToken(tid))
        t2.push_back(tid);
    EXPECT_EQ(t2, (std::vector<int>{6, 7}));
}

TEST(TextGenerationModel, ParallelBatchedGenerationLeftPaddedWithRoutedKV)
{
    TempBpeTokenizerDir tokDir;
    Tokenizer tok = Tokenizer::load(tokDir.dir);

    const int V = 10;
    // Lane 0 prompt "a" (len 1): 0 -> 1 -> 2 -> 9 (stops in 2 tokens: "bc")
    // Lane 1 prompt "cd" (len 2, ends in 'd'=3): 3 -> 4 -> 8 -> 1 -> 2 -> 9 (4 tokens: "exbc")
    auto table = makeDeterministicTable(V, {1, 2, 9, 4, 8, 9, 9, 9, 1, 9});
    auto onnxBytes = buildRoutedKVCacheLmOnnx(table, V);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);

    TextGenerationModel model(net, tok);
    model.setMaxNewTokens(6).setStopTokens({9}).setPadToken(9).setUseKVCache(true);

    std::vector<std::string> outputs = model.generateBatch({"a", "cd"});
    ASSERT_EQ(outputs.size(), 2u);
    EXPECT_EQ(outputs[0], "bc");
    EXPECT_EQ(outputs[1], "exbc");

    // Verify stepBatch streaming matches generateBatch and signals -1 on finished lanes.
    model.startBatch({"a", "cd"});
    std::vector<std::string> streamed(2);
    std::vector<int> ids;
    std::vector<std::string> pieces;
    int steps = 0;
    while (model.stepBatch(ids, pieces))
    {
        ASSERT_EQ(ids.size(), 2u);
        ASSERT_EQ(pieces.size(), 2u);
        if (steps >= 2)
        {
            EXPECT_EQ(ids[0], -1);  // lane 0 already hit stop token
        }
        streamed[0] += pieces[0];
        streamed[1] += pieces[1];
        ++steps;
    }
    EXPECT_EQ(streamed, outputs);
}

TEST(TextGenerationModel, SamplingSeedTopKTopPRepetitionPenalty)
{
    const int V = 6;
    // Nearly uniform logits across tokens 0..4, very low for token 5.
    std::vector<float> table(V * V, 0.0f);
    for (int r = 0; r < V; ++r)
    {
        table[r * V + 0] = 2.0f;
        table[r * V + 1] = 1.9f;
        table[r * V + 2] = 1.8f;
        table[r * V + 3] = 0.5f;
        table[r * V + 4] = 0.1f;
        table[r * V + 5] = -20.0f;
    }
    auto onnxBytes = buildTransitionLmOnnx(table, V);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);

    TextGenerationModel model(net);
    model.setMaxNewTokens(8).setTemperature(0.8f).setTopK(3).setTopP(0.95f).setSeed(42);

    std::vector<int> run1 = model.generateTokens({4});
    std::vector<int> run2 = model.generateTokens({4});
    EXPECT_EQ(run1, run2);  // deterministic with fixed seed
    ASSERT_EQ(run1.size(), 8u);
    for (int id : run1)
    {
        EXPECT_GE(id, 0);
        EXPECT_LE(id, 2);   // topK=3 restricts strictly to {0, 1, 2}
    }

    // Greedy + strong repetition penalty must avoid repeating token 0 after it is seen.
    model.setTemperature(0.0f).setTopK(0).setTopP(1.0f).setRepetitionPenalty(5.0f).setMaxNewTokens(3);
    std::vector<int> pen = model.generateTokens({0});
    ASSERT_EQ(pen.size(), 3u);
    EXPECT_EQ(pen[0], 1);  // token 0 penalized from 2.0 -> 0.4, so token 1 (1.9) wins
    EXPECT_EQ(pen[1], 2);  // tokens 0,1 penalized, so token 2 (1.8) wins
    EXPECT_EQ(pen[2], 3);  // tokens 0,1,2 penalized, so token 3 (0.5) wins
}

TEST(TextGenerationModel, CustomInputNameAndErrorValidation)
{
    const int V = 6;
    auto table = makeDeterministicTable(V, {1, 2, 3, 4, 5, 5});
    // GPT-2 style "idx" input name must be auto-detected cleanly.
    auto onnxBytes = buildTransitionLmOnnx(table, V, "idx", false);
    Net net = readNetFromONNX(onnxBytes, ENGINE_OPENCV);

    TextGenerationModel model(net);
    model.setMaxNewTokens(4).setStopTokens({5});
    EXPECT_EQ(model.generateTokens({0}), (std::vector<int>{1, 2, 3, 4}));

    // Calling stepToken() before start() or after reset() throws.
    model.reset();
    int tid = -1;
    EXPECT_THROW(model.stepToken(tid), cv::Exception);

    // Calling string API without a Tokenizer throws cleanly.
    EXPECT_THROW(model.generate("hello"), cv::Exception);

    // Invalid config parameters throw cleanly.
    EXPECT_THROW(model.setMaxNewTokens(-1), cv::Exception);
    EXPECT_THROW(model.setTemperature(-0.5f), cv::Exception);
    EXPECT_THROW(model.setTopK(-1), cv::Exception);
    EXPECT_THROW(model.setTopP(0.0f), cv::Exception);
    EXPECT_THROW(model.setTopP(1.5f), cv::Exception);
    EXPECT_THROW(model.setRepetitionPenalty(0.0f), cv::Exception);
    EXPECT_THROW(model.startTokens({}), cv::Exception);
}

// Builds an opset-23 causal LM with a fused Attention node (paged KV-cache supported).
// Logits genuinely depend on causal attention over all past tokens.
std::vector<uchar> buildPagedAttentionLmOnnx(int vocabSize)
{
    const int D = 4;
    std::vector<float> emb(vocabSize * D, 0.0f);
    std::vector<float> proj(D * vocabSize, 0.0f);
    for (int v = 0; v < vocabSize; ++v)
    {
        emb[v * D + 0] = std::cos(0.7f * (v + 1));
        emb[v * D + 1] = std::sin(0.9f * (v + 1));
        emb[v * D + 2] = 0.25f * static_cast<float>((v % 3) - 1);
        emb[v * D + 3] = 0.5f - 0.1f * static_cast<float>(v);
    }
    for (int d = 0; d < D; ++d)
    {
        for (int v = 0; v < vocabSize; ++v)
            proj[d * vocabSize + v] = std::sin(0.5f * (d + 1) * (v + 2));
    }

    std::vector<uchar> g;
    auto gatherEmb = pb::makeNode("Gather", {"E", "input_ids"}, {"emb"}, "gather_emb",
                                  {pb::makeIntAttr("axis", 0)});
    auto unsqQkv = pb::makeNode("Unsqueeze", {"emb", "axis_1"}, {"qkv"}, "unsq_qkv");
    auto attn = pb::makeNode("Attention", {"qkv", "qkv", "qkv"}, {"attn_out"}, "causal_attn",
                             {pb::makeIntAttr("is_causal", 1),
                              pb::makeIntAttr("q_num_heads", 1),
                              pb::makeIntAttr("kv_num_heads", 1)});
    auto sqOut = pb::makeNode("Squeeze", {"attn_out", "axis_1"}, {"hidden"}, "sq_out");
    auto matmul = pb::makeNode("MatMul", {"hidden", "W_out"}, {"logits"}, "lm_head");

    pb::writeMsg(g, 1, gatherEmb);
    pb::writeMsg(g, 1, unsqQkv);
    pb::writeMsg(g, 1, attn);
    pb::writeMsg(g, 1, sqOut);
    pb::writeMsg(g, 1, matmul);

    pb::writeString(g, 2, "paged_attn_lm");
    pb::writeMsg(g, 5, pb::makeFloatTensor("E", {vocabSize, D}, emb));
    pb::writeMsg(g, 5, pb::makeFloatTensor("W_out", {D, vocabSize}, proj));
    pb::writeMsg(g, 5, pb::makeInt64Tensor("axis_1", {1}, {1}));

    pb::writeMsg(g, 11, pb::makeValueInfo("input_ids", pb::ONNX_INT64, {"batch", "seq"}));
    pb::writeMsg(g, 12, pb::makeValueInfo("logits", pb::ONNX_FLOAT,
                                          {"batch", "seq", std::to_string(vocabSize)}));
    return pb::makeModel(g, 23);
}

TEST(TextGenerationModel, PagedAttentionKVCacheAndReserve)
{
    const int V = 8;
    auto onnxBytes = buildPagedAttentionLmOnnx(V);

    Net netKv = readNetFromONNX(onnxBytes, ENGINE_OPENCV);
    Net netNoKv = readNetFromONNX(onnxBytes, ENGINE_OPENCV);
    ASSERT_FALSE(netKv.empty());
    ASSERT_FALSE(netNoKv.empty());

    TextGenerationModel modelKv(netKv);
    modelKv.setMaxNewTokens(6).setUseKVCache(true);

    TextGenerationModel modelNoKv(netNoKv);
    modelNoKv.setMaxNewTokens(6).setUseKVCache(false);

    std::vector<int> prompt = {1, 3, 2};
    std::vector<int> outKv = modelKv.generateTokens(prompt);
    std::vector<int> outNoKv = modelNoKv.generateTokens(prompt);
    ASSERT_EQ(outKv.size(), 6u);
    EXPECT_EQ(outKv, outNoKv);

    // Multi-turn chunked prefill on paged KV-cache must also match non-KV-cache.
    modelKv.appendTokens({4, 0});
    modelNoKv.appendTokens({4, 0});
    std::vector<int> t2Kv, t2NoKv;
    int tid = -1;
    while (modelKv.stepToken(tid))
        t2Kv.push_back(tid);
    while (modelNoKv.stepToken(tid))
        t2NoKv.push_back(tid);
    ASSERT_EQ(t2Kv.size(), 6u);
    EXPECT_EQ(t2Kv, t2NoKv);
}

}}  // namespace
