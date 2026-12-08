// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "net_impl.hpp"

#include <opencv2/dnn/dnn.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN

namespace {

bool endsWithIgnoreCase(const std::string& str, const std::string& suffix)
{
    if (str.size() < suffix.size())
        return false;
    size_t offset = str.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(str[offset + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    }
    return true;
}

bool hasPagedAttentionRecursive(const Ptr<Graph>& graph)
{
    if (!graph)
        return false;
    for (const auto& layer : graph->prog())
    {
        if (layer->type == "AttentionOnnxAi")
        {
            Ptr<AttentionOnnxAiLayer> attn = layer.dynamicCast<AttentionOnnxAiLayer>();
            if (attn && attn->paged_cache_supported)
                return true;
        }
        if (layer->subgraphs())
        {
            for (const auto& sub : *layer->subgraphs())
            {
                if (hasPagedAttentionRecursive(sub))
                    return true;
            }
        }
    }
    return false;
}

bool hasRoutedKVCache(const Net& net)
{
    Ptr<Graph> graph = net.getMainGraph();
    if (!graph)
        return false;
    for (const Arg& outArg : graph->outputs())
    {
        const std::string& outName = net.argName(outArg);
        if (outName.compare(0, 8, "present.") != 0)
            continue;
        std::string pastName = "past_key_values." + outName.substr(8);
        if (net.haveArg(pastName))
            return true;
    }
    return false;
}

// Returns the byte offset in [start, s.size()] up to which `s` contains complete,
// valid UTF-8 codepoints. When flush is false, an incomplete trailing multi-byte
// sequence (or a trailing U+FFFD replacement emitted mid-sequence) is held back so
// the next token can complete it cleanly.
size_t utf8CompleteEnd(const std::string& s, size_t start, bool flush)
{
    size_t i = start;
    const size_t n = s.size();
    while (i < n)
    {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80)
        {
            ++i;
            continue;
        }

        size_t len = 0;
        if (c >= 0xC2 && c <= 0xDF)
            len = 2;
        else if (c >= 0xE0 && c <= 0xEF)
            len = 3;
        else if (c >= 0xF0 && c <= 0xF4)
            len = 4;
        else
        {
            // Invalid leading/continuation byte cannot be completed by future bytes.
            if (!flush)
                return i;
            break;
        }

        if (i + len > n)
        {
            // Truncated multi-byte sequence at the tail: wait for more tokens.
            break;
        }

        bool valid = true;
        for (size_t k = 1; k < len; ++k)
        {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80)
            {
                valid = false;
                break;
            }
        }

        if (valid)
        {
            uint32_t cp = 0;
            if (len == 2)
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            else if (len == 3)
                cp = ((c & 0x0F) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            else
                cp = ((c & 0x07) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3F);

            if ((len == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
                (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)))
            {
                valid = false;
            }
            else if (!flush && cp == 0xFFFD && i + len == n)
            {
                // Hold back trailing U+FFFD while streaming in case the next token resolves it.
                break;
            }
        }

        if (!valid)
            break;

        i += len;
    }
    return i;
}

// Replaces any invalid UTF-8 bytes in `in` with U+FFFD so returned strings are always valid UTF-8.
std::string sanitizeUtf8(const std::string& in)
{
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    while (i < in.size())
    {
        size_t next = utf8CompleteEnd(in, i, true);
        if (next > i)
        {
            out.append(in, i, next - i);
            i = next;
        }
        else
        {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

Mat makeIntMat2D(const std::vector<std::vector<int64_t>>& rows, int cvType)
{
    const int B = static_cast<int>(rows.size());
    CV_Assert(B > 0);
    const int S = static_cast<int>(rows[0].size());
    CV_Assert(S > 0);

    Mat m(B, S, cvType);
    if (cvType == CV_32S)
    {
        for (int b = 0; b < B; ++b)
        {
            CV_Assert(static_cast<int>(rows[b].size()) == S);
            int32_t* dst = m.ptr<int32_t>(b);
            for (int s = 0; s < S; ++s)
                dst[s] = static_cast<int32_t>(rows[b][s]);
        }
    }
    else
    {
        for (int b = 0; b < B; ++b)
        {
            CV_Assert(static_cast<int>(rows[b].size()) == S);
            int64_t* dst = m.ptr<int64_t>(b);
            for (int s = 0; s < S; ++s)
                dst[s] = rows[b][s];
        }
    }
    return m;
}

Mat makeIntMatCol(const std::vector<int64_t>& col, int cvType)
{
    const int B = static_cast<int>(col.size());
    CV_Assert(B > 0);

    Mat m(B, 1, cvType);
    if (cvType == CV_32S)
    {
        for (int b = 0; b < B; ++b)
            m.at<int32_t>(b, 0) = static_cast<int32_t>(col[b]);
    }
    else
    {
        for (int b = 0; b < B; ++b)
            m.at<int64_t>(b, 0) = col[b];
    }
    return m;
}

void extractLastStepLogits(const Mat& logitsRaw, int batchSize,
                           std::vector<std::vector<float>>& outLogits)
{
    CV_CheckFalse(logitsRaw.empty(), "TextGenerationModel: network produced empty logits");
    CV_CheckTrue(logitsRaw.dims == 3 || logitsRaw.dims == 2,
                 "TextGenerationModel: expected 2D [B, V] or 3D [B, S, V] logits tensor");
    CV_CheckEQ(logitsRaw.size[0], batchSize,
               "TextGenerationModel: logits batch dimension mismatch");

    Mat logitsF32;
    if (logitsRaw.depth() == CV_32F)
        logitsF32 = logitsRaw.isContinuous() ? logitsRaw : logitsRaw.clone();
    else
        logitsRaw.convertTo(logitsF32, CV_32F);

    if (!logitsF32.isContinuous())
        logitsF32 = logitsF32.clone();

    const int S = (logitsF32.dims == 3) ? logitsF32.size[1] : 1;
    const int V = (logitsF32.dims == 3) ? logitsF32.size[2] : logitsF32.size[1];
    CV_CheckGT(S, 0, "TextGenerationModel: logits sequence dimension must be positive");
    CV_CheckGT(V, 0, "TextGenerationModel: logits vocabulary dimension must be positive");

    const float* data = logitsF32.ptr<float>();
    outLogits.resize(batchSize);
    for (int b = 0; b < batchSize; ++b)
    {
        const float* row = data + (static_cast<size_t>(b) * S + (S - 1)) * V;
        outLogits[b].assign(row, row + V);
    }
}

}  // namespace

struct TextGenerationModel::Impl
{
    Net net;
    Tokenizer tokenizer;
    bool hasTokenizer = false;

    // Auto-detected or user-configured graph I/O names & dtypes.
    bool customInputNames = false;
    bool customOutputName = false;
    std::string inputIdsName = "input_ids";
    std::string attentionMaskName;
    std::string positionIdsName;
    std::string outputName;
    int inputIdsType = CV_64S;
    int attentionMaskType = CV_64S;
    int positionIdsType = CV_64S;
    bool graphHasPagedKV = false;
    bool graphHasRoutedKV = false;

    // Generation configuration.
    int maxNewTokens = 64;
    float temperature = 0.0f;
    int topK = 0;
    float topP = 1.0f;
    float repetitionPenalty = 1.0f;
    int seed = 0;
    std::vector<int> stopTokens;
    std::unordered_set<int> stopTokenSet;
    int bosToken = -1;
    int padToken = -1;
    bool useKVCache = true;

    // Active generation state.
    bool active = false;
    int batchSize = 0;
    bool kvCacheActive = false;
    int turnMaxNewTokens = 64;
    int generatedSteps = 0;
    bool allFinished = true;
    bool needForwardBeforeSample = false;
    std::mt19937_64 rng{0};

    std::vector<std::vector<int64_t>> fullHistory;
    std::vector<std::vector<int64_t>> fullPaddedSeq;
    std::vector<std::vector<int64_t>> fullAttentionMask;
    std::vector<std::vector<int64_t>> fullPositionIds;
    std::vector<int64_t> nextPosId;
    std::vector<int64_t> lastTokenToFeed;
    std::vector<bool> hasUnfedToken;
    std::vector<bool> laneFinished;
    std::vector<std::vector<int>> turnGeneratedTokens;
    std::vector<size_t> emittedUtf8Bytes;
    std::vector<std::vector<float>> pendingLogits;

    Impl() = default;

    explicit Impl(const Net& network)
    {
        initNet(network);
    }

    Impl(const Net& network, const Tokenizer& tok)
        : tokenizer(tok), hasTokenizer(true)
    {
        initNet(network);
    }

    void initNet(const Net& network)
    {
        CV_CheckFalse(network.empty(), "TextGenerationModel: network must not be empty");
        net = network;
        inspectGraph();
    }

    int resolveArgIntType(const std::string& name) const
    {
        if (name.empty() || !net.haveArg(name))
            return CV_64S;
        Ptr<Graph> graph = net.getMainGraph();
        if (!graph)
            return CV_64S;
        for (const Arg& arg : graph->inputs())
        {
            if (net.argName(arg) == name)
            {
                int t = net.argData(arg).type;
                return (t == CV_32S) ? CV_32S : CV_64S;
            }
        }
        return CV_64S;
    }

    void inspectGraph()
    {
        Ptr<Graph> graph = net.getMainGraph();
        graphHasPagedKV = hasPagedAttentionRecursive(graph);
        graphHasRoutedKV = hasRoutedKVCache(net);

        if (!graph)
            return;

        if (!customInputNames)
        {
            inputIdsName.clear();
            attentionMaskName.clear();
            positionIdsName.clear();

            std::vector<std::string> candidateInputs;
            for (const Arg& arg : graph->inputs())
            {
                const std::string& name = net.argName(arg);
                if (name.compare(0, 16, "past_key_values.") == 0)
                    continue;
                if (name == "attention_mask")
                    attentionMaskName = name;
                else if (name == "position_ids")
                    positionIdsName = name;
                else if (name == "input_ids")
                    inputIdsName = name;
                else
                    candidateInputs.push_back(name);
            }

            if (inputIdsName.empty())
            {
                auto itIdx = std::find(candidateInputs.begin(), candidateInputs.end(), "idx");
                if (itIdx != candidateInputs.end())
                    inputIdsName = *itIdx;
                else if (!candidateInputs.empty())
                    inputIdsName = candidateInputs.front();
                else
                    inputIdsName = "input_ids";
            }
        }

        inputIdsType = resolveArgIntType(inputIdsName);
        attentionMaskType = resolveArgIntType(attentionMaskName);
        positionIdsType = resolveArgIntType(positionIdsName);

        if (!customOutputName)
        {
            outputName.clear();
            for (const Arg& arg : graph->outputs())
            {
                const std::string& name = net.argName(arg);
                if (name == "logits")
                {
                    outputName = name;
                    break;
                }
                if (outputName.empty() && name.compare(0, 8, "present.") != 0)
                    outputName = name;
            }
        }
    }

    int64_t resolvedPadToken() const
    {
        if (padToken >= 0)
            return padToken;
        if (!stopTokens.empty())
            return stopTokens.front();
        return 0;
    }

    void ensureTokenizer() const
    {
        CV_CheckTrue(hasTokenizer,
                     "TextGenerationModel requires a Tokenizer for text operations; "
                     "pass tokenizerPath to the constructor or call setTokenizer()");
    }

    void reset()
    {
        active = false;
        batchSize = 0;
        generatedSteps = 0;
        allFinished = true;
        needForwardBeforeSample = false;
        fullHistory.clear();
        fullPaddedSeq.clear();
        fullAttentionMask.clear();
        fullPositionIds.clear();
        nextPosId.clear();
        lastTokenToFeed.clear();
        hasUnfedToken.clear();
        laneFinished.clear();
        turnGeneratedTokens.clear();
        emittedUtf8Bytes.clear();
        pendingLogits.clear();

        if (!net.empty() && kvCacheActive)
            net.resetKVCache();
        kvCacheActive = false;
    }

    void configureKVCacheForStart(int B, int promptLen)
    {
        if (useKVCache && (graphHasPagedKV || graphHasRoutedKV))
        {
            net.enableKVCache();
            if (graphHasRoutedKV && B > 1)
                net.getImpl()->kvCacheManager.initPastTensors(B);
            if (graphHasPagedKV)
                net.reserveKVCache(promptLen + turnMaxNewTokens);
            kvCacheActive = true;
        }
        else
        {
            if (net.getImpl() && net.getImpl()->useKVCache)
                net.disableKVCache();
            kvCacheActive = false;
        }
    }

    void forwardAndCaptureLogits(const Mat& inputIdsMat,
                                 const Mat& attentionMaskMat,
                                 const Mat& positionIdsMat)
    {
        net.setInput(inputIdsMat, inputIdsName);
        if (!attentionMaskName.empty())
            net.setInput(attentionMaskMat, attentionMaskName);
        if (!positionIdsName.empty())
            net.setInput(positionIdsMat, positionIdsName);

        Mat logits = outputName.empty() ? net.forward() : net.forward(outputName);
        extractLastStepLogits(logits, batchSize, pendingLogits);
    }

    int sampleToken(int lane)
    {
        std::vector<float> scores = pendingLogits[lane];
        const int vocabSize = static_cast<int>(scores.size());

        // Apply repetition penalty (Keskar et al. / HuggingFace convention).
        if (repetitionPenalty != 1.0f && !fullHistory[lane].empty())
        {
            std::unordered_set<int64_t> seen(fullHistory[lane].begin(), fullHistory[lane].end());
            for (int64_t tid : seen)
            {
                if (tid >= 0 && tid < vocabSize)
                {
                    float& s = scores[static_cast<size_t>(tid)];
                    s = (s < 0.0f) ? (s * repetitionPenalty) : (s / repetitionPenalty);
                }
            }
        }

        // Greedy decoding when temperature <= 0.
        if (temperature <= 0.0f)
        {
            auto it = std::max_element(scores.begin(), scores.end());
            return static_cast<int>(std::distance(scores.begin(), it));
        }

        const float invTemp = 1.0f / temperature;
        std::vector<std::pair<float, int>> candidates;
        candidates.reserve(vocabSize);
        for (int i = 0; i < vocabSize; ++i)
            candidates.emplace_back(scores[i] * invTemp, i);

        // Top-k truncation.
        if (topK > 0 && topK < vocabSize)
        {
            std::nth_element(candidates.begin(), candidates.begin() + topK, candidates.end(),
                             [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                                 return a.first > b.first;
                             });
            candidates.resize(static_cast<size_t>(topK));
        }

        // Sort descending for numerical stability and top-p filtering.
        std::sort(candidates.begin(), candidates.end(),
                  [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                      return a.first > b.first;
                  });

        const float maxLogit = candidates.front().first;
        std::vector<double> probs(candidates.size());
        double sumExp = 0.0;
        for (size_t i = 0; i < candidates.size(); ++i)
        {
            double p = std::exp(static_cast<double>(candidates[i].first - maxLogit));
            probs[i] = p;
            sumExp += p;
        }
        if (sumExp <= 0.0 || !std::isfinite(sumExp))
            return candidates.front().second;

        for (double& p : probs)
            p /= sumExp;

        // Top-p (nucleus) filtering: keep minimal prefix with cumulative probability >= topP.
        size_t keepCount = probs.size();
        if (topP > 0.0f && topP < 1.0f)
        {
            double cumProb = 0.0;
            keepCount = 0;
            for (size_t i = 0; i < probs.size(); ++i)
            {
                cumProb += probs[i];
                ++keepCount;
                if (cumProb >= static_cast<double>(topP))
                    break;
            }
            if (keepCount == 0)
                keepCount = 1;
        }

        double keepSum = 0.0;
        for (size_t i = 0; i < keepCount; ++i)
            keepSum += probs[i];

        std::uniform_real_distribution<double> dist(0.0, keepSum);
        double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < keepCount; ++i)
        {
            acc += probs[i];
            if (r <= acc)
                return candidates[i].second;
        }
        return candidates[keepCount - 1].second;
    }

    std::string decodeIncrementalDelta(int lane, bool flush)
    {
        const std::vector<int>& toks = turnGeneratedTokens[lane];
        if (toks.empty())
            return std::string();

        std::string full = tokenizer.decode(toks);
        size_t& emitted = emittedUtf8Bytes[lane];
        if (emitted >= full.size())
            return std::string();

        size_t safeEnd = utf8CompleteEnd(full, emitted, flush);
        if (!flush)
        {
            if (safeEnd <= emitted)
                return std::string();
            std::string delta = full.substr(emitted, safeEnd - emitted);
            emitted = safeEnd;
            return delta;
        }

        std::string tail = full.substr(emitted);
        emitted = full.size();
        return sanitizeUtf8(tail);
    }

    void startBatchTokens(const std::vector<std::vector<int>>& promptIdsBatch)
    {
        CV_CheckFalse(net.empty(), "TextGenerationModel: network is empty");
        CV_CheckFalse(promptIdsBatch.empty(), "TextGenerationModel: prompt batch must not be empty");
        CV_CheckGE(maxNewTokens, 0, "TextGenerationModel: maxNewTokens must be non-negative");

        const int B = static_cast<int>(promptIdsBatch.size());
        size_t maxPromptLen = 0;
        for (int b = 0; b < B; ++b)
        {
            CV_CheckFalse(promptIdsBatch[b].empty(),
                          "TextGenerationModel: every prompt in the batch must be non-empty");
            maxPromptLen = std::max(maxPromptLen, promptIdsBatch[b].size());
        }

        reset();

        batchSize = B;
        turnMaxNewTokens = maxNewTokens;
        generatedSteps = 0;
        rng.seed(static_cast<uint64_t>(seed));

        const int64_t padId = resolvedPadToken();

        fullHistory.assign(B, {});
        fullPaddedSeq.assign(B, std::vector<int64_t>(maxPromptLen, padId));
        fullAttentionMask.assign(B, std::vector<int64_t>(maxPromptLen, 0));
        fullPositionIds.assign(B, std::vector<int64_t>(maxPromptLen, 0));
        nextPosId.assign(B, 0);
        lastTokenToFeed.assign(B, padId);
        hasUnfedToken.assign(B, false);
        laneFinished.assign(B, turnMaxNewTokens == 0);
        turnGeneratedTokens.assign(B, {});
        emittedUtf8Bytes.assign(B, 0);

        for (int b = 0; b < B; ++b)
        {
            const std::vector<int>& ids = promptIdsBatch[b];
            const size_t padCount = maxPromptLen - ids.size();
            fullHistory[b].reserve(ids.size() + turnMaxNewTokens);
            for (size_t i = 0; i < ids.size(); ++i)
            {
                fullHistory[b].push_back(ids[i]);
                fullPaddedSeq[b][padCount + i] = ids[i];
                fullAttentionMask[b][padCount + i] = 1;
                fullPositionIds[b][padCount + i] = static_cast<int64_t>(i);
            }
            nextPosId[b] = static_cast<int64_t>(ids.size());
        }

        configureKVCacheForStart(B, static_cast<int>(maxPromptLen));

        Mat inputMat = makeIntMat2D(fullPaddedSeq, inputIdsType);
        Mat maskMat = attentionMaskName.empty() ? Mat() : makeIntMat2D(fullAttentionMask, attentionMaskType);
        Mat posMat = positionIdsName.empty() ? Mat() : makeIntMat2D(fullPositionIds, positionIdsType);

        forwardAndCaptureLogits(inputMat, maskMat, posMat);

        active = true;
        needForwardBeforeSample = false;
        allFinished = (turnMaxNewTokens == 0);
    }

    void appendTokens(const std::vector<int>& tokenIds)
    {
        CV_CheckTrue(active, "TextGenerationModel::appendTokens() requires an active session; call start() first");
        CV_CheckEQ(batchSize, 1, "TextGenerationModel::appendTokens() is only supported for single-sequence sessions");
        CV_CheckFalse(tokenIds.empty(), "TextGenerationModel::appendTokens(): tokenIds must not be empty");

        std::vector<int64_t> chunk;
        chunk.reserve(tokenIds.size() + 1);
        if (hasUnfedToken[0])
        {
            chunk.push_back(lastTokenToFeed[0]);
            hasUnfedToken[0] = false;
        }
        for (int id : tokenIds)
        {
            chunk.push_back(id);
            fullHistory[0].push_back(id);
        }

        std::vector<int64_t> chunkPos;
        chunkPos.reserve(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i)
        {
            fullPaddedSeq[0].push_back(chunk[i]);
            fullAttentionMask[0].push_back(1);
            int64_t p = nextPosId[0]++;
            fullPositionIds[0].push_back(p);
            chunkPos.push_back(p);
        }

        turnMaxNewTokens = maxNewTokens;
        generatedSteps = 0;
        turnGeneratedTokens[0].clear();
        emittedUtf8Bytes[0] = 0;
        laneFinished[0] = (turnMaxNewTokens == 0);
        allFinished = laneFinished[0];
        needForwardBeforeSample = false;

        if (kvCacheActive)
        {
            std::vector<std::vector<int64_t>> chunkRows = {chunk};
            std::vector<std::vector<int64_t>> posRows = {chunkPos};
            Mat inputMat = makeIntMat2D(chunkRows, inputIdsType);
            Mat maskMat = attentionMaskName.empty() ? Mat() : makeIntMat2D(fullAttentionMask, attentionMaskType);
            Mat posMat = positionIdsName.empty() ? Mat() : makeIntMat2D(posRows, positionIdsType);
            forwardAndCaptureLogits(inputMat, maskMat, posMat);
        }
        else
        {
            Mat inputMat = makeIntMat2D(fullPaddedSeq, inputIdsType);
            Mat maskMat = attentionMaskName.empty() ? Mat() : makeIntMat2D(fullAttentionMask, attentionMaskType);
            Mat posMat = positionIdsName.empty() ? Mat() : makeIntMat2D(fullPositionIds, positionIdsType);
            forwardAndCaptureLogits(inputMat, maskMat, posMat);
        }
    }

    bool stepBatchImpl(std::vector<int>& tokenIds, std::vector<std::string>* tokenTexts)
    {
        CV_CheckTrue(active, "TextGenerationModel::step() called before start() or startBatch()");

        if (allFinished)
        {
            tokenIds.clear();
            if (tokenTexts)
                tokenTexts->clear();
            return false;
        }

        if (needForwardBeforeSample)
        {
            const int64_t padId = resolvedPadToken();
            std::vector<int64_t> stepInputs(batchSize, padId);
            std::vector<int64_t> stepPos(batchSize, 0);

            for (int b = 0; b < batchSize; ++b)
            {
                if (laneFinished[b])
                {
                    stepInputs[b] = padId;
                    int64_t pos = std::max<int64_t>(0, nextPosId[b] - 1);
                    stepPos[b] = pos;
                    fullPaddedSeq[b].push_back(padId);
                    fullAttentionMask[b].push_back(0);
                    fullPositionIds[b].push_back(pos);
                }
                else
                {
                    stepInputs[b] = lastTokenToFeed[b];
                    int64_t pos = nextPosId[b]++;
                    stepPos[b] = pos;
                    fullPaddedSeq[b].push_back(stepInputs[b]);
                    fullAttentionMask[b].push_back(1);
                    fullPositionIds[b].push_back(pos);
                }
                hasUnfedToken[b] = false;
            }

            if (kvCacheActive)
            {
                Mat inputMat = makeIntMatCol(stepInputs, inputIdsType);
                Mat maskMat = attentionMaskName.empty() ? Mat() : makeIntMat2D(fullAttentionMask, attentionMaskType);
                Mat posMat = positionIdsName.empty() ? Mat() : makeIntMatCol(stepPos, positionIdsType);
                forwardAndCaptureLogits(inputMat, maskMat, posMat);
            }
            else
            {
                Mat inputMat = makeIntMat2D(fullPaddedSeq, inputIdsType);
                Mat maskMat = attentionMaskName.empty() ? Mat() : makeIntMat2D(fullAttentionMask, attentionMaskType);
                Mat posMat = positionIdsName.empty() ? Mat() : makeIntMat2D(fullPositionIds, positionIdsType);
                forwardAndCaptureLogits(inputMat, maskMat, posMat);
            }
            needForwardBeforeSample = false;
        }

        tokenIds.assign(batchSize, -1);
        if (tokenTexts)
            tokenTexts->assign(batchSize, std::string());

        const bool isLastAllowedStep = (generatedSteps + 1 >= turnMaxNewTokens);
        bool anyProduced = false;
        bool anyFlushed = false;
        bool anyRemaining = false;

        for (int b = 0; b < batchSize; ++b)
        {
            if (laneFinished[b])
                continue;

            int nextId = sampleToken(b);
            if (stopTokenSet.count(nextId) > 0)
            {
                laneFinished[b] = true;
                hasUnfedToken[b] = false;
                if (tokenTexts)
                {
                    (*tokenTexts)[b] = decodeIncrementalDelta(b, true);
                    if (!(*tokenTexts)[b].empty())
                        anyFlushed = true;
                }
                continue;
            }

            tokenIds[b] = nextId;
            turnGeneratedTokens[b].push_back(nextId);
            fullHistory[b].push_back(nextId);
            lastTokenToFeed[b] = nextId;
            hasUnfedToken[b] = true;
            anyProduced = true;

            if (isLastAllowedStep)
            {
                laneFinished[b] = true;
                if (tokenTexts)
                    (*tokenTexts)[b] = decodeIncrementalDelta(b, true);
            }
            else
            {
                anyRemaining = true;
                if (tokenTexts)
                    (*tokenTexts)[b] = decodeIncrementalDelta(b, false);
            }
        }

        if (anyProduced)
            ++generatedSteps;

        allFinished = !anyRemaining;
        needForwardBeforeSample = !allFinished;

        if (!anyProduced && !anyFlushed)
        {
            tokenIds.clear();
            if (tokenTexts)
                tokenTexts->clear();
            return false;
        }

        return true;
    }

    std::vector<int> encodePrompt(const std::string& prompt, bool prependBos)
    {
        ensureTokenizer();
        std::vector<int> ids = tokenizer.encode(prompt);
        if (prependBos && bosToken >= 0 && (ids.empty() || ids.front() != bosToken))
            ids.insert(ids.begin(), bosToken);
        return ids;
    }
};

TextGenerationModel::TextGenerationModel()
    : impl(makePtr<Impl>())
{
}

TextGenerationModel::TextGenerationModel(const std::string& model,
                                         const std::string& tokenizerPath,
                                         int engine)
{
    CV_CheckFalse(model.empty(), "TextGenerationModel: model path must not be empty");
    Net network = (endsWithIgnoreCase(model, ".onnx") || engine != ENGINE_AUTO)
                      ? readNetFromONNX(model, engine)
                      : readNet(model);
    if (network.empty())
        CV_Error(Error::StsError, "TextGenerationModel: failed to load model from " + model);

    if (!tokenizerPath.empty())
        impl = makePtr<Impl>(network, Tokenizer::load(tokenizerPath));
    else
        impl = makePtr<Impl>(network);
}

TextGenerationModel::TextGenerationModel(const Net& network)
    : impl(makePtr<Impl>(network))
{
}

TextGenerationModel::TextGenerationModel(const Net& network, const Tokenizer& tokenizer)
    : impl(makePtr<Impl>(network, tokenizer))
{
}

TextGenerationModel& TextGenerationModel::setPreferableBackend(dnn::Backend backendId)
{
    CV_Assert(impl);
    impl->net.setPreferableBackend(backendId);
    return *this;
}

TextGenerationModel& TextGenerationModel::setPreferableTarget(dnn::Target targetId)
{
    CV_Assert(impl);
    impl->net.setPreferableTarget(targetId);
    return *this;
}

TextGenerationModel& TextGenerationModel::enableWinograd(bool useWinograd)
{
    CV_Assert(impl);
    impl->net.enableWinograd(useWinograd);
    return *this;
}

TextGenerationModel& TextGenerationModel::enableTF32(bool useTF32)
{
    CV_Assert(impl);
    impl->net.enableTF32(useTF32);
    return *this;
}

TextGenerationModel& TextGenerationModel::setTokenizer(const Tokenizer& tokenizer)
{
    CV_Assert(impl);
    impl->tokenizer = tokenizer;
    impl->hasTokenizer = true;
    return *this;
}

TextGenerationModel& TextGenerationModel::setInputNames(const std::string& inputIdsName,
                                                        const std::string& attentionMaskName,
                                                        const std::string& positionIdsName)
{
    CV_Assert(impl);
    CV_CheckFalse(inputIdsName.empty(), "TextGenerationModel: inputIdsName must not be empty");
    impl->customInputNames = true;
    impl->inputIdsName = inputIdsName;
    impl->attentionMaskName = attentionMaskName;
    impl->positionIdsName = positionIdsName;
    impl->inputIdsType = impl->resolveArgIntType(inputIdsName);
    impl->attentionMaskType = impl->resolveArgIntType(attentionMaskName);
    impl->positionIdsType = impl->resolveArgIntType(positionIdsName);
    return *this;
}

TextGenerationModel& TextGenerationModel::setOutputName(const std::string& logitsName)
{
    CV_Assert(impl);
    impl->customOutputName = true;
    impl->outputName = logitsName;
    return *this;
}

TextGenerationModel& TextGenerationModel::setMaxNewTokens(int maxNewTokens)
{
    CV_Assert(impl);
    CV_CheckGE(maxNewTokens, 0, "TextGenerationModel: maxNewTokens must be non-negative");
    impl->maxNewTokens = maxNewTokens;
    return *this;
}

int TextGenerationModel::getMaxNewTokens() const
{
    CV_Assert(impl);
    return impl->maxNewTokens;
}

TextGenerationModel& TextGenerationModel::setTemperature(float temperature)
{
    CV_Assert(impl);
    CV_CheckGE(temperature, 0.0f, "TextGenerationModel: temperature must be non-negative");
    impl->temperature = temperature;
    return *this;
}

float TextGenerationModel::getTemperature() const
{
    CV_Assert(impl);
    return impl->temperature;
}

TextGenerationModel& TextGenerationModel::setTopK(int topK)
{
    CV_Assert(impl);
    CV_CheckGE(topK, 0, "TextGenerationModel: topK must be non-negative");
    impl->topK = topK;
    return *this;
}

int TextGenerationModel::getTopK() const
{
    CV_Assert(impl);
    return impl->topK;
}

TextGenerationModel& TextGenerationModel::setTopP(float topP)
{
    CV_Assert(impl);
    CV_CheckGT(topP, 0.0f, "TextGenerationModel: topP must be in (0, 1]");
    CV_CheckLE(topP, 1.0f, "TextGenerationModel: topP must be in (0, 1]");
    impl->topP = topP;
    return *this;
}

float TextGenerationModel::getTopP() const
{
    CV_Assert(impl);
    return impl->topP;
}

TextGenerationModel& TextGenerationModel::setRepetitionPenalty(float penalty)
{
    CV_Assert(impl);
    CV_CheckGT(penalty, 0.0f, "TextGenerationModel: repetitionPenalty must be positive");
    impl->repetitionPenalty = penalty;
    return *this;
}

float TextGenerationModel::getRepetitionPenalty() const
{
    CV_Assert(impl);
    return impl->repetitionPenalty;
}

TextGenerationModel& TextGenerationModel::setSeed(int seed)
{
    CV_Assert(impl);
    impl->seed = seed;
    return *this;
}

int TextGenerationModel::getSeed() const
{
    CV_Assert(impl);
    return impl->seed;
}

TextGenerationModel& TextGenerationModel::setStopTokens(const std::vector<int>& stopTokenIds)
{
    CV_Assert(impl);
    impl->stopTokens = stopTokenIds;
    impl->stopTokenSet = std::unordered_set<int>(stopTokenIds.begin(), stopTokenIds.end());
    return *this;
}

std::vector<int> TextGenerationModel::getStopTokens() const
{
    CV_Assert(impl);
    return impl->stopTokens;
}

TextGenerationModel& TextGenerationModel::setBosToken(int bosTokenId)
{
    CV_Assert(impl);
    impl->bosToken = bosTokenId;
    return *this;
}

int TextGenerationModel::getBosToken() const
{
    CV_Assert(impl);
    return impl->bosToken;
}

TextGenerationModel& TextGenerationModel::setPadToken(int padTokenId)
{
    CV_Assert(impl);
    impl->padToken = padTokenId;
    return *this;
}

int TextGenerationModel::getPadToken() const
{
    CV_Assert(impl);
    return impl->padToken;
}

TextGenerationModel& TextGenerationModel::setUseKVCache(bool useKVCache)
{
    CV_Assert(impl);
    impl->useKVCache = useKVCache;
    return *this;
}

bool TextGenerationModel::getUseKVCache() const
{
    CV_Assert(impl);
    return impl->useKVCache;
}

void TextGenerationModel::reset()
{
    CV_Assert(impl);
    impl->reset();
}

void TextGenerationModel::start(const std::string& prompt)
{
    CV_Assert(impl);
    std::vector<int> ids = impl->encodePrompt(prompt, true);
    impl->startBatchTokens({ids});
}

void TextGenerationModel::startTokens(const std::vector<int>& promptIds)
{
    CV_Assert(impl);
    impl->startBatchTokens({promptIds});
}

void TextGenerationModel::appendPrompt(const std::string& prompt)
{
    CV_Assert(impl);
    std::vector<int> ids = impl->encodePrompt(prompt, false);
    impl->appendTokens(ids);
}

void TextGenerationModel::appendTokens(const std::vector<int>& tokenIds)
{
    CV_Assert(impl);
    impl->appendTokens(tokenIds);
}

std::string TextGenerationModel::step(int& tokenId)
{
    CV_Assert(impl);
    impl->ensureTokenizer();
    CV_CheckTrue(impl->active, "TextGenerationModel::step() called before start()");
    CV_CheckEQ(impl->batchSize, 1,
               "TextGenerationModel::step() requires a single-sequence session; use stepBatch() for batches");
    std::vector<int> ids;
    std::vector<std::string> texts;
    bool ok = impl->stepBatchImpl(ids, &texts);
    if (!ok)
    {
        tokenId = -1;
        return std::string();
    }
    tokenId = ids[0];
    return std::move(texts[0]);
}

bool TextGenerationModel::stepToken(int& tokenId)
{
    CV_Assert(impl);
    CV_CheckTrue(impl->active, "TextGenerationModel::stepToken() called before start() or startTokens()");
    CV_CheckEQ(impl->batchSize, 1,
               "TextGenerationModel::stepToken() requires a single-sequence session; use stepBatchTokens() for batches");
    std::vector<int> ids;
    bool ok = impl->stepBatchImpl(ids, nullptr);
    if (!ok)
    {
        tokenId = -1;
        return false;
    }
    tokenId = ids[0];
    return true;
}

std::string TextGenerationModel::generate(const std::string& prompt)
{
    start(prompt);
    std::string result;
    while (!isFinished())
    {
        int tokenId = -1;
        result += step(tokenId);
    }
    return result;
}

std::string TextGenerationModel::generate(const std::string& prompt,
                                          const std::function<bool(const std::string&)>& callback)
{
    start(prompt);
    std::string result;
    while (!isFinished())
    {
        int tokenId = -1;
        std::string piece = step(tokenId);
        result += piece;
        if (callback && !piece.empty())
        {
            if (!callback(piece))
                break;
        }
    }
    return result;
}

std::vector<int> TextGenerationModel::generateTokens(const std::vector<int>& promptIds)
{
    startTokens(promptIds);
    std::vector<int> out;
    int tokenId = -1;
    while (stepToken(tokenId))
        out.push_back(tokenId);
    return out;
}

void TextGenerationModel::startBatch(const std::vector<std::string>& prompts)
{
    CV_Assert(impl);
    CV_CheckFalse(prompts.empty(), "TextGenerationModel::startBatch(): prompts must not be empty");
    std::vector<std::vector<int>> batch;
    batch.reserve(prompts.size());
    for (const std::string& p : prompts)
        batch.push_back(impl->encodePrompt(p, true));
    impl->startBatchTokens(batch);
}

void TextGenerationModel::startBatchTokens(const std::vector<std::vector<int>>& promptIdsBatch)
{
    CV_Assert(impl);
    impl->startBatchTokens(promptIdsBatch);
}

bool TextGenerationModel::stepBatch(std::vector<int>& tokenIds, std::vector<std::string>& tokenTexts)
{
    CV_Assert(impl);
    impl->ensureTokenizer();
    return impl->stepBatchImpl(tokenIds, &tokenTexts);
}

bool TextGenerationModel::stepBatchTokens(std::vector<int>& tokenIds)
{
    CV_Assert(impl);
    return impl->stepBatchImpl(tokenIds, nullptr);
}

std::vector<std::string> TextGenerationModel::generateBatch(const std::vector<std::string>& prompts)
{
    startBatch(prompts);
    std::vector<std::string> results(prompts.size());
    std::vector<int> ids;
    std::vector<std::string> pieces;
    while (stepBatch(ids, pieces))
    {
        for (size_t i = 0; i < pieces.size(); ++i)
            results[i] += pieces[i];
    }
    return results;
}

std::vector<std::vector<int>> TextGenerationModel::generateBatchTokens(
    const std::vector<std::vector<int>>& promptIdsBatch)
{
    startBatchTokens(promptIdsBatch);
    std::vector<std::vector<int>> results(promptIdsBatch.size());
    std::vector<int> ids;
    while (stepBatchTokens(ids))
    {
        for (size_t i = 0; i < ids.size(); ++i)
        {
            if (ids[i] >= 0)
                results[i].push_back(ids[i]);
        }
    }
    return results;
}

bool TextGenerationModel::isFinished() const
{
    CV_Assert(impl);
    return impl->allFinished;
}

int TextGenerationModel::getGeneratedTokenCount() const
{
    CV_Assert(impl);
    return impl->generatedSteps;
}

CV__DNN_INLINE_NS_END
}  // namespace dnn
}  // namespace cv
