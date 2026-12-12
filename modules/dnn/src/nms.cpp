// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "nms.inl.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/2d.hpp>

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

void NMSBoxes(const std::vector<Rect>& bboxes, const std::vector<float>& scores,
                          const float score_threshold, const float nms_threshold,
                          std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

void NMSBoxes(const std::vector<Rect2d>& bboxes, const std::vector<float>& scores,
                          const float score_threshold, const float nms_threshold,
                          std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

static inline float rotatedRectIOU(const RotatedRect& a, const RotatedRect& b)
{
    std::vector<Point2f> inter;
    int res = rotatedRectangleIntersection(a, b, inter);
    if (inter.empty() || res == INTERSECT_NONE)
        return 0.0f;
    if (res == INTERSECT_FULL)
        return 1.0f;
    float interArea = contourArea(inter);
    return interArea / (a.size.area() + b.size.area() - interArea);
}

void NMSBoxes(const std::vector<RotatedRect>& bboxes, const std::vector<float>& scores,
              const float score_threshold, const float nms_threshold,
              std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rotatedRectIOU);
}

template<class Rect_t>
static inline void NMSBoxesBatchedImpl(const std::vector<Rect_t>& bboxes,
                                       const std::vector<float>& scores, const std::vector<int>& class_ids,
                                       const float score_threshold, const float nms_threshold,
                                       std::vector<int>& indices, const float eta, const int top_k)
{
    double x1, y1, x2, y2, max_coord = 0, min_coord = 0;
    for (int i = 0; i < bboxes.size(); i++)
    {
        x1 = bboxes[i].x;
        y1 = bboxes[i].y;
        x2 = x1 + bboxes[i].width;
        y2 = y1 + bboxes[i].height;

        max_coord = std::max(x1, max_coord);
        max_coord = std::max(y1, max_coord);
        max_coord = std::max(x2, max_coord);
        max_coord = std::max(y2, max_coord);
        min_coord = std::min(x1, min_coord);
        min_coord = std::min(y1, min_coord);
        min_coord = std::min(x2, min_coord);
        min_coord = std::min(y2, min_coord);
    }

    // calculate offset and add offset to each bbox
    std::vector<Rect_t> bboxes_offset;
    double offset;
    for (int i = 0; i < bboxes.size(); i++)
    {
        offset = class_ids[i] * (max_coord - min_coord + 1);
        bboxes_offset.push_back(
            Rect_t(bboxes[i].x + offset, bboxes[i].y + offset,
                   bboxes[i].width, bboxes[i].height)
        );
    }

    NMSFast_(bboxes_offset, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

void NMSBoxesBatched(const std::vector<Rect>& bboxes,
                     const std::vector<float>& scores, const std::vector<int>& class_ids,
                     const float score_threshold, const float nms_threshold,
                     std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), scores.size() == class_ids.size(), nms_threshold >= 0, eta > 0);

    NMSBoxesBatchedImpl(bboxes, scores, class_ids, score_threshold, nms_threshold, indices, eta, top_k);
}

void NMSBoxesBatched(const std::vector<Rect2d>& bboxes,
                     const std::vector<float>& scores, const std::vector<int>& class_ids,
                     const float score_threshold, const float nms_threshold,
                     std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), scores.size() == class_ids.size(), nms_threshold >= 0, eta > 0);

    NMSBoxesBatchedImpl(bboxes, scores, class_ids, score_threshold, nms_threshold, indices, eta, top_k);
}

// If the sampled proposals are concentrated in just a few regions, most
// high scores may decay together. Prefer the contiguous scan in that case.
// This estimate only selects an implementation, it never removes a box.
static bool preferSoftNMSScan(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                              float scoreThreshold)
{
    const int samples = 32;
    const int regions = 8;
    Rect anchors[regions];
    int count = 0, active = 0;
    for (int i = 0; i < samples; ++i)
    {
        const size_t idx = static_cast<size_t>(static_cast<long long>(scores.size()) * i / samples);
        if (scores[idx] < scoreThreshold)
            continue;
        ++active;
        const Rect& box = boxes[idx];
        int j = 0;
        for (; j < count; ++j)
        {
            const Rect overlap = box & anchors[j];
            if (2LL * overlap.width >= std::max(box.width, anchors[j].width) &&
                2LL * overlap.height >= std::max(box.height, anchors[j].height))
                break;
        }
        if (j == count)
        {
            if (count == regions)
                return false;
            anchors[count++] = box;
        }
    }
    // A zero cutoff keeps even fully suppressed boxes in contention. In
    // that case, prefer the heap if different regions can skip each other.
    if (scoreThreshold == 0.f && count > 1)
    {
        Rect common = anchors[0];
        for (int j = 1; j < count; ++j)
            common &= anchors[j];
        if (common.empty())
            return false;
    }
    return active >= samples / 4;
}

struct SoftNMSCandidate
{
    float score;
    int applied;
    size_t index;

    bool operator<(const SoftNMSCandidate& other) const
    {
        return score == other.score ? index > other.index : score < other.score;
    }
};

static void softNMSHeap(const std::vector<Rect>& bboxes, std::vector<SoftNMSCandidate>& heap,
                        std::vector<float>& updated_scores, float score_threshold,
                        float nms_threshold, std::vector<int>& indices, size_t top_k,
                        float sigma, bool linear)
{
    // A key includes exactly the first 'applied' decays. Every pending factor
    // is in [0, 1], so this key bounds the box's current score from above.
    const auto refresh = [&](SoftNMSCandidate& c)
    {
        const Rect& b = bboxes[c.index];
        for (int i = c.applied; i < static_cast<int>(indices.size()); ++i)
        {
            const Rect& a = bboxes[indices[i]];
            // A zero-overlap Gaussian update is an identity on normal scores.
            // Preserve the multiply for denormals when flush-to-zero is enabled.
            if ((linear || c.score >= std::numeric_limits<float>::min()) &&
                (static_cast<long long>(a.x) + a.width <= b.x ||
                 static_cast<long long>(b.x) + b.width <= a.x ||
                 static_cast<long long>(a.y) + a.height <= b.y ||
                 static_cast<long long>(b.y) + b.height <= a.y))
                continue;

            const float overlap = rectOverlap(a, b);
            if (linear)
            {
                if (overlap > nms_threshold)
                    c.score *= 1.f - overlap;
            }
            else
                c.score *= std::exp(-(overlap * overlap) / sigma);

            if (c.score < score_threshold)
                break;
        }
        c.applied = static_cast<int>(indices.size());
    };

    std::make_heap(heap.begin(), heap.end());
    // Limit repeated heap repairs to O(N) work per selection.
    size_t levels = 1;
    for (size_t n = heap.size(); n > 1; n /= 2)
        ++levels;
    size_t misses = 0, lastRefresh = 0, previousRefresh = 0;
    while (!heap.empty() && indices.size() < top_k)
    {
        std::pop_heap(heap.begin(), heap.end());
        SoftNMSCandidate c = heap.back();
        heap.pop_back();
        refresh(c);
        if (c.score >= score_threshold)
        {
            // No stale key outranks this exact score, including on ties.
            if (heap.empty() || !(c < heap.front()))
            {
                indices.push_back(static_cast<int>(c.index));
                updated_scores.push_back(c.score);
                misses = 0;
                continue;
            }
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end());
        }
        // If many keys are stale, finish this round in one linear pass.
        if (++misses * levels > heap.size())
        {
            size_t count = 0;
            for (SoftNMSCandidate& item : heap)
            {
                refresh(item);
                if (item.score >= score_threshold)
                    heap[count++] = item;
            }
            heap.resize(count);
            // All survivors have exact scores. Three full refreshes in five
            // rounds indicate sustained overlap, so let the scan take over.
            if (previousRefresh != 0 && indices.size() - previousRefresh <= 4)
                return;
            previousRefresh = lastRefresh;
            lastRefresh = indices.size();
            std::make_heap(heap.begin(), heap.end());
            misses = 0;
        }
    }
}

void softNMSBoxes(const std::vector<Rect>& bboxes,
                  const std::vector<float>& scores,
                  std::vector<float>& updated_scores,
                  const float score_threshold,
                  const float nms_threshold,
                  std::vector<int>& indices,
                  size_t top_k,
                  const float sigma,
                  SoftNMSMethod method)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
                nms_threshold >= 0, sigma >= 0);

    indices.clear();
    updated_scores.clear();

    // Keep the sequential ordering for non-finite inputs, an undefined
    // Gaussian factor (sigma == 0) or an unsupported method. The scan
    // also handles small inputs without the sampling and heap overhead.
    const bool linear = method == SoftNMSMethod::SOFTNMS_LINEAR;
    const bool canFilter = scores.size() >= 64 &&
        scores.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        (linear || (method == SoftNMSMethod::SOFTNMS_GAUSSIAN && sigma > 0)) &&
        std::all_of(scores.begin(), scores.end(), [](float s) { return std::isfinite(s); });
    if (canFilter && top_k == 1)
    {
        const auto it = std::max_element(scores.begin(), scores.end());
        if (*it >= score_threshold)
        {
            indices.push_back(static_cast<int>(it - scores.begin()));
            updated_scores.push_back(*it);
        }
        return;
    }

    bool useHeap = canFilter && !preferSoftNMSScan(bboxes, scores, score_threshold);
    std::vector<SoftNMSCandidate> candidates;
    candidates.reserve(scores.size());
    for (size_t i = 0; i < scores.size(); ++i)
    {
        if (canFilter && scores[i] < score_threshold)
            continue;
        if (useHeap)
        {
            // Keep the original overlap calculation for empty boxes and when
            // the sum of two signed areas might not be representable.
            const Rect& box = bboxes[i];
            if (box.empty() || static_cast<long long>(box.width) * box.height > std::numeric_limits<int>::max() / 2)
                useHeap = false;
        }
        candidates.push_back({scores[i], 0, i});
    }

    top_k = top_k == 0 ? candidates.size() : std::min(top_k, candidates.size());
    if (useHeap)
        softNMSHeap(bboxes, candidates, updated_scores, score_threshold, nms_threshold,
                    indices, top_k, sigma, linear);

    size_t start = 0;
    while (indices.size() < top_k && start < candidates.size())
    {
        auto it = std::max_element(candidates.begin() + start, candidates.end());
        const float bscore = it->score;
        const size_t bidx = it->index;

        if (bscore < score_threshold)
        {
            break;
        }

        // At a zero cutoff a fully suppressed tail is still returned, in index
        // order. Check the bits because DAZ can make subnormals compare equal
        // to zero even though a later multiplication would change their bits.
        if (canFilter && bscore == 0.f)
        {
            auto begin = candidates.begin() + start;
            const auto isZero = [](const SoftNMSCandidate& c)
            {
                Cv32suf value;
                value.f = c.score;
                return (value.u << 1) == 0;
            };
            // Probe the actual arithmetic unit. Downward rounding can make
            // 1 - 1 negative zero and flip signs during linear decay.
            const volatile float one = 1.f;
            if ((!linear || !std::signbit(one - 1.f)) && std::all_of(begin, candidates.end(), isZero))
            {
                const size_t count = std::min(top_k - indices.size(), candidates.size() - start);
                std::partial_sort(begin, begin + count, candidates.end(),
                                  [](const SoftNMSCandidate& a, const SoftNMSCandidate& b)
                                  {
                                      return a.index < b.index;
                                  });
                for (size_t i = 0; i < count; ++i)
                {
                    indices.push_back(static_cast<int>(begin[i].index));
                    updated_scores.push_back(begin[i].score);
                }
                return;
            }
        }

        indices.push_back(static_cast<int>(bidx));
        updated_scores.push_back(bscore);
        std::swap(candidates[start], *it); // first start elements are chosen

        for (size_t i = start + 1; i < candidates.size(); ++i)
        {
            float& bscore_i = candidates[i].score;
            const size_t bidx_i = candidates[i].index;

            if (bscore_i < score_threshold)
            {
                continue;
            }

            float overlap = rectOverlap(bboxes[bidx], bboxes[bidx_i]);

            switch (method)
            {
                case SoftNMSMethod::SOFTNMS_LINEAR:
                    if (overlap > nms_threshold)
                    {
                        bscore_i *= 1.f - overlap;
                    }
                    break;
                case SoftNMSMethod::SOFTNMS_GAUSSIAN:
                    bscore_i *= std::exp(-(overlap * overlap) / sigma);
                    break;
                default:
                    CV_Error(Error::StsBadArg, "Not supported SoftNMS method.");
            }
        }
        ++start;
    }
}

CV__DNN_INLINE_NS_END
}// dnn
}// cv
