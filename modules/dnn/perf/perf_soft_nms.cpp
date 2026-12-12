// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test {

// Proposal count, maximum outputs, number of spatial clusters, Gaussian decay.
typedef TestBaseWithParam<tuple<int, int, int, bool> > SoftNMSBoxesPerf;

PERF_TEST_P(SoftNMSBoxesPerf, rect,
    testing::Values(
        make_tuple(32, 0, 8, false), make_tuple(32, 0, 8, true),
        make_tuple(1024, 0, 160, false), make_tuple(1024, 0, 160, true),
        make_tuple(8400, 300, 1, false), make_tuple(8400, 300, 1, true),
        make_tuple(8400, 300, 12, false), make_tuple(8400, 300, 12, true),
        make_tuple(8400, 300, 160, false), make_tuple(8400, 300, 160, true)))
{
    const int count = get<0>(GetParam());
    const int topK = get<1>(GetParam());
    const int groups = get<2>(GetParam());
    const SoftNMSMethod method = get<3>(GetParam()) ? SoftNMSMethod::SOFTNMS_GAUSSIAN
                                                   : SoftNMSMethod::SOFTNMS_LINEAR;
    RNG& rng = theRNG();
    std::vector<Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < count; ++i)
    {
        const int group = rng.uniform(0, groups);
        const int jitter = groups <= 12 ? 5 : 35;
        const int x = (group % 16) * 42 + rng.uniform(0, jitter);
        const int y = (group / 16) * 42 + rng.uniform(0, jitter);
        const int size = rng.uniform(groups <= 12 ? 80 : 20, 90);
        boxes.emplace_back(x, y, size, size + rng.uniform(0, 7));
        scores.push_back(rng.uniform(0.f, 1.f));
    }
    std::vector<int> indices;
    std::vector<float> updated;
    TEST_CYCLE()
    {
        softNMSBoxes(boxes, scores, updated, 0.25f, 0.5f, indices, topK, 0.5f, method);
    }
    SANITY_CHECK_NOTHING();
}

// A zero cutoff keeps suppressed scores eligible until every box is returned.
PERF_TEST(SoftNMSBoxesDense, linearZeroCutoff)
{
    RNG& rng = theRNG();
    std::vector<Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < 512; ++i)
    {
        const int x = rng.uniform(0, 350);
        const int y = rng.uniform(0, 350);
        boxes.emplace_back(x, y, 600, 600);
        scores.push_back(rng.uniform(0.f, 1.f));
    }
    std::vector<int> indices;
    std::vector<float> updated;
    TEST_CYCLE()
    {
        softNMSBoxes(boxes, scores, updated, 0.f, 0.2f, indices, 0, 0.5f, SoftNMSMethod::SOFTNMS_LINEAR);
    }
    ASSERT_EQ(boxes.size(), indices.size());
    SANITY_CHECK_NOTHING();
}

// A few distant proposals can make an otherwise dense input look sparse.
PERF_TEST(SoftNMSBoxesDense, gaussianWithOutliers)
{
    std::vector<Rect> boxes(4096, Rect(0, 0, 100, 100));
    std::vector<float> scores(boxes.size(), 1.f);
    for (int i = 0; i < 9; ++i)
    {
        boxes[i * 128].x = 1024 + 200 * i;
        scores[i * 128] = 0.9f;
    }
    std::vector<int> indices;
    std::vector<float> updated;
    TEST_CYCLE()
    {
        softNMSBoxes(boxes, scores, updated, 0.f, 0.5f, indices, 300, 1000.f, SoftNMSMethod::SOFTNMS_GAUSSIAN);
    }
    ASSERT_EQ(300u, indices.size());
    SANITY_CHECK_NOTHING();
}

} // namespace opencv_test
