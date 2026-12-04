// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

#include <algorithm>
#include <random>

namespace opencv_test {

// Parameters are eligible scores, top_k and score order (0=random, 1=ascending, 2=tied).
typedef TestBaseWithParam<tuple<int, int, int> > NMSBoxesTopK;

PERF_TEST_P(NMSBoxesTopK, rect,
    testing::Values(
        make_tuple(128, 32, 0),
        make_tuple(255, 63, 0), make_tuple(255, 64, 0),
        make_tuple(256, 64, 0), make_tuple(256, 1, 0),
        make_tuple(256, 65, 0), make_tuple(256, 255, 0), make_tuple(256, 0, 0),
        make_tuple(256, 64, 1), make_tuple(256, 64, 2),
        make_tuple(8400, 32, 0), make_tuple(8400, 300, 0),
        make_tuple(8400, 32, 1), make_tuple(8400, 32, 2)))
{
    const int eligible = get<0>(GetParam());
    const int topK = get<1>(GetParam());
    const int scoreOrder = get<2>(GetParam());
    const float scoreThreshold = 0.25f;
    std::mt19937 rng(0x27cd66b5);
    std::vector<Rect> boxes;
    std::vector<float> scores;
    // Add a small number of filtered scores to exercise the public filtering step.
    // Exactly 'eligible' scores exceed the threshold, including at gate boundaries.
    for (int i = 0; i < eligible + 16; ++i)
    {
        const int group = static_cast<int>(rng() % 160);
        const int x = (group % 16) * 42 + static_cast<int>(rng() % 35);
        const int y = (group / 16) * 42 + static_cast<int>(rng() % 35);
        const int size = 20 + static_cast<int>(rng() % 70);
        boxes.emplace_back(x, y, size, size + static_cast<int>(rng() % 7));
        const unsigned randomScore = rng() % 65536;
        float score = 0.5f + static_cast<float>(randomScore) / 131072.0f;
        if (scoreOrder == 1)
            score = 0.5f + 0.5f * static_cast<float>(i) / static_cast<float>(eligible);
        if (scoreOrder == 2)
            score = 0.75f;
        scores.push_back(i < eligible ? score : scoreThreshold);
    }
    ASSERT_EQ(eligible, static_cast<int>(std::count_if(scores.begin(), scores.end(),
              [scoreThreshold](float score) { return score > scoreThreshold; })));

    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, scoreThreshold, 0.5f, indices, 1.0f, topK);
    }
    SANITY_CHECK_NOTHING();
}

} // namespace opencv_test
