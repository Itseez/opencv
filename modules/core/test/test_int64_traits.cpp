// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

template<typename T>
void testInt64Construction()
{
    const T low = std::numeric_limits<T>::min();
    const T high = std::numeric_limits<T>::max();
    const T large = T(1) << 40;
    const cv::Vec<T, 4> vec(low, T(0), large, high);
    const cv::Mat_<T> fromVec(vec);
    ASSERT_EQ(4, fromVec.rows);
    ASSERT_EQ(1, fromVec.cols);
    ASSERT_EQ(cv::traits::Type<T>::value, fromVec.type());
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(vec[i], fromVec(i));

    const cv::Matx<T, 2, 2> matx(low, T(0), large, high);
    const cv::Mat_<T> fromMatx(matx);
    ASSERT_EQ(2, fromMatx.rows);
    ASSERT_EQ(2, fromMatx.cols);
    ASSERT_EQ(cv::traits::Type<T>::value, fromMatx.type());
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
            EXPECT_EQ(matx(y, x), fromMatx(y, x));
}

TEST(Core_Mat, int64Construction)
{
    testInt64Construction<int64_t>();
}

TEST(Core_Mat, uint64Construction)
{
    testInt64Construction<uint64_t>();
}

}} // namespace
