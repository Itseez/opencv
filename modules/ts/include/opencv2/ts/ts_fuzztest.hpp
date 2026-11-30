// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_TS_FUZZTEST_HPP
#define OPENCV_TS_FUZZTEST_HPP

#include <cstdint>
#include <limits>
#include <vector>

#include "fuzztest/fuzztest.h"
#include "opencv2/core.hpp"

namespace opencv_fuzztest {

// Creates a 2D matrix from a stream of random data.
// The size of the matrix is determined from the length of the data available.
// Domain of arbitrary OpenCV matrices, including empty matrices and Inf/NaN values.
inline auto Arbitrary2DMat() {
    auto depth = fuzztest::InRange(0, static_cast<int>(CV_64F));
    auto channels = fuzztest::InRange(1, 4);
    auto ratio = fuzztest::InRange(0.f, 1.f);
    auto bytes = fuzztest::Arbitrary<std::vector<uint8_t>>().WithMaxSize(4096);
    auto special_mode = fuzztest::InRange(0, 5);

    return fuzztest::Map(
        [](int depth, int channels, float ratio,
           const std::vector<uint8_t>& bytes, int special_mode) {
            if (special_mode == 0) {
                // Completely uninitialized empty matrix
                return cv::Mat();
            }

            unsigned int type = CV_MAKETYPE(depth, channels);
            size_t bytes_per_pixel = CV_ELEM_SIZE(type);
            if (bytes_per_pixel == 0)
                return cv::Mat();

            if (special_mode == 1) {
                // Empty matrix with specific dimension and type
                int w = (bytes.size() > 0) ? static_cast<int>(bytes[0] % 32) : 0;
                return cv::Mat(0, w, type);
            }

            // Compute the maximum number of pixels left.
            const int pixels = static_cast<int>(bytes.size() / bytes_per_pixel);
            int width = static_cast<int>(std::round(pixels * ratio));
            int height = (width == 0) ? 0 : pixels / width;

            if (width == 0 || height == 0) {
                return cv::Mat(height, width, type);
            }

            cv::Mat mat(height, width, type, const_cast<uint8_t*>(bytes.data()));
            mat = mat.clone();

            if (special_mode == 2 && (depth == CV_32F || depth == CV_64F)) {
                // Explicitly generate Inf / NaN / 0.0 values
                if (depth == CV_32F) {
                    float* ptr = mat.ptr<float>();
                    size_t total = static_cast<size_t>(mat.rows * mat.cols * mat.channels());
                    for (size_t i = 0; i < total; ++i) {
                        if (i % 4 == 0)
                            ptr[i] = std::numeric_limits<float>::quiet_NaN();
                        else if (i % 4 == 1)
                            ptr[i] = std::numeric_limits<float>::infinity();
                        else if (i % 4 == 2)
                            ptr[i] = -std::numeric_limits<float>::infinity();
                        else
                            ptr[i] = 0.0f;
                    }
                } else {
                    double* ptr = mat.ptr<double>();
                    size_t total = static_cast<size_t>(mat.rows * mat.cols * mat.channels());
                    for (size_t i = 0; i < total; ++i) {
                        if (i % 4 == 0)
                            ptr[i] = std::numeric_limits<double>::quiet_NaN();
                        else if (i % 4 == 1)
                            ptr[i] = std::numeric_limits<double>::infinity();
                        else if (i % 4 == 2)
                            ptr[i] = -std::numeric_limits<double>::infinity();
                        else
                            ptr[i] = 0.0;
                    }
                }
            }

            return mat;
        },
        depth, channels, ratio, bytes, special_mode);
}

// Creates an arbitrary Matx according to the input types.
template <typename T, int rows, int cols>
inline auto ArbitraryMatx() {
    auto bytes = fuzztest::Arbitrary<std::vector<T>>().WithSize(rows * cols);

    return fuzztest::Map(
        [](const std::vector<T>& bytes) {
            cv::Matx<T, rows, cols> mat(const_cast<T*>(bytes.data()));
            // A clone is automatically done (no internal pointer in Matx).
            return mat;
        },
        bytes);
}

// Domain of arbitrary cv::Scalar
inline auto ArbitraryScalar() {
    return fuzztest::Map(
        [](double v0, double v1, double v2, double v3, int mode) {
            if (mode == 1) {
                return cv::Scalar(std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  0.0);
            }
            return cv::Scalar(v0, v1, v2, v3);
        },
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::InRange(0, 4));
}

// Domain of arbitrary cv::Size
inline auto ArbitrarySize() {
    return fuzztest::Map(
        [](int w, int h) {
            return cv::Size(w, h);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::Point
inline auto ArbitraryPoint() {
    return fuzztest::Map(
        [](int x, int y) {
            return cv::Point(x, y);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::Point2f
inline auto ArbitraryPoint2f() {
    return fuzztest::Map(
        [](float x, float y) {
            return cv::Point2f(x, y);
        },
        fuzztest::Arbitrary<float>(),
        fuzztest::Arbitrary<float>());
}

// Domain of arbitrary cv::Rect
inline auto ArbitraryRect() {
    return fuzztest::Map(
        [](int x, int y, int w, int h) {
            return cv::Rect(x, y, w, h);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::Point3f
inline auto ArbitraryPoint3f() {
    return fuzztest::Map(
        [](float x, float y, float z) {
            return cv::Point3f(x, y, z);
        },
        fuzztest::Arbitrary<float>(),
        fuzztest::Arbitrary<float>(),
        fuzztest::Arbitrary<float>());
}

// Domain of arbitrary cv::Point3d
inline auto ArbitraryPoint3d() {
    return fuzztest::Map(
        [](double x, double y, double z) {
            return cv::Point3d(x, y, z);
        },
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>());
}

// Domain of arbitrary cv::Point3i
inline auto ArbitraryPoint3i() {
    return fuzztest::Map(
        [](int x, int y, int z) {
            return cv::Point3i(x, y, z);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::TermCriteria
inline auto ArbitraryTermCriteria() {
    return fuzztest::Map(
        [](int type, int maxCount, double epsilon) {
            return cv::TermCriteria(type, maxCount, epsilon);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::InRange(1, 100),
        fuzztest::InRange(1e-6, 1.0));
}

// Domain of arbitrary cv::Point2d
inline auto ArbitraryPoint2d() {
    return fuzztest::Map(
        [](double x, double y) {
            return cv::Point2d(x, y);
        },
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>());
}

// Domain of arbitrary cv::Size2f
inline auto ArbitrarySize2f() {
    return fuzztest::Map(
        [](float w, float h) {
            return cv::Size2f(w, h);
        },
        fuzztest::Arbitrary<float>(),
        fuzztest::Arbitrary<float>());
}

// Domain of arbitrary cv::Size2d
inline auto ArbitrarySize2d() {
    return fuzztest::Map(
        [](double w, double h) {
            return cv::Size2d(w, h);
        },
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>());
}

// Domain of arbitrary cv::Rect2d
inline auto ArbitraryRect2d() {
    return fuzztest::Map(
        [](double x, double y, double w, double h) {
            return cv::Rect2d(x, y, w, h);
        },
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>(),
        fuzztest::Arbitrary<double>());
}

// Domain of arbitrary cv::RotatedRect
inline auto ArbitraryRotatedRect() {
    return fuzztest::Map(
        [](cv::Point2f c, cv::Size2f s, float a) {
            return cv::RotatedRect(c, s, a);
        },
        ArbitraryPoint2f(),
        ArbitrarySize2f(),
        fuzztest::Arbitrary<float>());
}

// Domain of arbitrary cv::Range
inline auto ArbitraryRange() {
    return fuzztest::Map(
        [](int s, int e) {
            return cv::Range(s, e);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::KeyPoint
inline auto ArbitraryKeyPoint() {
    return fuzztest::Map(
        [](cv::Point2f pt, float size, float angle, float response, int octave, int class_id) {
            return cv::KeyPoint(pt, size, angle, response, octave, class_id);
        },
        ArbitraryPoint2f(),
        fuzztest::InRange(0.f, 100.f),
        fuzztest::InRange(-1.f, 360.f),
        fuzztest::Arbitrary<float>(),
        fuzztest::InRange(0, 10),
        fuzztest::Arbitrary<int>());
}

// Domain of arbitrary cv::DMatch
inline auto ArbitraryDMatch() {
    return fuzztest::Map(
        [](int queryIdx, int trainIdx, int imgIdx, float distance) {
            return cv::DMatch(queryIdx, trainIdx, imgIdx, distance);
        },
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<int>(),
        fuzztest::Arbitrary<float>());
}

// Domain of arbitrary cv::Vec<T, cn>
template <typename T, int cn>
inline auto ArbitraryVec() {
    return fuzztest::Map(
        [](const std::vector<T>& values) {
            cv::Vec<T, cn> v;
            for (int i = 0; i < cn; ++i)
                v[i] = values[i];
            return v;
        },
        fuzztest::Arbitrary<std::vector<T>>().WithSize(cn));
}

// Domain of arbitrary vector of cv::Mat
inline auto ArbitraryVector2DMat() {
    return fuzztest::VectorOf(Arbitrary2DMat());
}

// Initializes OpenCV to throw on errors and not redirect errors.
void InitializeOpenCV();

} // namespace opencv_fuzztest

#endif // OPENCV_TS_FUZZTEST_HPP
