// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#pragma once

// Private header: small geometric helpers shared by the marker and fractal detectors of aruco2.

#include <opencv2/core.hpp>
#include "opencv2/imgproc.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace cv {
namespace aruco2 {
namespace detail {

/** @brief Maps points of the unit square [0,1]x[0,1] to the quadrilateral given by 4 corners
 * (the unit square corners (0,0), (1,0), (1,1) and (0,1) go to out[0], out[1], out[2] and out[3]).
 */
struct Homographer {
    /** @param out pointer to the 4 corners of the quadrilateral */
    explicit Homographer(const cv::Point2f *out) {
        // closed-form square-to-quad homography (Heckbert), as in aruco2detect.cl
        const double x0 = out[0].x, y0 = out[0].y, x1 = out[1].x, y1 = out[1].y;
        const double x2 = out[2].x, y2 = out[2].y, x3 = out[3].x, y3 = out[3].y;
        const double dx1 = x1 - x2, dx2 = x3 - x2, sx = x0 - x1 + x2 - x3;
        const double dy1 = y1 - y2, dy2 = y3 - y2, sy = y0 - y1 + y2 - y3;
        const double det = dx1 * dy2 - dx2 * dy1;
        double g = 0, h = 0;
        if (std::abs(det) > 1e-12 && (sx != 0 || sy != 0)) {   // projective; otherwise affine
            g = (sx * dy2 - sy * dx2) / det;
            h = (sy * dx1 - sx * dy1) / det;
        }
        m[0] = x1 - x0 + g * x1; m[1] = x3 - x0 + h * x3; m[2] = x0;
        m[3] = y1 - y0 + g * y1; m[4] = y3 - y0 + h * y3; m[5] = y0;
        m[6] = g;                m[7] = h;                m[8] = 1;
    }
    explicit Homographer(const std::vector<cv::Point2f> &out) : Homographer(checked(out)) {}
    cv::Point2f operator()(const cv::Point2f &p) const {
        const double a = m[0] * p.x + m[1] * p.y + m[2];
        const double b = m[3] * p.x + m[4] * p.y + m[5];
        const double c = m[6] * p.x + m[7] * p.y + m[8];
        return cv::Point2f(float(a / c), float(b / c));
    }
    double m[9]; ///< row-major 3x3 homography
private:
    static const cv::Point2f *checked(const std::vector<cv::Point2f> &out) {
        CV_Assert(out.size() == 4);
        return out.data();
    }
};

/** @brief Exact radius search over a fixed set of 2D points, bucketed in a uniform grid.
 *
 * Replaces the cv::flann kd-tree for the small radius queries of the detectors.
 */
class PointGrid {
public:
    /** @param cellSize side of the grid cells; use the search radius */
    PointGrid(const std::vector<cv::Point2f> &points, float cellSize) : pts_(points), cell_(std::max(cellSize, 1e-3f)) {
        cells_.reserve(pts_.size());
        for (size_t i = 0; i < pts_.size(); i++)
            if (isValid(pts_[i])) // a NaN, infinite or huge point can never be found
                cells_.emplace_back(key(cellOf(pts_[i].x), cellOf(pts_[i].y)), (int)i);
        std::sort(cells_.begin(), cells_.end());
    }
    /** @brief Indices of the points whose squared distance to q is <= radiusSq, closest first (ties by index),
     * at most maxResults of them. Returns their number. */
    int radiusSearch(const cv::Point2f &q, float radiusSq, int maxResults, std::vector<int> &indices) const {
        indices.clear();
        found_.clear();
        if (maxResults <= 0 || cells_.empty() || !(radiusSq >= 0) || !(radiusSq <= MAX_COORD) || !isValid(q))
            return 0;
        const float r = std::sqrt(radiusSq);
        const int64_t cx0 = cellOf(q.x - r), cx1 = cellOf(q.x + r);
        const int64_t cy0 = cellOf(q.y - r), cy1 = cellOf(q.y + r);
        for (int64_t cy = cy0; cy <= cy1; cy++)
            for (int64_t cx = cx0; cx <= cx1; cx++) {
                auto range = std::equal_range(cells_.begin(), cells_.end(), std::make_pair(key(cx, cy), -1),
                                              [](const std::pair<uint64_t, int> &a, const std::pair<uint64_t, int> &b) { return a.first < b.first; });
                for (auto it = range.first; it != range.second; ++it) {
                    const cv::Point2f d = pts_[it->second] - q;
                    const float d2 = d.x * d.x + d.y * d.y;
                    if (d2 <= radiusSq)
                        found_.emplace_back(d2, it->second);
                }
            }
        std::sort(found_.begin(), found_.end());
        const size_t n = std::min(found_.size(), (size_t)maxResults);
        for (size_t i = 0; i < n; i++)
            indices.push_back(found_[i].second);
        return (int)n;
    }
private:
    static constexpr float MAX_COORD = 1e9f;
    // false for NaN, infinite and huge coordinates, which would overflow the cell index
    static bool isValid(const cv::Point2f &p) { return std::abs(p.x) <= MAX_COORD && std::abs(p.y) <= MAX_COORD; }
    int64_t cellOf(float v) const { return (int64_t)std::floor(v / cell_); }
    static uint64_t key(int64_t cx, int64_t cy) { return ((uint64_t)cy << 32) ^ (uint64_t)(uint32_t)cx; }
    std::vector<cv::Point2f> pts_;
    float cell_;
    std::vector<std::pair<uint64_t, int>> cells_;            ///< (cell key, point index), sorted
    mutable std::vector<std::pair<float, int>> found_;      ///< scratch buffer of radiusSearch
};

/** @brief Bilinear interpolation of a CV_8UC1 image at a subpixel position.
 *
 * Returns 0 when the 2x2 neighbourhood of the point is not fully inside the image.
 */
inline float getSubpixelValue(const cv::Mat &im_grey, const cv::Point2f &p) {
    const int ix = cvFloor(p.x);
    const int iy = cvFloor(p.y);
    // The 2x2 patch (ix..ix+1, iy..iy+1) must lie inside the image
    if (ix < 0 || iy < 0 || ix >= im_grey.cols - 1 || iy >= im_grey.rows - 1)
        return 0.0f;
    const float dx = p.x - ix;
    const float dy = p.y - iy;
    const uchar *ptr = im_grey.ptr<uchar>(iy) + ix;
    const size_t step = im_grey.step;
    const float top = ptr[0] + dx * (float(ptr[1]) - float(ptr[0]));
    const float bot = ptr[step] + dx * (float(ptr[step + 1]) - float(ptr[step]));
    return top + dy * (bot - top);
}

/** @brief Orders the 4 corners of a quadrilateral clockwise (in image coordinates, Y down),
 * keeping the first corner.
 */
inline void sortCornersClockwise(std::vector<cv::Point2f> &corners) {
    CV_DbgAssert(corners.size() == 4);
    const double dx1 = corners[1].x - corners[0].x;
    const double dy1 = corners[1].y - corners[0].y;
    const double dx2 = corners[2].x - corners[0].x;
    const double dy2 = corners[2].y - corners[0].y;
    // if the third point is on the left side of the line from the first to the second one,
    // the corners are anti-clockwise
    if ((dx1 * dy2) - (dy1 * dx2) < 0.0)
        std::swap(corners[1], corners[3]);
}

} // namespace detail
} // namespace aruco2
} // namespace cv
