// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef OPENCV_CONNECTEDCOMPONENTS_BACKGROUND_HPP
#define OPENCV_CONNECTEDCOMPONENTS_BACKGROUND_HPP

#include "opencv2/core.hpp"

#include <algorithm>
#include <cstring>

namespace cv {
namespace connectedcomponents {

// Spaghetti treats every nonzero byte as foreground, including signed input.
static inline Rect backgroundBounds(const Mat& img)
{
    int top = 0, bottom = img.rows - 1;
    int left = 0, right = img.cols - 1;
    if (img.ptr<uchar>(top)[left] == 0 && img.ptr<uchar>(bottom)[right] == 0)
        return Rect(0, 0, img.cols, img.rows);

    const uchar* topZero = nullptr;
    for (; top < img.rows; ++top)
    {
        topZero = static_cast<const uchar*>(std::memchr(img.ptr<uchar>(top), 0, img.cols));
        if (topZero)
            break;
    }
    if (!topZero)
        return Rect();

    const uchar* bottomZero = topZero;
    for (; bottom > top; --bottom)
    {
        const uchar* zero = static_cast<const uchar*>(std::memchr(img.ptr<uchar>(bottom), 0, img.cols));
        if (zero)
        {
            bottomZero = zero;
            break;
        }
    }

    const int topColumn = static_cast<int>(topZero - img.ptr<uchar>(top));
    const int bottomColumn = static_cast<int>(bottomZero - img.ptr<uchar>(bottom));
    left = std::min(topColumn, bottomColumn);
    right = std::max(topColumn, bottomColumn);

    // Only search outside the bounds already established by a zero.
    for (int r = top; r <= bottom && (left > 0 || right < img.cols - 1); ++r)
    {
        const uchar* row = img.ptr<uchar>(r);
        const uchar* first = static_cast<const uchar*>(std::memchr(row, 0, left));
        if (first)
            left = static_cast<int>(first - row);
        if (std::memchr(row + right + 1, 0, img.cols - right - 1))
        {
            int c = img.cols - 1;
            while (row[c] != 0)
                --c;
            right = c;
        }
    }
    return Rect(left, top, right - left + 1, bottom - top + 1);
}

}
}

#endif
