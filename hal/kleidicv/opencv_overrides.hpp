// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Included after kleidicv_hal.h to decline calls where KleidiCV differs from OpenCV.

#if defined(OPENCV_IMGPROC_HAL_REPLACEMENT_HPP) && !defined(OPENCV_KLEIDICV_IMGPROC_OVERRIDES_HPP)
#define OPENCV_KLEIDICV_IMGPROC_OVERRIDES_HPP

// KleidiCV INTER_NEAREST rounds half coordinates differently from cvRound
static inline int opencv_kleidicv_warpPerspective(
    int src_type, const uchar *src_data, size_t src_step, int src_width, int src_height,
    uchar *dst_data, size_t dst_step, int dst_width, int dst_height,
    const double M[9], int interpolation, int borderType, const double borderValue[4])
{
    if (interpolation == CV_HAL_INTER_NEAREST)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;
    return kleidicv_warp_perspective_with_fallback(src_type, src_data, src_step, src_width, src_height,
        dst_data, dst_step, dst_width, dst_height, M, interpolation, borderType, borderValue);
}

#undef cv_hal_warpPerspective
#define cv_hal_warpPerspective opencv_kleidicv_warpPerspective

#endif
