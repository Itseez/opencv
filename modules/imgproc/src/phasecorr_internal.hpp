// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

#ifndef OPENCV_IMGPROC_PHASECORR_INTERNAL_HPP
#define OPENCV_IMGPROC_PHASECORR_INTERNAL_HPP

#include <opencv2/core.hpp>
#include <vector>

namespace cv
{

void fftShift(InputOutputArray _out);

} // namespace cv

#endif // OPENCV_IMGPROC_PHASECORR_INTERNAL_HPP