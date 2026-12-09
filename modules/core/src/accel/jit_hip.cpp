// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "cvconfig.h"
#if defined(HAVE_HIP) && defined(OPENCV_ACCEL_HIP_JIT)
#define CV_ACCEL_GPU_HIP
#include "gpu/jit.impl.hpp"
#endif
