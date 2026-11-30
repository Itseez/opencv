// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_KERNELS_HPP

// Non-CPU HAL, GPU, imgproc: what the kernel translation units of its families share.

//! returns fn<T, cn>(...) for 1 to 4 channels
#define CV_ACCEL_GPU_BY_CN(fn, T, ...) \
    switch (cn) \
    { \
    case 1: return fn<T, 1>(__VA_ARGS__); \
    case 2: return fn<T, 2>(__VA_ARGS__); \
    case 3: return fn<T, 3>(__VA_ARGS__); \
    case 4: return fn<T, 4>(__VA_ARGS__); \
    default: return CV_GPU(ErrorInvalidValue); \
    }

//! returns fn<T, cn>(...) as bool for 1 to 4 channels, false for more
#define CV_ACCEL_GPU_BY_CN_BOOL(fn, T, ...) \
    switch (cn) \
    { \
    case 1: return fn<T, 1>(__VA_ARGS__); \
    case 2: return fn<T, 2>(__VA_ARGS__); \
    case 3: return fn<T, 3>(__VA_ARGS__); \
    case 4: return fn<T, 4>(__VA_ARGS__); \
    default: return false; \
    }

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_KERNELS_HPP
