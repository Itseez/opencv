// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_KERNELS_HPP

// Non-CPU HAL, GPU, core: what the kernel translation units of its families share.

//! returns fn<esz>(...) for the element sizes supportedElementSize() accepts
#define CV_ACCEL_GPU_BY_SIZE(fn, ...) \
    switch (esz) \
    { \
    case 1: return fn<1>(__VA_ARGS__); \
    case 2: return fn<2>(__VA_ARGS__); \
    case 3: return fn<3>(__VA_ARGS__); \
    case 4: return fn<4>(__VA_ARGS__); \
    case 6: return fn<6>(__VA_ARGS__); \
    case 8: return fn<8>(__VA_ARGS__); \
    case 12: return fn<12>(__VA_ARGS__); \
    case 16: return fn<16>(__VA_ARGS__); \
    case 24: return fn<24>(__VA_ARGS__); \
    case 32: return fn<32>(__VA_ARGS__); \
    default: return CV_GPU(ErrorInvalidValue); \
    }

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_KERNELS_HPP
