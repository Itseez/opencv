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

#ifdef CV_ACCEL_GPU_JIT_HOST
namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels { namespace {

//! the element type T of the kernels' templates, as their name expressions spell it
template<typename T> const char* jitTypeName();
template<> inline const char* jitTypeName<unsigned char>() { return "unsigned char"; }
template<> inline const char* jitTypeName<unsigned short>() { return "unsigned short"; }
template<> inline const char* jitTypeName<short>() { return "short"; }
template<> inline const char* jitTypeName<float>() { return "float"; }

//! the name expression of the instance @p kernel<@p args>
inline std::string jitKernel(const char* kernel, const std::string& args)
{
    return "&" + jitQualified(std::string(kernel) + "<" + args + " >");
}

}}}}} // namespace cv::accel::CV_GPU_NS::kernels::<anonymous>
#endif

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_KERNELS_HPP
