// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP

// Non-CPU HAL, GPU, imgproc: what its kernels and operations share, then the declarations of each family. Images are
// of @p depth (CV_8U, ...) with @p cn channels; borders are cv::BorderTypes.

#include <string.h>

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

/** @brief The compile-time configuration of the imgproc patch kernels: a thread computes @p PX x @p PY output
pixels, and reads each input once for the whole patch along the direction a filter runs. */
template<int PX_, int PY_>
struct PatchConfig
{
    enum { PX = PX_, PY = PY_ };
    static VariantInfo info()
    {
        static const Param params[] = { { "px", PX, 0, 0, 0, 0 }, { "py", PY, 0, 0, 0, 0 } };
        const VariantInfo v = { params, 2 };
        return v;
    }
};

//! the run-time parameter of the patch kernels, LaunchConfig::params[0]: the patches a thread covers down the image,
//! which makes the grid that many times shorter
enum { PATCH_LOOPY = 0 };

/** @brief The shape of a patch kernel over the @p w.rows x @p w.cols output: 2-D blocks of patches, and a grid of at
most MAX_GRID_Y rows, which the kernels loop beyond. */
template<typename Config>
inline LaunchShape patchShape(const Workload& w, const LaunchConfig& l)
{
    LaunchShape s;
    const long long loopY = l.params[PATCH_LOOPY] < 1 ? 1 : l.params[PATCH_LOOPY];
    const long long gy = blocksFor(w.rows, (long long)l.blockY * Config::PY * loopY);
    s.grid[0] = (unsigned)blocksFor(w.cols, (long long)l.blockX * Config::PX);
    s.grid[1] = (unsigned)(gy < MAX_GRID_Y ? gy : MAX_GRID_Y);
    s.block[0] = (unsigned)l.blockX;
    s.block[1] = (unsigned)l.blockY;
    s.block[2] = (unsigned)l.blockZ;
    return s;
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#include "smooth.hpp"
#include "warp.hpp"

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_COMMON_HPP
