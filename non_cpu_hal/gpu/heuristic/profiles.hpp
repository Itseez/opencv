// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP

// Non-CPU HAL, GPU: the calibrated efficiencies of the architectures the heuristic was fitted on (compiled with the
// GPU backend). An entry is per architecture, never per product: it scales the theoretical throughputs of any GPU of
// that architecture. calibration/ (README.md) measures, fits and writes these rows.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

// arch, dram, cache, memInstr, shared, fp, integer, launchUs, barrierCycles, blockCycles, workspaceUs, latencyCycles,
// cacheMB, latencyKB, issueWarps, tailWeight, overlap, trusted kernels. Fitted on an RTX 4080 (sm_89) and a Radeon
// 8060S (gfx1151) to 25,000 measured launches each; the first row, for any other GPU of the runtime, takes the fitted
// coefficients of its sibling but trusts no kernel, as nothing was validated there.
const Calibration CALIBRATIONS[] = {
#ifdef CV_ACCEL_GPU_HIP
    { "hip",
      3.255, 3.599, 9.084, 9.085, 0.285, 0.5158, 2.037, 509.5, 81.6, 2.083, 1057, 63.28, 2, 49.53, 1.33, 1.359,
      "" },
    { "gfx1151",
      3.255, 3.599, 9.084, 9.085, 0.285, 0.5158, 2.037, 509.5, 81.6, 2.083, 1057, 63.28, 2, 49.53, 1.33, 1.359,
      "warpAffine" },
#else
    { "cuda",
      1.035, 2.36, 0.513, 20.3, 0.1302, 0.5053, 1.408, 229, 40.5, 1.603, 200, 105.1, 2, 26.56, 1.293, 2.552,
      "" },
    { "sm_89",
      1.035, 2.36, 0.513, 20.3, 0.1302, 0.5053, 1.408, 229, 40.5, 1.603, 200, 105.1, 2, 26.56, 1.293, 2.552,
      "gaussianBlur,blurTiled,blurRows,blurCols,warpAffine" },
#endif
};

/** @brief How a compiled variant runs on an architecture against the model's estimate, for what the model does not
see, such as the registers and the instruction-level parallelism of a larger patch: a factor on its predicted time,
keyed by stableKey() so a changed variant list drops it. */
struct VariantCalibration
{
    const char* arch;
    const char* variant;
    double factor;
};

const VariantCalibration VARIANT_CALIBRATIONS[] = {
#ifdef CV_ACCEL_GPU_HIP
    { "gfx1151", "blurCols/v1/px=1,py=1", 0.791 },
    { "gfx1151", "blurCols/v1/px=1,py=4", 0.347 },
    { "gfx1151", "blurCols/v1/px=2,py=2", 0.406 },
    { "gfx1151", "blurCols/v1/px=4,py=1", 0.227 },
    { "gfx1151", "blurRows/v1/px=1,py=1", 1.727 },
    { "gfx1151", "blurRows/v1/px=1,py=4", 1.452 },
    { "gfx1151", "blurTiled/v1/px=1,py=4", 1.178 },
    { "gfx1151", "blurTiled/v1/px=1,py=8", 1.151 },
    { "gfx1151", "blurTiled/v1/px=2,py=2", 1.191 },
    { "gfx1151", "blurTiled/v1/px=2,py=4", 1.072 },
    { "gfx1151", "reduceToColumn/v1/algo=block", 1.072 },
    { "gfx1151", "reduceToColumn/v1/algo=thread", 1.016 },
    { "gfx1151", "reduceToRow/v1/algo=block", 4.079 },
    { "gfx1151", "reduceToRow/v1/algo=thread", 2.094 },
    { "gfx1151", "warpAffine/v1/px=1,py=1", 0.896 },
    { "gfx1151", "warpAffine/v1/px=2,py=1", 1.096 },
#else
    { "sm_89", "blurCols/v1/px=1,py=1", 1.157 },
    { "sm_89", "blurCols/v1/px=1,py=4", 1.050 },
    { "sm_89", "blurCols/v1/px=2,py=2", 1.006 },
    { "sm_89", "blurCols/v1/px=4,py=1", 0.902 },
    { "sm_89", "blurRows/v1/px=1,py=1", 1.076 },
    { "sm_89", "blurRows/v1/px=1,py=4", 0.881 },
    { "sm_89", "blurTiled/v1/px=1,py=4", 1.132 },
    { "sm_89", "blurTiled/v1/px=1,py=8", 1.196 },
    { "sm_89", "blurTiled/v1/px=2,py=2", 1.101 },
    { "sm_89", "blurTiled/v1/px=2,py=4", 1.109 },
    { "sm_89", "reduceToColumn/v1/algo=block", 1.001 },
    { "sm_89", "reduceToColumn/v1/algo=thread", 1.134 },
    { "sm_89", "reduceToRow/v1/algo=block", 2.117 },
    { "sm_89", "reduceToRow/v1/algo=thread", 0.773 },
    { "sm_89", "warpAffine/v1/px=1,py=1", 0.507 },
    { "sm_89", "warpAffine/v1/px=2,py=1", 0.615 },
#endif
};

//! the factor of variant @p key on @p arch, 1 when none is calibrated
inline double variantFactor(const std::string& arch, const std::string& key)
{
    for (const VariantCalibration& v : VARIANT_CALIBRATIONS)
        if (arch == v.arch && key == v.variant)
            return v.factor;
    return 1;
}

//! the calibration of @p arch, else its runtime's guesses
inline const Calibration& calibrationOf(const std::string& arch)
{
    for (const Calibration& c : CALIBRATIONS)
        if (arch == c.arch)
            return c;
    return CALIBRATIONS[0];
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
