// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef _CODERS_SPLAT_INTERNAL_H_
#define _CODERS_SPLAT_INTERNAL_H_

#include "precomp.hpp"

#include <opencv2/core/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cv {

// 3D Gaussian Splatting internals shared by the loader, the decoders and the renderer.
// Deliberately free of OpenGL so it stays testable on headless builds.
namespace splat {

enum
{
    // Column order of getGaussianSplatPlyPropNames(), which decodeGaussianSplats() reads.
    RAW_STRIDE = 14,
    RAW_OFS_POS = 0,
    RAW_OFS_DC = 3,
    RAW_OFS_OPACITY = 6,
    RAW_OFS_SCALE = 7,
    RAW_OFS_ROT = 10,

    // Byte layout of a ".splat" record, which decodeGaussianSplatsPacked() reads.
    PACKED_STRIDE = 32,
    PACKED_OFS_POS = 0,
    PACKED_OFS_SCALE = 12,
    PACKED_OFS_RGBA = 24,
    PACKED_OFS_ROT = 28
};

inline float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

inline float shDcToColor(float dc)
{
    return std::min(1.0f, std::max(0.0f, 0.5f + 0.28209479177387814f * dc));
}

// Sigma = R S S^T R^T, symmetric positive semi-definite for any rotation and scale.
inline Matx33f covariance(const Vec3f& scale, const Vec4f& rot)
{
    Quatf q(rot[0], rot[1], rot[2], rot[3]);
    if (q.norm() < Quatf::CV_QUAT_EPS)
        q = Quatf(1.f, 0.f, 0.f, 0.f);
    Matx33f rs = q.toRotMat3x3(QUAT_ASSUME_NOT_UNIT);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            rs(i, j) *= scale[j];
    return rs * rs.t();
}

// Column of a model-view matrix that gives camera-space z of a point, for the row vector
// convention the viz3d shaders use: z = p * depth_col.xyz + depth_col.w.
inline Vec4f depthColumn(const Matx44f& mv)
{
    return Vec4f(mv(0, 2), mv(1, 2), mv(2, 2), mv(3, 2));
}

inline float viewDepth(const Vec4f& depth_col, const float* p)
{
    return p[0] * depth_col[0] + p[1] * depth_col[1] + p[2] * depth_col[2] + depth_col[3];
}

namespace detail {

struct DepthKeyIdx
{
    uint32_t key;
    int idx;
};

// Order-preserving map from IEEE-754 float to uint32_t such that unsigned ascending
// order equals descending float order (back-to-front). NaNs map to the end.
inline uint32_t floatToDescKey(float z)
{
    static_assert(sizeof(float) == sizeof(uint32_t), "32-bit IEEE-754 float expected");
    if (std::isnan(z))
        return 0xFFFFFFFFu;
    if (z == 0.0f)
        z = 0.0f; // normalize -0.0f to +0.0f so zero ties preserve input order
    uint32_t u = 0;
    std::memcpy(&u, &z, sizeof(u));
    return (u & 0x80000000u) ? u : (u ^ 0x7FFFFFFFu);
}

} // namespace detail

// Back to front order of the rows of a Nx3 position matrix, as alpha blending needs.
// Sorts by camera-space depth, the order the reference 3DGS rasterizer composites in,
// so trained scenes blend the way they were optimized.
// Uses a stable 3-pass (11-11-10 bit) LSD radix sort over IEEE-754 depth keys.
inline void sortByDepth(const Mat& pos, const Vec4f& depth_col, std::vector<int>& order)
{
    CV_Assert(pos.type() == CV_32F && pos.cols == 3);

    const int n = pos.rows;
    order.resize(n);
    if (n <= 1)
    {
        if (n == 1)
            order[0] = 0;
        return;
    }

    constexpr int kBins[3] = { 2048, 2048, 1024 };
    constexpr int kShift[3] = { 0, 11, 22 };
    constexpr uint32_t kMask[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
    constexpr int kHistOfs[3] = { 0, 2048, 4096 };
    constexpr int kHistStride = 5120; // 2048 + 2048 + 1024

    const int maxThreads = std::min(std::max(1, getNumThreads()), 32);
    const int numStripes = std::max(1, std::min(maxThreads, n / 32768));
    const int64_t n64 = static_cast<int64_t>(n);
    const int64_t stripeSize = (n64 + numStripes - 1) / numStripes;

    std::vector<uint32_t> keys(n);
    std::vector<uint32_t> hists(static_cast<size_t>(numStripes) * kHistStride, 0u);

    auto forEachStripe = [&](auto&& body)
    {
        parallel_for_(Range(0, numStripes), [&](const Range& range)
        {
            for (int s = range.start; s < range.end; s++)
            {
                const int64_t begin64 = static_cast<int64_t>(s) * stripeSize;
                if (begin64 >= n64)
                    continue;
                const int begin = static_cast<int>(begin64);
                const int end = static_cast<int>(std::min(n64, begin64 + stripeSize));
                body(s, begin, end);
            }
        });
    };

    forEachStripe([&](int s, int begin, int end)
    {
        uint32_t* h0 = hists.data() + static_cast<size_t>(s) * kHistStride;
        uint32_t* h1 = h0 + kHistOfs[1];
        uint32_t* h2 = h0 + kHistOfs[2];
        for (int i = begin; i < end; i++)
        {
            const uint32_t k = detail::floatToDescKey(viewDepth(depth_col, pos.ptr<float>(i)));
            keys[i] = k;
            h0[k & kMask[0]]++;
            h1[(k >> kShift[1]) & kMask[1]]++;
            h2[k >> kShift[2]]++;
        }
    });

    bool active[3] = { false, false, false };
    int lastPass = -1;
    for (int p = 0; p < 3; p++)
    {
        const int bins = kBins[p];
        const int ofs = kHistOfs[p];
        bool singleBucket = false;
        for (int b = 0; b < bins; b++)
        {
            uint32_t total = 0;
            for (int s = 0; s < numStripes; s++)
                total += hists[static_cast<size_t>(s) * kHistStride + ofs + b];
            if (total == static_cast<uint32_t>(n))
            {
                singleBucket = true;
                break;
            }
        }
        if (!singleBucket)
        {
            active[p] = true;
            lastPass = p;
        }
    }

    if (lastPass < 0)
    {
        for (int i = 0; i < n; i++)
            order[i] = i;
        return;
    }

    std::vector<detail::DepthKeyIdx> bufA, bufB;
    std::vector<uint32_t> offsets;
    bool haveSrc = false;
    bool srcInA = true;

    for (int p = 0; p < 3; p++)
    {
        if (!active[p])
            continue;

        const int bins = kBins[p];
        const int shift = kShift[p];
        const uint32_t mask = kMask[p];
        const bool isLast = (p == lastPass);

        offsets.assign(static_cast<size_t>(numStripes) * bins, 0u);
        if (!haveSrc)
        {
            // Reuse per-stripe histograms computed during key generation.
            const int ofs = kHistOfs[p];
            uint32_t sum = 0;
            for (int b = 0; b < bins; b++)
            {
                for (int s = 0; s < numStripes; s++)
                {
                    const uint32_t c = hists[static_cast<size_t>(s) * kHistStride + ofs + b];
                    offsets[static_cast<size_t>(s) * bins + b] = sum;
                    sum += c;
                }
            }
            if (isLast)
            {
                forEachStripe([&](int s, int begin, int end)
                {
                    uint32_t* off = offsets.data() + static_cast<size_t>(s) * bins;
                    for (int i = begin; i < end; i++)
                        order[off[(keys[i] >> shift) & mask]++] = i;
                });
                return;
            }
            bufA.resize(n);
            forEachStripe([&](int s, int begin, int end)
            {
                uint32_t* off = offsets.data() + static_cast<size_t>(s) * bins;
                for (int i = begin; i < end; i++)
                {
                    const uint32_t k = keys[i];
                    bufA[off[(k >> shift) & mask]++] = detail::DepthKeyIdx{ k, i };
                }
            });
            haveSrc = true;
            srcInA = true;
        }
        else
        {
            const detail::DepthKeyIdx* src = srcInA ? bufA.data() : bufB.data();
            if (numStripes == 1)
            {
                const uint32_t* h = hists.data() + kHistOfs[p];
                uint32_t sum = 0;
                for (int b = 0; b < bins; b++)
                {
                    offsets[b] = sum;
                    sum += h[b];
                }
            }
            else
            {
                forEachStripe([&](int s, int begin, int end)
                {
                    uint32_t* cnt = offsets.data() + static_cast<size_t>(s) * bins;
                    for (int i = begin; i < end; i++)
                        cnt[(src[i].key >> shift) & mask]++;
                });
                uint32_t sum = 0;
                for (int b = 0; b < bins; b++)
                {
                    for (int s = 0; s < numStripes; s++)
                    {
                        uint32_t& cell = offsets[static_cast<size_t>(s) * bins + b];
                        const uint32_t c = cell;
                        cell = sum;
                        sum += c;
                    }
                }
            }

            if (isLast)
            {
                forEachStripe([&](int s, int begin, int end)
                {
                    uint32_t* off = offsets.data() + static_cast<size_t>(s) * bins;
                    for (int i = begin; i < end; i++)
                        order[off[(src[i].key >> shift) & mask]++] = src[i].idx;
                });
                return;
            }

            std::vector<detail::DepthKeyIdx>& dstVec = srcInA ? bufB : bufA;
            dstVec.resize(n);
            detail::DepthKeyIdx* dst = dstVec.data();
            forEachStripe([&](int s, int begin, int end)
            {
                uint32_t* off = offsets.data() + static_cast<size_t>(s) * bins;
                for (int i = begin; i < end; i++)
                {
                    const detail::DepthKeyIdx item = src[i];
                    dst[off[(item.key >> shift) & mask]++] = item;
                }
            });
            srcInA = !srcInA;
        }
    }
}

} // namespace splat
} // namespace cv

#endif
