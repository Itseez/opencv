// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "types.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/grid_sample.hpp"

#include <opencv2/core.hpp>

#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {

        enum { M_NEAREST = 0, M_BILINEAR = 1, M_BICUBIC = 2 };
        enum { P_ZEROS = 0, P_BORDER = 1, P_REFLECTION = 2 };

        __device__ inline float reflect_coord(float x, int limit, bool align_corners) {
            if (limit <= 1) return 0.f;

            const float minv = align_corners ? 0.f : -0.5f;
            const float maxv = align_corners ? float(limit - 1) : float(limit) - 0.5f;
            const float m = maxv - minv;
            const float two_m = 2.f * m;

            float t = fmodf(x - minv, two_m);
            if (t < 0) t += two_m;
            if (t > m) t = two_m - t;
            return t + minv;
        }

        __device__ inline void cubic_coeffs(float x, float A, float* c) {
            c[0] = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
            c[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
            c[2] = ((A + 2.0f) * (1.0f - x) - (A + 3.0f)) * (1.0f - x) * (1.0f - x) + 1.0f;
            c[3] = 1.0f - c[0] - c[1] - c[2];
        }

        /* Offset of the pixel a tap reads after padding, or -1 when zero padding leaves it outside.
         * The padding mode is decided per layer, so this branch is warp-uniform. */
        __device__ inline int tap_offset(int yy, int xx, const GridSampleParams& p) {
            int px = xx, py = yy;
            if (p.padding == P_BORDER) {
                px = static_cast<int>(fminf(float(p.width - 1),  fmaxf(0.f, float(px))));
                py = static_cast<int>(fminf(float(p.height - 1), fmaxf(0.f, float(py))));
            } else if (p.padding == P_REFLECTION) {
                px = static_cast<int>(floorf(reflect_coord(float(px), p.width,  p.align_corners) + 0.5f));
                py = static_cast<int>(floorf(reflect_coord(float(py), p.height, p.align_corners) + 0.5f));
            }
            if (px < 0 || py < 0 || px >= p.width || py >= p.height) return -1;
            return py * p.width + px;
        }

        template <class T>
        __device__ inline float tap(const T* plane, int offset) {
            return offset < 0 ? 0.f : static_cast<float>(plane[offset]);
        }

        /* One thread per output pixel: the grid point, its padded taps and their weights are
         * worked out once and reused for every channel. */
        template <class T, int Mode>
        __global__ void grid_sample(Span<T> output, View<T> input, View<float> grid, GridSampleParams p,
                                    size_type pixels, fast_divmod out_w, fast_divmod out_h)
        {
            const float delta = p.align_corners ? 1.f : 0.f;
            const float xscale = 0.5f * (p.width - delta);
            const float yscale = 0.5f * (p.height - delta);
            const float xdelta = 0.5f * (p.width - delta)  + 0.5f * (delta - 1.f);
            const float ydelta = 0.5f * (p.height - delta) + 0.5f * (delta - 1.f);
            const std::int64_t in_plane = static_cast<std::int64_t>(p.height) * p.width;
            const std::int64_t out_plane = static_cast<std::int64_t>(p.output_height) * p.output_width;

            for (auto id : grid_stride_range(pixels)) {
                int rest, w, h, n;
                out_w.divmod(id, rest, w);
                out_h.divmod(rest, n, h);

                // the grid is [N, OH, OW, 2], so the pixel index is its row
                const float nx = grid.data().get()[2 * static_cast<std::int64_t>(id) + 0];
                const float ny = grid.data().get()[2 * static_cast<std::int64_t>(id) + 1];

                const float xf = nx * xscale + xdelta;
                const float yf = ny * yscale + ydelta;

                int off[16];
                float wx[4], wy[4];
                if (Mode == M_NEAREST) {
                    off[0] = tap_offset(__float2int_rn(yf), __float2int_rn(xf), p);
                } else if (Mode == M_BILINEAR) {
                    const int x0 = static_cast<int>(floorf(xf));
                    const int y0 = static_cast<int>(floorf(yf));
                    const float dx = xf - x0, dy = yf - y0;
                    off[0] = tap_offset(y0,     x0,     p);
                    off[1] = tap_offset(y0,     x0 + 1, p);
                    off[2] = tap_offset(y0 + 1, x0,     p);
                    off[3] = tap_offset(y0 + 1, x0 + 1, p);
                    wx[0] = 1.f - dx; wx[1] = dx;
                    wy[0] = 1.f - dy; wy[1] = dy;
                } else {
                    const int x1 = static_cast<int>(floorf(xf));
                    const int y1 = static_cast<int>(floorf(yf));
                    cubic_coeffs(xf - x1, p.cubic_alpha, wx);
                    cubic_coeffs(yf - y1, p.cubic_alpha, wy);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            off[j * 4 + i] = tap_offset(y1 - 1 + j, x1 - 1 + i, p);
                }

                const T* in = input.data().get() + n * p.channels * in_plane;
                T* out = output.data().get() + n * p.channels * out_plane + (id - n * out_plane);
                for (int c = 0; c < p.channels; c++, in += in_plane, out += out_plane) {

                    float outv;
                    if (Mode == M_NEAREST) {
                        outv = tap(in, off[0]);
                    } else if (Mode == M_BILINEAR) {
                        const float vx0 = tap(in, off[0]) * wx[0] + tap(in, off[1]) * wx[1];
                        const float vx1 = tap(in, off[2]) * wx[0] + tap(in, off[3]) * wx[1];
                        outv = vx0 * wy[0] + vx1 * wy[1];
                    } else {
                        outv = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float rowv = 0.f;
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                rowv += tap(in, off[j * 4 + i]) * wx[i];
                            outv += rowv * wy[j];
                        }
                    }
                    *out = static_cast<T>(outv);
                }
            }
        }
    }

    template <class T, int Mode>
    static void launch_grid_sample(const Stream& stream, Span<T> output, View<T> input, View<float> grid,
                                   const GridSampleParams& params)
    {
        const size_type pixels = output.size() / params.channels;
        auto kernel = raw::grid_sample<T, Mode>;
        auto policy = make_policy(kernel, pixels, 0, stream);
        launch_kernel(kernel, policy, output, input, grid, params, pixels,
                      fast_divmod(params.output_width), fast_divmod(params.output_height));
    }

    template <class T>
    void grid_sample(const Stream& stream,
        Span<T> output, View<T> input, View<float> grid,
        const GridSampleParams& params)
    {
        CV_Assert(params.channels > 0 && params.height > 0 && params.width > 0);
        CV_Assert(params.output_height > 0 && params.output_width > 0);
        CV_Assert(params.mode >= 0 && params.mode <= 2);
        CV_Assert(params.padding >= 0 && params.padding <= 2);

        if (output.size() == 0)
            return;

        if (params.mode == raw::M_NEAREST)
            launch_grid_sample<T, raw::M_NEAREST>(stream, output, input, grid, params);
        else if (params.mode == raw::M_BILINEAR)
            launch_grid_sample<T, raw::M_BILINEAR>(stream, output, input, grid, params);
        else
            launch_grid_sample<T, raw::M_BICUBIC>(stream, output, input, grid, params);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void grid_sample(const Stream&, Span<__half>, View<__half>, View<float>, const GridSampleParams&);
#endif
    template void grid_sample(const Stream&, Span<float>, View<float>, View<float>, const GridSampleParams&);
    template void grid_sample(const Stream&, Span<int8_t>, View<int8_t>, View<float>, const GridSampleParams&);
    template void grid_sample(const Stream&, Span<uint8_t>, View<uint8_t>, View<float>, const GridSampleParams&);
    template void grid_sample(const Stream&, Span<int32_t>, View<int32_t>, View<float>, const GridSampleParams&);
    template void grid_sample(const Stream&, Span<int64_t>, View<int64_t>, View<float>, const GridSampleParams&);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
