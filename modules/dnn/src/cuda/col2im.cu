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
#include "math.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"
#include "../cuda4dnn/kernels/col2im.hpp"

#include <opencv2/core.hpp>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T>
        __global__ void col2im_2d(Span<T> output, View<T> cols, View<T> bias, Col2ImParams p,
                                  fast_divmod out_w, fast_divmod out_h, fast_divmod channels)
        {
            const index_type in_plane = p.in_h * p.in_w;
            const index_type extent_h = (p.kernel_h - 1) * p.dil_h + 1;
            const index_type extent_w = (p.kernel_w - 1) * p.dil_w + 1;
            for (auto i : grid_stride_range(output.size())) {
                int rest, ox, oy, c, n;
                out_w.divmod(i, rest, ox);
                out_h.divmod(rest, rest, oy);
                channels.divmod(rest, n, c);

                // input pixel iy feeds oy through tap ky when iy * stride + ky * dilation == oy + pad
                const index_type ty = oy + p.pad_h, tx = ox + p.pad_w;
                const index_type iy_begin = ty < extent_h ? 0 : (ty - extent_h) / p.stride_h + 1;
                const index_type ix_begin = tx < extent_w ? 0 : (tx - extent_w) / p.stride_w + 1;
                const index_type iy_end = device::min<index_type>(ty / p.stride_h + 1, p.in_h);
                const index_type ix_end = device::min<index_type>(tx / p.stride_w + 1, p.in_w);

                const T* col = cols.data().get() + (n * p.channels + c) * p.kernel_h * p.kernel_w * in_plane;
                float acc = bias.size() ? static_cast<float>(bias[c]) : 0.f;
                for (index_type iy = iy_begin; iy < iy_end; iy++) {
                    const index_type dy = ty - iy * p.stride_h;
                    if (dy % p.dil_h != 0)
                        continue;
                    const index_type ky = dy / p.dil_h;
                    for (index_type ix = ix_begin; ix < ix_end; ix++) {
                        const index_type dx = tx - ix * p.stride_w;
                        if (dx % p.dil_w != 0)
                            continue;
                        const index_type kx = dx / p.dil_w;
                        acc += static_cast<float>(col[(ky * p.kernel_w + kx) * in_plane + iy * p.in_w + ix]);
                    }
                }
                output[i] = static_cast<T>(acc);
            }
        }
    }

    template <class T>
    void col2im_2d(const Stream& stream, Span<T> output, View<T> cols, View<T> bias, const Col2ImParams& params)
    {
        CV_Assert(output.size() == (std::size_t)params.batch * params.channels * params.out_h * params.out_w);
        if (output.size() == 0)
            return;
        auto kernel = raw::col2im_2d<T>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, cols, bias, params,
                      fast_divmod(params.out_w), fast_divmod(params.out_h), fast_divmod(params.channels));
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void col2im_2d(const Stream&, Span<__half>, View<__half>, View<__half>, const Col2ImParams&);
#endif
    template void col2im_2d(const Stream&, Span<float>, View<float>, View<float>, const Col2ImParams&);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
