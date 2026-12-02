// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "types.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"
#include "../cuda4dnn/kernels/rotary_embedding.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <limits>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace rotary_detail {

        template <class T> __device__ __forceinline__ float to_f32(T x);
        template <> __device__ __forceinline__ float to_f32<float>(float x) { return x; }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <> __device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }
#endif

        template <class T> __device__ __forceinline__ T from_f32(float x);
        template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
#endif

        // Fused gather (optional position_ids) + rotary embedding + partial-rotary passthrough.
        // Each thread processes one work item per (b, h, s) head-vector:
        //   d in [0, dhalf)            -> rotates pair (d, d + dhalf) or (2*d, 2*d + 1)
        //   d in [dhalf, work_per_head)-> copies unrotated tail element rotary_dim + (d - dhalf)
        template <class T, bool IS_4D, bool INTERLEAVED, bool HAS_POS_IDS>
        __global__ void rotary_embedding_kernel(
            T* out,
            const T* in,
            const T* __restrict__ cos_cache,
            const T* __restrict__ sin_cache,
            const std::int64_t* __restrict__ pos_ids,
            int total_work,
            fast_divmod div_work_per_head,
            fast_divmod div_seq_len,
            fast_divmod div_n_heads,
            int seq_len,
            int seq_len_max,
            int dim_head,
            int rotary_dim,
            int dhalf,
            bool start_pos_only,
            int* error_flag)
        {
            for (int id : grid_stride_range(total_work))
            {
                int vec_id, d;
                div_work_per_head.divmod(id, vec_id, d);
                const int base = vec_id * dim_head;

                int cache_bt, seq_idx = 0;
                if (IS_4D) {
                    int bh;
                    div_seq_len.divmod(vec_id, bh, seq_idx);
                    const int b = div_n_heads.div(bh);
                    cache_bt = b * seq_len + seq_idx;
                } else {
                    cache_bt = div_n_heads.div(vec_id);
                }

                int cache_row = cache_bt;
                if (HAS_POS_IDS) {
                    std::int64_t pos;
                    bool oob;
                    if (start_pos_only) {
                        if (!IS_4D)
                            seq_idx = div_seq_len.mod(cache_bt);
                        const std::int64_t start = pos_ids[0];
                        oob = (start < 0 || seq_idx >= seq_len_max ||
                               start >= static_cast<std::int64_t>(seq_len_max - seq_idx));
                        pos = oob ? 0 : (start + seq_idx);
                    } else {
                        pos = pos_ids[cache_bt];
                        oob = (pos < 0 || pos >= seq_len_max);
                    }
                    if (oob) {
                        *error_flag = 1;
                        if (d < dhalf) {
                            if (INTERLEAVED) {
                                out[base + 2 * d] = from_f32<T>(0.f);
                                out[base + 2 * d + 1] = from_f32<T>(0.f);
                            } else {
                                out[base + d] = from_f32<T>(0.f);
                                out[base + dhalf + d] = from_f32<T>(0.f);
                            }
                        } else {
                            out[base + rotary_dim + (d - dhalf)] = from_f32<T>(0.f);
                        }
                        continue;
                    }
                    cache_row = static_cast<int>(pos);
                }

                if (d < dhalf) {
                    const int c_idx = cache_row * dhalf + d;
                    const float c = to_f32(cos_cache[c_idx]);
                    const float s = to_f32(sin_cache[c_idx]);
                    if (INTERLEAVED) {
                        const float r = to_f32(in[base + 2 * d]);
                        const float im = to_f32(in[base + 2 * d + 1]);
                        out[base + 2 * d]     = from_f32<T>(r * c - im * s);
                        out[base + 2 * d + 1] = from_f32<T>(im * c + r * s);
                    } else {
                        const float r = to_f32(in[base + d]);
                        const float im = to_f32(in[base + dhalf + d]);
                        out[base + d]         = from_f32<T>(r * c - im * s);
                        out[base + dhalf + d] = from_f32<T>(im * c + r * s);
                    }
                } else {
                    const int tail_d = rotary_dim + (d - dhalf);
                    out[base + tail_d] = in[base + tail_d];
                }
            }
        }

    } // namespace rotary_detail

    template <class T>
    void rotary_embedding(
        const Stream& stream,
        Span<T> output,
        View<T> input,
        View<T> cos_cache,
        View<T> sin_cache,
        const std::int64_t* position_ids,
        int batch_size,
        int seq_len,
        int seq_len_max,
        int n_heads,
        int dim_head,
        int rotary_dim,
        bool is_data_4d,
        bool interleaved,
        bool start_pos_only,
        int* error_flag)
    {
        CV_Assert(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= dim_head);
        const int dhalf = rotary_dim / 2;
        const int work_per_head = dim_head - dhalf;
        const std::int64_t total_vecs = static_cast<std::int64_t>(batch_size) * n_heads * seq_len;
        const std::int64_t total_work64 = total_vecs * work_per_head;
        if (total_work64 <= 0)
            return;
        CV_Assert(total_vecs * dim_head <= std::numeric_limits<int>::max());
        if (position_ids != nullptr)
            CV_Assert(static_cast<std::int64_t>(seq_len_max) * dhalf <= std::numeric_limits<int>::max());
        const int total_work = static_cast<int>(total_work64);

        fast_divmod div_wph(work_per_head);
        fast_divmod div_s(seq_len);
        fast_divmod div_h(n_heads);

        using kernel_t = void(*)(T*, const T*, const T*, const T*, const std::int64_t*,
                                 int, fast_divmod, fast_divmod, fast_divmod,
                                 int, int, int, int, int, bool, int*);
        static const kernel_t table[8] = {
            rotary_detail::rotary_embedding_kernel<T, false, false, false>,
            rotary_detail::rotary_embedding_kernel<T, false, false, true>,
            rotary_detail::rotary_embedding_kernel<T, false, true,  false>,
            rotary_detail::rotary_embedding_kernel<T, false, true,  true>,
            rotary_detail::rotary_embedding_kernel<T, true,  false, false>,
            rotary_detail::rotary_embedding_kernel<T, true,  false, true>,
            rotary_detail::rotary_embedding_kernel<T, true,  true,  false>,
            rotary_detail::rotary_embedding_kernel<T, true,  true,  true>,
        };

        const int mode = (is_data_4d ? 4 : 0) | (interleaved ? 2 : 0) | (position_ids != nullptr ? 1 : 0);
        auto kernel = table[mode];
        auto policy = make_policy(kernel, total_work, 0, stream);
        launch_kernel(kernel, policy,
                      output.data().get(), input.data().get(),
                      cos_cache.data().get(), sin_cache.data().get(), position_ids,
                      total_work, div_wph, div_s, div_h,
                      seq_len, seq_len_max, dim_head, rotary_dim, dhalf, start_pos_only, error_flag);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void rotary_embedding(const Stream&, Span<__half>, View<__half>, View<__half>, View<__half>,
                                   const std::int64_t*, int, int, int, int, int, int, bool, bool, bool, int*);
#endif
    template void rotary_embedding(const Stream&, Span<float>, View<float>, View<float>, View<float>,
                                   const std::int64_t*, int, int, int, int, int, int, bool, bool, bool, int*);

}}}} // namespace cv::dnn::cuda4dnn::kernels
