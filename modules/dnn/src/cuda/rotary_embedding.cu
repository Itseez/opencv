// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"
#include "../cuda4dnn/kernels/rotary_embedding.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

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
            std::int64_t total_work,
            fast_divmod div_work_per_head,
            fast_divmod div_seq_len,
            fast_divmod div_n_heads,
            int seq_len,
            int seq_len_max,
            int dim_head,
            int rotary_dim,
            int dhalf,
            int* error_flag)
        {
            const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
            for (std::int64_t id = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 id < total_work;
                 id += stride)
            {
                std::int64_t vec_id;
                int d;
                if (id <= 2147483647LL) {
                    int vid_i;
                    div_work_per_head.divmod(static_cast<int>(id), vid_i, d);
                    vec_id = vid_i;
                } else {
                    vec_id = id / div_work_per_head.d_;
                    d = static_cast<int>(id - vec_id * div_work_per_head.d_);
                }

                const std::int64_t base = vec_id * dim_head;

                std::int64_t cache_bt;
                if (IS_4D) {
                    int bh, s;
                    if (vec_id <= 2147483647LL) {
                        div_seq_len.divmod(static_cast<int>(vec_id), bh, s);
                        const int b = div_n_heads.div(bh);
                        cache_bt = static_cast<std::int64_t>(b) * seq_len + s;
                    } else {
                        const std::int64_t bh64 = vec_id / seq_len;
                        const std::int64_t s64 = vec_id - bh64 * seq_len;
                        const std::int64_t b64 = bh64 / div_n_heads.d_;
                        cache_bt = b64 * seq_len + s64;
                    }
                } else {
                    if (vec_id <= 2147483647LL)
                        cache_bt = div_n_heads.div(static_cast<int>(vec_id));
                    else
                        cache_bt = vec_id / div_n_heads.d_;
                }

                std::int64_t cache_row = cache_bt;
                if (HAS_POS_IDS) {
                    const std::int64_t pos = pos_ids[cache_bt];
                    if (pos < 0 || pos >= seq_len_max) {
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
                    cache_row = pos;
                }

                if (d < dhalf) {
                    const std::int64_t c_idx = cache_row * dhalf + d;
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

        template <class T, bool IS_4D, bool INTERLEAVED, bool HAS_POS_IDS>
        void launch_rotary(
            const Stream& stream,
            T* out, const T* in, const T* cos_c, const T* sin_c, const std::int64_t* pos_ids,
            std::int64_t total_work,
            fast_divmod div_wph, fast_divmod div_s, fast_divmod div_h,
            int seq_len, int seq_len_max, int dim_head, int rotary_dim, int dhalf,
            int* error_flag)
        {
            constexpr int BLOCK = 256;
            const int grid = static_cast<int>(std::min<std::int64_t>((total_work + BLOCK - 1) / BLOCK, 65535LL));
            rotary_embedding_kernel<T, IS_4D, INTERLEAVED, HAS_POS_IDS><<<grid, BLOCK, 0, stream.get()>>>(
                out, in, cos_c, sin_c, pos_ids,
                total_work, div_wph, div_s, div_h,
                seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag);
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
        int* error_flag)
    {
        const int dhalf = rotary_dim / 2;
        const int work_per_head = dim_head - dhalf;
        const std::int64_t total_vecs = static_cast<std::int64_t>(batch_size) * n_heads * seq_len;
        const std::int64_t total_work = total_vecs * work_per_head;
        if (total_work <= 0)
            return;

        fast_divmod div_wph(work_per_head);
        fast_divmod div_s(seq_len);
        fast_divmod div_h(n_heads);

        T* out_p = output.data().get();
        const T* in_p = input.data().get();
        const T* cos_p = cos_cache.data().get();
        const T* sin_p = sin_cache.data().get();
        const bool has_pos = (position_ids != nullptr);

        const int mode = (is_data_4d ? 4 : 0) | (interleaved ? 2 : 0) | (has_pos ? 1 : 0);
        switch (mode) {
            case 0: rotary_detail::launch_rotary<T, false, false, false>(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 1: rotary_detail::launch_rotary<T, false, false, true >(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 2: rotary_detail::launch_rotary<T, false, true,  false>(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 3: rotary_detail::launch_rotary<T, false, true,  true >(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 4: rotary_detail::launch_rotary<T, true,  false, false>(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 5: rotary_detail::launch_rotary<T, true,  false, true >(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 6: rotary_detail::launch_rotary<T, true,  true,  false>(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
            case 7: rotary_detail::launch_rotary<T, true,  true,  true >(stream, out_p, in_p, cos_p, sin_p, position_ids, total_work, div_wph, div_s, div_h, seq_len, seq_len_max, dim_head, rotary_dim, dhalf, error_flag); break;
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void rotary_embedding(const Stream&, Span<__half>, View<__half>, View<__half>, View<__half>,
                                   const std::int64_t*, int, int, int, int, int, int, bool, bool, int*);
#endif
    template void rotary_embedding(const Stream&, Span<float>, View<float>, View<float>, View<float>,
                                   const std::int64_t*, int, int, int, int, int, int, bool, bool, int*);

}}}} // namespace cv::dnn::cuda4dnn::kernels
