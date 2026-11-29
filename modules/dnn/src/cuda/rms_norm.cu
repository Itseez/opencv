// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "math.hpp"
#include "vector_traits.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"
#include "../cuda4dnn/kernels/rms_norm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

namespace rms_norm_detail {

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

    __device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int wid = tid >> 5;
        const int nwarps = blockDim.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val += WARP_SHFL_XOR(val, off);
        if (lane == 0) smem[wid] = val;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? smem[lane] : 0.f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += WARP_SHFL_XOR(v, off);
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        const float res = smem[0];
        __syncthreads();
        return res;
    }

    // Single-pass vectorized register-cached RMSNorm (norm_size <= 4096, 16-byte aligned).
    // Static unrolling over MAX_VECS x V keeps reg[][] in hardware registers with 0 local spills.
    template <class T, int V, int MAX_VECS>
    __global__ void fused_rmsnorm_reg_vec_kernel(
        T* output, const T* input, const T* __restrict__ scale,
        std::int64_t loops, int nvec, float inv_n, float eps)
    {
        using vec_t = device::vector_type<T, V>;
        __shared__ float smem[32];
        constexpr int BLOCK = 256;
        const int tid = threadIdx.x;
        const auto* s_v = reinterpret_cast<const vec_t*>(scale);

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            const auto* in_v = reinterpret_cast<const vec_t*>(input) + row * nvec;
            auto* out_v = reinterpret_cast<vec_t*>(output) + row * nvec;

            float reg[MAX_VECS][V];
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * BLOCK;
                if (vc < nvec) {
                    vec_t xv;
                    device::v_load(xv, in_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        const float fx = to_f32(xv.data[j]);
                        reg[i][j] = fx;
                        sq += fx * fx;
                    }
                }
            }
            const float inv_rms = rsqrtf(block_reduce_sum(sq, smem) * inv_n + eps);

#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * BLOCK;
                if (vc < nvec) {
                    vec_t sv, ov;
                    device::v_load(sv, s_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j)
                        ov.data[j] = from_f32<T>(reg[i][j] * inv_rms * to_f32(sv.data[j]));
                    device::v_store(out_v[vc], ov);
                }
            }
        }
    }

    // Single-pass scalar register-cached RMSNorm (norm_size <= 4096, unaligned fallback).
    template <class T>
    __global__ void fused_rmsnorm_reg_scalar_kernel(
        T* output, const T* input, const T* __restrict__ scale,
        std::int64_t loops, int norm_size, float inv_n, float eps)
    {
        __shared__ float smem[32];
        constexpr int BLOCK = 256;
        const int tid = threadIdx.x;

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            const T* in_r = input + row * norm_size;
            T* out_r = output + row * norm_size;

            float reg[16];
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int c = tid + i * BLOCK;
                if (c < norm_size) {
                    const float fx = to_f32(in_r[c]);
                    reg[i] = fx;
                    sq += fx * fx;
                }
            }
            const float inv_rms = rsqrtf(block_reduce_sum(sq, smem) * inv_n + eps);

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int c = tid + i * BLOCK;
                if (c < norm_size)
                    out_r[c] = from_f32<T>(reg[i] * inv_rms * to_f32(scale[c]));
            }
        }
    }

    // Two-pass streaming RMSNorm for large rows (norm_size > 4096), zero workspace.
    template <class T>
    __global__ void fused_rmsnorm_2pass_kernel(
        T* output, const T* input, const T* __restrict__ scale,
        std::int64_t loops, std::size_t norm_size, float eps)
    {
        __shared__ float smem[32];
        const int tid = threadIdx.x;

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            const T* in_r = input + row * static_cast<std::int64_t>(norm_size);
            T* out_r = output + row * static_cast<std::int64_t>(norm_size);

            float sq = 0.f;
            for (std::size_t c = tid; c < norm_size; c += blockDim.x) {
                const float fx = to_f32(in_r[c]);
                sq += fx * fx;
            }
            const float inv_rms = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(norm_size) + eps);

            for (std::size_t c = tid; c < norm_size; c += blockDim.x)
                out_r[c] = from_f32<T>(to_f32(in_r[c]) * inv_rms * to_f32(scale[c]));
        }
    }

} // namespace rms_norm_detail

template <class T>
void fused_rmsnorm(const Stream& stream, Span<T> output, View<T> input,
                   View<T> scale, std::size_t loops, std::size_t norm_size, float eps)
{
    if (loops == 0 || norm_size == 0)
        return;

    CV_Assert(output.size() == input.size());
    CV_Assert(input.size() == loops * norm_size);
    CV_Assert(scale.size() == norm_size);

    T* out_p = output.data().get();
    const T* in_p = input.data().get();
    const T* s_p = scale.data().get();
    const std::int64_t n_rows = static_cast<std::int64_t>(loops);
    const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(loops, 65535));
    constexpr int BLOCK = 256;

    if (norm_size <= 4096) {
        const float inv_n = 1.f / static_cast<float>(norm_size);
        constexpr int V16 = 16 / static_cast<int>(sizeof(T));
        const bool aligned16 = (norm_size % V16 == 0) &&
                               (reinterpret_cast<std::uintptr_t>(out_p) % 16 == 0) &&
                               (reinterpret_cast<std::uintptr_t>(in_p) % 16 == 0) &&
                               (reinterpret_cast<std::uintptr_t>(s_p) % 16 == 0);
        if (aligned16) {
            const int nvec = static_cast<int>(norm_size / V16);
            if (nvec <= BLOCK) {
                rms_norm_detail::fused_rmsnorm_reg_vec_kernel<T, V16, 1><<<grid, BLOCK, 0, stream.get()>>>(
                    out_p, in_p, s_p, n_rows, nvec, inv_n, eps);
            } else {
                constexpr int MAX_V = 16 / V16;
                rms_norm_detail::fused_rmsnorm_reg_vec_kernel<T, V16, MAX_V><<<grid, BLOCK, 0, stream.get()>>>(
                    out_p, in_p, s_p, n_rows, nvec, inv_n, eps);
            }
        } else {
            rms_norm_detail::fused_rmsnorm_reg_scalar_kernel<T><<<grid, BLOCK, 0, stream.get()>>>(
                out_p, in_p, s_p, n_rows, static_cast<int>(norm_size), inv_n, eps);
        }
    } else {
        rms_norm_detail::fused_rmsnorm_2pass_kernel<T><<<grid, BLOCK, 0, stream.get()>>>(
            out_p, in_p, s_p, n_rows, norm_size, eps);
    }
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void fused_rmsnorm(const Stream&, Span<__half>, View<__half>, View<__half>, std::size_t, std::size_t, float);
#endif
template void fused_rmsnorm(const Stream&, Span<float>, View<float>, View<float>, std::size_t, std::size_t, float);

}}}} // namespace cv::dnn::cuda4dnn::kernels
