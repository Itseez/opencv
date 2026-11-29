// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "math.hpp"
#include "limits.hpp"
#include "vector_traits.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/softmax.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace detail {

        template <class T>
        struct softmax_accum { using type = T; };
        template <>
        struct softmax_accum<__half> { using type = float; };

        template <typename T>
        struct Add {
            __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
        };

        template <typename T>
        struct Max {
            __device__ __forceinline__ T operator()(T a, T b) const { return a < b ? b : a; }
        };

        template <typename acc_t, int WARP_BATCH, int WARP_SIZE, template <typename> class ReduceOp>
        __device__ __forceinline__ void warp_reduce(acc_t* sum) {
            ReduceOp<acc_t> r;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
#pragma unroll
                for (int i = 0; i < WARP_BATCH; ++i) {
                    acc_t b = WARP_SHFL_XOR(sum[i], offset, WARP_SIZE);
                    sum[i] = r(sum[i], b);
                }
            }
        }

        template <typename input_t, typename output_t, typename acc_t, int log2_elements, bool is_log_softmax>
        __global__ void softmax_warp_forward(output_t* dst, const input_t* src, int batch_size, int stride, int element_count) {
            constexpr int next_power_of_two = 1 << log2_elements;
            constexpr int WARP_SIZE = (next_power_of_two < GPU_WARP_SIZE) ? next_power_of_two : GPU_WARP_SIZE;
            constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
            constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;

            int first_batch = (blockDim.y * blockIdx.x + threadIdx.y) * WARP_BATCH;

            int local_batches = batch_size - first_batch;
            if (local_batches > WARP_BATCH)
                local_batches = WARP_BATCH;

            int local_idx = threadIdx.x;

            src += static_cast<std::int64_t>(first_batch) * stride + local_idx;
            dst += static_cast<std::int64_t>(first_batch) * stride + local_idx;

            acc_t elements[WARP_BATCH][WARP_ITERATIONS];
            for (int i = 0; i < WARP_BATCH; ++i) {
                int batch_element_count = (i >= local_batches) ? 0 : element_count;
                for (int it = 0; it < WARP_ITERATIONS; ++it) {
                    int element_index = local_idx + it * WARP_SIZE;
                    if (element_index < batch_element_count) {
                        elements[i][it] = src[i * element_count + it * WARP_SIZE];
                    } else {
                        elements[i][it] = static_cast<acc_t>(-INFINITY);
                    }
                }
            }

            acc_t max_value[WARP_BATCH];
#pragma unroll
            for (int i = 0; i < WARP_BATCH; ++i) {
                max_value[i] = elements[i][0];
#pragma unroll
                for (int it = 1; it < WARP_ITERATIONS; ++it) {
                    max_value[i] = (max_value[i] > elements[i][it]) ? max_value[i] : elements[i][it];
                }
            }
            warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Max>(max_value);

            acc_t sum[WARP_BATCH]{0.0f};
#pragma unroll
            for (int i = 0; i < WARP_BATCH; ++i) {
#pragma unroll
                for (int it = 0; it < WARP_ITERATIONS; ++it) {
                    if (is_log_softmax) {
                        sum[i] += std::exp((float)(elements[i][it] - max_value[i]));
                    } else {
                        elements[i][it] = std::exp((float)(elements[i][it] - max_value[i]));
                        sum[i] += elements[i][it];
                    }
                }
            }
            warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Add>(sum);

#pragma unroll
            for (int i = 0; i < WARP_BATCH; ++i) {
                if (i >= local_batches)
                    break;
                // subtract the max before the log-sum: max + log(sum) rounds away small terms at large inputs
                if (is_log_softmax) sum[i] = std::log((float)(sum[i]));
#pragma unroll
                for (int it = 0; it < WARP_ITERATIONS; ++it) {
                    int element_index = local_idx + it * WARP_SIZE;
                    if (element_index < element_count) {
                        if (is_log_softmax) {
                            dst[i * element_count + it * WARP_SIZE] = (elements[i][it] - max_value[i]) - sum[i];
                        } else {
                            dst[i * element_count + it * WARP_SIZE] = elements[i][it] / sum[i];
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        template <typename input_t, typename output_t, typename acc_t, int log2_elements, bool is_log_softmax>
        __global__ void softmax_warp_forward_resource_efficient(output_t* dst, const input_t* src, int batch_size, int stride, int element_count) {
            constexpr int next_power_of_two = 1 << log2_elements;
            constexpr int WARP_SIZE = (next_power_of_two < GPU_WARP_SIZE) ? next_power_of_two : GPU_WARP_SIZE;
            constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;

            int local_idx = threadIdx.x;
            src += static_cast<std::int64_t>(blockIdx.x) * stride + local_idx;
            dst += static_cast<std::int64_t>(blockIdx.x) * stride + local_idx;
            extern __shared__ unsigned char smem[];
            input_t(&elements)[WARP_ITERATIONS][WARP_SIZE] = *reinterpret_cast<input_t(*)[WARP_ITERATIONS][WARP_SIZE]>(smem);
#pragma unroll
            for (int it = 0; it < WARP_ITERATIONS; ++it) {
                int element_index = local_idx + it * WARP_SIZE;
                if (element_index < element_count) {
                    elements[it][local_idx] = src[it * WARP_SIZE];
                } else {
                    elements[it][local_idx] = static_cast<input_t>(static_cast<acc_t>(-INFINITY));
                }
            }
            input_t max_value = elements[0][local_idx];
#pragma unroll
            for (int it = 1; it < WARP_ITERATIONS; ++it) {
                max_value = (max_value > elements[it][local_idx]) ? max_value : elements[it][local_idx];
            }
            warp_reduce<input_t, 1, WARP_SIZE, Max>(&max_value);
            acc_t sum{0.0f};
            for (int it = 0; it < WARP_ITERATIONS; ++it) {
                int element_index = local_idx + it * WARP_SIZE;
                if (element_index >= element_count)
                    break;
                if (is_log_softmax) {
                    sum += std::exp((float)(elements[it][local_idx] - max_value));
                } else {
                    acc_t tmp = std::exp((float)(elements[it][local_idx] - max_value));
                    elements[it][local_idx] = tmp;
                    sum += tmp;
                }
            }
            warp_reduce<acc_t, 1, WARP_SIZE, Add>(&sum);
            if (is_log_softmax) sum = std::log((float)(sum));
            acc_t invsum = static_cast<acc_t>(1.0f / sum);
#pragma unroll
            for (int it = 0; it < WARP_ITERATIONS; ++it) {
                int element_index = local_idx + it * WARP_SIZE;
                if (element_index < element_count) {
                    if (is_log_softmax) {
                        dst[it * WARP_SIZE] = ((float)elements[it][local_idx] - (float)max_value) - sum;
                    } else {
                        dst[it * WARP_SIZE] = (float)elements[it][local_idx] * invsum;
                    }
                } else {
                    break;
                }
            }
        }

        template <typename input_t, typename output_t, typename acc_t, bool is_log_softmax>
        void dispatch_warpwise_softmax_forward(cudaStream_t stream, output_t* dst, const input_t* src, int softmax_elements,
                                               int softmax_elements_stride, int batch_count) {
            if (softmax_elements == 0) {
                return;
            } else {
                int log2_elements = log2_ceil(softmax_elements);
                const int next_power_of_two = 1 << log2_elements;

                int warp_size = (next_power_of_two < GPU_WARP_SIZE) ? next_power_of_two : GPU_WARP_SIZE;
                int threads_per_block, shared_memory_size;
                int batches_per_warp = (next_power_of_two <= 128) ? 2 : 1;
                if (log2_elements <= 10) {
                    threads_per_block = 128;
                    shared_memory_size = 0;
                } else {
                    threads_per_block = 32;
                    shared_memory_size = next_power_of_two * sizeof(input_t);
                }
                int warps_per_block = (threads_per_block / warp_size);
                int batches_per_block = warps_per_block * batches_per_warp;
                int blocks = (batch_count + batches_per_block - 1) / batches_per_block;
                dim3 threads(warp_size, warps_per_block, 1);
                switch (log2_elements) {
#define LAUNCH_KERNEL(kernel_name, log2_elements_value)                      \
    kernel_name<input_t, output_t, acc_t, log2_elements_value, is_log_softmax> \
        <<<blocks, threads, shared_memory_size, stream>>>(dst, src, batch_count, softmax_elements_stride, softmax_elements);

#define CASE_LOG2_ELEMENTS(kernel_name, log2_elements_value)                      \
    case log2_elements_value: {                                                   \
        LAUNCH_KERNEL(kernel_name, log2_elements_value)                           \
    } break

                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 0);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 1);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 2);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 3);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 4);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 5);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 6);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 7);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 8);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 9);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward, 10);
                    CASE_LOG2_ELEMENTS(softmax_warp_forward_resource_efficient, 11);
#undef LAUNCH_KERNEL
#undef CASE_LOG2_ELEMENTS
                }
            }
        }

        const int max_threads = 1024;

        dim3 SoftMax_getBlockSize(int ILP, uint64_t dim_size) {
            uint64_t block_size = 1;
            uint64_t max_block_size = std::min(dim_size / ILP, static_cast<uint64_t>(max_threads));

            if (ILP > 1) {
                max_block_size /= 2;
            }

            while (block_size < (max_block_size)) block_size *= 2;
            block_size = std::max(block_size, static_cast<uint64_t>(GPU_WARP_SIZE));
            return dim3(static_cast<unsigned int>(block_size));
        }

        template <typename T, typename AccumT>
        struct MaxFloat {
            __device__ __forceinline__ AccumT operator()(AccumT max, T v) const {
                return ::max(max, (AccumT)v);
            }
        };

        template <typename T, typename AccumT>
        struct AddFloat {
            __device__ __forceinline__ AccumT operator()(AccumT sum, T v) const {
                return sum + (AccumT)v;
            }
        };

        template <typename T, typename AccumT>
        struct SumExpFloat {
            __device__ __forceinline__ SumExpFloat(AccumT v) : max_k(v) {}

            __device__ __forceinline__ AccumT operator()(AccumT sum, T v) const {
                return sum + std::exp((AccumT)v - max_k);
            }

            const AccumT max_k;
        };

        template <template <typename> class Reduction, typename AccumT>
        __device__ __forceinline__ AccumT blockReduce(AccumT* smem, AccumT val,
                                                      const Reduction<AccumT>& r,
                                                      AccumT defaultVal) {
            __syncthreads();

            smem[threadIdx.x] = val;

            __syncthreads();

            AccumT warpVal = defaultVal;

            if (threadIdx.x < GPU_WARP_SIZE) {
                int warps_per_block = blockDim.x / GPU_WARP_SIZE;
                for (int i = 0; i < warps_per_block; ++i) {
                    warpVal = r(warpVal, smem[i * GPU_WARP_SIZE + threadIdx.x]);
                }
                smem[threadIdx.x] = warpVal;
            }

            __syncthreads();

            AccumT blockVal = defaultVal;

            if (threadIdx.x == 0) {
#pragma unroll
                for (int i = 0; i < GPU_WARP_SIZE; ++i) {
                    blockVal = r(blockVal, smem[i]);
                }
                smem[0] = blockVal;
            }

            __syncthreads();
            return smem[0];
        }

        template <template <typename, typename> class Reduction, int ILP, typename T, typename AccumT>
        __device__ __forceinline__ AccumT ilpReduce(int shift,
                                                    T* data,
                                                    int size,
                                                    const Reduction<T, AccumT>& r,
                                                    AccumT defaultVal) {
            using LoadT = aligned_vector<T, ILP>;
            AccumT threadVal = defaultVal;
            int offset = threadIdx.x;

            if (shift > 0) {
                data -= shift;
                size += shift;
                if (threadIdx.x >= shift && threadIdx.x < size) {
                    threadVal = r(threadVal, data[offset]);
                }
                size -= blockDim.x;
                data += blockDim.x;
            }

            if (size <= 0) return threadVal;

            int last = size % (ILP * blockDim.x);

            T v[ILP];
            LoadT* value = reinterpret_cast<LoadT*>(&v);

            for (; offset * ILP < (size - last); offset += blockDim.x) {
                *value = reinterpret_cast<LoadT*>(data)[offset];

#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    threadVal = r(threadVal, v[j]);
                }
            }

            offset = size - last + threadIdx.x;
            for (; offset < size; offset += blockDim.x)
                threadVal = r(threadVal, data[offset]);

            return threadVal;
        }

        template <int ILP, typename scalar_t, typename accum_t, typename outscalar_t, template <typename, typename, typename> class Epilogue>
        __device__ __forceinline__ void WriteFpropResultsVectorized(int size,
                                                                    const int shift,
                                                                    scalar_t* input,
                                                                    outscalar_t* output,
                                                                    Epilogue<scalar_t, accum_t, outscalar_t> epilogue) {
            using LoadT = aligned_vector<scalar_t, ILP>;
            using StoreT = aligned_vector<outscalar_t, ILP>;

            int offset = threadIdx.x;

            if (shift > 0) {
                input -= shift;
                output -= shift;
                size += shift;

                if (threadIdx.x >= shift && threadIdx.x < size) {
                    output[offset] = epilogue(input[offset]);
                }
                size -= blockDim.x;
                input += blockDim.x;
                output += blockDim.x;
            }

            if (size <= 0) return;

            const int last = size % (ILP * blockDim.x);

            scalar_t in_v[ILP];
            LoadT* in_value = reinterpret_cast<LoadT*>(&in_v);

            outscalar_t out_v[ILP];
            StoreT* out_value = reinterpret_cast<StoreT*>(&out_v);

            for (; offset * ILP < (size - last); offset += blockDim.x) {
                *in_value = reinterpret_cast<LoadT*>(input)[offset];

#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    out_v[j] = epilogue(in_v[j]);
                }

                reinterpret_cast<StoreT*>(output)[offset] = *out_value;
            }

            offset = size - last + threadIdx.x;
            for (; offset < size; offset += blockDim.x) {
                output[offset] = epilogue(input[offset]);
            }
        }

        template <int ILP, typename scalar_t, typename accum_t, typename outscalar_t, template <typename, typename, typename> class Epilogue>
        __device__ __forceinline__ void WriteFpropResults(int classes,
                                                          scalar_t* input,
                                                          outscalar_t* output,
                                                          Epilogue<scalar_t, accum_t, outscalar_t> epilogue) {
            int offset = threadIdx.x;

            int last = classes % (ILP * blockDim.x);

            for (; offset < classes - last; offset += blockDim.x * ILP) {
                scalar_t tmp[ILP];

#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    tmp[j] = input[offset + j * blockDim.x];
                }
#pragma unroll
                for (int j = 0; j < ILP; ++j) {
                    output[offset + j * blockDim.x] = epilogue(tmp[j]);
                }
            }

            for (; offset < classes; offset += blockDim.x) {
                output[offset] = epilogue(input[offset]);
            }
        }

        template <typename T, typename AccumT, typename OutT>
        struct LogSoftMaxForwardEpilogue {
            __device__ __forceinline__ LogSoftMaxForwardEpilogue(AccumT max_input, AccumT sum)
                : max_input(max_input), logsum(std::log(sum)) {}

            __device__ __forceinline__ OutT operator()(T input) const {
                return static_cast<OutT>((AccumT)input - max_input - logsum);
            }

            const AccumT max_input;
            const AccumT logsum;
        };

        template <typename T, typename AccumT, typename OutT>
        struct SoftMaxForwardEpilogue {
            __device__ __forceinline__ SoftMaxForwardEpilogue(AccumT max_input, AccumT sum)
                : max_input(max_input), sum(sum) {}

            __device__ __forceinline__ OutT operator()(T input) const {
                return static_cast<OutT>(std::exp((AccumT)input - max_input) / sum);
            }

            const AccumT max_input;
            const AccumT sum;
        };

        template <int ILP, typename scalar_t, typename accscalar_t, typename outscalar_t,
                  template <typename, typename, typename> class Epilogue>
        __global__ void softmax_block_forward(outscalar_t* output, scalar_t* input, int classes,
                                              int input_stride, int output_stride) {
            extern __shared__ unsigned char smem[];
            auto sdata = reinterpret_cast<accscalar_t*>(smem);

            input += static_cast<std::int64_t>(blockIdx.x) * input_stride;
            output += static_cast<std::int64_t>(blockIdx.x) * output_stride;

            const int input_align_bytes = ILP * sizeof(scalar_t);
            const int output_align_bytes = ILP * sizeof(outscalar_t);

            const int shift = ((uint64_t)input) % input_align_bytes / sizeof(scalar_t);
            const int output_shift = ((uint64_t)output) % output_align_bytes / sizeof(outscalar_t);

            accscalar_t threadMax = ilpReduce<MaxFloat, ILP, scalar_t, accscalar_t>(
                shift, input, classes, MaxFloat<scalar_t, accscalar_t>(), device::numeric_limits<accscalar_t>::lowest());
            accscalar_t max_k = blockReduce<Max, accscalar_t>(
                sdata, threadMax, Max<accscalar_t>(), device::numeric_limits<accscalar_t>::lowest());

            accscalar_t threadExp = ilpReduce<SumExpFloat, ILP, scalar_t, accscalar_t>(
                shift, input, classes, SumExpFloat<scalar_t, accscalar_t>(max_k), static_cast<accscalar_t>(0));
            accscalar_t sumAll = blockReduce<Add, accscalar_t>(
                sdata, threadExp, Add<accscalar_t>(), static_cast<accscalar_t>(0));

            Epilogue<scalar_t, accscalar_t, outscalar_t> epilogue(max_k, sumAll);

            if (shift == output_shift) {
                WriteFpropResultsVectorized<ILP, scalar_t, accscalar_t, outscalar_t, Epilogue>(classes, shift, input, output, epilogue);
            } else {
                WriteFpropResults<ILP, scalar_t, accscalar_t, outscalar_t, Epilogue>(classes, input, output, epilogue);
            }
        }

        template <typename input_t, typename output_t, typename acc_t, bool is_log_softmax>
        void dispatch_blockwise_softmax_forward(cudaStream_t stream, output_t* output, const input_t* input, int softmax_elements,
                                                int input_stride, int output_stride, int batch_count) {
            dim3 grid(batch_count);
            constexpr int ILP = sizeof(float4) / sizeof(input_t);
            dim3 block = SoftMax_getBlockSize(ILP, softmax_elements);
            if (is_log_softmax) {
                softmax_block_forward<ILP, input_t, acc_t, output_t, LogSoftMaxForwardEpilogue>
                    <<<grid, block, block.x * sizeof(acc_t), stream>>>(output, const_cast<input_t*>(input),
                                                                       softmax_elements, input_stride, output_stride);
            } else {
                softmax_block_forward<ILP, input_t, acc_t, output_t, SoftMaxForwardEpilogue>
                    <<<grid, block, block.x * sizeof(acc_t), stream>>>(output, const_cast<input_t*>(input),
                                                                       softmax_elements, input_stride, output_stride);
            }
        }

        template <typename input_t, typename output_t, typename acc_t, bool is_log_softmax>
        __global__ void softmax_strided_forward(output_t* dst, const input_t* src,
                                                int axis_size, int inner_size, std::int64_t num_lanes) {
            for (std::int64_t lane = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 lane < num_lanes;
                 lane += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
            {
                const std::int64_t outer = lane / inner_size;
                const std::int64_t stride = inner_size;
                const std::int64_t base = outer * static_cast<std::int64_t>(axis_size) * stride + (lane - outer * stride);

                acc_t max_value = static_cast<acc_t>(-INFINITY);
                for (int k = 0; k < axis_size; k++) {
                    const acc_t v = static_cast<acc_t>(src[base + k * stride]);
                    max_value = v > max_value ? v : max_value;
                }

                acc_t sum = static_cast<acc_t>(0);
                for (int k = 0; k < axis_size; k++)
                    sum += std::exp((float)(static_cast<acc_t>(src[base + k * stride]) - max_value));

                if (is_log_softmax) {
                    const acc_t log_sum = static_cast<acc_t>(std::log((float)sum));
                    for (int k = 0; k < axis_size; k++) {
                        const std::int64_t o = base + k * stride;
                        dst[o] = static_cast<output_t>(static_cast<acc_t>(src[o]) - max_value - log_sum);
                    }
                } else {
                    for (int k = 0; k < axis_size; k++) {
                        const std::int64_t o = base + k * stride;
                        dst[o] = static_cast<output_t>(std::exp((float)(static_cast<acc_t>(src[o]) - max_value)) / sum);
                    }
                }
            }
        }

        template <typename input_t, typename output_t, typename acc_t, bool is_log_softmax>
        void dispatch_strided_softmax_forward(cudaStream_t stream, output_t* output, const input_t* input,
                                              int axis_size, int outer_size, int inner_size) {
            const std::int64_t num_lanes = static_cast<std::int64_t>(outer_size) * static_cast<std::int64_t>(inner_size);
            constexpr int BLOCK_SIZE = 256;
            std::int64_t num_blocks = (num_lanes + BLOCK_SIZE - 1) / BLOCK_SIZE;
            if (num_blocks > 65535)
                num_blocks = 65535;
            softmax_strided_forward<input_t, output_t, acc_t, is_log_softmax>
                <<<(unsigned int)num_blocks, BLOCK_SIZE, 0, stream>>>(output, input, axis_size, inner_size, num_lanes);
        }
    }

    template <class T>
    void softmax(const Stream& stream, Span<T> output, View<T> input, int axis_size, int outer_size, int inner_size, bool log_softmax) {
        using acc_t = typename detail::softmax_accum<T>::type;

        const int D = axis_size;
        const int N = outer_size;
        if (D == 0 || N == 0 || inner_size == 0)
            return;

        T* dst = output.data().get();
        const T* src = input.data().get();

        if (inner_size != 1) {
            if (log_softmax)
                detail::dispatch_strided_softmax_forward<T, T, acc_t, true>(stream.get(), dst, src, D, N, inner_size);
            else
                detail::dispatch_strided_softmax_forward<T, T, acc_t, false>(stream.get(), dst, src, D, N, inner_size);
            return;
        }

        const bool use_softmax_warp_forward_resource_efficient =
            1024 < D && D <= 2048 && D * static_cast<int>(sizeof(T)) <= 4096 && N >= 8192;
        if ((D <= 1024 && D * static_cast<int>(sizeof(T)) <= 4096) || use_softmax_warp_forward_resource_efficient) {
            if (log_softmax)
                detail::dispatch_warpwise_softmax_forward<T, T, acc_t, true>(stream.get(), dst, src, D, D, N);
            else
                detail::dispatch_warpwise_softmax_forward<T, T, acc_t, false>(stream.get(), dst, src, D, D, N);
        } else {
            if (log_softmax)
                detail::dispatch_blockwise_softmax_forward<T, T, acc_t, true>(stream.get(), dst, src, D, D, D, N);
            else
                detail::dispatch_blockwise_softmax_forward<T, T, acc_t, false>(stream.get(), dst, src, D, D, D, N);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void softmax(const Stream&, Span<__half>, View<__half>, int, int, int, bool);
#endif
    template void softmax(const Stream&, Span<float>, View<float>, int, int, int, bool);

    namespace attn_detail {

        template <class T>
        __device__ __forceinline__ float to_float(T x);
        template <>
        __device__ __forceinline__ float to_float<float>(float x) { return x; }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <>
        __device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }
#endif

        template <class T>
        __device__ __forceinline__ T from_float(float x);
        template <>
        __device__ __forceinline__ float from_float<float>(float x) { return x; }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <>
        __device__ __forceinline__ __half from_float<__half>(float x) { return __float2half_rn(x); }
#endif

        template <class T, int MAX_ELEMS_PER_THREAD>
        __global__ void row_softmax_warp_kernel(
            T* output, const T* input, std::int64_t total_rows, int row_len)
        {
            const std::int64_t warp_id = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
            const int lane = threadIdx.x & 31;
            const std::int64_t total_warps = (static_cast<std::int64_t>(gridDim.x) * blockDim.x) >> 5;

            for (std::int64_t row = warp_id; row < total_rows; row += total_warps) {
                const std::int64_t row_off = row * row_len;
                const T* row_in = input + row_off;
                T* row_out = output + row_off;

                float buf[MAX_ELEMS_PER_THREAD];
                float tmax = -INFINITY;
#pragma unroll
                for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
                    const int k = lane + i * 32;
                    if (k < row_len) {
                        const float v = to_float(row_in[k]);
                        buf[i] = v;
                        tmax = fmaxf(tmax, v);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    tmax = fmaxf(tmax, WARP_SHFL_XOR(tmax, off));

                float tsum = 0.0f;
#pragma unroll
                for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
                    const int k = lane + i * 32;
                    if (k < row_len) {
                        const float e = expf(buf[i] - tmax);
                        buf[i] = e;
                        tsum += e;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    tsum += WARP_SHFL_XOR(tsum, off);

                const float inv_sum = 1.0f / tsum;
#pragma unroll
                for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
                    const int k = lane + i * 32;
                    if (k < row_len)
                        row_out[k] = from_float<T>(buf[i] * inv_sum);
                }
            }
        }

        template <class T>
        __global__ void row_softmax_smem_kernel(
            T* output, const T* input, std::int64_t total_rows, int row_len)
        {
            extern __shared__ float smem[];
            __shared__ float warp_buf[32];
            __shared__ float block_stat;

            const int tid = threadIdx.x;
            const int lane = tid & 31;
            const int wid = tid >> 5;
            const int nwarps = blockDim.x >> 5;

            for (std::int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
                const std::int64_t row_off = row * row_len;
                const T* row_in = input + row_off;
                T* row_out = output + row_off;

                float tmax = -INFINITY;
                for (int k = tid; k < row_len; k += blockDim.x) {
                    const float v = to_float(row_in[k]);
                    smem[k] = v;
                    tmax = fmaxf(tmax, v);
                }

#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    tmax = fmaxf(tmax, WARP_SHFL_XOR(tmax, off));
                if (lane == 0)
                    warp_buf[wid] = tmax;
                __syncthreads();

                if (wid == 0) {
                    float v = (lane < nwarps) ? warp_buf[lane] : -INFINITY;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        v = fmaxf(v, WARP_SHFL_XOR(v, off));
                    if (lane == 0)
                        block_stat = v;
                }
                __syncthreads();
                const float bmax = block_stat;
                __syncthreads();

                float tsum = 0.0f;
                for (int k = tid; k < row_len; k += blockDim.x) {
                    const float e = expf(smem[k] - bmax);
                    smem[k] = e;
                    tsum += e;
                }

#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    tsum += WARP_SHFL_XOR(tsum, off);
                if (lane == 0)
                    warp_buf[wid] = tsum;
                __syncthreads();

                if (wid == 0) {
                    float v = (lane < nwarps) ? warp_buf[lane] : 0.0f;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        v += WARP_SHFL_XOR(v, off);
                    if (lane == 0)
                        block_stat = 1.0f / v;
                }
                __syncthreads();
                const float inv_sum = block_stat;

                for (int k = tid; k < row_len; k += blockDim.x)
                    row_out[k] = from_float<T>(smem[k] * inv_sum);
                __syncthreads();
            }
        }

        __device__ __forceinline__ void online_combine(float& m1, float& d1, float m2, float d2) {
            if (m2 > m1) {
                d1 = (m1 > -INFINITY ? d1 * expf(m1 - m2) : 0.0f) + d2;
                m1 = m2;
            } else if (m2 > -INFINITY) {
                d1 += d2 * expf(m2 - m1);
            }
        }

        template <class T>
        __global__ void row_softmax_online_kernel(
            T* output, const T* input, std::int64_t total_rows, int row_len)
        {
            __shared__ float sm_m[32];
            __shared__ float sm_d[32];

            const int tid = threadIdx.x;
            const int lane = tid & 31;
            const int wid = tid >> 5;
            const int nwarps = blockDim.x >> 5;

            for (std::int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
                const std::int64_t row_off = row * row_len;
                const T* row_in = input + row_off;
                T* row_out = output + row_off;

                float m = -INFINITY;
                float d = 0.0f;
                for (int k = tid; k < row_len; k += blockDim.x) {
                    const float v = to_float(row_in[k]);
                    if (v > m) {
                        d = (m > -INFINITY) ? (d * expf(m - v) + 1.0f) : 1.0f;
                        m = v;
                    } else if (v > -INFINITY) {
                        d += expf(v - m);
                    }
                }

#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float om = WARP_SHFL_XOR(m, off);
                    float od = WARP_SHFL_XOR(d, off);
                    online_combine(m, d, om, od);
                }
                if (lane == 0) {
                    sm_m[wid] = m;
                    sm_d[wid] = d;
                }
                __syncthreads();

                if (wid == 0) {
                    float bm = (lane < nwarps) ? sm_m[lane] : -INFINITY;
                    float bd = (lane < nwarps) ? sm_d[lane] : 0.0f;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float om = WARP_SHFL_XOR(bm, off);
                        float od = WARP_SHFL_XOR(bd, off);
                        online_combine(bm, bd, om, od);
                    }
                    if (lane == 0) {
                        sm_m[0] = bm;
                        sm_d[0] = 1.0f / bd;
                    }
                }
                __syncthreads();

                const float global_m = sm_m[0];
                const float inv_d = sm_d[0];
                for (int k = tid; k < row_len; k += blockDim.x) {
                    const float v = to_float(row_in[k]);
                    row_out[k] = from_float<T>(expf(v - global_m) * inv_d);
                }
                __syncthreads();
            }
        }

        template <class T, int V>
        __global__ void scatter_ctx_tile_vec_kernel(
            T* output, const T* ctx_tile,
            int B, int N, int S_q, int q_start, int qlen,
            int dV_v, int total_v, device::fast_divmod dV_dm)
        {
            using vec_t = device::vector_type<T, V>;
            const int vc = blockIdx.x * blockDim.x + threadIdx.x;
            if (vc >= total_v)
                return;
            int h = 0, d = 0;
            dV_dm.divmod(vc, h, d);
            const auto* src_v = reinterpret_cast<const vec_t*>(ctx_tile);
            auto* dst_v = reinterpret_cast<vec_t*>(output);
            for (int b = blockIdx.z; b < B; b += gridDim.z) {
                const std::int64_t src_head = (static_cast<std::int64_t>(b) * N + h) * qlen * dV_v + d;
                const std::int64_t dst_batch = static_cast<std::int64_t>(b) * S_q * total_v;
                for (int qi = blockIdx.y; qi < qlen; qi += gridDim.y) {
                    vec_t val;
                    device::v_load(val, src_v + src_head + static_cast<std::int64_t>(qi) * dV_v);
                    device::v_store(dst_v + dst_batch + static_cast<std::int64_t>(q_start + qi) * total_v + vc, val);
                }
            }
        }

        template <class T>
        __global__ void scatter_ctx_tile_scalar_kernel(
            T* output, const T* ctx_tile,
            int B, int N, int S_q, int q_start, int qlen,
            int dV, int total_c, device::fast_divmod dV_dm)
        {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= total_c)
                return;
            int h = 0, d = 0;
            dV_dm.divmod(c, h, d);
            for (int b = blockIdx.z; b < B; b += gridDim.z) {
                const std::int64_t src_head = (static_cast<std::int64_t>(b) * N + h) * qlen * dV + d;
                const std::int64_t dst_batch = static_cast<std::int64_t>(b) * S_q * total_c;
                for (int qi = blockIdx.y; qi < qlen; qi += gridDim.y) {
                    output[dst_batch + static_cast<std::int64_t>(q_start + qi) * total_c + c] =
                        ctx_tile[src_head + static_cast<std::int64_t>(qi) * dV];
                }
            }
        }

        template <class T>
        __global__ void transpose_last2_kernel(
            T* output, const T* input,
            int batch, int rows, int cols)
        {
            __shared__ T tile[32][33];
            const int x_in = blockIdx.x * 32 + threadIdx.x;
            const int y_out = blockIdx.x * 32 + threadIdx.y;
            const std::int64_t mat_elems = static_cast<std::int64_t>(rows) * cols;

            for (int tile_y = blockIdx.y * 32; tile_y < rows; tile_y += gridDim.y * 32) {
                const int y_in = tile_y + threadIdx.y;
                const int x_out = tile_y + threadIdx.x;
                for (int b = blockIdx.z; b < batch; b += gridDim.z) {
                    const T* src = input + static_cast<std::int64_t>(b) * mat_elems;
                    T* dst = output + static_cast<std::int64_t>(b) * mat_elems;
#pragma unroll
                    for (int j = 0; j < 32; j += 8) {
                        if (x_in < cols && (y_in + j) < rows)
                            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<std::int64_t>(y_in + j) * cols + x_in];
                    }
                    __syncthreads();
#pragma unroll
                    for (int j = 0; j < 32; j += 8) {
                        if (x_out < rows && (y_out + j) < cols)
                            dst[static_cast<std::int64_t>(y_out + j) * rows + x_out] = tile[threadIdx.x][threadIdx.y + j];
                    }
                    __syncthreads();
                }
            }
        }

    } /* namespace attn_detail */

    template <class T>
    void row_softmax(const Stream& stream,
        Span<T> output, View<T> input,
        std::int64_t total_rows, int row_len)
    {
        if (total_rows <= 0 || row_len <= 0)
            return;
        CV_Assert(output.size() == input.size());
        CV_Assert(static_cast<std::int64_t>(output.size()) >= total_rows * row_len);

        T* dst = output.data().get();
        const T* src = input.data().get();

        if (row_len <= 1024) {
            constexpr int WARPS_PER_BLOCK = 4;
            constexpr int BLOCK = WARPS_PER_BLOCK * 32;
            const unsigned int blocks = static_cast<unsigned int>(
                std::min<std::int64_t>((total_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 65535));
            if (row_len <= 32) {
                attn_detail::row_softmax_warp_kernel<T, 1><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            } else if (row_len <= 64) {
                attn_detail::row_softmax_warp_kernel<T, 2><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            } else if (row_len <= 128) {
                attn_detail::row_softmax_warp_kernel<T, 4><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            } else if (row_len <= 256) {
                attn_detail::row_softmax_warp_kernel<T, 8><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            } else if (row_len <= 512) {
                attn_detail::row_softmax_warp_kernel<T, 16><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            } else {
                attn_detail::row_softmax_warp_kernel<T, 32><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
            }
        } else if (row_len <= 8192) {
            const int BLOCK = (row_len > 2048) ? 512 : 256;
            const unsigned int blocks = static_cast<unsigned int>(std::min<std::int64_t>(total_rows, 65535));
            const std::size_t smem_bytes = static_cast<std::size_t>(row_len) * sizeof(float);
            attn_detail::row_softmax_smem_kernel<T><<<blocks, BLOCK, smem_bytes, stream.get()>>>(dst, src, total_rows, row_len);
        } else {
            constexpr int BLOCK = 512;
            const unsigned int blocks = static_cast<unsigned int>(std::min<std::int64_t>(total_rows, 65535));
            attn_detail::row_softmax_online_kernel<T><<<blocks, BLOCK, 0, stream.get()>>>(dst, src, total_rows, row_len);
        }
    }

    template <class T>
    void scatter_attention_ctx_tile(const Stream& stream,
        Span<T> output, View<T> ctx_tile,
        int B, int N, int S_q, int q_start, int qlen, int dV)
    {
        if (B <= 0 || N <= 0 || qlen <= 0 || dV <= 0)
            return;
        T* dst = output.data().get();
        const T* src = ctx_tile.data().get();
        constexpr int V16 = 16 / static_cast<int>(sizeof(T));
        const bool aligned16 = (dV % V16 == 0) &&
                               (reinterpret_cast<std::uintptr_t>(dst) % 16 == 0) &&
                               (reinterpret_cast<std::uintptr_t>(src) % 16 == 0);
        constexpr int BLOCK = 256;
        const int gy = std::min(qlen, 65535);
        const int gz = std::min(B, 65535);
        if (aligned16) {
            const int dV_v = dV / V16;
            const int total_v = N * dV_v;
            const dim3 grid(static_cast<unsigned int>((static_cast<std::size_t>(total_v) + BLOCK - 1) / BLOCK), gy, gz);
            attn_detail::scatter_ctx_tile_vec_kernel<T, V16><<<grid, BLOCK, 0, stream.get()>>>(
                dst, src, B, N, S_q, q_start, qlen, dV_v, total_v, device::fast_divmod(dV_v));
        } else {
            const int total_c = N * dV;
            const dim3 grid(static_cast<unsigned int>((static_cast<std::size_t>(total_c) + BLOCK - 1) / BLOCK), gy, gz);
            attn_detail::scatter_ctx_tile_scalar_kernel<T><<<grid, BLOCK, 0, stream.get()>>>(
                dst, src, B, N, S_q, q_start, qlen, dV, total_c, device::fast_divmod(dV));
        }
    }

    template <class T>
    void transpose_last2(const Stream& stream, Span<T> output, View<T> input, int batch, int rows, int cols) {
        if (batch <= 0 || rows <= 0 || cols <= 0)
            return;
        const dim3 block(32, 8);
        const unsigned int gx = static_cast<unsigned int>((static_cast<std::size_t>(cols) + 31) / 32);
        const unsigned int gy = static_cast<unsigned int>(std::min<std::size_t>((static_cast<std::size_t>(rows) + 31) / 32, 65535));
        const unsigned int gz = static_cast<unsigned int>(std::min(batch, 65535));
        const dim3 grid(gx, gy, gz);
        attn_detail::transpose_last2_kernel<T><<<grid, block, 0, stream.get()>>>(
            output.data().get(), input.data().get(), batch, rows, cols);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void row_softmax(const Stream&, Span<__half>, View<__half>, std::int64_t, int);
    template void scatter_attention_ctx_tile(const Stream&, Span<__half>, View<__half>, int, int, int, int, int, int);
    template void transpose_last2(const Stream&, Span<__half>, View<__half>, int, int, int);
#endif
    template void row_softmax(const Stream&, Span<float>, View<float>, std::int64_t, int);
    template void scatter_attention_ctx_tile(const Stream&, Span<float>, View<float>, int, int, int, int, int, int);
    template void transpose_last2(const Stream&, Span<float>, View<float>, int, int, int);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
