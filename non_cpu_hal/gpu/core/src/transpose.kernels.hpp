// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of transpose, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

const int TILE = 32;

// a TILE x TILE block goes through shared memory, so both the reads and the writes walk along rows
template<typename T>
__global__ void transposeKernel(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                                int rows, int cols)
{
    __shared__ T tile[TILE][TILE + 1];
    const int x0 = blockIdx.x * TILE;
    for (int y0 = blockIdx.y * TILE; y0 < rows; y0 += gridDim.y * TILE)
    {
        const int x = x0 + threadIdx.x;
        for (int j = threadIdx.y; j < TILE; j += BLOCK_Y)
            if (x < cols && y0 + j < rows)
                tile[j][threadIdx.x] = ((const T*)(src + (size_t)(y0 + j) * sstep))[x];
        __syncthreads();
        const int ox = y0 + threadIdx.x;
        for (int j = threadIdx.y; j < TILE; j += BLOCK_Y)
            if (ox < rows && x0 + j < cols)
                ((T*)(dst + (size_t)(x0 + j) * dstep))[ox] = tile[threadIdx.x][j];
        __syncthreads();
    }
}

// each element above the diagonal is swapped with its counterpart below it
template<typename T>
__global__ void transposeInplaceKernel(unsigned char* data, size_t step, int n)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= n)
        return;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y; y < (unsigned)x; y += gridDim.y * blockDim.y)
    {
        T* a = (T*)(data + (size_t)y * step) + x;
        T* b = (T*)(data + (size_t)x * step) + y;
        const T t = *a;
        *a = *b;
        *b = t;
    }
}

template<int N>
CV_GPU(Error_t) transposeN(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                           int rows, int cols, CV_GPU(Stream_t) s)
{
    void* args[] = { &src, &sstep, &dst, &dstep, &rows, &cols };
    const bool wide = aligned(src, sstep, dst, dstep, alignof(Elem<N>));
    const void* k = wide ? (const void*)transposeKernel<Elem<N> >
                         : (const void*)transposeKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(rows, cols, TILE, TILE), dim3(TILE, BLOCK_Y), args, 0, s);
}

template<int N>
CV_GPU(Error_t) transposeInplaceN(unsigned char* data, size_t step, int n, CV_GPU(Stream_t) s)
{
    void* args[] = { &data, &step, &n };
    const bool wide = aligned(data, step, data, step, alignof(Elem<N>));
    const void* k = wide ? (const void*)transposeInplaceKernel<Elem<N> >
                         : (const void*)transposeInplaceKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(n, n, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y), args, 0, s);
}

} // namespace

CV_GPU(Error_t) transpose(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                          int rows, int cols, int esz, CV_GPU(Stream_t) s)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(transposeN, src, sstep, dst, dstep, rows, cols, s)
}

CV_GPU(Error_t) transposeInplace(unsigned char* data, size_t step, int n, int esz, CV_GPU(Stream_t) s)
{
    if (n <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(transposeInplaceN, data, step, n, s)
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_KERNELS_HPP
