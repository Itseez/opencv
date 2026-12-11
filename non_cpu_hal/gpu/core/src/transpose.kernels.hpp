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

#ifndef CV_ACCEL_GPU_JIT_HOST

/* a TILE x TILE block goes through @p tile in shared memory, so both the reads and the writes walk along rows; every
   thread of the block calls it */
template<typename T>
__device__ __forceinline__ void transposeDevice(const unsigned char* src, size_t sstep, unsigned char* dst,
                                                size_t dstep, int rows, int cols, const ThreadContext2D& ctx,
                                                T (*tile)[TILE + 1])
{
    const int x0 = ctx.blockX * TILE;
    for (int y0 = ctx.blockY * TILE; y0 < rows; y0 += ctx.gridSizeY * TILE)
    {
        const int x = x0 + ctx.threadX;
        for (int j = ctx.threadY; j < TILE; j += BLOCK_Y)
            if (x < cols && y0 + j < rows)
                tile[j][ctx.threadX] = ((const T*)(src + (size_t)(y0 + j) * sstep))[x];
        __syncthreads();
        const int ox = y0 + ctx.threadX;
        for (int j = ctx.threadY; j < TILE; j += BLOCK_Y)
            if (ox < rows && x0 + j < cols)
                ((T*)(dst + (size_t)(x0 + j) * dstep))[ox] = tile[ctx.threadX][j];
        __syncthreads();
    }
}

template<typename T>
__global__ void transposeKernel(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                                int rows, int cols)
{
    __shared__ T tile[TILE][TILE + 1];
    transposeDevice<T>(src, sstep, dst, dstep, rows, cols, currentThreadContext2D(), tile);
}

// each element above the diagonal is swapped with its counterpart below it
template<typename T>
__device__ __forceinline__ void transposeInplaceDevice(unsigned char* data, size_t step, int n,
                                                       const ThreadContext2D& ctx)
{
    const int x = ctx.blockX * ctx.blockSizeX + ctx.threadX;
    if (x >= n)
        return;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)x;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        T* a = (T*)(data + (size_t)y * step) + x;
        T* b = (T*)(data + (size_t)x * step) + y;
        const T t = *a;
        *a = *b;
        *b = t;
    }
}

template<typename T>
__global__ void transposeInplaceKernel(unsigned char* data, size_t step, int n)
{
    transposeInplaceDevice<T>(data, step, n, currentThreadContext2D());
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<int N>
CV_GPU(Error_t) transposeN(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                           int rows, int cols, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &src, &sstep, &dst, &dstep, &rows, &cols };
    const bool wide = aligned(src, sstep, dst, dstep, alignof(Elem<N>));
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string names[2] = { jitElementKernel("transposeKernel", N, false),
                                          jitElementKernel("transposeKernel", N, true) };
    return jitLaunch(jit, "transpose", names[wide], grid(rows, cols, TILE, TILE), dim3(TILE, BLOCK_Y), args, s);
#else
    (void)jit;
    const void* k = wide ? (const void*)transposeKernel<Elem<N> >
                         : (const void*)transposeKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(rows, cols, TILE, TILE), dim3(TILE, BLOCK_Y), args, 0, s);
#endif
}

template<int N>
CV_GPU(Error_t) transposeInplaceN(unsigned char* data, size_t step, int n, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &data, &step, &n };
    const bool wide = aligned(data, step, data, step, alignof(Elem<N>));
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string names[2] = { jitElementKernel("transposeInplaceKernel", N, false),
                                          jitElementKernel("transposeInplaceKernel", N, true) };
    return jitLaunch(jit, "transpose", names[wide], grid(n, n, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y), args, s);
#else
    (void)jit;
    const void* k = wide ? (const void*)transposeInplaceKernel<Elem<N> >
                         : (const void*)transposeInplaceKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(n, n, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y), args, 0, s);
#endif
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the kernel instances the launchers above use, all compiled together on the first use of any, as they are cheap
inline void transposeJitInstances(const std::string&, std::vector<std::string>& names)
{
    jitElementInstances("transposeKernel", names);
    jitElementInstances("transposeInplaceKernel", names);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
CV_GPU(Error_t) transpose(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                          int rows, int cols, int esz, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(transposeN, src, sstep, dst, dstep, rows, cols, s, jit)
}

CV_GPU(Error_t) transposeInplace(unsigned char* data, size_t step, int n, int esz, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (n <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(transposeInplaceN, data, step, n, s, jit)
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_TRANSPOSE_KERNELS_HPP
