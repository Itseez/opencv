// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of flip, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

#ifndef CV_ACCEL_GPU_JIT_HOST

template<typename T>
__device__ __forceinline__ void flipDevice(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                                           int rows, int cols, bool flipRows, bool flipCols, const ThreadContext2D& ctx)
{
    const int x = ctx.blockX * ctx.blockSizeX + ctx.threadX;
    if (x >= cols)
        return;
    const int sx = flipCols ? cols - 1 - x : x;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)rows;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        const unsigned sy = flipRows ? (unsigned)rows - 1 - y : y;
        ((T*)(dst + (size_t)y * dstep))[x] = ((const T*)(src + (size_t)sy * sstep))[sx];
    }
}

template<typename T>
__global__ void flipKernel(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                           int rows, int cols, bool flipRows, bool flipCols)
{
    flipDevice<T>(src, sstep, dst, dstep, rows, cols, flipRows, flipCols, currentThreadContext2D());
}

// each mirrored pair is swapped once, by the thread of its first element
template<typename T>
__device__ __forceinline__ void flipInplaceDevice(unsigned char* data, size_t step, int rows, int cols, bool flipRows,
                                                  bool flipCols, const ThreadContext2D& ctx)
{
    const int x = ctx.blockX * ctx.blockSizeX + ctx.threadX;
    if (x >= cols)
        return;
    const int mx = flipCols ? cols - 1 - x : x;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)rows;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        const unsigned my = flipRows ? (unsigned)rows - 1 - y : y;
        if (y > my || (y == my && x >= mx))
            continue;
        T* a = (T*)(data + (size_t)y * step) + x;
        T* b = (T*)(data + (size_t)my * step) + mx;
        const T t = *a;
        *a = *b;
        *b = t;
    }
}

template<typename T>
__global__ void flipInplaceKernel(unsigned char* data, size_t step, int rows, int cols, bool flipRows, bool flipCols)
{
    flipInplaceDevice<T>(data, step, rows, cols, flipRows, flipCols, currentThreadContext2D());
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<int N>
CV_GPU(Error_t) flipN(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                      int rows, int cols, int mode, CV_GPU(Stream_t) s, JitCache* jit)
{
    // OpenCV's codes: 0 around the x axis (rows), > 0 around the y axis (columns), < 0 both
    bool flipRows = mode <= 0, flipCols = mode != 0;
    void* args[] = { &src, &sstep, &dst, &dstep, &rows, &cols, &flipRows, &flipCols };
    const bool wide = aligned(src, sstep, dst, dstep, alignof(Elem<N>));
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string names[2] = { jitElementKernel("flipKernel", N, false),
                                          jitElementKernel("flipKernel", N, true) };
    return jitLaunch(jit, "flip", names[wide], grid(rows, cols, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y), args, s);
#else
    (void)jit;
    const void* k = wide ? (const void*)flipKernel<Elem<N> > : (const void*)flipKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(rows, cols, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y),
                                args, 0, s);
#endif
}

template<int N>
CV_GPU(Error_t) flipInplaceN(unsigned char* data, size_t step, int rows, int cols, int mode, CV_GPU(Stream_t) s, JitCache* jit)
{
    bool flipRows = mode <= 0, flipCols = mode != 0;
    void* args[] = { &data, &step, &rows, &cols, &flipRows, &flipCols };
    const bool wide = aligned(data, step, data, step, alignof(Elem<N>));
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string names[2] = { jitElementKernel("flipInplaceKernel", N, false),
                                          jitElementKernel("flipInplaceKernel", N, true) };
    return jitLaunch(jit, "flip", names[wide], grid(rows, cols, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y), args, s);
#else
    (void)jit;
    const void* k = wide ? (const void*)flipInplaceKernel<Elem<N> > : (const void*)flipInplaceKernel<Bytes<N> >;
    return CV_GPU(LaunchKernel)(k, grid(rows, cols, BLOCK_X, BLOCK_Y), dim3(BLOCK_X, BLOCK_Y),
                                args, 0, s);
#endif
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the kernel instances the launchers above use, all compiled together on the first use of any, as they are cheap
inline void flipJitInstances(const std::string&, std::vector<std::string>& names)
{
    jitElementInstances("flipKernel", names);
    jitElementInstances("flipInplaceKernel", names);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
CV_GPU(Error_t) flip(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep,
                     int rows, int cols, int esz, int mode, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(flipN, src, sstep, dst, dstep, rows, cols, mode, s, jit)
}

CV_GPU(Error_t) flipInplace(unsigned char* data, size_t step, int rows, int cols, int esz, int mode,
                            CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    CV_ACCEL_GPU_BY_SIZE(flipInplaceN, data, step, rows, cols, mode, s, jit)
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_KERNELS_HPP
