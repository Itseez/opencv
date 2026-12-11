// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of warpAffine, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

//! cv::InterpolationFlags, which core does not see
enum { INTER_NEAREST = 0, INTER_LINEAR = 1 };

//! the output pixels a thread computes, PX x PY: 1 x 1 was the best default on an RTX 4080 and a gfx1151
const int WARP_PX = 1, WARP_PY = 1;

//! warpAffine's work as its kernel takes it (warpAffine() in warp.hpp)
struct WarpAffineArgs
{
    const unsigned char* src;
    size_t sstep;
    int srows, scols;
    unsigned char* dst;
    size_t dstep;
    int drows, dcols;
    float M[6];         // output (x, y) -> input
    float bval[4];
    int interpolation, border;
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! input pixel (@p x, @p y) as floats; outside the image the border's pixel
template<typename T, int CN>
__device__ inline void readPixel(const WarpAffineArgs& a, int x, int y, float* v)
{
    x = borderIndex(x, a.scols, a.border);
    y = borderIndex(y, a.srows, a.border);
    const T* q = (const T*)(a.src + (size_t)(y < 0 ? 0 : y) * a.sstep) + (x < 0 ? 0 : x) * CN;
    for (int c = 0; c < CN; c++)
        v[c] = x < 0 || y < 0 ? a.bval[c] : (float)q[c];
}

//! bilinear interpolation at (@p sx, @p sy), with the CPU's operations (warp_common.vector.hpp)
template<typename T, int CN>
__device__ inline void sampleLinear(const WarpAffineArgs& a, float sx, float sy, float* v)
{
    const int ix = __float2int_rd(sx), iy = __float2int_rd(sy);
    const int ix1 = ix < 0x7fffffff ? ix + 1 : ix, iy1 = iy < 0x7fffffff ? iy + 1 : iy;   // no overflow far outside
    const float fx = sx - (float)ix, fy = sy - (float)iy;
    float p00[CN], p01[CN], p10[CN], p11[CN];
    readPixel<T, CN>(a, ix, iy, p00);
    readPixel<T, CN>(a, ix1, iy, p01);
    readPixel<T, CN>(a, ix, iy1, p10);
    readPixel<T, CN>(a, ix1, iy1, p11);
    for (int c = 0; c < CN; c++)
    {
        const float v0 = fmaf(fx, p01[c] - p00[c], p00[c]);
        const float v1 = fmaf(fx, p11[c] - p10[c], p10[c]);
        v[c] = fmaf(fy, v1 - v0, v0);
    }
}

//! output pixel (@p x, @p y) before it is stored, so that a fused kernel can use it without writing an image
template<typename T, int CN>
__device__ __forceinline__ Pixel<CN> warpAffineAt(const WarpAffineArgs& a, int x, int y)
{
    // the CPU's fma(M0, x, y*M1 + M2) (warp_kernels.simd.hpp)
    const float sx = fmaf(a.M[0], (float)x, mulThenAdd(a.M[1], (float)y, a.M[2]));
    const float sy = fmaf(a.M[3], (float)x, mulThenAdd(a.M[4], (float)y, a.M[5]));
    Pixel<CN> p;
    if (a.interpolation == INTER_NEAREST)
        readPixel<T, CN>(a, __float2int_rn(sx), __float2int_rn(sy), p.v);
    else
        sampleLinear<T, CN>(a, sx, sy, p.v);
    return p;
}

// a thread computes PX x PY output pixels
template<typename T, int CN, int PX, int PY>
__device__ __forceinline__ void warpAffineDevice(const WarpAffineArgs& a, const ThreadContext2D& ctx)
{
    const int drows = a.drows, dcols = a.dcols;     // copies: stores through out would make the compiler reload a
    const int x0 = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX) * PX;
    if (x0 >= dcols)
        return;
    for (unsigned y0 = (ctx.blockY * ctx.blockSizeY + ctx.threadY) * PY; y0 < (unsigned)drows;
         y0 += ctx.gridSizeY * ctx.blockSizeY * PY)
    {
#pragma unroll
        for (int m = 0; m < PY; m++)
        {
            const unsigned y = y0 + m;
            if (y >= (unsigned)drows)
                break;
            T* out = (T*)(a.dst + (size_t)y * a.dstep) + x0 * CN;
#pragma unroll
            for (int i = 0; i < PX; i++)
            {
                const int x = x0 + i;
                if (x >= dcols)
                    break;
                storePixel<T, CN>(out + i * CN, warpAffineAt<T, CN>(a, x, (int)y));
            }
        }
    }
}

template<typename T, int CN, int PX, int PY>
__global__ void warpAffineKernel(WarpAffineArgs a)
{
    warpAffineDevice<T, CN, PX, PY>(a, currentThreadContext2D());
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the name expression of warpAffineKernel for elements of @p type with @p cn channels
inline std::string warpAffineName(const char* type, int cn)
{
    return jitKernel("warpAffineKernel", format("%s, %d, %d, %d", type, cn, WARP_PX, WARP_PY));
}
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<typename T, int CN>
CV_GPU(Error_t) warpAffineN(WarpAffineArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &a };
    const dim3 g = grid(a.drows, a.dcols, BLOCK_X * WARP_PX, BLOCK_Y * WARP_PY), b(BLOCK_X, BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string name = warpAffineName(jitTypeName<T>(), CN);
    return jitLaunch(jit, "warp", name, g, b, args, s);
#else
    (void)jit;
    return CV_GPU(LaunchKernel)((const void*)warpAffineKernel<T, CN, WARP_PX, WARP_PY>, g, b, args, 0, s);
#endif
}

// 2 channels are left out: the CPU warps them in fixed point, which the kernels do not follow
template<typename T>
CV_GPU(Error_t) warpAffineT(WarpAffineArgs& a, int cn, CV_GPU(Stream_t) s, JitCache* jit)
{
    switch (cn)
    {
    case 1: return warpAffineN<T, 1>(a, s, jit);
    case 3: return warpAffineN<T, 3>(a, s, jit);
    case 4: return warpAffineN<T, 4>(a, s, jit);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! @p instance if the launchers above use it: each compiles alone on first use, as it costs 50-70 ms with hiprtc
inline void warpJitInstances(const std::string& instance, std::vector<std::string>& names)
{
    for (const char* type : { jitTypeName<unsigned char>(), jitTypeName<unsigned short>(), jitTypeName<float>() })
        for (int cn : { 1, 3, 4 })
            if (instance == warpAffineName(type, cn))
                names.push_back(instance);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
CV_GPU(Error_t) warpAffine(const unsigned char* src, size_t sstep, int srows, int scols,
                           unsigned char* dst, size_t dstep, int drows, int dcols, int depth, int cn,
                           const float M[6], const float bval[4], int interpolation, int border,
                           CV_GPU(Stream_t) s, JitCache* jit)
{
    if (drows <= 0 || dcols <= 0)
        return CV_GPU(Success);
    WarpAffineArgs a;
    a.src = src;
    a.sstep = sstep;
    a.srows = srows;
    a.scols = scols;
    a.dst = dst;
    a.dstep = dstep;
    a.drows = drows;
    a.dcols = dcols;
    for (int i = 0; i < 6; i++)
        a.M[i] = M[i];
    for (int c = 0; c < 4; c++)
        a.bval[c] = bval[c];
    a.interpolation = interpolation;
    a.border = border;
    switch (depth)
    {
    case CV_8U: return warpAffineT<unsigned char>(a, cn, s, jit);
    case CV_16U: return warpAffineT<unsigned short>(a, cn, s, jit);
    case CV_32F: return warpAffineT<float>(a, cn, s, jit);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_KERNELS_HPP
