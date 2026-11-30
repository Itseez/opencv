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

// a thread computes PX x PY output pixels
template<typename T, int CN, typename Config>
__global__ void warpAffineKernel(WarpAffineArgs a)
{
    const int PX = Config::PX, PY = Config::PY;
    const int drows = a.drows, dcols = a.dcols;     // copies: stores through out would make the compiler reload a
    const int x0 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * PX;
    if (x0 >= dcols)
        return;
    for (unsigned y0 = (blockIdx.y * blockDim.y + threadIdx.y) * PY; y0 < (unsigned)drows; y0 += gridDim.y * blockDim.y * PY)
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
                // the CPU's fma(M0, x, y*M1 + M2) (warp_kernels.simd.hpp)
                const float sx = fmaf(a.M[0], (float)x, mulThenAdd(a.M[1], (float)y, a.M[2]));
                const float sy = fmaf(a.M[3], (float)x, mulThenAdd(a.M[4], (float)y, a.M[5]));
                float v[CN];
                if (a.interpolation == INTER_NEAREST)
                    readPixel<T, CN>(a, __float2int_rn(sx), __float2int_rn(sy), v);
                else
                    sampleLinear<T, CN>(a, sx, sy, v);
                for (int c = 0; c < CN; c++)
                    out[i * CN + c] = saturate<T>(v[c]);
            }
        }
    }
}

// the instances of warpAffine for T and CN
template<typename T, int CN>
struct WarpAffineInstances : WarpAffineKernel
{
    typedef WarpAffineArgs Args;
    template<typename Config> static const void* function() { return (const void*)warpAffineKernel<T, CN, Config>; }
};

template<typename T, int CN>
CV_GPU(Error_t) warpAffineN(const WarpAffineArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                            CV_GPU(Stream_t) s)
{
    const CV_GPU(Error_t) r = launchVariant<WarpAffineInstances<T, CN> >(c, w, a, s);
    submitted = r == CV_GPU(Success);
    return r;
}

template<typename T, int CN>
bool warpAffineResourcesN(int id, int device, KernelResources& r)
{
    return variantResources<WarpAffineInstances<T, CN> >(id, device, r);
}

} // namespace

bool warpAffineResources(int type, int id, int device, KernelResources& r)
{
    const int cn = channelsOf(type);
    switch (CV_MAT_DEPTH(type))
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN_BOOL(warpAffineResourcesN, unsigned char, id, device, r)
    case CV_16U: CV_ACCEL_GPU_BY_CN_BOOL(warpAffineResourcesN, unsigned short, id, device, r)
    case CV_32F: CV_ACCEL_GPU_BY_CN_BOOL(warpAffineResourcesN, float, id, device, r)
    default: return false;
    }
}

CV_GPU(Error_t) warpAffine(const WarpAffineArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                           CV_GPU(Stream_t) s)
{
    submitted = 0;
    if (a.drows <= 0 || a.dcols <= 0)
        return CV_GPU(Success);
    const int cn = a.cn;
    switch (a.depth)
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN(warpAffineN, unsigned char, a, c, w, submitted, s)
    case CV_16U: CV_ACCEL_GPU_BY_CN(warpAffineN, unsigned short, a, c, w, submitted, s)
    case CV_32F: CV_ACCEL_GPU_BY_CN(warpAffineN, float, a, c, w, submitted, s)
    default: return CV_GPU(ErrorInvalidValue);
    }
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_KERNELS_HPP
