// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of bilateralFilter, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

//! bilateralFilter as its kernel takes it (bilateralFilter() in bilateral.hpp)
struct BilateralArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols, radius, border;
    float colorCoeff;
    double spaceCoeff;
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! row @p y of the input; read through the border unless INSIDE, NULL for BORDER_CONSTANT outside
template<bool INSIDE, typename T>
__device__ __forceinline__ const T* bilateralRow(const BilateralArgs& a, int y)
{
    if (!INSIDE)
        y = borderIndex(y, a.rows, a.border);
    return y < 0 ? 0 : (const T*)(a.src + (size_t)y * a.sstep);
}

//! pixel @p x of @p row, a row bilateralRow() gave; read through the border unless INSIDE, zeros outside for
//! BORDER_CONSTANT, as in the CPU's copyMakeBorder()
template<bool INSIDE, typename T, int CN>
__device__ __forceinline__ void bilateralLoad(const BilateralArgs& a, const T* row, int x, float (&v)[CN])
{
    if (!INSIDE)
        x = borderIndex(x, a.cols, a.border);
    const bool zero = !INSIDE && (row == 0 || x < 0);
    for (int c = 0; c < CN; c++)
        v[c] = zero ? 0.f : (float)row[x * CN + c];
}

/* Output pixel (@p x, @p y) of CV_8U: the weights of the space table @p spaceW, by squared distance, times those of the
   color table @p colorW, by the sum of absolute differences, summed as the CPU's vector loop sums them (an fma for
   each weighted value), then divided and rounded as it does. INSIDE: the window is within the image. */
template<bool INSIDE, int CN>
__device__ __forceinline__ void bilateralPixel(const BilateralArgs& a, const float* spaceW, const float* colorW,
                                               int x, int y, unsigned char)
{
#pragma clang fp contract(off)
    const int radius = a.radius, n2 = radius * radius;
    float p[CN], sum[CN], wsum = 0.f;
    bilateralLoad<true>(a, bilateralRow<true, unsigned char>(a, y), x, p);
    for (int c = 0; c < CN; c++)
        sum[c] = 0.f;
    int half = radius;
    for (int dy = -radius; dy <= radius; dy++)
    {
        // the row's half width within the circle, which grows to the middle row and shrinks after it
        while (half * half + dy * dy > n2)
            half--;
        while ((half + 1) * (half + 1) + dy * dy <= n2)
            half++;
        const unsigned char* row = bilateralRow<INSIDE, unsigned char>(a, y + dy);
        for (int dx = -half; dx <= half; dx++)
        {
            float v[CN];
            bilateralLoad<INSIDE>(a, row, x + dx, v);
            int diff = 0;
            for (int c = 0; c < CN; c++)
                diff += abs((int)v[c] - (int)p[c]);
            const float w = spaceW[dx * dx + dy * dy] * colorW[diff];
            wsum += w;
            for (int c = 0; c < CN; c++)
                sum[c] = fmaf(v[c], w, sum[c]);
        }
    }
    unsigned char* out = a.dst + (size_t)y * a.dstep + (size_t)x * CN;
    if (CN == 1)
        out[0] = saturate<unsigned char>(sum[0] / wsum);
    else
    {
        const float inv = 1.f / wsum;
        for (int c = 0; c < CN; c++)
            out[c] = saturate<unsigned char>(sum[c] * inv);
    }
}

/* Output pixel (@p x, @p y) of CV_32F, as the CPU computes it but for the color weight, which the GPU computes with its
   exponent instruction where the CPU interpolates it in a table: the inputs but p itself and those with a NaN channel,
   weighted by color only when p has no NaN, then p added with weight 1 when it has none. */
template<bool INSIDE, int CN>
__device__ __forceinline__ void bilateralPixel(const BilateralArgs& a, const float* spaceW, const float*,
                                               int x, int y, float)
{
#pragma clang fp contract(off)
    const int radius = a.radius, n2 = radius * radius;
    float p[CN], sum[CN], wsum = 0.f;
    bilateralLoad<true>(a, bilateralRow<true, float>(a, y), x, p);
    bool pNaN = false;
    for (int c = 0; c < CN; c++)
    {
        pNaN = pNaN || __builtin_isnan(p[c]);
        sum[c] = 0.f;
    }
    int half = radius;
    for (int dy = -radius; dy <= radius; dy++)
    {
        while (half * half + dy * dy > n2)
            half--;
        while ((half + 1) * (half + 1) + dy * dy <= n2)
            half++;
        const float* row = bilateralRow<INSIDE, float>(a, y + dy);
        for (int dx = -half; dx <= half; dx++)
        {
            if (dx == 0 && dy == 0)
                continue;
            float v[CN];
            bilateralLoad<INSIDE>(a, row, x + dx, v);
            bool vNaN = false;
            float diff = 0.f;
            for (int c = 0; c < CN; c++)
            {
                vNaN = vNaN || __builtin_isnan(v[c]);
                diff += fabsf(v[c] - p[c]);
            }
            if (vNaN)
                continue;
            const float w = spaceW[dx * dx + dy * dy] * (pNaN ? 1.f : __expf(diff * diff * a.colorCoeff));
            wsum += w;
            for (int c = 0; c < CN; c++)
                sum[c] = fmaf(v[c], w, sum[c]);
        }
    }
    float* out = (float*)(a.dst + (size_t)y * a.dstep) + (size_t)x * CN;
    if (CN == 1)
        out[0] = pNaN ? sum[0] / wsum : (sum[0] + p[0]) / (wsum + 1.f);
    else
    {
        const float inv = pNaN ? 1.f / wsum : 1.f / (wsum + 1.f);
        for (int c = 0; c < CN; c++)
            out[c] = (sum[c] + (pNaN ? 0.f : p[c])) * inv;
    }
}

/* A thread per output pixel. The block first fills @p shared, its dynamic shared memory, with the CPU's weight
   tables: the space weights by squared distance n, exp(sqrt(n)^2 * spaceCoeff) in double as the CPU computes them,
   and for CV_8U the color weights by the sum of absolute differences i, exp(i^2 * colorCoeff) in float. */
template<typename T, int CN>
__device__ __forceinline__ void bilateralDevice(const BilateralArgs& a, const ThreadContext2D& ctx, float* shared)
{
    const int radius = a.radius, n2 = radius * radius;
    float* spaceW = shared;
    float* colorW = shared + n2 + 1;
    const int threads = ctx.blockSizeX * ctx.blockSizeY, tid = ctx.threadY * ctx.blockSizeX + ctx.threadX;
    for (int n = tid; n <= n2; n += threads)
    {
        const double r = sqrt((double)n);
        spaceW[n] = (float)exp(r * r * a.spaceCoeff);
    }
    if (sizeof(T) == 1)
        for (int i = tid; i < 256 * CN; i += threads)
            colorW[i] = expf((float)(i * i) * a.colorCoeff);
    __syncthreads();
    const int rows = a.rows, cols = a.cols;
    const int x = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX);
    if (x >= cols)
        return;
    const bool insideX = x - radius >= 0 && x + radius < cols;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)rows; y += ctx.gridSizeY * ctx.blockSizeY)
    {
        if (insideX && (int)y - radius >= 0 && (int)y + radius < rows)
            bilateralPixel<true, CN>(a, spaceW, colorW, x, (int)y, T());
        else
            bilateralPixel<false, CN>(a, spaceW, colorW, x, (int)y, T());
    }
}

template<typename T, int CN>
__global__ void bilateralKernel(BilateralArgs a)
{
    extern __shared__ float bilateralTables[];
    bilateralDevice<T, CN>(a, currentThreadContext2D(), bilateralTables);
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the name expression of the instance the launcher below uses for elements of @p type with @p cn channels
inline std::string bilateralName(const char* type, int cn)
{
    return jitKernel("bilateralKernel", format("%s, %d", type, cn));
}
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<typename T, int CN>
CV_GPU(Error_t) bilateralFilterN(BilateralArgs& a, size_t sharedBytes, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &a };
    const dim3 g = grid(a.rows, a.cols, BLOCK_X, BLOCK_Y), b(BLOCK_X, BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string name = bilateralName(jitTypeName<T>(), CN);
    return jitLaunch(jit, "bilateral", name, g, b, args, s, sharedBytes);
#else
    (void)jit;
    return CV_GPU(LaunchKernel)((const void*)bilateralKernel<T, CN>, g, b, args, sharedBytes, s);
#endif
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the four instances the launcher above uses, all compiled together on the first use of any: with hiprtc on a gfx1151
//! one costs about 0.2 s and the four 0.31 s
inline void bilateralJitInstances(const std::string&, std::vector<std::string>& names)
{
    for (const char* type : { jitTypeName<unsigned char>(), jitTypeName<float>() })
        for (int cn : { 1, 3 })
            names.push_back(bilateralName(type, cn));
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
size_t bilateralFilterTableBytes(int depth, int cn, int radius)
{
    return ((size_t)radius * radius + 1 + (depth == CV_8U ? 256 * (size_t)cn : 0)) * sizeof(float);
}

CV_GPU(Error_t) bilateralFilter(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep, int rows,
                                int cols, int depth, int cn, int radius, float colorCoeff, double spaceCoeff,
                                int border, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    if (radius < 1 || radius > 1 << 14)
        return CV_GPU(ErrorInvalidValue);
    BilateralArgs a;
    a.src = src;
    a.sstep = sstep;
    a.dst = dst;
    a.dstep = dstep;
    a.rows = rows;
    a.cols = cols;
    a.radius = radius;
    a.border = border;
    a.colorCoeff = colorCoeff;
    a.spaceCoeff = spaceCoeff;
    const size_t sharedBytes = bilateralFilterTableBytes(depth, cn, radius);
    if (depth == CV_8U && cn == 1)
        return bilateralFilterN<unsigned char, 1>(a, sharedBytes, s, jit);
    if (depth == CV_8U && cn == 3)
        return bilateralFilterN<unsigned char, 3>(a, sharedBytes, s, jit);
    if (depth == CV_32F && cn == 1)
        return bilateralFilterN<float, 1>(a, sharedBytes, s, jit);
    if (depth == CV_32F && cn == 3)
        return bilateralFilterN<float, 3>(a, sharedBytes, s, jit);
    return CV_GPU(ErrorInvalidValue);
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BILATERAL_KERNELS_HPP
