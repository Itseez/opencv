// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of boxFilter, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

// tiles of 32 x 64 output pixels, 2 x 4 per thread of 16 x 16 blocks
const int BOX_BLOCK_X = 16, BOX_BLOCK_Y = 16, BOX_PX = 2, BOX_PY = 4;

//! how a window sum becomes an output pixel, as the CPU's column filter does it for the type of its sums
enum { BOX_SUM = 0,     // saturated: not normalized, or a window of one pixel
       BOX_FIXED = 1,   // CV_8U windows of up to 256 pixels: (sum + divDelta) * divScale >> 23
       BOX_SCALE = 2 }; // times 1 / area in float, rounded half to even and saturated

//! boxFilter's arithmetic per depth: row sums W, kept in shared memory, and window sums A; the integer ones are the
//! CPU's exact sums (box_filter.simd.hpp), the float ones sum in float where the CPU sums in double
template<typename T> struct Box { typedef int W; typedef int A; };
template<> struct Box<unsigned char> { typedef unsigned short W; typedef unsigned A; };
template<> struct Box<float> { typedef float W; typedef float A; };

//! a pixel, aligned as far as its size allows, so that WIDE kernels load and store it at once
template<typename T, int CN> struct alignas(elemAlign(sizeof(T) * CN)) BoxPixel { T v[CN]; };

//! boxFilter as its kernel takes it (boxFilter() in box.hpp)
struct BoxTiledArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols;
    int kw, kh, ax, ay;
    int border, mode;
    unsigned divDelta, divScale;
    float scale;
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! a window sum as an output pixel, as @p a's mode says
template<typename T> __device__ inline T boxResult(typename Box<T>::A s, const BoxTiledArgs& a);
template<> __device__ inline unsigned char boxResult<unsigned char>(unsigned s, const BoxTiledArgs& a)
{
    if (a.mode == BOX_FIXED)
        return (unsigned char)((s + a.divDelta) * a.divScale >> 23);
    if (a.mode == BOX_SCALE)
        return saturate<unsigned char>((float)s * a.scale);
    return (unsigned char)(s < 255u ? s : 255u);
}
template<> __device__ inline unsigned short boxResult<unsigned short>(int s, const BoxTiledArgs& a)
{
    if (a.mode == BOX_SCALE)
        return saturate<unsigned short>((float)s * a.scale);
    return (unsigned short)(s > 65535 ? 65535 : s);
}
template<> __device__ inline short boxResult<short>(int s, const BoxTiledArgs& a)
{
    if (a.mode == BOX_SCALE)
        return saturate<short>((float)s * a.scale);
    return (short)(s < -32768 ? -32768 : s > 32767 ? 32767 : s);
}
template<> __device__ inline float boxResult<float>(float s, const BoxTiledArgs& a)
{
    return a.mode == BOX_SCALE ? s * a.scale : s;
}

//! pixel @p p of @p line, a line of @p len pixels, read through @p border, in one load if WIDE; zeros outside for
//! BORDER_CONSTANT
template<bool INSIDE, int WIDE, int CN, typename A, typename T>
__device__ __forceinline__ void loadPixel(const T* line, int p, int len, int border, A (&v)[CN])
{
    const int q = INSIDE ? p : borderIndex(p, len, border);
    if (WIDE)
    {
        const BoxPixel<T, CN> px = q < 0 ? BoxPixel<T, CN>() : ((const BoxPixel<T, CN>*)line)[q];
        for (int c = 0; c < CN; c++)
            v[c] = (A)px.v[c];
    }
    else
        for (int c = 0; c < CN; c++)
            v[c] = q < 0 ? (A)0 : (A)line[q * CN + c];
}

/* The sums along @p line of the RX windows of @p kw pixels that start at @p x, x + 1, ...: the first adds its pixels,
   each next one adds the pixel that enters and subtracts the one that leaves, which is exact for integers. INSIDE
   skips the border, for windows all within the line. */
template<int RX, bool INSIDE, int WIDE, int CN, typename A, typename T>
__device__ __forceinline__ void rowSums(const T* line, int x, int kw, int len, int border, A (&acc)[RX][CN])
{
    A s[CN];
    for (int c = 0; c < CN; c++)
        s[c] = 0;
    for (int j = 0; j < kw; j++)
    {
        A v[CN];
        loadPixel<INSIDE, WIDE>(line, x + j, len, border, v);
        for (int c = 0; c < CN; c++)
            s[c] += v[c];
    }
#pragma unroll
    for (int i = 0; i < RX; i++)
    {
        if (i > 0)
        {
            A in[CN], out[CN];
            loadPixel<INSIDE, WIDE>(line, x + i + kw - 1, len, border, in);
            loadPixel<INSIDE, WIDE>(line, x + i - 1, len, border, out);
            for (int c = 0; c < CN; c++)
                s[c] = s[c] + in[c] - out[c];
        }
        for (int c = 0; c < CN; c++)
            acc[i][c] = s[c];
    }
}

/* A block per tile of TW x TH output pixels (the block size times PX x PY). First the sums along x for the tile's
   columns, RX per work item, of its rows and of the kh - 1 rows its windows reach beyond them, into @p shared, the
   block's dynamic shared memory; then each thread sums down PX columns a block width apart, so that its writes
   coalesce, PY rows each: the first adds its kh row sums, each next one slides down a row. WIDE loads and stores a
   pixel at once, for rows aligned to its BoxPixel. */
template<typename T, int CN, int PX, int PY, int WIDE>
__device__ __forceinline__ void boxTiledDevice(const BoxTiledArgs& a, const ThreadContext2D& ctx,
                                               unsigned long long* shared)
{
    typedef typename Box<T>::W W;
    typedef typename Box<T>::A A;
    W* mid = (W*)shared;
    const int RX = 4;
    const int rows = a.rows, cols = a.cols, border = a.border, kw = a.kw, kh = a.kh, ax = a.ax, ay = a.ay;
    const int TW = ctx.blockSizeX * PX, TH = ctx.blockSizeY * PY, midRows = TH + kh - 1;
    const int x0 = ctx.blockX * TW;
    const int groups = (TW + RX - 1) / RX, threads = ctx.blockSizeX * ctx.blockSizeY;
    // the row stage walks (row, group) pairs threads apart, stepping both instead of dividing per pair
    const int tid = ctx.threadY * ctx.blockSizeX + ctx.threadX;
    const int rFirst = tid / groups, gFirst = tid - rFirst * groups;
    const int rStep = threads / groups, gStep = threads - rStep * groups;
    const bool insideX = x0 - ax >= 0 && x0 + groups * RX + kw - 1 - ax <= cols;
    const unsigned tiles = (unsigned)((rows + TH - 1) / TH);
    for (unsigned tile = ctx.blockY; tile < tiles; tile += ctx.gridSizeY)
    {
        const int y0 = (int)tile * TH;
        const bool inside = insideX && y0 - ay >= 0 && y0 + midRows - ay <= rows;
        for (int r = rFirst, g = gFirst; r < midRows; r += rStep)
        {
            const int c = g * RX;
            const int y = inside ? y0 + r - ay : borderIndex(y0 + r - ay, rows, border);
            A acc[RX][CN];
            if (y < 0)
            {
                for (int i = 0; i < RX; i++)
                    for (int ch = 0; ch < CN; ch++)
                        acc[i][ch] = 0;
            }
            else
            {
                const T* line = (const T*)(a.src + (size_t)y * a.sstep);
                if (inside)
                    rowSums<RX, true, WIDE>(line, x0 + c - ax, kw, cols, border, acc);
                else
                    rowSums<RX, false, WIDE>(line, x0 + c - ax, kw, cols, border, acc);
            }
#pragma unroll
            for (int i = 0; i < RX; i++)
                if (c + i < TW)
                    for (int ch = 0; ch < CN; ch++)
                        mid[(r * TW + c + i) * CN + ch] = (W)acc[i][ch];
            g += gStep;
            if (g >= groups)
            {
                g -= groups;
                r++;
            }
        }
        __syncthreads();
        const int r0 = ctx.threadY * PY;
#pragma unroll
        for (int i = 0; i < PX; i++)
        {
            const int c = ctx.threadX + i * ctx.blockSizeX;
            if (x0 + c >= cols)
                continue;
            A s[CN];
            for (int ch = 0; ch < CN; ch++)
                s[ch] = 0;
            for (int t = 0; t < kh; t++)
            {
                const W* line = mid + ((r0 + t) * TW + c) * CN;
                for (int ch = 0; ch < CN; ch++)
                    s[ch] += (A)line[ch];
            }
#pragma unroll
            for (int m = 0; m < PY; m++)
            {
                if (y0 + r0 + m >= rows)
                    break;
                if (m > 0)
                {
                    const W* in = mid + ((r0 + m + kh - 1) * TW + c) * CN;
                    const W* out = mid + ((r0 + m - 1) * TW + c) * CN;
                    for (int ch = 0; ch < CN; ch++)
                        s[ch] = s[ch] + (A)in[ch] - (A)out[ch];
                }
                BoxPixel<T, CN> px;
                for (int ch = 0; ch < CN; ch++)
                    px.v[ch] = boxResult<T>(s[ch], a);
                T* o = (T*)(a.dst + (size_t)(y0 + r0 + m) * a.dstep) + (x0 + c) * CN;
                if (WIDE)
                    *(BoxPixel<T, CN>*)o = px;
                else
                    for (int ch = 0; ch < CN; ch++)
                        o[ch] = px.v[ch];
            }
        }
        __syncthreads();
    }
}

template<typename T, int CN, int PX, int PY, int WIDE>
__global__ void boxTiled(BoxTiledArgs a)
{
    extern __shared__ unsigned long long boxTile[];
    boxTiledDevice<T, CN, PX, PY, WIDE>(a, currentThreadContext2D(), boxTile);
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the name expression of the instance the launchers below use for elements of @p type with @p cn channels
inline std::string boxTiledName(const char* type, int cn, int wide)
{
    return jitKernel("boxTiled", format("%s, %d, %d, %d, %d", type, cn, BOX_PX, BOX_PY, wide));
}
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<typename T, int CN, int WIDE>
CV_GPU(Error_t) boxTiledN(BoxTiledArgs& t, size_t sharedBytes, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &t };
    const dim3 g = grid(t.rows, t.cols, BOX_BLOCK_X * BOX_PX, BOX_BLOCK_Y * BOX_PY), b(BOX_BLOCK_X, BOX_BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string name = boxTiledName(jitTypeName<T>(), CN, WIDE);
    return jitLaunch(jit, "box", name, g, b, args, s, sharedBytes);
#else
    (void)jit;
    return CV_GPU(LaunchKernel)((const void*)boxTiled<T, CN, BOX_PX, BOX_PY, WIDE>, g, b, args, sharedBytes, s);
#endif
}

//! the WIDE kernel for 2 and 4 channels, whose pixels are wider than their elements, where the rows are aligned to them
template<typename T, int CN>
CV_GPU(Error_t) boxFilterN(BoxTiledArgs& t, size_t sharedBytes, CV_GPU(Stream_t) s, JitCache* jit)
{
    const int W = CN == 2 || CN == 4;
    return W && aligned(t.src, t.sstep, t.dst, t.dstep, elemAlign(sizeof(T) * CN))
         ? boxTiledN<T, CN, W>(t, sharedBytes, s, jit) : boxTiledN<T, CN, 0>(t, sharedBytes, s, jit);
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! @p instance if the launchers above use it: each compiles alone on its first use, as with hiprtc on a gfx1151 one
//! costs about 0.25 s and all 24 more than 2 s
inline void boxJitInstances(const std::string& instance, std::vector<std::string>& names)
{
    for (const char* type : { jitTypeName<unsigned char>(), jitTypeName<unsigned short>(), jitTypeName<short>(),
                              jitTypeName<float>() })
        for (int cn = 1; cn <= 4; cn++)
            for (int wide = 0; wide <= (cn == 2 || cn == 4); wide++)
                if (instance == boxTiledName(type, cn, wide))
                    names.push_back(instance);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
size_t boxFilterTileBytes(int depth, int cn, int kh)
{
    // the tile's rows and the kh - 1 rows its windows reach beyond them, summed along x, in the depth of W
    const size_t rows = (size_t)BOX_BLOCK_Y * BOX_PY + kh - 1;
    return rows * BOX_BLOCK_X * BOX_PX * cn * (depth == CV_8U ? 2 : 4);
}

CV_GPU(Error_t) boxFilter(const unsigned char* src, size_t sstep, unsigned char* dst, size_t dstep, int rows, int cols,
                          int depth, int cn, int kw, int kh, int ax, int ay, bool normalize, int border,
                          CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    // W holds the row sums of 8-bit pixels in 16 bits
    if (kw < 1 || kh < 1 || kw > 257 || ax < 0 || ax >= kw || ay < 0 || ay >= kh)
        return CV_GPU(ErrorInvalidValue);
    BoxTiledArgs t;
    t.src = src;
    t.sstep = sstep;
    t.dst = dst;
    t.dstep = dstep;
    t.rows = rows;
    t.cols = cols;
    t.kw = kw;
    t.kh = kh;
    t.ax = ax;
    t.ay = ay;
    t.border = border;
    // the CPU's choice (createBoxFilter() and ColumnSumOps in box_filter.simd.hpp): 16-bit sums of 8-bit windows of
    // up to 256 pixels, divided in fixed point; else 32-bit sums, scaled in float where its vector loops run
    const int area = kw * kh;
    t.mode = !normalize || area == 1 ? BOX_SUM : depth == CV_8U && area <= 256 ? BOX_FIXED : BOX_SCALE;
    t.scale = (float)(1. / area);
    t.divDelta = 0;
    t.divScale = 1;
    if (t.mode == BOX_FIXED)
    {
        const double scalef = (double)(1 << 23) / area;
        const unsigned ds = (unsigned)scalef;
        const bool down = scalef - ds < 0.5;
        t.divDelta = area / 2 + (down ? 1 : 0);
        t.divScale = ds + (down ? 0 : 1);
    }
    const size_t sharedBytes = boxFilterTileBytes(depth, cn, kh);
    switch (depth)
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN(boxFilterN, unsigned char, t, sharedBytes, s, jit)
    case CV_16U: CV_ACCEL_GPU_BY_CN(boxFilterN, unsigned short, t, sharedBytes, s, jit)
    case CV_16S: CV_ACCEL_GPU_BY_CN(boxFilterN, short, t, sharedBytes, s, jit)
    case CV_32F: CV_ACCEL_GPU_BY_CN(boxFilterN, float, t, sharedBytes, s, jit)
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_BOX_KERNELS_HPP
