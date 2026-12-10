// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of resize, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

//! the source coordinates of the separable kernels: from pixel centres, or INTER_AREA's rule when it enlarges
enum { RESIZE_COORD_CENTER = 0, RESIZE_COORD_AREA = 1 };

//! INTER_RESIZE_COEF_SCALE, the one of the CPU's fixed-point weights for CV_8U
const int RESIZE_ONE = 2048;

//! a pixel, aligned as far as its size allows, so that WIDE kernels load and store it at once
template<typename T, int CN> struct alignas(elemAlign(sizeof(T) * CN)) ResizePixel { T v[CN]; };

/* The output pixels a thread computes, PX along a row and PY rows, so that each keeps enough memory accesses in flight:
   pixels of under 4 bytes in whole 32-bit words, and 4 rows (2 for the 16 taps of INTER_CUBIC). With a pixel per
   thread, the kernels were bound by the latency of their accesses, at a tenth of the memory's bandwidth for CV_8UC1. */
template<typename T, int CN> struct ResizePX { enum { V = sizeof(T) * CN >= 4 ? 1 : 4 / (int)(sizeof(T) * CN) }; };
const int RESIZE_PY = 4, RESIZE_CUBIC_PY = 2;

//! resize as its kernels take it (resize() in resize.hpp)
struct ResizeArgs
{
    const unsigned char* src;
    size_t sstep;
    int srows, scols;
    unsigned char* dst;
    size_t dstep;
    int drows, dcols;
    double scaleX, scaleY;          // src/dst
    double invScaleX, invScaleY;    // dst/src
    int coord;                      // the RESIZE_COORD_ of the separable kernels
    int ix, iy;                     // the factors of the area kernel
    int words;                      // the output's rows are aligned to 32-bit words
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! pixel @p x of @p row, in one load if WIDE
template<int WIDE, typename T, int CN>
__device__ __forceinline__ ResizePixel<T, CN> loadPixel(const T* row, int x)
{
    if (WIDE)
        return ((const ResizePixel<T, CN>*)row)[x];
    ResizePixel<T, CN> p;
    for (int c = 0; c < CN; c++)
        p.v[c] = row[x * CN + c];
    return p;
}

//! @p p into pixel @p x of @p row, in one store if WIDE
template<int WIDE, typename T, int CN>
__device__ __forceinline__ void storePixel(T* row, int x, const ResizePixel<T, CN>& p)
{
    if (WIDE)
        ((ResizePixel<T, CN>*)row)[x] = p;
    else
        for (int c = 0; c < CN; c++)
            row[x * CN + c] = p.v[c];
}

//! the PX pixels @p p from column @p x0 of output row @p y: in one 32-bit word where they are whole and the rows are
//! aligned to words, else pixel by pixel
template<int WIDE, typename T, int CN, int PX>
__device__ __forceinline__ void storePixels(const ResizeArgs& a, int y, int x0, const ResizePixel<T, CN * PX>& p)
{
    T* row = (T*)(a.dst + (size_t)y * a.dstep);
    if (PX > 1 && a.words && x0 + PX <= a.dcols)
    {
        *(ResizePixel<T, CN * PX>*)(row + (size_t)x0 * CN) = p;
        return;
    }
    for (int i = 0; i < PX && x0 + i < a.dcols; i++)
    {
        ResizePixel<T, CN> q;
        for (int c = 0; c < CN; c++)
            q.v[c] = p.v[i * CN + c];
        storePixel<WIDE>(row, x0 + i, q);
    }
}

/* INTER_NEAREST: source index floor(dst * src/dst), clamped to the last pixel, in double as the CPU's table. A block
   computes the source columns of its columns once into @p xs, and the source row offsets of the rows of each pass
   into @p ys, as double arithmetic is slow on most GPUs; a thread then copies PX x RESIZE_PY pixels. */
template<typename T, int CN, int WIDE>
__device__ __forceinline__ void resizeNearestDevice(const ResizeArgs& a, const ThreadContext2D& ctx, int* xs,
                                                    size_t* ys)
{
    const int PX = ResizePX<T, CN>::V, PY = RESIZE_PY;
    const int tid = (int)(ctx.threadY * ctx.blockSizeX + ctx.threadX), threads = (int)(ctx.blockSizeX * ctx.blockSizeY);
    const int nx = (int)ctx.blockSizeX * PX, ny = (int)ctx.blockSizeY * PY;
    const int xb = (int)ctx.blockX * nx, x0 = xb + (int)ctx.threadX * PX;
    for (int e = tid; e < nx && xb + e < a.dcols; e += threads)
        xs[e] = (int)fmin((xb + e) * a.scaleX, (double)(a.scols - 1));
    for (unsigned y0 = ctx.blockY * ny; y0 < (unsigned)a.drows; y0 += ctx.gridSizeY * ny)
    {
        for (int e = tid; e < ny && y0 + e < (unsigned)a.drows; e += threads)
            ys[e] = (size_t)(int)fmin((int)(y0 + e) * a.scaleY, (double)(a.srows - 1)) * a.sstep;
        __syncthreads();
#pragma unroll
        for (int m = 0; m < PY; m++)
        {
            const int r = (int)ctx.threadY * PY + m, y = (int)y0 + r;
            if (y >= a.drows || x0 >= a.dcols)
                break;
            const T* row = (const T*)(a.src + ys[r]);
            ResizePixel<T, CN * PX> out;
#pragma unroll
            for (int i = 0; i < PX; i++)
            {
                if (x0 + i >= a.dcols)
                    break;
                const ResizePixel<T, CN> p = loadPixel<WIDE, T, CN>(row, xs[(int)ctx.threadX * PX + i]);
                for (int c = 0; c < CN; c++)
                    out.v[i * CN + c] = p.v[c];
            }
            storePixels<WIDE, T, CN, PX>(a, y, x0, out);
        }
        __syncthreads();
    }
}

template<typename T, int CN, int WIDE>
__global__ void resizeNearest(ResizeArgs a)
{
    __shared__ int xs[BLOCK_X * ResizePX<T, CN>::V];
    __shared__ size_t ys[BLOCK_Y * RESIZE_PY];
    resizeNearestDevice<T, CN, WIDE>(a, currentThreadContext2D(), xs, ys);
}

//! source index @p s and fraction @p f of output @p d along an axis, as the CPU's SeparableKernel computes them
__device__ __forceinline__ void resizeCoord(int d, double scale, double invScale, int coord, int& s, float& f)
{
#pragma clang fp contract(off)
    if (coord == RESIZE_COORD_CENTER)
    {
        f = (float)((d + 0.5) * scale - 0.5);
        s = (int)floorf(f);
        f -= s;
    }
    else
    {
        s = (int)floor(d * scale);
        f = (float)((d + 1) - (s + 1) * invScale);
        f = f <= 0 ? 0.f : f - floorf(f);
    }
}

//! the weights of the K taps at fraction @p f: linear, or interpolateCubic() with A = -0.75
template<int K>
__device__ __forceinline__ void resizeTaps(float f, float (&w)[K])
{
#pragma clang fp contract(off)
    if (K == 2)
    {
        w[0] = 1.f - f;
        w[1] = f;
    }
    else
    {
        const float A = -0.75f;
        w[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
        w[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
        w[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
        w[3] = 1.f - w[0] - w[1] - w[2];
    }
}

//! the separable kernels' arithmetic per depth, with the weight of one: CV_8U in the CPU's 11-bit fixed point, the
//! others in float
template<typename T> struct ResizeWork { typedef float W; enum { ONE = 1 }; };
template<> struct ResizeWork<unsigned char> { typedef int W; enum { ONE = RESIZE_ONE }; };

//! a weight as the kernels of W use it: saturate_cast<short>(w * 2048) for fixed point
template<typename W> __device__ __forceinline__ W resizeWeight(float w);
template<> __device__ __forceinline__ int resizeWeight<int>(float w)
{
    return (int)fminf(fmaxf(rintf(w * RESIZE_ONE), -32768.f), 32767.f);
}
template<> __device__ __forceinline__ float resizeWeight<float>(float w) { return w; }

/* One channel of an output pixel from the row values @p h of its K source rows and the row weights @p b, as the CPU's
   vector loops combine them (VResizeLinearVec_32s8u, VResizeCubicVec_32s8u, VResizeVec_32f): for CV_8U and two taps,
   each product truncated to 16 bits before the sum; otherwise an fma per tap in float. */
template<typename T, int K>
__device__ __forceinline__ T resizeColumn(const float (&h)[K], const float (&b)[K])
{
    float v = h[K - 1] * b[K - 1];
    for (int k = K - 2; k >= 0; k--)
        v = fmaf(h[k], b[k], v);
    return saturate<T>(v);
}
template<typename T, int K>
__device__ __forceinline__ T resizeColumn(const int (&h)[K], const int (&b)[K])
{
    if (K == 2)
    {
        const int v = ((b[0] * (h[0] >> 4)) >> 16) + ((b[1] * (h[1] >> 4)) >> 16);
        const int r = (v + 2) >> 2;
        return (T)(r < 0 ? 0 : r > 255 ? 255 : r);
    }
    const float scale = 1.f / (RESIZE_ONE * RESIZE_ONE);
    float hf[K], bf[K];
    for (int k = 0; k < K; k++)
    {
        hf[k] = (float)h[k];
        bf[k] = b[k] * scale;
    }
    return resizeColumn<T, K>(hf, bf);
}

//! the K source columns of an output column and their weights; edge: past the last pair, the pixel itself
template<typename W, int K> struct ResizeColumnTaps { int c[K]; W w[K]; int edge; };
//! the byte offsets of the K source rows of an output row and their weights
template<typename W, int K> struct ResizeRowTaps { size_t r[K]; W w[K]; };

//! the taps of output column @p x, as the CPU's SeparableKernel computes them: two-tap columns clamped to the image
template<typename W, int K>
__device__ __forceinline__ ResizeColumnTaps<W, K> resizeColumnTaps(const ResizeArgs& a, int x)
{
    const int scols = a.scols;
    int sx;
    float fx;
    resizeCoord(x, a.scaleX, a.invScaleX, a.coord, sx, fx);
    ResizeColumnTaps<W, K> t;
    t.edge = 0;
    if (K == 2)
    {
        if (sx < 0)
        {
            fx = 0.f;
            sx = 0;
        }
        if (sx >= scols - 1)
        {
            fx = 0.f;
            sx = scols - 1;
            t.edge = 1;
        }
    }
    float w[K];
    resizeTaps<K>(fx, w);
    for (int j = 0; j < K; j++)
    {
        t.w[j] = resizeWeight<W>(w[j]);
        const int c = sx - K / 2 + 1 + j;
        t.c[j] = c < 0 ? 0 : c >= scols ? scols - 1 : c;
    }
    return t;
}

//! the taps of output row @p y; the CPU clamps only the rows it reads
template<typename W, int K>
__device__ __forceinline__ ResizeRowTaps<W, K> resizeRowTaps(const ResizeArgs& a, int y)
{
    int sy;
    float fy;
    resizeCoord(y, a.scaleY, a.invScaleY, a.coord, sy, fy);
    float w[K];
    resizeTaps<K>(fy, w);
    ResizeRowTaps<W, K> t;
    for (int k = 0; k < K; k++)
    {
        t.w[k] = resizeWeight<W>(w[k]);
        const int r = sy - K / 2 + 1 + k;
        t.r[k] = (size_t)(r < 0 ? 0 : r >= a.srows ? a.srows - 1 : r) * a.sstep;
    }
    return t;
}

//! one output pixel of the separable kernels from the taps of its column and its row
template<typename T, int CN, int K, int WIDE, typename W>
__device__ __forceinline__ ResizePixel<T, CN> resizeSeparablePixel(const ResizeArgs& a, const ResizeColumnTaps<W, K>& tx,
                                                                   const ResizeRowTaps<W, K>& ty)
{
#pragma clang fp contract(off)
    W h[CN][K];
#pragma unroll
    for (int k = 0; k < K; k++)
    {
        const T* row = (const T*)(a.src + ty.r[k]);
        if (tx.edge)
        {
            const ResizePixel<T, CN> p = loadPixel<WIDE, T, CN>(row, tx.c[0]);
            for (int c = 0; c < CN; c++)
                h[c][k] = (W)p.v[c] * (W)ResizeWork<T>::ONE;
            continue;
        }
#pragma unroll
        for (int j = 0; j < K; j++)
        {
            const ResizePixel<T, CN> p = loadPixel<WIDE, T, CN>(row, tx.c[j]);
            for (int c = 0; c < CN; c++)
                h[c][k] = j == 0 ? (W)p.v[c] * tx.w[j] : h[c][k] + (W)p.v[c] * tx.w[j];
        }
    }
    W b[K];
    for (int k = 0; k < K; k++)
        b[k] = ty.w[k];
    ResizePixel<T, CN> out;
    for (int c = 0; c < CN; c++)
        out.v[c] = resizeColumn<T, K>(h[c], b);
    return out;
}

/* The separable INTER_LINEAR (K = 2, also INTER_AREA when it enlarges) and INTER_CUBIC (K = 4): each output pixel
   weighs K source rows, each the weighted sum of K pixels, from the CPU's weights. Taps beyond the image repeat its
   edge, and two-tap columns past the last pair take the last pixel itself, as the CPU does. A block computes the taps
   of its columns once into @p xs and those of the rows of each pass into @p ys, as their coordinates are double; a
   thread then computes PX x PY pixels. */
template<typename T, int CN, int K, int WIDE>
__device__ __forceinline__ void resizeSeparableDevice(const ResizeArgs& a, const ThreadContext2D& ctx,
                                                      ResizeColumnTaps<typename ResizeWork<T>::W, K>* xs,
                                                      ResizeRowTaps<typename ResizeWork<T>::W, K>* ys)
{
    typedef typename ResizeWork<T>::W W;
    const int PX = ResizePX<T, CN>::V, PY = K == 4 ? RESIZE_CUBIC_PY : RESIZE_PY;
    const int tid = (int)(ctx.threadY * ctx.blockSizeX + ctx.threadX), threads = (int)(ctx.blockSizeX * ctx.blockSizeY);
    const int nx = (int)ctx.blockSizeX * PX, ny = (int)ctx.blockSizeY * PY;
    const int xb = (int)ctx.blockX * nx, x0 = xb + (int)ctx.threadX * PX;
    for (int e = tid; e < nx && xb + e < a.dcols; e += threads)
        xs[e] = resizeColumnTaps<W, K>(a, xb + e);
    for (unsigned y0 = ctx.blockY * ny; y0 < (unsigned)a.drows; y0 += ctx.gridSizeY * ny)
    {
        for (int e = tid; e < ny && y0 + e < (unsigned)a.drows; e += threads)
            ys[e] = resizeRowTaps<W, K>(a, (int)(y0 + e));
        __syncthreads();
#pragma unroll
        for (int m = 0; m < PY; m++)
        {
            const int r = (int)ctx.threadY * PY + m, y = (int)y0 + r;
            if (y >= a.drows || x0 >= a.dcols)
                break;
            const ResizeRowTaps<W, K> ty = ys[r];
            ResizePixel<T, CN * PX> out;
#pragma unroll
            for (int i = 0; i < PX; i++)
            {
                if (x0 + i >= a.dcols)
                    break;
                const ResizePixel<T, CN> p =
                    resizeSeparablePixel<T, CN, K, WIDE>(a, xs[(int)ctx.threadX * PX + i], ty);
                for (int c = 0; c < CN; c++)
                    out.v[i * CN + c] = p.v[c];
            }
            storePixels<WIDE, T, CN, PX>(a, y, x0, out);
        }
        __syncthreads();
    }
}

template<typename T, int CN, int K, int WIDE>
__global__ void resizeSeparable(ResizeArgs a)
{
    typedef typename ResizeWork<T>::W W;
    __shared__ ResizeColumnTaps<W, K> xs[BLOCK_X * ResizePX<T, CN>::V];
    __shared__ ResizeRowTaps<W, K> ys[BLOCK_Y * (K == 4 ? RESIZE_CUBIC_PY : RESIZE_PY)];
    resizeSeparableDevice<T, CN, K, WIDE>(a, currentThreadContext2D(), xs, ys);
}

//! INTER_AREA's block sums: in int for CV_8U, in float otherwise, as the CPU's
template<typename T> struct AreaWork { typedef float W; };
template<> struct AreaWork<unsigned char> { typedef int W; };

/* INTER_AREA at integer factors ix x iy (resizeAreaFast_Invoker): the mean of each whole block, which for 2 x 2 blocks
   of 8 and 16 bits with 1, 3 or 4 channels is (sum + 2) >> 2 and otherwise sum * (1/area) rounded half to even; a
   block cut by the image's edge is the mean of what is inside, and a block wholly outside zero. */
template<typename T, int CN, int WIDE>
__device__ __forceinline__ void resizeAreaFastDevice(const ResizeArgs& a, const ThreadContext2D& ctx)
{
#pragma clang fp contract(off)
    typedef typename AreaWork<T>::W W;
    const int x = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX);
    if (x >= a.dcols)
        return;
    const int srows = a.srows, scols = a.scols, ix = a.ix, iy = a.iy, sx0 = x * ix;
    const float scale = 1.f / (ix * iy);
    const bool halve = ix == 2 && iy == 2 && (CN == 1 || CN == 3 || CN == 4) && sizeof(T) < 4;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)a.drows;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        const int sy0 = (int)y * iy;
        ResizePixel<T, CN> out;
        if (sy0 >= srows)
        {
            for (int c = 0; c < CN; c++)
                out.v[c] = 0;
        }
        else if (sx0 + ix <= scols && sy0 + iy <= srows && halve)
        {
            int s[CN];
            for (int c = 0; c < CN; c++)
                s[c] = 0;
            for (int r = 0; r < 2; r++)
            {
                const T* row = (const T*)(a.src + (size_t)(sy0 + r) * a.sstep);
                for (int i = 0; i < 2; i++)
                {
                    const ResizePixel<T, CN> p = loadPixel<WIDE, T, CN>(row, sx0 + i);
                    for (int c = 0; c < CN; c++)
                        s[c] += p.v[c];
                }
            }
            for (int c = 0; c < CN; c++)
                out.v[c] = (T)((s[c] + 2) >> 2);
        }
        else
        {
            const bool whole = sx0 + ix <= scols && sy0 + iy <= srows;
            W s[CN];
            for (int c = 0; c < CN; c++)
                s[c] = 0;
            int count = 0;
            for (int r = 0; r < iy && sy0 + r < srows; r++)
            {
                const T* row = (const T*)(a.src + (size_t)(sy0 + r) * a.sstep);
                for (int i = 0; i < ix && sx0 + i < scols; i++, count++)
                {
                    const ResizePixel<T, CN> p = loadPixel<WIDE, T, CN>(row, sx0 + i);
                    for (int c = 0; c < CN; c++)
                        s[c] += (W)p.v[c];
                }
            }
            for (int c = 0; c < CN; c++)
                out.v[c] = saturate<T>(whole ? (float)s[c] * scale : (float)s[c] / (float)count);
        }
        storePixel<WIDE>((T*)(a.dst + (size_t)y * a.dstep), x, out);
    }
}

template<typename T, int CN, int WIDE>
__global__ void resizeAreaFast(ResizeArgs a)
{
    resizeAreaFastDevice<T, CN, WIDE>(a, currentThreadContext2D());
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the name expressions of the instances the launchers below use for elements of @p type with @p cn channels
inline std::string resizeNearestName(const char* type, int cn, int wide)
{
    return jitKernel("resizeNearest", format("%s, %d, %d", type, cn, wide));
}

inline std::string resizeSeparableName(const char* type, int cn, int taps, int wide)
{
    return jitKernel("resizeSeparable", format("%s, %d, %d, %d", type, cn, taps, wide));
}

inline std::string resizeAreaFastName(const char* type, int cn, int wide)
{
    return jitKernel("resizeAreaFast", format("%s, %d, %d", type, cn, wide));
}
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

template<typename T, int CN, int WIDE>
CV_GPU(Error_t) resizeLaunch(ResizeArgs& a, ResizeKind kind, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &a };
    // the area kernel computes a pixel per thread, the others PX x PY
    const int px = kind == RESIZE_AREA_FAST ? 1 : ResizePX<T, CN>::V;
    const int py = kind == RESIZE_AREA_FAST ? 1 : kind == RESIZE_CUBIC ? RESIZE_CUBIC_PY : RESIZE_PY;
    const dim3 g = grid(a.drows, a.dcols, BLOCK_X * px, BLOCK_Y * py), b(BLOCK_X, BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string nearest = resizeNearestName(jitTypeName<T>(), CN, WIDE);
    static const std::string linear = resizeSeparableName(jitTypeName<T>(), CN, 2, WIDE);
    static const std::string cubic = resizeSeparableName(jitTypeName<T>(), CN, 4, WIDE);
    static const std::string area = resizeAreaFastName(jitTypeName<T>(), CN, WIDE);
    const std::string& name = kind == RESIZE_NEAREST ? nearest : kind == RESIZE_CUBIC ? cubic
                            : kind == RESIZE_AREA_FAST ? area : linear;
    return jitLaunch(jit, "resize", name, g, b, args, s);
#else
    (void)jit;
    const void* f = kind == RESIZE_NEAREST ? (const void*)resizeNearest<T, CN, WIDE>
                  : kind == RESIZE_CUBIC ? (const void*)resizeSeparable<T, CN, 4, WIDE>
                  : kind == RESIZE_AREA_FAST ? (const void*)resizeAreaFast<T, CN, WIDE>
                  : (const void*)resizeSeparable<T, CN, 2, WIDE>;
    return CV_GPU(LaunchKernel)(f, g, b, args, 0, s);
#endif
}

//! the WIDE kernels for 2 and 4 channels, whose pixels are wider than their elements, where the rows are aligned to them
template<typename T, int CN>
CV_GPU(Error_t) resizeN(ResizeArgs& a, ResizeKind kind, CV_GPU(Stream_t) s, JitCache* jit)
{
    const int W = CN == 2 || CN == 4;
    return W && aligned(a.src, a.sstep, a.dst, a.dstep, elemAlign(sizeof(T) * CN))
         ? resizeLaunch<T, CN, W>(a, kind, s, jit) : resizeLaunch<T, CN, 0>(a, kind, s, jit);
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! @p instance if the launchers above use it: each compiles alone on its first use
inline void resizeJitInstances(const std::string& instance, std::vector<std::string>& names)
{
    for (const char* type : { jitTypeName<unsigned char>(), jitTypeName<unsigned short>(), jitTypeName<short>(),
                              jitTypeName<float>() })
        for (int cn = 1; cn <= 4; cn++)
            for (int wide = 0; wide <= (cn == 2 || cn == 4); wide++)
                for (const std::string& name : { resizeNearestName(type, cn, wide), resizeSeparableName(type, cn, 2, wide),
                                                 resizeSeparableName(type, cn, 4, wide), resizeAreaFastName(type, cn, wide) })
                    if (instance == name)
                        names.push_back(instance);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
CV_GPU(Error_t) resize(const unsigned char* src, size_t sstep, int srows, int scols, unsigned char* dst, size_t dstep,
                       int drows, int dcols, int depth, int cn, ResizeKind kind, double invScaleX, double invScaleY,
                       int ix, int iy, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (drows <= 0 || dcols <= 0)
        return CV_GPU(Success);
    if (srows <= 0 || scols <= 0 || !(invScaleX > 0) || !(invScaleY > 0) ||
        (kind == RESIZE_AREA_FAST && (ix < 1 || iy < 1)))
        return CV_GPU(ErrorInvalidValue);
    ResizeArgs a;
    a.src = src;
    a.sstep = sstep;
    a.srows = srows;
    a.scols = scols;
    a.dst = dst;
    a.dstep = dstep;
    a.drows = drows;
    a.dcols = dcols;
    a.scaleX = 1. / invScaleX;
    a.scaleY = 1. / invScaleY;
    a.invScaleX = invScaleX;
    a.invScaleY = invScaleY;
    a.coord = kind == RESIZE_AREA_UP ? RESIZE_COORD_AREA : RESIZE_COORD_CENTER;
    a.ix = ix;
    a.iy = iy;
    a.words = aligned(dst, dstep, dst, dstep, 4);
    switch (depth)
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN(resizeN, unsigned char, a, kind, s, jit)
    case CV_16U: CV_ACCEL_GPU_BY_CN(resizeN, unsigned short, a, kind, s, jit)
    case CV_16S: CV_ACCEL_GPU_BY_CN(resizeN, short, a, kind, s, jit)
    case CV_32F: CV_ACCEL_GPU_BY_CN(resizeN, float, a, kind, s, jit)
    default: return CV_GPU(ErrorInvalidValue);
    }
}
#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_RESIZE_KERNELS_HPP
