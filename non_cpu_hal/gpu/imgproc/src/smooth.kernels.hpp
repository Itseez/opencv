// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of GaussianBlur, compiled in a translation unit of their own on the runtime.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

// the output pixels a thread computes, PX x PY, and the blocks, as sweeps on an RTX 4080 and a gfx1151 chose them: a
// pixel per thread in the two passes, 2 x 4 pixels per thread of 16 x 16 blocks in the one pass, tiles of 32 x 64
const int PASS_PX = 1, PASS_PY = 1;
const int TILE_BLOCK_X = 16, TILE_BLOCK_Y = 16, TILE_PX = 2, TILE_PY = 4;

// GaussianBlur's arithmetic per depth: taps K, row results W (the buffer), column sums A. For 8U
// and 16U it is the CPU's fixed point (smooth.simd.hpp): exact integer sums rounded once at the end
template<typename T> struct Blur { typedef float K; typedef float W; typedef float A; };
template<> struct Blur<unsigned char> { typedef unsigned short K; typedef unsigned short W; typedef unsigned A; };
template<> struct Blur<unsigned short> { typedef unsigned K; typedef unsigned W; typedef unsigned long long A; };

template<typename K> struct Taps { K v[GAUSSIAN_MAX_TAPS]; int n; };

//! one pass of GaussianBlur: @p src filtered with @p k along rows or columns into @p dst
template<typename K>
struct BlurPassArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols;
    Taps<K> k;
    int border;
};

//! the taps of the tiled kernel, in whole 32-bit words: with 16-bit ones in its arguments, gfx1151 code read some
//! taps of the second row of a patch from the wrong address
template<typename K> struct TapWord { typedef K type; };
template<> struct TapWord<unsigned short> { typedef unsigned type; };

//! both passes in one launch: @p src filtered with @p kx along rows and @p ky along columns into @p dst
template<typename K>
struct BlurTiledArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols, border;
    Taps<K> kx, ky;
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! a column sum back to T: the fixed-point ones carry 16 (8U) or 32 (16U) fraction bits
template<typename T> __device__ inline T blurResult(typename Blur<T>::A a) { return saturate<T>(a); }
template<> __device__ inline unsigned char blurResult<unsigned char>(unsigned a)
{
    const unsigned v = (a + (1u << 15)) >> 16;
    return (unsigned char)(v < 255u ? v : 255u);
}
template<> __device__ inline unsigned short blurResult<unsigned short>(unsigned long long a)
{
    const unsigned long long v = (a + (1ull << 31)) >> 32;
    return (unsigned short)(v < 65535ull ? v : 65535ull);
}

/* The taps @p k along @p lines of M lines @p lineStep bytes apart: N outputs each from @p i0 of @p len pixels @p stride
   bytes apart. Input t feeds output i through tap t - i, so each is read once; BORDER_CONSTANT adds zeros. KN > 0 is
   the tap count known at compile time, so the loops unroll; INSIDE skips the border, for inputs all within the line. */
template<int KN = 0, bool INSIDE = false, typename A, int M, int N, int CN, typename K, typename S>
__device__ inline void convolve(const Taps<K>& k, int i0, int len, int border, const S* base, size_t stride,
                                size_t lineStep, int lines, A (&acc)[M][N][CN])
{
    const int n = KN > 0 ? KN : k.n;
#pragma unroll
    for (int m = 0; m < M; m++)
    {
#pragma unroll
        for (int i = 0; i < N; i++)
            for (int c = 0; c < CN; c++)
                acc[m][i][c] = 0;
    }
    for (int t = 0; t < n + N - 1; t++)
    {
        const int p = INSIDE ? i0 + t - n / 2 : borderIndex(i0 + t - n / 2, len, border);
        if (!INSIDE && p < 0)
            continue;
#pragma unroll
        for (int m = 0; m < M; m++)
        {
            if (m >= lines)
                break;
            const S* q = (const S*)((const unsigned char*)base + (size_t)p * stride + m * lineStep);
            S v[CN];
            for (int c = 0; c < CN; c++)
                v[c] = q[c];
#pragma unroll
            for (int i = 0; i < N; i++)
            {
                const int j = t - i;
                if (j >= 0 && j < n)
                    for (int c = 0; c < CN; c++)
                        acc[m][i][c] += (A)k.v[j] * v[c];
            }
        }
    }
}

// a thread filters PX pixels along each of PY rows
template<typename T, int CN, int PX, int PY>
__device__ __forceinline__ void blurRowsDevice(const BlurPassArgs<typename Blur<T>::K>& a, const ThreadContext2D& ctx)
{
    const int rows = a.rows, cols = a.cols;     // copies: stores through out would make the compiler reload a
    typedef typename Blur<T>::W W;
    const int x0 = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX) * PX;
    if (x0 >= cols)
        return;
    for (unsigned y0 = (ctx.blockY * ctx.blockSizeY + ctx.threadY) * PY; y0 < (unsigned)rows;
         y0 += ctx.gridSizeY * ctx.blockSizeY * PY)
    {
        const int lines = PY < rows - (int)y0 ? PY : rows - (int)y0;
        W acc[PY][PX][CN];
        convolve(a.k, x0, cols, a.border, (const T*)(a.src + (size_t)y0 * a.sstep), CN * sizeof(T), a.sstep, lines, acc);
#pragma unroll
        for (int m = 0; m < PY; m++)
        {
            if (m >= lines)
                break;
            W* out = (W*)(a.dst + (size_t)(y0 + m) * a.dstep) + x0 * CN;
#pragma unroll
            for (int i = 0; i < PX; i++)
                if (x0 + i < cols)
                    for (int c = 0; c < CN; c++)
                        out[i * CN + c] = acc[m][i][c];
        }
    }
}

template<typename T, int CN, int PX, int PY>
__global__ void blurRows(BlurPassArgs<typename Blur<T>::K> a)
{
    blurRowsDevice<T, CN, PX, PY>(a, currentThreadContext2D());
}

// a thread filters PY pixels down each of PX columns
template<typename T, int CN, int PX, int PY>
__device__ __forceinline__ void blurColsDevice(const BlurPassArgs<typename Blur<T>::K>& a, const ThreadContext2D& ctx)
{
    const int rows = a.rows, cols = a.cols;     // copies: stores through out would make the compiler reload a
    typedef typename Blur<T>::W W;
    typedef typename Blur<T>::A A;
    const int x0 = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX) * PX;
    if (x0 >= cols)
        return;
    const int lines = PX < cols - x0 ? PX : cols - x0;
    for (unsigned y0 = (ctx.blockY * ctx.blockSizeY + ctx.threadY) * PY; y0 < (unsigned)rows;
         y0 += ctx.gridSizeY * ctx.blockSizeY * PY)
    {
        A acc[PX][PY][CN];
        convolve(a.k, (int)y0, rows, a.border, (const W*)a.src + x0 * CN, a.sstep, CN * sizeof(W), lines, acc);
#pragma unroll
        for (int i = 0; i < PY; i++)
        {
            if (y0 + i >= (unsigned)rows)
                break;
            T* out = (T*)(a.dst + (size_t)(y0 + i) * a.dstep) + x0 * CN;
#pragma unroll
            for (int m = 0; m < PX; m++)
                if (m < lines)
                    for (int c = 0; c < CN; c++)
                        out[m * CN + c] = blurResult<T>(acc[m][i][c]);
        }
    }
}

template<typename T, int CN, int PX, int PY>
__global__ void blurCols(BlurPassArgs<typename Blur<T>::K> a)
{
    blurColsDevice<T, CN, PX, PY>(a, currentThreadContext2D());
}

/* A block per tile of TW x TH output pixels (the block size times PX x PY). First the tile's columns are filtered
   along x into @p shared, the block's dynamic shared memory, RX neighbours per thread, for its rows and the ry rows
   above and below that the y taps reach, as the row pass would filter them; then each thread filters PY rows down PX
   columns, a block width apart so that its writes coalesce, from shared memory. Every sum takes its taps in the order
   the two passes do, so the results are theirs. KN > 0 is the tap count of both directions, known at compile time;
   a tile whose inputs are all inside the image skips the border. */
template<typename T, int CN, int PX, int PY, int KN>
__device__ __forceinline__ void blurTiledDevice(const BlurTiledArgs<typename TapWord<typename Blur<T>::K>::type>& a,
                                                const ThreadContext2D& ctx, unsigned long long* shared)
{
    typedef typename Blur<T>::W W;
    typedef typename Blur<T>::A A;
    W* mid = (W*)shared;
    const int RX = 4;   // 2 and 8 were slower on an RTX 4080
    const int rows = a.rows, cols = a.cols, border = a.border;
    const int kyn = KN > 0 ? KN : a.ky.n;
    const int rx = (KN > 0 ? KN : a.kx.n) / 2, ry = kyn / 2;
    const int TW = ctx.blockSizeX * PX, TH = ctx.blockSizeY * PY, midRows = TH + 2 * ry;
    const int x0 = ctx.blockX * TW;
    const int groups = (TW + RX - 1) / RX, threads = ctx.blockSizeX * ctx.blockSizeY;
    // the row stage walks (row, group) pairs threads apart, stepping both instead of dividing per pair
    const int tid = ctx.threadY * ctx.blockSizeX + ctx.threadX;
    const int rFirst = tid / groups, gFirst = tid - rFirst * groups;
    const int rStep = threads / groups, gStep = threads - rStep * groups;
    const bool insideX = x0 - rx >= 0 && x0 + groups * RX + rx <= cols;
    const unsigned tiles = (unsigned)((rows + TH - 1) / TH);
    for (unsigned tile = ctx.blockY; tile < tiles; tile += ctx.gridSizeY)
    {
        const int y0 = (int)tile * TH;
        const bool inside = insideX && y0 - ry >= 0 && y0 + midRows - ry <= rows;
        for (int r = rFirst, g = gFirst; r < midRows; r += rStep)
        {
            const int c = g * RX;
            const int y = inside ? y0 + r - ry : borderIndex(y0 + r - ry, rows, border);
            const T* line = (const T*)(a.src + (size_t)(y < 0 ? 0 : y) * a.sstep);
            W acc[1][RX][CN];
            if (inside)
                convolve<KN, true>(a.kx, x0 + c, cols, border, line, CN * sizeof(T), 0, 1, acc);
            else if (y >= 0)
                convolve<KN, false>(a.kx, x0 + c, cols, border, line, CN * sizeof(T), 0, 1, acc);
            else
                for (int i = 0; i < RX; i++)
                    for (int ch = 0; ch < CN; ch++)
                        acc[0][i][ch] = 0;
#pragma unroll
            for (int i = 0; i < RX; i++)
                if (c + i < TW)
                    for (int ch = 0; ch < CN; ch++)
                        mid[(r * TW + c + i) * CN + ch] = acc[0][i][ch];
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
            A acc[PY][CN];
#pragma unroll
            for (int m = 0; m < PY; m++)
                for (int ch = 0; ch < CN; ch++)
                    acc[m][ch] = 0;
            for (int t = 0; t < kyn + PY - 1; t++)
            {
                const W* line = mid + ((r0 + t) * TW + c) * CN;
                A v[CN];
                for (int ch = 0; ch < CN; ch++)
                    v[ch] = line[ch];
#pragma unroll
                for (int m = 0; m < PY; m++)
                {
                    const int j = t - m;
                    if (j >= 0 && j < kyn)
                        for (int ch = 0; ch < CN; ch++)
                            acc[m][ch] += (A)(typename Blur<T>::K)a.ky.v[j] * v[ch];   // narrowed back from TapWord
                }
            }
#pragma unroll
            for (int m = 0; m < PY; m++)
            {
                if (y0 + r0 + m >= rows)
                    break;
                T* out = (T*)(a.dst + (size_t)(y0 + r0 + m) * a.dstep) + (x0 + c) * CN;
                for (int ch = 0; ch < CN; ch++)
                    out[ch] = blurResult<T>(acc[m][ch]);
            }
        }
        __syncthreads();
    }
}

template<typename T, int CN, int PX, int PY, int KN>
__global__ void blurTiled(BlurTiledArgs<typename TapWord<typename Blur<T>::K>::type> a)
{
    extern __shared__ unsigned long long blurTile[];
    blurTiledDevice<T, CN, PX, PY, KN>(a, currentThreadContext2D(), blurTile);
}

/* blurTiled of 8UC1 with KN taps, four bytes per thread. The row stage loads the three aligned words around its four
   outputs and sums each with one dot4u8 per four taps; the column stage reads the four row sums of a line at once and
   stores the four bytes with one write. The integer arithmetic is blurTiled's, so are the results. Its launcher checks
   what it needs: x taps below 256, rows aligned to 4 bytes, and PX x PY and the tile's width multiples of 4. */
template<int PX, int PY, int KN>
__device__ __forceinline__ void blurTiledBytesDevice(const BlurTiledArgs<unsigned>& a, const ThreadContext2D& ctx,
                                                     unsigned long long* shared)
{
    typedef unsigned short W;
    W* mid = (W*)shared;
    const int RX = 4, RPT = PX * PY / RX;   // the bytes and rows of a thread in the column stage
    const int rows = a.rows, cols = a.cols, border = a.border, r = KN / 2;
    const int TW = ctx.blockSizeX * PX, TH = ctx.blockSizeY * PY, midRows = TH + 2 * r;
    const int x0 = ctx.blockX * TW;
    const int groups = TW / RX, threads = ctx.blockSizeX * ctx.blockSizeY;
    const int tid = ctx.threadY * ctx.blockSizeX + ctx.threadX;
    const int rFirst = tid / groups, gFirst = tid - rFirst * groups;
    const int rStep = threads / groups, gStep = threads - rStep * groups;
    const int c1 = gFirst * RX, r1 = rFirst * RPT;     // the column stage's bytes and rows
    unsigned kx[2] = { 0, 0 };
#pragma unroll
    for (int j = 0; j < KN; j++)
        kx[j / 4] |= a.kx.v[j] << (8 * (j % 4));
    const bool insideX = x0 >= 4 && x0 + TW + 4 <= cols;
    const unsigned tiles = (unsigned)((rows + TH - 1) / TH);
    for (unsigned tile = ctx.blockY; tile < tiles; tile += ctx.gridSizeY)
    {
        const int y0 = (int)tile * TH;
        const bool inside = insideX && y0 - r >= 0 && y0 + midRows - r <= rows;
        for (int rr = rFirst, g = gFirst; rr < midRows; rr += rStep)
        {
            const int c = g * RX, yy = y0 + rr - r;
            W s[RX];
            if (inside)
            {
                // bytes x0 + c - 4 ... x0 + c + 7; output i reads KN of them from 4 + i - r, then multiplies zero taps
                const unsigned* q = (const unsigned*)(a.src + (size_t)yy * a.sstep + x0 + c);
                const unsigned b[4] = { q[-1], q[0], q[1], 0 };
#pragma unroll
                for (int i = 0; i < RX; i++)
                {
                    unsigned v = dot4u8(bytesAt(b, 4 + i - r), kx[0], 0);
                    if (KN > 4)
                        v = dot4u8(bytesAt(b, 8 + i - r), kx[1], v);
                    s[i] = (W)v;
                }
            }
            else
            {
                const int y = borderIndex(yy, rows, border);
                W acc[1][RX][1];
                if (y >= 0)
                    convolve<KN, false>(a.kx, x0 + c, cols, border, a.src + (size_t)y * a.sstep, 1, 0, 1, acc);
                else
                    for (int i = 0; i < RX; i++)
                        acc[0][i][0] = 0;
                for (int i = 0; i < RX; i++)
                    s[i] = acc[0][i][0];
            }
            *(uint2*)(mid + rr * TW + c) = make_uint2(s[0] | (unsigned)s[1] << 16, s[2] | (unsigned)s[3] << 16);
            g += gStep;
            if (g >= groups)
            {
                g -= groups;
                rr++;
            }
        }
        __syncthreads();
        unsigned acc[RPT][RX];
#pragma unroll
        for (int m = 0; m < RPT; m++)
            for (int i = 0; i < RX; i++)
                acc[m][i] = 0;
#pragma unroll
        for (int t = 0; t < KN + RPT - 1; t++)
        {
            const uint2 w = *(const uint2*)(mid + (r1 + t) * TW + c1);
            const unsigned v[RX] = { w.x & 0xffffu, w.x >> 16, w.y & 0xffffu, w.y >> 16 };
#pragma unroll
            for (int m = 0; m < RPT; m++)
            {
                const int j = t - m;
                if (j >= 0 && j < KN)
                    for (int i = 0; i < RX; i++)
                        acc[m][i] += (unsigned short)a.ky.v[j] * v[i];   // 16-bit taps: 24-bit multiplies
            }
        }
#pragma unroll
        for (int m = 0; m < RPT; m++)
        {
            const int y = y0 + r1 + m;
            if (y >= rows)
                break;
            unsigned char* out = a.dst + (size_t)y * a.dstep + x0 + c1;
            if (x0 + c1 + RX <= cols)
                *(unsigned*)out = blurResult<unsigned char>(acc[m][0]) | blurResult<unsigned char>(acc[m][1]) << 8 |
                                  blurResult<unsigned char>(acc[m][2]) << 16 |
                                  (unsigned)blurResult<unsigned char>(acc[m][3]) << 24;
            else
                for (int i = 0; i < RX; i++)
                    if (x0 + c1 + i < cols)
                        out[i] = blurResult<unsigned char>(acc[m][i]);
        }
        __syncthreads();
    }
}

template<int PX, int PY, int KN>
__global__ void blurTiledBytes(BlurTiledArgs<unsigned> a)
{
    extern __shared__ unsigned long long blurTile[];
    blurTiledBytesDevice<PX, PY, KN>(a, currentThreadContext2D(), blurTile);
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the name expressions of the instances the launchers below use, for elements of @p type with @p cn channels
inline std::string blurPassName(const char* kernel, const char* type, int cn)
{
    return jitKernel(kernel, format("%s, %d, %d, %d", type, cn, PASS_PX, PASS_PY));
}

inline std::string blurTiledName(const char* type, int cn, int kn)
{
    return jitKernel("blurTiled", format("%s, %d, %d, %d, %d", type, cn, TILE_PX, TILE_PY, kn));
}

inline std::string blurTiledBytesName(int kn)
{
    return jitKernel("blurTiledBytes", format("%d, %d, %d", TILE_PX, TILE_PY, kn));
}
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

//! the arguments of one pass: @p src filtered with the @p n taps @p k into @p dst
template<typename K>
BlurPassArgs<K> blurPass(const GaussianBlurArgs& a, const unsigned char* src, size_t sstep, unsigned char* dst,
                         size_t dstep, const void* k, int n)
{
    BlurPassArgs<K> p;
    p.src = src;
    p.sstep = sstep;
    p.dst = dst;
    p.dstep = dstep;
    p.rows = a.rows;
    p.cols = a.cols;
    p.border = a.border;
    p.k.n = n;
    for (int j = 0; j < n; j++)
        p.k.v[j] = ((const K*)k)[j];
    return p;
}

// two passes through the row buffer: along rows into it, then down its columns
template<typename T, int CN>
CV_GPU(Error_t) blurTwoPassN(const GaussianBlurArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    typedef typename Blur<T>::K K;
    BlurPassArgs<K> rows = blurPass<K>(a, a.src, a.sstep, a.buf, a.bstep, a.kx, a.kxn);
    BlurPassArgs<K> cols = blurPass<K>(a, a.buf, a.bstep, a.dst, a.dstep, a.ky, a.kyn);
    void* rowArgs[] = { &rows };
    void* colArgs[] = { &cols };
    const dim3 g = grid(a.rows, a.cols, BLOCK_X * PASS_PX, BLOCK_Y * PASS_PY), b(BLOCK_X, BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string rowName = blurPassName("blurRows", jitTypeName<T>(), CN);
    static const std::string colName = blurPassName("blurCols", jitTypeName<T>(), CN);
    const CV_GPU(Error_t) r = jitLaunch(jit, "smooth", rowName, g, b, rowArgs, s);
    return r != CV_GPU(Success) ? r : jitLaunch(jit, "smooth", colName, g, b, colArgs, s);
#else
    (void)jit;
    const CV_GPU(Error_t) r = CV_GPU(LaunchKernel)((const void*)blurRows<T, CN, PASS_PX, PASS_PY>, g, b, rowArgs, 0, s);
    return r != CV_GPU(Success) ? r
         : CV_GPU(LaunchKernel)((const void*)blurCols<T, CN, PASS_PX, PASS_PY>, g, b, colArgs, 0, s);
#endif
}

//! the tap count the one-pass kernels have instances for: square kernels of 3, 5 or 7 taps, else 0 for any
inline int blurTiledTaps(int kxn, int kyn)
{
    return kxn == kyn && (kxn == 3 || kxn == 5 || kxn == 7) ? kxn : 0;
}

template<typename T, int CN, int KN>
CV_GPU(Error_t) blurTiledN(BlurTiledArgs<typename TapWord<typename Blur<T>::K>::type>& t, size_t sharedBytes,
                           CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &t };
    const dim3 g = grid(t.rows, t.cols, TILE_BLOCK_X * TILE_PX, TILE_BLOCK_Y * TILE_PY), b(TILE_BLOCK_X, TILE_BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string name = blurTiledName(jitTypeName<T>(), CN, KN);
    return jitLaunch(jit, "smooth", name, g, b, args, s, sharedBytes);
#else
    (void)jit;
    return CV_GPU(LaunchKernel)((const void*)blurTiled<T, CN, TILE_PX, TILE_PY, KN>, g, b, args, sharedBytes, s);
#endif
}

template<int KN>
CV_GPU(Error_t) blurTiledBytesN(BlurTiledArgs<unsigned>& t, size_t sharedBytes, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &t };
    const dim3 g = grid(t.rows, t.cols, TILE_BLOCK_X * TILE_PX, TILE_BLOCK_Y * TILE_PY), b(TILE_BLOCK_X, TILE_BLOCK_Y);
#ifdef CV_ACCEL_GPU_JIT_HOST
    static const std::string name = blurTiledBytesName(KN);
    return jitLaunch(jit, "smooth", name, g, b, args, s, sharedBytes);
#else
    (void)jit;
    return CV_GPU(LaunchKernel)((const void*)blurTiledBytes<TILE_PX, TILE_PY, KN>, g, b, args, sharedBytes, s);
#endif
}

//! blurTiledBytes where the call fits it, launched into @p r; false, for blurTiled to run, where it does not
template<typename T, int CN>
struct BlurTiledBytesLaunch
{
    template<typename Args>
    static bool run(Args&, size_t, CV_GPU(Stream_t), JitCache*, CV_GPU(Error_t)&) { return false; }
};

template<>
struct BlurTiledBytesLaunch<unsigned char, 1>
{
    // 3, 5 or 7 taps, those along x below 256 to fit dot4u8's bytes, and rows aligned to 4 bytes
    static bool run(BlurTiledArgs<unsigned>& t, size_t sharedBytes, CV_GPU(Stream_t) s, JitCache* jit,
                    CV_GPU(Error_t)& r)
    {
        static_assert(TILE_PX * TILE_PY % 4 == 0 && TILE_BLOCK_X * TILE_PX % 4 == 0, "four bytes per thread");
        const int kn = blurTiledTaps(t.kx.n, t.ky.n);
        if (kn == 0 || !aligned(t.src, t.sstep, t.dst, t.dstep, 4))
            return false;
        for (int j = 0; j < kn; j++)
            if (t.kx.v[j] > 255)
                return false;
        r = kn == 3 ? blurTiledBytesN<3>(t, sharedBytes, s, jit)
          : kn == 5 ? blurTiledBytesN<5>(t, sharedBytes, s, jit) : blurTiledBytesN<7>(t, sharedBytes, s, jit);
        return true;
    }
};

// one pass of tiles, with the taps known at compile time where an instance has them
template<typename T, int CN>
CV_GPU(Error_t) blurTiledT(const GaussianBlurArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    typedef typename Blur<T>::K K;
    BlurTiledArgs<typename TapWord<K>::type> t;
    t.src = a.src;
    t.sstep = a.sstep;
    t.dst = a.dst;
    t.dstep = a.dstep;
    t.rows = a.rows;
    t.cols = a.cols;
    t.border = a.border;
    t.kx.n = a.kxn;
    t.ky.n = a.kyn;
    for (int j = 0; j < a.kxn; j++)
        t.kx.v[j] = ((const K*)a.kx)[j];
    for (int j = 0; j < a.kyn; j++)
        t.ky.v[j] = ((const K*)a.ky)[j];
    const size_t sharedBytes = gaussianBlurTileBytes(a.depth, CN, a.kyn);
    CV_GPU(Error_t) r;
    if (BlurTiledBytesLaunch<T, CN>::run(t, sharedBytes, s, jit, r))
        return r;
    switch (blurTiledTaps(a.kxn, a.kyn))
    {
    case 3: return blurTiledN<T, CN, 3>(t, sharedBytes, s, jit);
    case 5: return blurTiledN<T, CN, 5>(t, sharedBytes, s, jit);
    case 7: return blurTiledN<T, CN, 7>(t, sharedBytes, s, jit);
    default: return blurTiledN<T, CN, 0>(t, sharedBytes, s, jit);
    }
}

template<typename T, int CN>
CV_GPU(Error_t) gaussianBlurN(const GaussianBlurArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    return a.buf ? blurTwoPassN<T, CN>(a, s, jit) : blurTiledT<T, CN>(a, s, jit);
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the instances the launchers above use with @p instance in one call, compiled together on its first use: the two
//! passes, or one instance of the one pass, as an instance costs up to ~110 ms with hiprtc (all 99: 8 s on a gfx1151)
inline void smoothJitInstances(const std::string& instance, std::vector<std::string>& names)
{
    for (const char* type : { jitTypeName<unsigned char>(), jitTypeName<unsigned short>(), jitTypeName<short>(),
                              jitTypeName<float>() })
        for (int cn = 1; cn <= 4; cn++)
        {
            const std::string rows = blurPassName("blurRows", type, cn), cols = blurPassName("blurCols", type, cn);
            if (instance == rows || instance == cols)
            {
                names.push_back(rows);
                names.push_back(cols);
                return;
            }
            for (int kn : { 0, 3, 5, 7 })
                if (instance == blurTiledName(type, cn, kn))
                {
                    names.push_back(instance);
                    return;
                }
        }
    for (int kn : { 3, 5, 7 })
        if (instance == blurTiledBytesName(kn))
            names.push_back(instance);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
size_t gaussianBlurTileBytes(int depth, int cn, int kyn)
{
    // the tile's rows and the rows above and below it that the y taps reach, filtered along x, in the depth of the
    // row buffer
    const size_t rows = (size_t)TILE_BLOCK_Y * TILE_PY + 2 * (kyn / 2);
    return rows * TILE_BLOCK_X * TILE_PX * cn * (depth == CV_8U ? 2 : 4);
}

CV_GPU(Error_t) gaussianBlur(const GaussianBlurArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    if (a.rows <= 0 || a.cols <= 0)
        return CV_GPU(Success);
    if (a.kxn < 1 || a.kxn > GAUSSIAN_MAX_TAPS || a.kyn < 1 || a.kyn > GAUSSIAN_MAX_TAPS)
        return CV_GPU(ErrorInvalidValue);
    const int cn = a.cn;
    switch (a.depth)
    {
    case CV_8U: CV_ACCEL_GPU_BY_CN(gaussianBlurN, unsigned char, a, s, jit)
    case CV_16U: CV_ACCEL_GPU_BY_CN(gaussianBlurN, unsigned short, a, s, jit)
    case CV_16S: CV_ACCEL_GPU_BY_CN(gaussianBlurN, short, a, s, jit)
    case CV_32F: CV_ACCEL_GPU_BY_CN(gaussianBlurN, float, a, s, jit)
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_KERNELS_HPP
