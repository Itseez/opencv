// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_HPP

// Non-CPU HAL, GPU: cv::reduce of a CV_32F matrix into a row or a column, what its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! cv::ReduceTypes; the kernels do not include core's C++ headers
enum { REDUCE_OP_SUM = 0, REDUCE_OP_AVG = 1, REDUCE_OP_MAX = 2, REDUCE_OP_MIN = 3, REDUCE_OP_SUM2 = 4 };

//! the algorithms: a thread per output element, in the CPU's order; or a block per element, a tree of partial results
enum { REDUCE_THREAD = 0, REDUCE_BLOCK = 1 };

/** @brief The compile-time configuration of reduce: its algorithm, an enumerated parameter. */
template<int ALGO_>
struct ReduceConfig
{
    enum { ALGO = ALGO_ };
    static VariantInfo info()
    {
        static const char* const labels[] = { "thread", "block" };
        static const Param params[] = { { "algo", ALGO, 0, 0, labels, 2 } };
        const VariantInfo v = { params, 1 };
        return v;
    }
};

typedef VariantList<ReduceConfig<REDUCE_THREAD>, ReduceConfig<REDUCE_BLOCK> > ReduceVariants;

/** @brief cv::reduce's work, which its kernels take as it is: @p src, @p rows x @p cols of @p cn channels, reduced
along @p dim (0: the rows, into one row; 1: the columns, into one column) by @p op into @p dst, a row or a column;
AVG multiplies the sums by @p scale. */
struct ReduceArgs
{
    const unsigned char* src;
    size_t sstep;
    unsigned char* dst;
    size_t dstep;
    int rows, cols, cn, dim, op;
    float scale;
};

/** @brief What reduce's selection knows of the work (Workload::detail): the direction, the operation and the length
reduced into each output element. */
struct ReduceWork
{
    int dim, op, length;
};

/** @brief reduce as selection and its launch see it: an output element per thread of 1-D blocks, or per block with
blockDim.x x cn floats of dynamic shared memory. The workload is the output, a row or a column. */
struct ReduceKernel
{
    typedef ReduceVariants Variants;

    template<typename Config> static LaunchShape shape(const Workload& w, const LaunchConfig& l)
    {
        LaunchShape s;
        const long long outputs = (long long)w.rows * w.cols;
        s.block[0] = (unsigned)l.blockX;
        s.block[1] = (unsigned)l.blockY;
        s.block[2] = (unsigned)l.blockZ;
        if ((int)Config::ALGO == (int)REDUCE_THREAD)
            s.grid[0] = (unsigned)blocksFor(outputs, l.blockX);
        else
        {
            s.grid[0] = (unsigned)(outputs < 1 ? 1 : outputs);
            s.sharedBytes = (size_t)l.blockX * channelsOf(w.type) * sizeof(float);
        }
        return s;
    }
};

//! reduce, run as @p c chose for @p w; @p submitted is 1 when its kernel was queued
CV_GPU(Error_t) reduce(const ReduceArgs& a, const KernelChoice& c, const Workload& w, int& submitted,
                       CV_GPU(Stream_t) s);
//! what variant @p id of reduce's instance for @p type takes on @p device, the current one
bool reduceResources(int type, int id, int device, KernelResources& r);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_HPP
