// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_OPS_HPP

// Non-CPU HAL, GPU: the operation of reduce, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the longest side reduce takes, so its positions stay within int
const int MAX_REDUCE_SIDE = 1 << 30;

//! 1-D blocks; the block algorithm's tree needs a power of two
bool reduceLaunchAccepted(const kernels::KernelChoice& c, const DeviceInfo&, const kernels::Workload&)
{
    const kernels::LaunchConfig& l = c.launch;
    const kernels::VariantInfo v = kernels::variantInfo(kernels::ReduceVariants(), c.variant);
    const bool tree = v.params[0].value == kernels::REDUCE_BLOCK;
    return l.blockY == 1 && l.blockZ == 1 && (!tree || (l.blockX & (l.blockX - 1)) == 0);
}

//! reduce in one direction, running @p algorithm by default on blocks of 256 threads
TunableKernel makeReduceTunable(const char* name, int algorithm)
{
    TunableKernel k = tunableKernel<kernels::ReduceKernel>(name, 0, 0, &kernels::reduceResources,
                                                           &reduceLaunchAccepted);
    k.cost = &variantCost<kernels::ReduceKernel, ReduceCost>;
    k.candidates = &reduceCandidates;
    k.sameResults = &reduceSameResults;
    k.defaults.variant = algorithm;
    k.defaults.launch.blockX = 256;
    k.defaults.launch.blockY = 1;
    return k;
}

//! reduce into a row, as tunings name it: a thread per column reads along rows, so its loads coalesce
const TunableKernel& reduceToRowTunable()
{
    static const TunableKernel k = makeReduceTunable("reduceToRow", kernels::REDUCE_THREAD);
    return k;
}

//! reduce into a column: a block per row, as a thread per row strides across rows (20 times slower at 1080p)
const TunableKernel& reduceToColumnTunable()
{
    static const TunableKernel k = makeReduceTunable("reduceToColumn", kernels::REDUCE_BLOCK);
    return k;
}

//! reduce, one of the CoreOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuReduceOps : Base
{
    GpuReduceOps()
    {
        registerKernel(reduceToRowTunable());
        registerKernel(reduceToColumnTunable());
    }

    bool reduce(const UMat& src, UMat& dst, int dim, int op, Stream& stream) CV_OVERRIDE;
};

// CV_32F into CV_32F with 1 to 4 channels, as the CPU computes it in float; an output in the input's buffer is left
// to the CPU, as the kernels would read what they write
template<typename Base>
bool GpuReduceOps<Base>::reduce(const UMat& src, UMat& dst, int dim, int op, Stream& stream)
{
    if (src.dims != 2 || src.depth() != CV_32F || dst.type() != src.type() || src.channels() > 4 ||
        (dim != 0 && dim != 1) || op < kernels::REDUCE_OP_SUM || op > kernels::REDUCE_OP_SUM2 ||
        src.rows > MAX_REDUCE_SIDE || src.cols > MAX_REDUCE_SIDE || src.u == dst.u ||
        src.u->refcount != 0 || dst.u->refcount != 0)
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    const kernels::ReduceWork work = { dim, op, dim == 0 ? src.rows : src.cols };
    kernels::Workload w;
    w.rows = dst.rows;
    w.cols = dst.cols;
    w.type = src.type();
    w.detail = &work;
    w.detailBytes = (int)sizeof(work);
    kernels::KernelChoice c;
    if (!selectLaunch(currentTuning(), dim == 0 ? reduceToRowTunable() : reduceToColumnTunable(), s.device_, w, c))
        return false;
    kernels::ReduceArgs a;
    a.src = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    a.sstep = src.step[0];
    a.dst = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    a.dstep = dst.step[0];
    a.rows = src.rows;
    a.cols = src.cols;
    a.cn = src.channels();
    a.dim = dim;
    a.op = op;
    a.scale = (float)(1. / (dim == 0 ? src.rows : src.cols));    // as cv::reduce's convertTo of the sums
    clearStaleError();
    int submitted = 0;
    const CV_GPU(Error_t) r = kernels::reduce(a, c, w, submitted, s.s_);
    if (!finished(r, submitted, s, "reduce"))
        return false;
    stream.retain({ src, dst });
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_REDUCE_OPS_HPP
