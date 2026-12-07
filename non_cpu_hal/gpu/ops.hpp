// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_OPS_HPP

// Non-CPU HAL, GPU: the operations of every module, which core's GPU backend includes at its end; each module
// registers its own (ModuleOpsRegistration), so the backend names none.

#include "common.hpp"
#include "tuning.ops.hpp"
#include "heuristic/policy.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

/** @brief Temporary device memory for one operation on its stream. From the device's pool, ordered on the stream, so
neither taking it nor giving it back waits for the device; on a device without a pool (shared memory) a UMat that
the stream keeps until its work is done. */
class Workspace
{
public:
    //! @p rows rows of @p rowBytes bytes, contiguous, on the device of @p s
    Workspace(GpuStream& s, const Device& device, int rows, size_t rowBytes) : s_(s), p_(0), pooled_(false)
    {
        CV_Assert(rows > 0 && rowBytes > 0);
        p_ = (unsigned char*)allocateWorkspace(s.device_, (size_t)rows * rowBytes, s.s_);
        pooled_ = p_ != 0;
        if (!pooled_)
        {
            CV_Assert(rowBytes <= (size_t)INT_MAX);
            buf_.createOn(device, Size((int)rowBytes, rows), CV_8U);
            p_ = (unsigned char*)buf_.handle(ACCESS_WRITE);
        }
    }
    ~Workspace()
    {
        if (pooled_)
            releaseWorkspace(p_, s_.s_);
    }

    unsigned char* data() const { return p_; }

    //! keeps a UMat workspace until the work queued on @p stream is done; a pooled one is released in stream order
    void keepUntilDone(Stream& stream) const
    {
        if (!pooled_)
            stream.retain({ buf_ });
    }

private:
    Workspace(const Workspace&);
    Workspace& operator=(const Workspace&);

    GpuStream& s_;
    unsigned char* p_;
    bool pooled_;
    UMat buf_;
};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "core/src/ops.hpp"
#ifdef HAVE_OPENCV_IMGPROC
#include "imgproc/src/ops.hpp"
#endif

#endif // OPENCV_NON_CPU_HAL_GPU_OPS_HPP
