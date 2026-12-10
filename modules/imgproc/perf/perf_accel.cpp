// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.

#include "perf_precomp.hpp"
#include "opencv2/core/accel.hpp"
#include "opencv2/core/private/accel_backend.hpp"

namespace opencv_test { namespace {
using namespace perf;

CV_ENUM(AccelInter, INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA)

typedef perf::TestBaseWithParam<tuple<Size, Size, MatType, AccelInter> > Accel_resize;
typedef perf::TestBaseWithParam<Size> Accel_Size_Pipeline;

// the first accelerator device whose backend has imgproc operations (hip:0); the tests are skipped without one
static accel::Device firstDevice()
{
    for (const accel::Device& d : accel::Device::enumerate())
        if (d.ops<accel::ImgprocOps>("imgproc"))
            return d;
    throw SkipTestException("no accelerator device with imgproc operations");
}

static UMat onDevice(const accel::Device& d, Size sz, int type)
{
    Mat h(sz, type);
    randu(h, 0, 255);
    return h.upload(d);
}

//! whether the device wrote @p m, so the CPU did not run the function measured
static bool writtenByDevice(const UMat& m)
{
    return m.u && m.u->hostCopyObsolete();
}

// shrinking by 1.5, 2 and 3, and enlarging twice
PERF_TEST_P(Accel_resize, resize,
            testing::Combine(testing::Values(sz1080p, sz2160p), testing::Values(Size(1280, 720), sz1080p, sz2160p),
                             testing::Values(CV_8UC1, CV_8UC3, CV_32FC1), AccelInter::all()))
{
    const accel::Device d = firstDevice();
    const Size ssize = get<0>(GetParam()), dsize = get<1>(GetParam());
    const int inter = get<3>(GetParam());
    if (ssize == dsize)
        throw SkipTestException("the same size is a copy");
    if (inter == INTER_AREA && ssize == sz1080p && dsize.width < ssize.width)
        throw SkipTestException("INTER_AREA shrinking by 1.5 runs on the CPU");
    UMat src = onDevice(d, ssize, get<2>(GetParam())), dst;
    cv::resize(src, dst, dsize, 0, 0, inter);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, dst, dsize, 0, 0, inter);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// the host's cost of one call: a tiny image, so dispatch, selection and launch dominate
PERF_TEST(Accel_Dispatch, resize_16x16)
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::resize(src, dst, Size(24, 24));
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, dst, Size(24, 24));
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// operations in a row on the device, waited for once: queueing overlaps the work before it
PERF_TEST_P(Accel_Size_Pipeline, resize_down_up, testing::Values(sz1080p, sz2160p))
{
    const accel::Device d = firstDevice();
    const Size sz = GetParam(), half(sz.width / 2, sz.height / 2);
    UMat src = onDevice(d, sz, CV_8UC3), a, b;
    cv::resize(src, a, half, 0, 0, INTER_AREA);
    cv::resize(a, b, sz, 0, 0, INTER_LINEAR);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(b)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, a, half, 0, 0, INTER_AREA);
        cv::resize(a, b, sz, 0, 0, INTER_LINEAR);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

}} // namespace
