// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.

#include "perf_precomp.hpp"
#include "opencv2/core/accel.hpp"

namespace opencv_test { namespace {
using namespace perf;

#define ACCEL_SIZES sz1080p, sz2160p
#define ACCEL_TYPES CV_8UC1, CV_8UC3, CV_8UC4, CV_32FC1, CV_32FC4

typedef perf::TestBaseWithParam<tuple<Size, MatType> > Accel_Size_MatType;

// the first device of the built-in CUDA backend, else of the HIP one; the tests are skipped without one
static accel::Device gpu()
{
    accel::Device d = accel::Device::find("cuda");
    if (d.empty())
        d = accel::Device::find("hip");
    if (d.empty())
        throw SkipTestException("no CUDA or HIP device");
    return d;
}

static UMat onDevice(const accel::Device& d, Size sz, int type)
{
    Mat h(sz, type);
    randu(h, 0, 255);
    return h.upload(d);
}

PERF_TEST_P(Accel_Size_MatType, flip, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::flip(src, dst, 1);

    TEST_CYCLE()
    {
        cv::flip(src, dst, 1);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Accel_Size_MatType, transpose, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::transpose(src, dst);

    TEST_CYCLE()
    {
        cv::transpose(src, dst);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// upload, flip, download: what a call costs when the data starts and ends in host memory
PERF_TEST_P(Accel_Size_MatType, flip_round_trip, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    Mat src(get<0>(GetParam()), get<1>(GetParam())), dst;
    randu(src, 0, 255);

    TEST_CYCLE()
    {
        UMat u = src.upload(d), flipped;
        cv::flip(u, flipped, 1);
        flipped.copyTo(dst);
    }

    SANITY_CHECK_NOTHING();
}

// flip_round_trip through Mat views of device memory: nothing is copied where the device shares host
// memory; on discrete GPUs releasing the write view uploads and the read view downloads
PERF_TEST_P(Accel_Size_MatType, flip_zero_copy, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::flip(src, dst, 1);
    accel::synchronize(d);
    uchar k = 0;

    TEST_CYCLE()
    {
        {
            Mat w = src.getMat(ACCESS_WRITE);
            w.ptr()[0] = k++;
        }
        cv::flip(src, dst, 1);
        Mat r = dst.getMat(ACCESS_READ);
    }

    SANITY_CHECK_NOTHING();
}

typedef perf::TestBaseWithParam<tuple<Size, MatType, int> > Accel_Size_MatType_Reads;

// the CPU changes device data through a Mat view, then the device reads it @p reads times
PERF_TEST_P(Accel_Size_MatType_Reads, cpu_write_then_flip,
            testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(CV_8UC1, CV_8UC4, CV_32FC1), testing::Values(1, 4)))
{
    const accel::Device d = gpu();
    const int reads = get<2>(GetParam());
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::flip(src, dst, 1);
    accel::synchronize(d);

    TEST_CYCLE()
    {
        {
            Mat m = src.getMat(ACCESS_RW);
            cv::add(m, Scalar::all(1), m);
        }
        for (int i = 0; i < reads; i++)
            cv::flip(src, dst, 1);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

}}  // namespace opencv_test
