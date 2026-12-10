// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: imgproc functions on the accelerator devices whose backend has imgproc operations (HIP), against
// the CPU.

#include "test_precomp.hpp"
#include "opencv2/core/accel.hpp"
#include "opencv2/core/private/accel_backend.hpp"

#include <atomic>
#include <thread>

namespace opencv_test { namespace {

std::vector<accel::Device> devices()
{
    std::vector<accel::Device> d;
    for (const accel::Device& device : accel::Device::enumerate())
        if (device.ops<accel::ImgprocOps>("imgproc"))
            d.push_back(device);
    if (d.empty())
        throw SkipTestException("no accelerator device with imgproc operations");
    return d;
}

//! a kernel wrote @p m (UMat::handle(ACCESS_WRITE)); the CPU path leaves the host copy current
bool writtenByDevice(const UMat& m)
{
    return m.u->hostCopyObsolete();
}

Mat toHost(const UMat& u)
{
    Mat m;
    u.copyTo(m);
    return m;
}

Mat randomImage(Size size, int type)
{
    Mat m(size, type);
    const int depth = CV_MAT_DEPTH(type);
    randu(m, depth == CV_16S ? -32768 : 0, depth == CV_16U ? 65536 : depth == CV_16S ? 32768 : 256);
    return m;
}

//! the CPU's own resize, which the kernels follow; IPP, which the CPU runs for some types, rounds differently
Mat resizeOnCpu(const Mat& src, Size dsize, double fx, double fy, int interpolation)
{
    const bool useIPP = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    Mat dst;
    cv::resize(src, dst, dsize, fx, fy, interpolation);
    cv::ipp::setUseIPP(useIPP);
    return dst;
}

/* INTER_NEAREST copies, and CV_8U INTER_LINEAR and INTER_AREA are the CPU's integer arithmetic: those are exact. The
   others weigh in float with an fma per tap, as the CPU's vector loops do, while its scalar tails do not, so an
   integer result may be one apart, and a float one a little; CV_8U INTER_CUBIC as well, whose tail is fixed point. */
::testing::AssertionResult resizeMatches(const Mat& expected, const Mat& actual, int interpolation)
{
    if (expected.size() != actual.size() || expected.type() != actual.type())
        return ::testing::AssertionFailure() << "size or type differ";
    const int depth = expected.depth();
    if (depth == CV_32F)
    {
        const double err = cvtest::norm(expected, actual, NORM_INF | NORM_RELATIVE);
        if (err > 1e-5)
            return ::testing::AssertionFailure() << "relative error " << err;
        return ::testing::AssertionSuccess();
    }
    Mat diff;
    absdiff(expected, actual, diff);
    diff = diff.reshape(1);
    const double maxDiff = cvtest::norm(diff, NORM_INF);
    const int apart = countNonZero(diff);
    const bool exact = interpolation == INTER_NEAREST ||
                       (depth == CV_8U && (interpolation == INTER_LINEAR || interpolation == INTER_AREA));
    if ((exact && maxDiff > 0) || maxDiff > 1 || apart > std::max(2., 1e-3 * diff.total()))
        return ::testing::AssertionFailure() << "max difference " << maxDiff << ", " << apart << " of " << diff.total()
                                             << " values apart";
    return ::testing::AssertionSuccess();
}

/* resize of @p src on @p d matches the CPU's own, and so does one whose output is the input itself */
void expectResizeMatchesCpu(const accel::Device& d, const Mat& src, Size dsize, double fx, double fy, int interpolation)
{
    const Mat expected = resizeOnCpu(src, dsize, fx, fy, interpolation);
    UMat u = src.upload(d), dst;
    cv::resize(u, dst, dsize, fx, fy, interpolation);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_TRUE(resizeMatches(expected, toHost(dst), interpolation))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " to " << expected.size() << " inter "
        << interpolation;
    cv::resize(u, u, dsize, fx, fy, interpolation);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_TRUE(resizeMatches(expected, toHost(u), interpolation))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " to " << expected.size() << " inter "
        << interpolation << " in place";
}

const int INTERS[] = { INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA };

TEST(Imgproc_Accel, resize_matches_cpu)
{
    struct Case { Size ssize, dsize; double fx, fy; };
    // halving and integer factors take the area kernel for INTER_LINEAR and INTER_AREA; 2x enlarging is the CPU's
    // own 8-bit kernel; the mixed one shrinks x and enlarges y; the last two derive the output size from fx/fy, so
    // that the area kernel's last blocks are cut by the edge
    const Case cases[] = { { Size(640, 480), Size(320, 240), 0, 0 }, { Size(641, 481), Size(320, 240), 0, 0 },
                           { Size(639, 480), Size(213, 160), 0, 0 }, { Size(320, 240), Size(640, 480), 0, 0 },
                           { Size(321, 241), Size(545, 409), 0, 0 }, { Size(400, 300), Size(170, 420), 0, 0 },
                           { Size(641, 479), Size(), 0.5, 0.5 }, { Size(98, 62), Size(), 1. / 3, 1. / 3 } };
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC3, CV_32FC1, CV_32FC4 };
    for (const accel::Device& d : devices())
        for (int type : types)
            for (const Case& c : cases)
            {
                const Mat src = randomImage(c.ssize, type);
                for (int inter : INTERS)
                {
                    // INTER_AREA shrinking by other than integer factors runs on the CPU
                    if (inter == INTER_AREA && c.ssize == Size(641, 481))
                        continue;
                    expectResizeMatchesCpu(d, src, c.dsize, c.fx, c.fy, inter);
                }
            }
}

TEST(Imgproc_Accel, resize_every_type)
{
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (int inter : INTERS)
                {
                    expectResizeMatchesCpu(d, src, Size(311, 97), 0, 0, inter);
                    expectResizeMatchesCpu(d, src, Size(), 0.5, 0.5, inter);
                }
            }
}

TEST(Imgproc_Accel, resize_small_images)
{
    const Size sizes[] = { Size(1, 1), Size(2, 1), Size(1, 3), Size(3, 2) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_16SC3, CV_32FC1 })
            for (Size ssize : sizes)
                for (int inter : INTERS)
                {
                    const Mat src = randomImage(ssize, type);
                    expectResizeMatchesCpu(d, src, Size(5, 4), 0, 0, inter);
                    if (inter != INTER_AREA)
                        expectResizeMatchesCpu(d, randomImage(Size(9, 7), type), ssize, 0, 0, inter);
                }
}

TEST(Imgproc_Accel, resize_regions_and_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        const UMat whole = src.upload(d);

        // a region reads only its own pixels, whatever its parent holds around it
        UMat dst;
        cv::resize(whole(r), dst, Size(100, 75), 0, 0, INTER_LINEAR);
        EXPECT_TRUE(writtenByDevice(dst));
        EXPECT_TRUE(resizeMatches(resizeOnCpu(src(r), Size(100, 75), 0, 0, INTER_LINEAR), toHost(dst), INTER_LINEAR))
            << d.name() << " input region";

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(Rect(5, 6, 160, 120));
        cv::resize(whole, out, out.size(), 0, 0, INTER_AREA);
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        resizeOnCpu(src, Size(160, 120), 0, 0, INTER_AREA).copyTo(expectedCanvas(Rect(5, 6, 160, 120)));
        EXPECT_EQ(0, cvtest::norm(expectedCanvas, toHost(canvas), NORM_INF)) << d.name() << " into a region";

        // 8-bit pixels go four to a store, but not into rows that do not start on a word
        const Mat gray = randomImage(Size(320, 240), CV_8UC1);
        UMat grayCanvas = Mat(gray.size(), CV_8UC1, Scalar::all(7)).upload(d), grayOut = grayCanvas(Rect(1, 2, 101, 60));
        cv::resize(gray.upload(d), grayOut, grayOut.size(), 0, 0, INTER_LINEAR);
        EXPECT_TRUE(writtenByDevice(grayCanvas));
        Mat expectedGray(gray.size(), CV_8UC1, Scalar::all(7));
        resizeOnCpu(gray, Size(101, 60), 0, 0, INTER_LINEAR).copyTo(expectedGray(Rect(1, 2, 101, 60)));
        EXPECT_EQ(0, cvtest::norm(expectedGray, toHost(grayCanvas), NORM_INF)) << d.name() << " unaligned region";

        // a region of the input's own buffer: resized from a copy of the input
        UMat shared = src.upload(d), inside = shared(Rect(0, 0, 160, 120));
        cv::resize(shared(r), inside, inside.size(), 0, 0, INTER_LINEAR);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone();
        resizeOnCpu(src(r), Size(160, 120), 0, 0, INTER_LINEAR).copyTo(expectedShared(Rect(0, 0, 160, 120)));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";

        // the same size: a copy on the device
        UMat same;
        cv::resize(whole, same, src.size(), 0, 0, INTER_CUBIC);
        EXPECT_EQ(d, accel::getDevice(same));
        EXPECT_EQ(0, cvtest::norm(src, toHost(same), NORM_INF)) << d.name() << " same size";

        // what the kernels leave to the CPU: the output is still on the device
        for (int inter : { (int)INTER_LANCZOS4, (int)INTER_LINEAR_EXACT, (int)INTER_NEAREST_EXACT, (int)INTER_AREA })
        {
            const Size dsize = inter == INTER_AREA ? Size(130, 100) : Size(130, 170);
            UMat cpu;
            cv::resize(whole, cpu, dsize, 0, 0, inter);
            EXPECT_EQ(d, accel::getDevice(cpu));
            EXPECT_FALSE(writtenByDevice(cpu)) << d.name() << " inter " << inter;
            Mat expected;
            cv::resize(src, expected, dsize, 0, 0, inter);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(cpu), NORM_INF)) << d.name() << " inter " << inter;
        }
    }
}

TEST(Imgproc_Accel, kernels_are_launched)
{
    // The operations' own result is true only once their kernels are queued. The flags of a UMat cannot tell that from
    // a CPU fallback where the CPU addresses the device's memory in place.
    for (const accel::Device& d : devices())
    {
        accel::ImgprocOps* ops = d.ops<accel::ImgprocOps>("imgproc");
        ASSERT_TRUE(ops != 0) << d.name();
        const Mat src = randomImage(Size(97, 129), CV_8UC3);
        UMat input = src.upload(d), linear, area;
        linear.createOn(d, Size(150, 70), src.type());
        area.createOn(d, Size(48, 64), src.type());
        ASSERT_TRUE(ops->resize(input, linear, 150. / 97, 70. / 129, INTER_LINEAR, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->resize(input, area, 0.5, 0.5, INTER_AREA, d.threadStream())) << d.name();
        accel::synchronize(d);
        EXPECT_EQ(0, cvtest::norm(resizeOnCpu(src, Size(150, 70), 0, 0, INTER_LINEAR), toHost(linear), NORM_INF))
            << d.name();
        EXPECT_EQ(0, cvtest::norm(resizeOnCpu(src, Size(), 0.5, 0.5, INTER_AREA), toHost(area), NORM_INF))
            << d.name();
    }
}

TEST(Imgproc_Accel, tall_images)
{
    // taller than one launch covers without its loop over y: 65535 blocks of 32 rows, 8 for the area kernel
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(5, 65535 * 16 + 13), CV_8UC1);
        expectResizeMatchesCpu(d, src, Size(3, 65535 * 32 + 31), 0, 0, INTER_LINEAR);
        expectResizeMatchesCpu(d, src, Size(9, 65535 * 32 + 31), 0, 0, INTER_NEAREST);
        expectResizeMatchesCpu(d, randomImage(Size(4, 65535 * 16 + 40), CV_8UC1), Size(), 0.5, 0.5, INTER_AREA);
    }
}

//! resizes images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void resizeOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            const Size dsize(90 + i, 130);
            UMat linear, inPlace = src.upload(d), area;
            cv::resize(src.upload(d), linear, dsize);
            cv::resize(inPlace, inPlace, dsize, 0, 0, INTER_CUBIC);
            cv::resize(src.upload(d), area, Size(), 0.5, 0.5, INTER_AREA);
            if (!resizeMatches(resizeOnCpu(src, dsize, 0, 0, INTER_LINEAR), toHost(linear), INTER_LINEAR) ||
                !resizeMatches(resizeOnCpu(src, dsize, 0, 0, INTER_CUBIC), toHost(inPlace), INTER_CUBIC) ||
                !resizeMatches(resizeOnCpu(src, Size(), 0.5, 0.5, INTER_AREA), toHost(area), INTER_AREA))
                (*mismatches)++;
        }
        catch (const cv::Exception&)
        {
            (*mismatches)++;
        }
    }
}

TEST(Imgproc_Accel, concurrent_calls)
{
    for (const accel::Device& d : devices())
    {
        std::atomic<int> mismatches(0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++)
            threads.push_back(std::thread(resizeOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

}} // namespace
