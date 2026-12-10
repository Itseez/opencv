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

/* The integer sums are the CPU's, and so is the division of 8-bit windows of up to 256 pixels. Other normalized
   integer windows are scaled in float, as the CPU's vector loops do, while its scalar tail scales in double, which
   can round a sum one apart. Floats sum in float where the CPU sums in double. */
double boxError(const Mat& expected, const Mat& actual, Size ksize, bool normalize)
{
    if (expected.depth() == CV_32F)
        return cvtest::norm(expected, actual, NORM_INF | NORM_RELATIVE) > 1e-5 ? 1e9 : 0;
    const int area = ksize.area();
    const double allowed = normalize && area > 1 && !(expected.depth() == CV_8U && area <= 256) ? 1 : 0;
    return std::max(cvtest::norm(expected, actual, NORM_INF) - allowed, 0.);
}

/* boxFilter of @p src on @p d matches the CPU's, out of place and in place, where the input is copied first */
void expectBoxMatchesCpu(const accel::Device& d, const Mat& src, int ddepth, Size ksize, Point anchor, bool normalize,
                         int border)
{
    Mat expected;
    cv::boxFilter(src, expected, ddepth, ksize, anchor, normalize, border);
    UMat u = src.upload(d), dst;
    cv::boxFilter(u, dst, ddepth, ksize, anchor, normalize, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_EQ(0, boxError(expected, toHost(dst), ksize, normalize))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " anchor "
        << anchor << " normalize " << normalize << " border " << border;
    cv::boxFilter(u, u, ddepth, ksize, anchor, normalize, border);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_EQ(0, boxError(expected, toHost(u), ksize, normalize))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " anchor "
        << anchor << " normalize " << normalize << " border " << border << " in place";
}

const int FILTER_BORDERS[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101 };

TEST(Imgproc_Accel, boxFilter_matches_cpu)
{
    // 16 x 16 is the largest window of 8-bit sums divided in fixed point, 17 x 17 the smallest scaled in float
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size ksizes[] = { Size(3, 3), Size(5, 5), Size(4, 6), Size(1, 9), Size(17, 1), Size(16, 16), Size(17, 17),
                            Size(31, 31) };
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(Size(641, 361), type);
            for (Size ksize : ksizes)
                for (int border : FILTER_BORDERS)
                    for (bool normalize : { true, false })
                        expectBoxMatchesCpu(d, src, -1, ksize, Point(-1, -1), normalize, border);
        }
}

TEST(Imgproc_Accel, boxFilter_every_type_and_anchor)
{
    const Point anchors[] = { Point(-1, -1), Point(0, 0), Point(4, 6), Point(1, 5) };
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (Point anchor : anchors)
                    for (int border : { BORDER_CONSTANT, BORDER_REFLECT_101 })
                        expectBoxMatchesCpu(d, src, -1, Size(5, 7), anchor, true, border);
            }
}

TEST(Imgproc_Accel, boxFilter_images_smaller_than_the_window)
{
    const Size sizes[] = { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2), Size(2, 5) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_16SC3, CV_32FC1 })
            for (Size sz : sizes)
                for (int border : FILTER_BORDERS)
                    for (int isolated : { 0, (int)BORDER_ISOLATED })
                        expectBoxMatchesCpu(d, randomImage(sz, type), -1, Size(5, 7), Point(-1, -1), true,
                                            border | isolated);
}

TEST(Imgproc_Accel, blur_runs_on_the_device)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        UMat dst;
        cv::blur(src.upload(d), dst, Size(9, 9));
        EXPECT_TRUE(writtenByDevice(dst));
        Mat expected;
        cv::blur(src, expected, Size(9, 9));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
    }
}

TEST(Imgproc_Accel, boxFilter_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(160, 120), CV_8UC1);
        const UMat u = src.upload(d);
        Mat expected;

        // another output depth: the CPU runs it, the output is still on the device
        UMat other;
        cv::boxFilter(u, other, CV_32F, Size(5, 5));
        EXPECT_EQ(d, accel::getDevice(other));
        EXPECT_FALSE(writtenByDevice(other));
        cv::boxFilter(src, expected, CV_32F, Size(5, 5));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(other), NORM_INF)) << d.name() << " CV_8U to CV_32F";

        // a window whose tile is larger than the shared memory of a block
        const Mat wide = randomImage(Size(160, 120), CV_32FC4);
        UMat tall;
        cv::boxFilter(wide.upload(d), tall, -1, Size(3, 121));
        EXPECT_FALSE(writtenByDevice(tall));
        cv::boxFilter(wide, expected, -1, Size(3, 121));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(tall), NORM_INF)) << d.name() << " tall window";
    }
}

TEST(Imgproc_Accel, boxFilter_regions)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        Mat expected;

        // an isolated region is the whole input; otherwise the CPU reads its parent beyond its edges
        const UMat whole = src.upload(d);
        for (int isolated : { (int)BORDER_ISOLATED, 0 })
        {
            UMat dst;
            cv::boxFilter(whole(r), dst, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            cv::boxFilter(src(r), expected, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name() << " isolated " << isolated;
        }

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(r);
        cv::boxFilter(whole(r), out, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        cv::boxFilter(src(r), expectedCanvas(r), -1, Size(7, 7), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_EQ(0, cvtest::norm(expectedCanvas, toHost(canvas), NORM_INF)) << d.name() << " into a region";

        // a region of the input's own buffer, overlapping it: filtered from a copy of the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::boxFilter(shared(r + Point(3, 2)), inside, -1, Size(5, 5), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone(), shifted;
        cv::boxFilter(src(r + Point(3, 2)), shifted, -1, Size(5, 5), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        shifted.copyTo(expectedShared(r));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";
    }
}

//! the CPU's own bilateralFilter, as the kernels follow it; IPP's, which the CPU may run instead, rounds differently
Mat bilateralOnCpu(const Mat& src, int d, double sigmaColor, double sigmaSpace, int border)
{
    const bool useIPP = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    Mat dst;
    cv::bilateralFilter(src, dst, d, sigmaColor, sigmaSpace, border);
    cv::ipp::setUseIPP(useIPP);
    return dst;
}

/* CV_8U sums in the CPU's order with an fma per weighted value, as its vector loop does; its scalar tail and its
   reordered 5 x 5 loop round some sums apart, and its color table may differ in the last bit of a weight, so a
   rounded result may be one apart. CV_32F computes the color weight the CPU interpolates in a table. Pixels that are
   NaN must be NaN in both. */
::testing::AssertionResult bilateralMatches(const Mat& expected, const Mat& actual)
{
    Mat e = expected.clone(), a = actual.clone();
    if (e.depth() == CV_32F)
    {
        Mat nanE, nanA;
        cv::compare(e, e, nanE, CMP_NE);
        cv::compare(a, a, nanA, CMP_NE);
        if (cvtest::norm(nanE, nanA, NORM_INF) != 0)
            return ::testing::AssertionFailure() << "NaN at other pixels";
        patchNaNs(e, 0);
        patchNaNs(a, 0);
        const double err = cvtest::norm(e, a, NORM_INF | NORM_RELATIVE);
        if (err > 1e-4)
            return ::testing::AssertionFailure() << "relative error " << err;
        return ::testing::AssertionSuccess();
    }
    Mat diff;
    absdiff(e, a, diff);
    diff = diff.reshape(1);
    const double maxDiff = cvtest::norm(diff, NORM_INF);
    const int apart = countNonZero(diff);
    if (maxDiff > 1 || apart > std::max(2., 1e-3 * diff.total()))
        return ::testing::AssertionFailure() << "max difference " << maxDiff << ", " << apart << " of " << diff.total()
                                             << " values apart";
    return ::testing::AssertionSuccess();
}

void expectBilateralMatchesCpu(const accel::Device& d, const Mat& src, int diameter, double sigmaColor,
                               double sigmaSpace, int border)
{
    const Mat expected = bilateralOnCpu(src, diameter, sigmaColor, sigmaSpace, border);
    UMat dst;
    cv::bilateralFilter(src.upload(d), dst, diameter, sigmaColor, sigmaSpace, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_TRUE(bilateralMatches(expected, toHost(dst)))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " d " << diameter << " sigmaColor "
        << sigmaColor << " sigmaSpace " << sigmaSpace << " border " << border;
}

TEST(Imgproc_Accel, bilateralFilter_matches_cpu)
{
    struct Case { int d; double sigmaColor, sigmaSpace; };
    // diameters 3 and 5 take the CPU's loops for 5 and 13 neighbours; -1 derives the radius from sigmaSpace
    const Case cases[] = { { 3, 30, 10 }, { 5, 30, 10 }, { 9, 75, 75 }, { -1, 20, 3 }, { 15, 10, 4 } };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC3 })
        {
            const Mat src = randomImage(Size(321, 241), type);
            for (const Case& c : cases)
                for (int border : borders)
                    expectBilateralMatchesCpu(d, src, c.d, c.sigmaColor, c.sigmaSpace, border);
        }
}

TEST(Imgproc_Accel, bilateralFilter_float_NaN_and_small_images)
{
    for (const accel::Device& d : devices())
    {
        for (int type : { CV_32FC1, CV_32FC3 })
        {
            Mat src = randomImage(Size(97, 61), type);
            const float nan = std::numeric_limits<float>::quiet_NaN();
            src.ptr<float>(30)[40 * src.channels()] = nan;
            src.ptr<float>(0)[0] = nan;
            src.ptr<float>(60)[96 * src.channels() + src.channels() - 1] = nan;
            expectBilateralMatchesCpu(d, src, 7, 40, 5, BORDER_REFLECT_101);
        }
        for (Size sz : { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2) })
            for (int type : { CV_8UC1, CV_32FC3 })
                for (int border : FILTER_BORDERS)
                    expectBilateralMatchesCpu(d, randomImage(sz, type), 5, 30, 10, border);
    }
}

TEST(Imgproc_Accel, bilateralFilter_regions_and_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        const UMat whole = src.upload(d);

        // an isolated region is the whole input; otherwise the CPU reads its parent beyond its edges
        for (int isolated : { (int)BORDER_ISOLATED, 0 })
        {
            UMat dst;
            cv::bilateralFilter(whole(r), dst, 5, 30, 10, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            EXPECT_TRUE(bilateralMatches(bilateralOnCpu(src(r), 5, 30, 10, BORDER_REFLECT_101 | isolated),
                                         toHost(dst))) << d.name() << " isolated " << isolated;
        }

        // a region of the input's own buffer, overlapping it: filtered from a copy of the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::bilateralFilter(shared(r + Point(3, 2)), inside, 5, 30, 10, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone();
        bilateralOnCpu(src(r + Point(3, 2)), 5, 30, 10, BORDER_REFLECT_101 | BORDER_ISOLATED)
            .copyTo(expectedShared(r));
        EXPECT_TRUE(bilateralMatches(expectedShared, toHost(shared))) << d.name() << " overlapping region";

        // the output the input itself: refused by the device as by the CPU
        UMat inPlace = src.upload(d);
        Mat inPlaceOnCpu = src.clone();
        bool cpuThrew = false, deviceThrew = false;
        try { cv::bilateralFilter(inPlaceOnCpu, inPlaceOnCpu, 5, 30, 10); } catch (const cv::Exception&) { cpuThrew = true; }
        try { cv::bilateralFilter(inPlace, inPlace, 5, 30, 10); } catch (const cv::Exception&) { deviceThrew = true; }
        EXPECT_EQ(cpuThrew, deviceThrew) << d.name() << " in place";

        // a radius whose weight table is larger than the shared memory of a block: the CPU runs it
        const Mat small = randomImage(Size(40, 30), CV_8UC1);
        UMat far;
        cv::bilateralFilter(small.upload(d), far, -1, 30, 100);
        EXPECT_EQ(d, accel::getDevice(far));
        EXPECT_FALSE(writtenByDevice(far));
        Mat expected;
        cv::bilateralFilter(small, expected, -1, 30, 100);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(far), NORM_INF)) << d.name() << " large radius";

        // types the CPU does not filter: it reports them
        UMat ushorts = randomImage(Size(40, 30), CV_16UC1).upload(d), out;
        EXPECT_THROW(cv::bilateralFilter(ushorts, out, 5, 30, 10), cv::Exception) << d.name();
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
        UMat input = src.upload(d), inPlace = src.upload(d), boxed, bilateral;
        boxed.createOn(d, src.size(), src.type());
        bilateral.createOn(d, src.size(), src.type());
        ASSERT_TRUE(ops->boxFilter(input, boxed, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101,
                                   d.threadStream())) << d.name();
        ASSERT_TRUE(ops->boxFilter(inPlace, inPlace, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101,
                                   d.threadStream())) << d.name();
        ASSERT_TRUE(ops->bilateralFilter(input, bilateral, 5, 30, 10, BORDER_REFLECT_101, d.threadStream()))
            << d.name();
        accel::synchronize(d);
        Mat boxedOnCpu;
        cv::boxFilter(src, boxedOnCpu, -1, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101);
        EXPECT_EQ(0, cvtest::norm(boxedOnCpu, toHost(boxed), NORM_INF)) << d.name();
        EXPECT_EQ(0, cvtest::norm(boxedOnCpu, toHost(inPlace), NORM_INF)) << d.name();
        EXPECT_TRUE(bilateralMatches(bilateralOnCpu(src, 5, 30, 10, BORDER_REFLECT_101), toHost(bilateral)))
            << d.name();
    }
}

TEST(Imgproc_Accel, tall_images)
{
    // taller than one launch covers without its loop over y: 65535 tiles of 64 rows, 65535 blocks of 8 rows
    for (const accel::Device& d : devices())
    {
        expectBoxMatchesCpu(d, randomImage(Size(3, 65535 * 64 + 13), CV_8UC1), -1, Size(3, 5), Point(-1, -1), true,
                            BORDER_REFLECT_101);
        expectBilateralMatchesCpu(d, randomImage(Size(3, 65535 * 8 + 13), CV_8UC1), 3, 30, 10, BORDER_REFLECT_101);
    }
}

//! filters images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void filterOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            UMat boxed, inPlace = src.upload(d), bilateral;
            cv::boxFilter(src.upload(d), boxed, -1, Size(5, 5));
            cv::boxFilter(inPlace, inPlace, -1, Size(5, 5));
            cv::bilateralFilter(src.upload(d), bilateral, 5, 30, 10);
            Mat boxedOnCpu;
            cv::boxFilter(src, boxedOnCpu, -1, Size(5, 5));
            if (boxError(boxedOnCpu, toHost(boxed), Size(5, 5), true) != 0 ||
                boxError(boxedOnCpu, toHost(inPlace), Size(5, 5), true) != 0 ||
                !bilateralMatches(bilateralOnCpu(src, 5, 30, 10, BORDER_DEFAULT), toHost(bilateral)))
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
            threads.push_back(std::thread(filterOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

}} // namespace
