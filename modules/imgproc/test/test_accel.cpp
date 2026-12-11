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

//! 8U and 16U are bit-exact; the floating-point ones round differently
double blurTolerance(int depth)
{
    return depth == CV_8U || depth == CV_16U ? 0 : depth == CV_16S ? 1 : 1e-3;
}

/* GaussianBlur of @p src on @p d matches the CPU's, out of place, which runs in one pass of tiles where a tile fits,
   and in place, which runs in two passes */
void expectBlurMatchesCpu(const accel::Device& d, const Mat& src, Size ksize, double sigmaX, double sigmaY, int border)
{
    Mat expected;
    cv::GaussianBlur(src, expected, ksize, sigmaX, sigmaY, border);
    const double tolerance = blurTolerance(src.depth());
    UMat u = src.upload(d), dst;
    cv::GaussianBlur(u, dst, ksize, sigmaX, sigmaY, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), tolerance)
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " border " << border;
    cv::GaussianBlur(u, u, ksize, sigmaX, sigmaY, border);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_LE(cvtest::norm(expected, toHost(u), NORM_INF), tolerance)
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " border " << border
        << " in place";
}

struct BlurCase { Size ksize; double sigmaX, sigmaY; };

const int BLUR_BORDERS[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101 };

TEST(Imgproc_Accel, GaussianBlur_matches_cpu)
{
    // 61 taps on CV_32FC4: the largest tile, 62 KB of shared memory
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4 };
    const BlurCase cases[] = { { Size(3, 3), 0, 0 }, { Size(5, 5), 0, 0 }, { Size(7, 7), 1.6, 0 },
                               { Size(7, 3), 1.3, 0.8 }, { Size(1, 9), 0, 2 }, { Size(0, 0), 2.5, 0 },
                               { Size(61, 61), 9, 0 } };
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(Size(641, 361), type);
            for (const BlurCase& c : cases)
                for (int border : BLUR_BORDERS)
                    expectBlurMatchesCpu(d, src, c.ksize, c.sigmaX, c.sigmaY, border);
        }
}

TEST(Imgproc_Accel, GaussianBlur_every_type_and_kernel_height)
{
    // kernel heights that end a patch's loop over its taps in different ways
    const Size ksizes[] = { Size(7, 5), Size(5, 1), Size(3, 9) };
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (Size ksize : ksizes)
                    for (int border : { BORDER_CONSTANT, BORDER_REFLECT_101 })
                        expectBlurMatchesCpu(d, src, ksize, 1.7, 1.1, border);
            }
}

TEST(Imgproc_Accel, GaussianBlur_8UC1_rows_aligned_to_4_bytes)
{
    // 3, 5 and 7 taps on such rows run four bytes per thread; 637 columns end inside a word, and sigma 0.1 makes a
    // center tap of 256, too wide for a byte, so blurTiled runs that one
    const BlurCase cases[] = { { Size(3, 3), 0, 0 }, { Size(5, 5), 1.1, 0 }, { Size(7, 7), 1.6, 0 },
                               { Size(3, 3), 0.1, 0 } };
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(640, 361), CV_8UC1);
        const UMat u = src.upload(d);
        for (int cols : { 640, 637 })
        {
            const Rect r(0, 0, cols, src.rows);
            for (const BlurCase& c : cases)
                for (int border : BLUR_BORDERS)
                {
                    UMat canvas = Mat(src.size(), CV_8UC1, Scalar::all(7)).upload(d), out = canvas(r);
                    cv::GaussianBlur(u(r), out, c.ksize, c.sigmaX, c.sigmaY, border | BORDER_ISOLATED);
                    EXPECT_TRUE(writtenByDevice(canvas));
                    Mat expected(src.size(), CV_8UC1, Scalar::all(7));
                    cv::GaussianBlur(src(r), expected(r), c.ksize, c.sigmaX, c.sigmaY, border | BORDER_ISOLATED);
                    EXPECT_EQ(0, cvtest::norm(expected, toHost(canvas), NORM_INF))
                        << d.name() << " cols " << cols << " ksize " << c.ksize << " sigma " << c.sigmaX << " border "
                        << border;
                }
        }
    }
}

TEST(Imgproc_Accel, GaussianBlur_images_smaller_than_the_kernel)
{
    const Size sizes[] = { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2), Size(2, 5) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_32FC1 })
            for (Size sz : sizes)
                for (int border : BLUR_BORDERS)
                    expectBlurMatchesCpu(d, randomImage(sz, type), Size(5, 7), 0, 0, border);
}

TEST(Imgproc_Accel, GaussianBlur_long_kernels_run_on_the_cpu)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(160, 120), CV_32FC1);
        UMat dst;
        cv::GaussianBlur(src.upload(d), dst, Size(0, 0), 12);    // 97 taps, more than the kernels take
        EXPECT_EQ(d, accel::getDevice(dst));
        EXPECT_FALSE(writtenByDevice(dst));
        Mat expected;
        cv::GaussianBlur(src, expected, Size(0, 0), 12);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
    }
}

TEST(Imgproc_Accel, GaussianBlur_regions)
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
            cv::GaussianBlur(whole(r), dst, Size(7, 7), 0, 0, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            cv::GaussianBlur(src(r), expected, Size(7, 7), 0, 0, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name() << " isolated " << isolated;
        }

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(r);
        cv::GaussianBlur(whole(r), out, Size(7, 7), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        cv::GaussianBlur(src(r), expectedCanvas(r), Size(7, 7), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_EQ(0, cvtest::norm(expectedCanvas, toHost(canvas), NORM_INF)) << d.name() << " into a region";

        // a region of the input's own buffer: two passes, which let the output overlap the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::GaussianBlur(shared(r + Point(3, 2)), inside, Size(5, 5), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone(), shifted;
        cv::GaussianBlur(src(r + Point(3, 2)), shifted, Size(5, 5), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        shifted.copyTo(expectedShared(r));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";
    }
}

/* The GPU computes coordinates as the CPU's SIMD body does, but the CPU's scalar tail, IPP and
   compilers that fuse y*M1 + M2 round them differently: a coordinate one ulp away moves a linear
   result a little and may flip a nearest one. */
double warpMismatches(const Mat& expected, const Mat& actual)
{
    const int depth = expected.depth();
    Mat diff;
    absdiff(expected, actual, diff);
    diff = diff.reshape(1);
    return (double)countNonZero(diff > (depth == CV_8U ? 1 : depth == CV_16U ? 8 : 0.05)) / diff.total();
}

TEST(Imgproc_Accel, warpAffine_matches_cpu)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC4, CV_32FC1, CV_32FC3 };
    const int inters[] = { INTER_NEAREST, INTER_LINEAR, INTER_AREA };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 };
    const Size ssize(641, 481), dsize(500, 401);
    Mat M = getRotationMatrix2D(Point2f(320.f, 240.f), 33., 0.83);
    M.at<double>(0, 2) += 41.5;
    M.at<double>(1, 2) -= 23.25;
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(ssize, type);
            const UMat u = src.upload(d);
            for (int inter : inters)
                for (int border : borders)
                    for (int inverse : { 0, (int)WARP_INVERSE_MAP })
                    {
                        const Scalar bval(10, 50, 100, 200);
                        UMat dst;
                        cv::warpAffine(u, dst, M, dsize, inter | inverse, border, bval);
                        EXPECT_EQ(d, accel::getDevice(dst));
                        EXPECT_TRUE(writtenByDevice(dst));
                        Mat expected, actual = toHost(dst);
                        cv::warpAffine(src, expected, M, dsize, inter | inverse, border, bval);
                        EXPECT_LE(warpMismatches(expected, actual), 1e-3)
                            << d.name() << " " << typeToString(type) << " inter " << inter << " border " << border
                            << " inverse " << inverse;
                    }
        }
}

TEST(Imgproc_Accel, warpAffine_every_type)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC3, CV_16UC4, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size size(203, 131);
    const Mat M = getRotationMatrix2D(Point2f(100.f, 65.f), 25., 0.9);
    for (const accel::Device& d : devices())
        for (int type : types)
            for (int inter : { INTER_NEAREST, INTER_LINEAR })
            {
                const Mat src = randomImage(size, type);
                UMat dst;
                cv::warpAffine(src.upload(d), dst, M, size, inter, BORDER_REFLECT);
                EXPECT_TRUE(writtenByDevice(dst));
                Mat expected;
                cv::warpAffine(src, expected, M, size, inter, BORDER_REFLECT);
                EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3)
                    << d.name() << " " << typeToString(type) << " inter " << inter;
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
        const Mat src = randomImage(Size(97, 129), CV_8UC4);
        const Mat kx = getGaussianKernel(5, 0, CV_64F), ky = getGaussianKernel(3, 0, CV_64F);
        const Mat M = getRotationMatrix2D(Point2f(48.f, 64.f), 30., 0.9);
        UMat input = src.upload(d), inPlace = src.upload(d), blurred, warped;
        blurred.createOn(d, src.size(), src.type());
        warped.createOn(d, src.size(), src.type());
        ASSERT_TRUE(ops->gaussianBlur(input, blurred, kx, ky, BORDER_REFLECT_101, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->gaussianBlur(inPlace, inPlace, kx, ky, BORDER_REFLECT_101, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->warpAffine(input, warped, M, INTER_LINEAR, BORDER_CONSTANT, Scalar(), d.threadStream()))
            << d.name();
        accel::synchronize(d);
        Mat blurredOnCpu, warpedOnCpu;
        cv::GaussianBlur(src, blurredOnCpu, Size(5, 3), 0, 0, BORDER_REFLECT_101);
        cv::warpAffine(src, warpedOnCpu, M, src.size(), INTER_LINEAR, BORDER_CONSTANT);
        EXPECT_EQ(0, cvtest::norm(blurredOnCpu, toHost(blurred), NORM_INF)) << d.name();
        EXPECT_EQ(0, cvtest::norm(blurredOnCpu, toHost(inPlace), NORM_INF)) << d.name();
        EXPECT_LE(warpMismatches(warpedOnCpu, toHost(warped)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, tall_images)
{
    // taller than one launch covers without its loop over y: 65535 tiles of 64 rows, 65535 blocks of 8 rows
    for (const accel::Device& d : devices())
    {
        expectBlurMatchesCpu(d, randomImage(Size(3, 65535 * 64 + 13), CV_8UC1), Size(3, 5), 0, 0, BORDER_REFLECT_101);
        const Mat src = randomImage(Size(3, 65535 * 8 + 13), CV_8UC1);
        const double shift[] = { 1, 0, 0.25, 0, 1, -0.5 };
        const Mat M(2, 3, CV_64F, (void*)shift);
        UMat dst;
        cv::warpAffine(src.upload(d), dst, M, src.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_TRUE(writtenByDevice(dst));
        Mat expected;
        cv::warpAffine(src, expected, M, src.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3) << d.name();
    }
}

//! blurs and warps images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void blurAndWarpOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    const Mat M = getRotationMatrix2D(Point2f(60.f, 50.f), 15., 0.95);
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            UMat blurred, warped, inPlace = src.upload(d);
            cv::GaussianBlur(src.upload(d), blurred, Size(5, 5), 0);
            cv::GaussianBlur(inPlace, inPlace, Size(5, 5), 0);
            cv::warpAffine(src.upload(d), warped, M, src.size());
            Mat blurredOnCpu, warpedOnCpu;
            cv::GaussianBlur(src, blurredOnCpu, Size(5, 5), 0);
            cv::warpAffine(src, warpedOnCpu, M, src.size());
            if (cvtest::norm(blurredOnCpu, toHost(blurred), NORM_INF) > blurTolerance(src.depth()) ||
                cvtest::norm(blurredOnCpu, toHost(inPlace), NORM_INF) > blurTolerance(src.depth()) ||
                warpMismatches(warpedOnCpu, toHost(warped)) > 1e-3)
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
            threads.push_back(std::thread(blurAndWarpOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

TEST(Imgproc_Accel, warpAffine_in_place_to_a_new_size)
{
    const Mat M = getRotationMatrix2D(Point2f(100.f, 80.f), -20., 1.1);
    const Size dsize(120, 90);
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(200, 160), CV_8UC3);
        Mat expected;
        cv::warpAffine(src, expected, M, dsize);
        UMat u = src.upload(d);
        cv::warpAffine(u, u, M, dsize);
        EXPECT_EQ(d, accel::getDevice(u));
        EXPECT_TRUE(writtenByDevice(u));
        EXPECT_LE(warpMismatches(expected, toHost(u)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, warpAffine_in_place_region_and_fallbacks)
{
    const Mat M = getRotationMatrix2D(Point2f(100.f, 80.f), -20., 1.1);
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(200, 160), CV_8UC3);
        Mat expected;
        cv::warpAffine(src, expected, M, src.size());

        UMat u = src.upload(d);
        cv::warpAffine(u, u, M, u.size());
        EXPECT_TRUE(writtenByDevice(u));
        EXPECT_LE(warpMismatches(expected, toHost(u)), 1e-3) << d.name() << " in place";

        // a region of an output on the device is written there
        UMat big = Mat(Mat::zeros(300, 400, CV_8UC3)).upload(d);
        cv::warpAffine(src.upload(d), big(Rect(50, 70, 200, 160)), M, src.size());
        Mat bigExpected = Mat::zeros(300, 400, CV_8UC3);
        expected.copyTo(bigExpected(Rect(50, 70, 200, 160)));
        EXPECT_LE(warpMismatches(bigExpected, toHost(big)), 1e-3) << d.name() << " region";

        // no kernel for cubic interpolation: the CPU runs it, the output is still on the device
        UMat cubic;
        cv::warpAffine(src.upload(d), cubic, M, src.size(), INTER_CUBIC);
        EXPECT_EQ(d, accel::getDevice(cubic));
        EXPECT_FALSE(writtenByDevice(cubic));
        cv::warpAffine(src, expected, M, src.size(), INTER_CUBIC);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(cubic), NORM_INF)) << d.name() << " cubic";

        // BORDER_TRANSPARENT keeps what the output held, wherever it is
        Mat keep(src.size(), CV_8UC3, Scalar(1, 2, 3));
        UMat transparent;
        keep.copyTo(transparent);
        cv::warpAffine(src.upload(d), transparent, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        cv::warpAffine(src, keep, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        EXPECT_EQ(0, cvtest::norm(keep, toHost(transparent), NORM_INF)) << d.name() << " transparent";
    }
}

}} // namespace
