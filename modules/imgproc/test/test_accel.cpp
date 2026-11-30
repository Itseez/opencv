// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: imgproc functions on the accelerator devices of the build (CUDA, HIP), against the CPU.

#include "test_precomp.hpp"
#include <fstream>
#include "opencv2/core/accel.hpp"
#include "opencv2/core/private/accel_backend.hpp"

#include <atomic>
#include <thread>

namespace opencv_test { namespace {

std::vector<accel::Device> devices()
{
    std::vector<accel::Device> d = accel::Device::enumerate();
    if (d.empty())
        throw SkipTestException("no accelerator device");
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

struct BlurCase { Size ksize; double sigmaX, sigmaY; };

//! gives @p backend its own tuning back when it goes out of scope
struct TuningReset
{
    explicit TuningReset(const String& backend) : backend_(backend) {}
    ~TuningReset() { accel::setTuning(backend_, String()); }
    String backend_;
};

//! the tunings that make GaussianBlur run each of its algorithms
const char* const BLUR_ALGORITHMS[] = { "gaussianBlur:algo=twopass", "gaussianBlur:algo=tiled" };

TEST(Imgproc_Accel, GaussianBlur_matches_cpu)
{
    // 61 taps on CV_32FC4 need more shared memory per tile than CUDA gives by default, so it runs in two passes there
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4 };
    const BlurCase cases[] = { { Size(3, 3), 0, 0 }, { Size(5, 5), 0, 0 }, { Size(7, 3), 1.3, 0.8 },
                               { Size(1, 9), 0, 2 }, { Size(0, 0), 2.5, 0 }, { Size(61, 61), 9, 0 } };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101 };
    for (const accel::Device& d : devices())
        for (const char* algorithm : BLUR_ALGORITHMS)
        {
            TuningReset reset(d.backend());
            accel::setTuning(d.backend(), algorithm);
            for (int type : types)
            {
                const Mat src = randomImage(Size(641, 361), type);
                const UMat u = src.upload(d);
                for (const BlurCase& c : cases)
                    for (int border : borders)
                    {
                        UMat dst;
                        cv::GaussianBlur(u, dst, c.ksize, c.sigmaX, c.sigmaY, border);
                        EXPECT_EQ(d, accel::getDevice(dst));
                        EXPECT_TRUE(writtenByDevice(dst));
                        Mat expected;
                        cv::GaussianBlur(src, expected, c.ksize, c.sigmaX, c.sigmaY, border);
                        EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), blurTolerance(CV_MAT_DEPTH(type)))
                            << d.name() << " " << algorithm << " " << typeToString(type) << " ksize " << c.ksize
                            << " border " << border;
                    }
            }
        }
}

TEST(Imgproc_Accel, GaussianBlur_images_smaller_than_the_kernel)
{
    const Size sizes[] = { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2), Size(2, 5) };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101 };
    for (const accel::Device& d : devices())
      for (const char* algorithm : BLUR_ALGORITHMS)
      {
        TuningReset reset(d.backend());
        accel::setTuning(d.backend(), algorithm);
        for (int type : { CV_8UC1, CV_32FC1 })
            for (Size sz : sizes)
                for (int border : borders)
                {
                    const Mat src = randomImage(sz, type);
                    UMat dst;
                    cv::GaussianBlur(src.upload(d), dst, Size(5, 7), 0, 0, border);
                    EXPECT_TRUE(writtenByDevice(dst));
                    Mat expected;
                    cv::GaussianBlur(src, expected, Size(5, 7), 0, 0, border);
                    EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), blurTolerance(CV_MAT_DEPTH(type)))
                        << d.name() << " " << algorithm << " " << typeToString(type) << " " << sz << " border " << border;
                }
      }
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

TEST(Imgproc_Accel, GaussianBlur_in_place_and_regions)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        Mat expected;

        UMat u = src.upload(d);
        cv::GaussianBlur(u, u, Size(5, 5), 0);
        EXPECT_TRUE(writtenByDevice(u));
        cv::GaussianBlur(src, expected, Size(5, 5), 0);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(u), NORM_INF)) << d.name() << " in place";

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

//! GaussianBlur on @p d, tuned as @p spec says, matches the CPU
void expectBlurMatchesCpu(const accel::Device& d, const String& spec)
{
    // kernel heights that end a patch's loop over its taps in different ways
    const Size ksizes[] = { Size(7, 5), Size(5, 1), Size(3, 9) };
    for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
        for (int cn = 1; cn <= 4; cn++)
        {
            const int type = CV_MAKETYPE(depth, cn);
            const Mat src = randomImage(Size(203, 131), type);
            for (Size ksize : ksizes)
                for (int border : { BORDER_CONSTANT, BORDER_REFLECT_101 })
                {
                    UMat dst;
                    cv::GaussianBlur(src.upload(d), dst, ksize, 1.7, 1.1, border);
                    EXPECT_TRUE(writtenByDevice(dst));
                    Mat expected;
                    cv::GaussianBlur(src, expected, ksize, 1.7, 1.1, border);
                    EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), blurTolerance(depth))
                        << d.name() << " " << spec << " " << typeToString(type) << " ksize " << ksize << " border "
                        << border;
                }
        }
}

//! warpAffine on @p d, tuned as @p spec says, matches the CPU
void expectWarpMatchesCpu(const accel::Device& d, const String& spec)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC3, CV_16UC4, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size size(203, 131);
    const Mat M = getRotationMatrix2D(Point2f(100.f, 65.f), 25., 0.9);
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
                << d.name() << " " << spec << " " << typeToString(type) << " inter " << inter;
        }
}

TEST(Imgproc_Accel, kernels_match_cpu_in_every_tuning)
{
    const char* kernels[] = { "blurRows", "blurCols", "blurTiled", "warpAffine" };
    const char* blocks[] = { "32x8", "7x5", "64x2", "128x1", "16x16" };
    unsigned n = 0;
    for (const accel::Device& d : devices())
        for (const char* kernel : kernels)
        {
            int compiled = 0;
            for (int px : { 1, 2, 4 })
                for (int py : { 1, 2, 4 })
                {
                    const String algorithm = String(kernel) == "blurTiled" ? "gaussianBlur:algo=tiled;"
                                           : String(kernel).compare(0, 4, "blur") == 0 ? "gaussianBlur:algo=twopass;" : "";
                    const String spec = algorithm + kernel + cv::format(":px=%d,py=%d,block=", px, py) + blocks[n % 5] +
                                        cv::format(",loopy=%d", (int)(1 + n % 3));
                    n++;
                    TuningReset reset(d.backend());
                    try
                    {
                        accel::setTuning(d.backend(), spec);
                    }
                    catch (const cv::Exception& e)
                    {
                        ASSERT_EQ(Error::StsBadArg, e.code) << e.what();   // a variant the kernel is not compiled for
                        continue;
                    }
                    compiled++;
                    if (String(kernel) == "warpAffine")
                        expectWarpMatchesCpu(d, spec);
                    else
                        expectBlurMatchesCpu(d, spec);
                }
            EXPECT_GE(compiled, 2) << d.name() << " " << kernel;
        }
}

TEST(Imgproc_Accel, tunings_are_checked)
{
    const char* bad[] = { "blurRows", "blurRows:px", "blurRows:px=0", "blurRows:px=3", "blurRows:pz=1",
                          "blurRows:px=2", "warpAffine:py=4", "blurRows:block=64", "blurRows:block=64x32",
                          "blurRows:block=8x8x0", "blurRows:block=2x2x2x2", "blurRows:loopy=-1", "nosuch:px=1",
                          "blurRows@8UC9:px=1", "blurRows@9U:px=1", "blurRows#99:py=4", "blurRows#x:py=4",
                          "blurRows#-1:py=4", "blurRows@8UC1#:py=4", "blurRows:block=999999999x999999999",
                          "blurRows:block=2147483647x2", "blurRows:loopy=2147483648", "blurRows:loopy=1073741825",
                          "blurRows:loopy=0", "blurRows:px=-1" };
    for (const accel::Device& d : devices())
    {
        for (const char* spec : bad)
            EXPECT_THROW(accel::setTuning(d.backend(), spec), cv::Exception) << d.name() << " " << spec;
        TuningReset reset(d.backend());
        accel::setTuning(d.backend(), " gaussianBlur:algo=twopass ; blurRows:block=64x4 ; blurRows@8UC1:py=4 ;"
                                      " blurCols@CV_32FC1:px=4,loopy=2 ;");
        const Mat src = randomImage(Size(99, 77), CV_8UC1);
        UMat dst;
        cv::GaussianBlur(src.upload(d), dst, Size(5, 5), 0);
        Mat expected;
        cv::GaussianBlur(src, expected, Size(5, 5), 0);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();

        // well formed, but the patch kernels take 2-D blocks only: an error where it is used
        accel::setTuning(d.backend(), "gaussianBlur:algo=twopass;blurRows:block=8x8x2");
        EXPECT_THROW(cv::GaussianBlur(src.upload(d), dst, Size(5, 5), 0), cv::Exception) << d.name();
    }
    EXPECT_THROW(accel::setTuning("nosuch", String()), cv::Exception);
}

TEST(Imgproc_Accel, extreme_and_per_device_tunings_match_cpu)
{
    for (const accel::Device& d : devices())
    {
        TuningReset reset(d.backend());
        const String huge = "blurRows:block=1024x1,loopy=999999999;blurCols:block=1x1024,loopy=999999999;"
                            "warpAffine:block=32x32,loopy=999999999";
        accel::setTuning(d.backend(), huge);
        expectBlurMatchesCpu(d, huge);
        expectWarpMatchesCpu(d, huge);
        const String perDevice = cv::format("blurRows#%d:py=4;blurCols@8UC1#%d:px=4,block=16x16;"
                                            "warpAffine#%d@8UC4:px=2", d.index(), d.index(), d.index());
        accel::setTuning(d.backend(), perDevice);
        expectBlurMatchesCpu(d, perDevice);
        expectWarpMatchesCpu(d, perDevice);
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
            UMat blurred, warped;
            cv::GaussianBlur(src.upload(d), blurred, Size(5, 5), 0);
            cv::warpAffine(src.upload(d), warped, M, src.size());
            Mat blurredOnCpu, warpedOnCpu;
            cv::GaussianBlur(src, blurredOnCpu, Size(5, 5), 0);
            cv::warpAffine(src, warpedOnCpu, M, src.size());
            if (cvtest::norm(blurredOnCpu, toHost(blurred), NORM_INF) > blurTolerance(src.depth()) ||
                warpMismatches(warpedOnCpu, toHost(warped)) > 1e-3)
                (*mismatches)++;
        }
        catch (const cv::Exception&)
        {
            (*mismatches)++;
        }
    }
}

TEST(Imgproc_Accel, concurrent_calls_while_the_tuning_changes)
{
    const char* specs[] = { "blurRows:py=4,block=64x2;blurCols:px=4;warpAffine:px=2,block=16x16", "" };
    for (const accel::Device& d : devices())
    {
        TuningReset reset(d.backend());
        std::atomic<int> mismatches(0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++)
            threads.push_back(std::thread(blurAndWarpOnDevice, d, &mismatches));
        for (int i = 0; i < 40; i++)
            accel::setTuning(d.backend(), specs[i % 2]);
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

//! gives @p backend its default selection policy back when it goes out of scope
struct PolicyReset
{
    explicit PolicyReset(const String& backend) : backend_(backend) {}
    ~PolicyReset() { accel::setSelectionPolicy(backend_, "default"); }
    String backend_;
};

TEST(Imgproc_Accel, selection_policy_choices_are_validated)
{
    // valid entries run; one the kernel refuses (3-D blocks) runs the default, one the build lacks is skipped
    const String table = "blurRows:py=4,block=64x2;blurCols:px=4;warpAffine:px=2,block=16x16;"
                         "blurCols@8UC1:block=8x8x2;blurRows@16UC3:block=4x4x4;warpAffine@8UC4:px=4;"
                         "nosuch:px=1;blurRows:pz=1";
    for (const accel::Device& d : devices())
    {
        PolicyReset reset(d.backend());
        accel::setSelectionPolicy(d.backend(), "table", table);
        expectBlurMatchesCpu(d, table);
        expectWarpMatchesCpu(d, table);
        EXPECT_THROW(accel::setSelectionPolicy(d.backend(), "table", "blurRows"), cv::Exception);
        EXPECT_THROW(accel::setSelectionPolicy(d.backend(), "nosuch"), cv::Exception);
        TuningReset tuning(d.backend());
        accel::setTuning(d.backend(), "blurRows:block=16x16");     // a manual tuning comes first
        expectBlurMatchesCpu(d, "manual tuning over the policy");
    }
}

//! disarms the launch failures injected into @p backend when it goes out of scope
struct InjectionReset
{
    explicit InjectionReset(const String& backend) : backend_(backend) {}
    ~InjectionReset() { accel::injectLaunchFailure(backend_, 0); }
    String backend_;
};

TEST(Imgproc_Accel, heuristic_choices_match_cpu)
{
    // every kernel trusted, so GaussianBlur's algorithm and each launch are the heuristic's; sizes that are not a
    // multiple of any tile, and kernels from 1 tap to wide ones
    const Size sizes[] = { Size(203, 131), Size(640, 17), Size(37, 480) };
    const int types[] = { CV_8UC1, CV_8UC3, CV_16UC1, CV_32FC4 };
    const Size ksizes[] = { Size(3, 3), Size(7, 1), Size(15, 9) };
    for (const accel::Device& d : devices())
    {
        PolicyReset reset(d.backend());
        accel::setSelectionPolicy(d.backend(), "heuristic", "trust=all");
        for (Size sz : sizes)
            for (int type : types)
            {
                const Mat src = randomImage(sz, type);
                const UMat u = src.upload(d);
                for (Size k : ksizes)
                {
                    UMat dst;
                    cv::GaussianBlur(u, dst, k, 0, 0, BORDER_REFLECT_101);
                    EXPECT_TRUE(writtenByDevice(dst));
                    Mat expected;
                    cv::GaussianBlur(src, expected, k, 0, 0, BORDER_REFLECT_101);
                    EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), blurTolerance(CV_MAT_DEPTH(type)))
                        << d.name() << " " << typeToString(type) << " " << sz << " ksize " << k;
                }
                UMat in = u.clone();
                cv::GaussianBlur(in, in, Size(5, 5), 0);     // in place: the tiled pass cannot, two passes run
                Mat expected;
                cv::GaussianBlur(src, expected, Size(5, 5), 0);
                EXPECT_LE(cvtest::norm(expected, toHost(in), NORM_INF), blurTolerance(CV_MAT_DEPTH(type)))
                    << d.name() << " in place " << typeToString(type) << " " << sz;
                const Mat M = getRotationMatrix2D(Point2f(sz.width / 2.f, sz.height / 2.f), 30., 0.9);
                for (int inter : { INTER_NEAREST, INTER_LINEAR })
                {
                    UMat dst;
                    cv::warpAffine(u, dst, M, sz, inter, BORDER_REFLECT);
                    EXPECT_TRUE(writtenByDevice(dst));
                    cv::warpAffine(src, expected, M, sz, inter, BORDER_REFLECT);
                    EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3)
                        << d.name() << " warp " << typeToString(type) << " " << sz << " " << inter;
                }
            }
    }
}

TEST(Imgproc_Accel, heuristic_settings_are_checked_and_its_dump_written)
{
    for (const accel::Device& d : devices())
    {
        PolicyReset reset(d.backend());
        for (const char* bad : { "nosuch=1", "margin=2", "dram=-1", "reuse=2", "trust=some", "margin" })
            EXPECT_THROW(accel::setSelectionPolicy(d.backend(), "heuristic", bad), cv::Exception) << bad;
        const std::string path = cv::tempfile(".tsv");
        accel::setSelectionPolicy(d.backend(), "heuristic", "trust=all,reuse=0,margin=0.05,dram=0.9,dump=" + path);
        const Mat src = randomImage(Size(99, 77), CV_8UC1);
        UMat dst;
        cv::GaussianBlur(src.upload(d), dst, Size(5, 5), 0);
        Mat expected;
        cv::GaussianBlur(src, expected, Size(5, 5), 0);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
        std::ifstream dump(path);
        std::string header, line;
        ASSERT_TRUE((bool)std::getline(dump, header)) << d.name() << " no dump at " << path;
        EXPECT_EQ(0u, header.find("kind\tkernel\t"));
        int plans = 0, launches = 0;
        while (std::getline(dump, line))
        {
            plans += line.compare(0, 5, "plan\t") == 0;
            launches += line.compare(0, 7, "launch\t") == 0;
        }
        EXPECT_EQ(2, plans) << d.name();         // tiled and two passes, priced whole
        EXPECT_GT(launches, 10) << d.name();
        remove(path.c_str());
    }
}

TEST(Imgproc_Accel, failed_launches_are_errors_and_never_run_on_the_cpu)
{
    for (const accel::Device& d : devices())
    {
        InjectionReset reset(d.backend());
        const Mat src = randomImage(Size(64, 48), CV_8UC1);
        Mat blurred, warped;
        cv::GaussianBlur(src, blurred, Size(5, 5), 0);
        const Mat M = getRotationMatrix2D(Point2f(30.f, 20.f), 10., 1.);
        cv::warpAffine(src, warped, M, src.size());
        UMat dst;
        TuningReset tuning(d.backend());
        accel::setTuning(d.backend(), "gaussianBlur:algo=twopass");
        accel::injectLaunchFailure(d.backend(), 2);     // the column pass, once the row pass is queued
        EXPECT_THROW(cv::GaussianBlur(src.upload(d), dst, Size(5, 5), 0), cv::Exception) << d.name();
        accel::injectLaunchFailure(d.backend(), 1);     // the first launch: nothing queued, still an error
        EXPECT_THROW(cv::GaussianBlur(src.upload(d), dst, Size(5, 5), 0), cv::Exception) << d.name();
        accel::injectLaunchFailure(d.backend(), 1);
        EXPECT_THROW(cv::warpAffine(src.upload(d), dst, M, src.size()), cv::Exception) << d.name();
        accel::injectLaunchFailure(d.backend(), 0);
        UMat blurredOnDevice, warpedOnDevice;          // the device runs as before
        cv::GaussianBlur(src.upload(d), blurredOnDevice, Size(5, 5), 0);
        cv::warpAffine(src.upload(d), warpedOnDevice, M, src.size());
        EXPECT_TRUE(writtenByDevice(blurredOnDevice));
        EXPECT_EQ(0, cvtest::norm(blurred, toHost(blurredOnDevice), NORM_INF)) << d.name();
        EXPECT_LE(warpMismatches(warped, toHost(warpedOnDevice)), 1e-3) << d.name();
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
