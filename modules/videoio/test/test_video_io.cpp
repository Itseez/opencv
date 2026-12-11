// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <set>
#include <thread>
#include "opencv2/core/utils/filesystem.hpp"

namespace opencv_test
{

class Videoio_Test_Base
{
protected:
    string ext;
    string video_file;
    VideoCaptureAPIs apiPref;
protected:
    Videoio_Test_Base() {}
    virtual ~Videoio_Test_Base() {}
    virtual void writeVideo() {}
    virtual void checkFrameContent(Mat &, int) {}
    virtual void checkFrameCount(int &) {}
    void checkFrameRead(int idx, VideoCapture & cap)
    {
        //int frameID = (int)cap.get(CAP_PROP_POS_FRAMES);
        Mat img;
        ASSERT_NO_THROW(cap >> img);
        //std::cout << "idx=" << idx << " img=" << img.size() << " frameID=" << frameID << std::endl;
        ASSERT_FALSE(img.empty()) << "idx=" << idx;
        checkFrameContent(img, idx);
    }
    void checkFrameSeek(int idx, VideoCapture & cap)
    {
        bool canSeek = false;
        ASSERT_NO_THROW(canSeek = cap.set(CAP_PROP_POS_FRAMES, idx));
        if (!canSeek)
        {
            std::cout << "Seek to frame '" << idx << "' is not supported. SKIP." << std::endl;
            return;
        }
        EXPECT_EQ(idx, (int)cap.get(CAP_PROP_POS_FRAMES));
        checkFrameRead(idx, cap);
    }
public:
    void doTest()
    {
        if (!videoio_registry::hasBackend(apiPref))
            throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));
        if (cvtest::skipUnstableTests && apiPref == CAP_MSMF && (ext == "h264" || ext == "h265" || ext == "mpg"))
            throw SkipTestException("Unstable MSMF test");
#ifdef __linux__
        if (cvtest::skipUnstableTests && apiPref == CAP_GSTREAMER &&
            (ext == "avi" || ext == "mkv") &&
            (video_file.find("MPEG") != std::string::npos))
        {
            throw SkipTestException("Unstable GSTREAMER test");
        }
#endif
        writeVideo();
        VideoCapture cap;
        ASSERT_NO_THROW(cap.open(video_file, apiPref));
        if (!cap.isOpened())
        {
            std::cout << "SKIP test: backend " << apiPref << " can't open the video: " << video_file << std::endl;
            return;
        }

        EXPECT_EQ(static_cast<double>(CAP_PROP_UNKNOWN), cap.get(CV__CAP_PROP_LATEST));

        int n_frames = -1;
        EXPECT_NO_THROW(n_frames = (int)cap.get(CAP_PROP_FRAME_COUNT));
        if (n_frames > 0)
        {
            ASSERT_GT(n_frames, 0);
            checkFrameCount(n_frames);
        }
        else
        {
            std::cout << "CAP_PROP_FRAME_COUNT is not supported by backend. Assume 50 frames." << std::endl;
            n_frames = 50;
        }
        // GStreamer can't read frame count of big_buck_bunny.wmv
        if (apiPref == CAP_GSTREAMER && ext == "wmv")
        {
            n_frames = 125;
        }

        {
            SCOPED_TRACE("consecutive read");
            if (apiPref == CAP_GSTREAMER)
            {
                // This workaround is for GStreamer 1.3.1.1 and older.
                // Old Gstreamer has a bug which handles the total duration 1 frame shorter
                // Old Gstreamer are used in Ubuntu 14.04, so the following code could be removed after it's EOL
                n_frames--;
            }
            for (int k = 0; k < n_frames; ++k)
            {
                checkFrameRead(k, cap);
                if (::testing::Test::HasFailure() && k % 10 == 0)
                    break;
            }
        }
        bool canSeek = false;
        EXPECT_NO_THROW(canSeek = cap.set(CAP_PROP_POS_FRAMES, 0));
        if (!canSeek)
        {
            std::cout << "Seek to frame '0' is not supported. SKIP all 'seek' tests." << std::endl;
            return;
        }

        if (ext != "wmv" && ext != "h264" && ext != "h265")
        {
            SCOPED_TRACE("progressive seek");
            bool res = false;
            EXPECT_NO_THROW(res = cap.set(CAP_PROP_POS_FRAMES, 0));
            ASSERT_TRUE(res);
            for (int k = 0; k < n_frames; k += 20)
            {
                checkFrameSeek(k, cap);
                if (::testing::Test::HasFailure() && k % 10 == 0)
                    break;
            }
        }

        if (ext != "mpg" && ext != "wmv" && ext != "h264" && ext != "h265")
        {
            SCOPED_TRACE("random seek");
            bool res = false;
            EXPECT_NO_THROW(res = cap.set(CAP_PROP_POS_FRAMES, 0));
            ASSERT_TRUE(res);
            for (int k = 0; k < 10; ++k)
            {
                checkFrameSeek(cvtest::TS::ptr()->get_rng().uniform(0, n_frames), cap);
                if (::testing::Test::HasFailure() && k % 10 == 0)
                    break;
            }
        }
    }
};

//==================================================================================================
typedef tuple<string, VideoCaptureAPIs> Backend_Type_Params;

class videoio_bunny : public Videoio_Test_Base, public testing::TestWithParam<Backend_Type_Params>
{
    BunnyParameters bunny_param;
public:
    videoio_bunny()
    {
        ext = get<0>(GetParam());
        apiPref = get<1>(GetParam());
        video_file = BunnyParameters::getFilename(String(".") + ext);
    }
    void doFrameCountTest()
    {
        if (!videoio_registry::hasBackend(apiPref))
            throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));
        if (cvtest::skipUnstableTests && apiPref == CAP_MSMF && (ext == "h264" || ext == "h265" || ext == "mpg"))
            throw SkipTestException("Unstable MSMF test");
        VideoCapture cap;
        EXPECT_NO_THROW(cap.open(video_file, apiPref));
        if (!cap.isOpened())
        {
            std::cout << "SKIP test: backend " << apiPref << " can't open the video: " << video_file << std::endl;
            return;
        }

        Size actual;
        EXPECT_NO_THROW(actual = Size((int)cap.get(CAP_PROP_FRAME_WIDTH),
                                      (int)cap.get(CAP_PROP_FRAME_HEIGHT)));
        EXPECT_EQ(bunny_param.getWidth(), actual.width);
        EXPECT_EQ(bunny_param.getHeight(), actual.height);

        double fps_prop = 0;
        EXPECT_NO_THROW(fps_prop = cap.get(CAP_PROP_FPS));
        if (fps_prop > 0)
            EXPECT_NEAR(fps_prop, bunny_param.getFps(), 1);
        else
            std::cout << "FPS is not available. SKIP check." << std::endl;

        int count_prop = 0;
        EXPECT_NO_THROW(count_prop = (int)cap.get(CAP_PROP_FRAME_COUNT));
        // mpg file reports 5.08 sec * 24 fps => property returns 122 frames
        // but actual number of frames returned is 125
        if (ext != "mpg" && !(apiPref == CAP_GSTREAMER && ext == "wmv"))
        {
            if (count_prop > 0)
            {
                EXPECT_EQ(bunny_param.getCount(), count_prop);
            }
        }

        int count_actual = 0;
        while (cap.isOpened())
        {
            Mat frame;
            EXPECT_NO_THROW(cap >> frame);
            if (frame.empty())
                break;
            EXPECT_EQ(bunny_param.getWidth(), frame.cols);
            EXPECT_EQ(bunny_param.getHeight(), frame.rows);
            count_actual += 1;
            if (::testing::Test::HasFailure() && count_actual % 10 == 0)
                break;
        }
        if (count_prop > 0)
        {
            EXPECT_NEAR(bunny_param.getCount(), count_actual, 1);
        }
        else
            std::cout << "Frames counter is not available. Actual frames: " << count_actual << ". SKIP check." << std::endl;
    }

    void doTimestampTest()
    {
        if (!isBackendAvailable(apiPref, cv::videoio_registry::getStreamBackends()))
            throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

        if (((apiPref == CAP_GSTREAMER) && (ext == "avi")))
            throw SkipTestException(cv::String("Backend ") +  cv::videoio_registry::getBackendName(apiPref) +
                    cv::String(" does not support CAP_PROP_POS_MSEC option"));

        if (((apiPref == CAP_FFMPEG || apiPref == CAP_GSTREAMER) && ((ext == "h264") || (ext == "h265"))))
            throw SkipTestException(cv::String("Backend ") +  cv::videoio_registry::getBackendName(apiPref) +
                    cv::String(" does not support CAP_PROP_POS_MSEC option"));

        if (cvtest::skipUnstableTests && apiPref == CAP_MSMF && (ext == "h264" || ext == "h265" || ext == "mpg"))
            throw SkipTestException("Unstable MSMF test");

        VideoCapture cap;
        EXPECT_NO_THROW(cap.open(video_file, apiPref));
        if (!cap.isOpened())
            throw SkipTestException(cv::String("Backend ") +  cv::videoio_registry::getBackendName(apiPref) +
                    cv::String(" can't open the video: ")  + video_file);

        int frame_count = (int)cap.get(CAP_PROP_FRAME_COUNT);

        // HACK: Video consists of 125 frames, but cv::VideoCapture with FFmpeg reports only 122 frames for mpg video.
        // mpg file reports 5.08 sec * 24 fps => property returns 122 frames,but actual number of frames returned is 125
        // HACK: CAP_PROP_FRAME_COUNT is not supported for vmw + MSMF. Just force check for all 125 frames
        if (ext == "mpg")
            EXPECT_GE(frame_count, 114);
        else if ((ext == "wmv") && (apiPref == CAP_MSMF || apiPref == CAP_GSTREAMER))
            frame_count = 125;
        else
            EXPECT_EQ(frame_count, 125);
        Mat img;

        // HACK: FFmpeg reports picture_pts = AV_NOPTS_VALUE_ for the last frame for AVI container by some reason
        if ((ext == "avi") && (apiPref == CAP_FFMPEG))
            frame_count--;

        for (int i = 0; i < frame_count; i++)
        {
            double timestamp = 0;
            ASSERT_NO_THROW(cap >> img);
            EXPECT_NO_THROW(timestamp = cap.get(CAP_PROP_POS_MSEC));
            if (cvtest::debugLevel > 0)
                std::cout << "i = " << i << ": timestamp = " << timestamp << std::endl;
            const double frame_period = 1000.f/bunny_param.getFps();
            // big_buck_bunny.mpg starts at 0.500 msec
            if ((ext == "mpg") && (apiPref == CAP_GSTREAMER))
                timestamp -= 500.0;
            // NOTE: eps == frame_period, because videoCapture returns frame beginning timestamp or frame end
            // timestamp depending on codec and back-end. So the first frame has timestamp 0 or frame_period.
            EXPECT_NEAR(timestamp, i*frame_period, frame_period) << "i=" << i;
        }
    }
};

//==================================================================================================

struct Ext_Fourcc_PSNR
{
    const char* ext;
    const char* fourcc;
    float PSNR;
    VideoCaptureAPIs api;
};
typedef tuple<Size, Ext_Fourcc_PSNR> Size_Ext_Fourcc_PSNR;

class videoio_synthetic : public Videoio_Test_Base, public testing::TestWithParam<Size_Ext_Fourcc_PSNR>
{
    Size frame_size;
    int fourcc;
    float PSNR_GT;
    int frame_count;
    double fps;
public:
    videoio_synthetic()
    {
        frame_size = get<0>(GetParam());
        const Ext_Fourcc_PSNR p = get<1>(GetParam());
        ext = p.ext;
        fourcc = fourccFromString(p.fourcc);
        PSNR_GT = p.PSNR;
        video_file = cv::tempfile((fourccToString(fourcc) + "." + ext).c_str());
        frame_count = 100;
        fps = 25.;
        apiPref = p.api;
    }
    void TearDown()
    {
        remove(video_file.c_str());
    }
    virtual void writeVideo()
    {
        Mat img(frame_size, CV_8UC3);
        VideoWriter writer;
        EXPECT_NO_THROW(writer.open(video_file, apiPref, fourcc, fps, frame_size, true));
        ASSERT_TRUE(writer.isOpened());
        for(int i = 0; i < frame_count; ++i )
        {
            generateFrame(i, frame_count, img);
            EXPECT_NO_THROW(writer << img);
            if (::testing::Test::HasFailure() && i % 10 == 0)
                break;
        }
        EXPECT_NO_THROW(writer.release());
    }
    virtual void checkFrameContent(Mat & img, int idx)
    {
        Mat imgGT(frame_size, CV_8UC3);
        generateFrame(idx, frame_count, imgGT);
        double psnr = cvtest::PSNR(img, imgGT);
        ASSERT_GT(psnr, PSNR_GT) << "frame " << idx;
    }
    virtual void checkFrameCount(int &actual)
    {
        Range expected_frame_count = Range(frame_count, frame_count);

        // Hack! Newer FFmpeg versions in this combination produce a file
        // whose reported duration is one frame longer than needed, and so
        // the calculated frame count is also off by one. Ideally, we'd want
        // to fix both writing (to produce the correct duration) and reading
        // (to correctly report frame count for such files), but I don't know
        // how to do either, so this is a workaround for now.
        if (fourcc == VideoWriter::fourcc('M', 'P', 'E', 'G') && ext == "mkv")
            expected_frame_count.end += 1;

        // Workaround for some gstreamer pipelines
        if (apiPref == CAP_GSTREAMER)
        {
            expected_frame_count.start -= 1;
            expected_frame_count.end += 1;
        }

        ASSERT_LE(expected_frame_count.start, actual);
        ASSERT_GE(expected_frame_count.end, actual);

        actual = expected_frame_count.start; // adjust actual frame boundary to possible minimum
    }
};

//==================================================================================================

static const VideoCaptureAPIs backend_params[] = {
#ifdef HAVE_AVFOUNDATION
   CAP_AVFOUNDATION,
#endif

#ifdef _WIN32
    CAP_MSMF,
#endif

    CAP_GSTREAMER,
    CAP_FFMPEG,

#ifdef HAVE_XINE
    CAP_XINE,
#endif

    CAP_OPENCV_MJPEG
    // CAP_INTEL_MFX
};

static const string bunny_params[] = {
    string("wmv"),
    string("mov"),
    string("mp4"),
    string("mpg"),
    string("avi"),
    string("h264"),
    string("h265"),
    string("mjpg.avi")
};

TEST_P(videoio_bunny, read_position) { doTest(); }

TEST_P(videoio_bunny, frame_count) { doFrameCountTest(); }

TEST_P(videoio_bunny, frame_timestamp) { doTimestampTest(); }

inline static std::string videoio_bunny_name_printer(const testing::TestParamInfo<videoio_bunny::ParamType>& info)
{
    std::ostringstream os;
    os << extToStringSafe(get<0>(info.param)) << "_"
        << getBackendNameSafe(get<1>(info.param));
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, videoio_bunny,
                          testing::Combine(
                              testing::ValuesIn(bunny_params),
                              testing::ValuesIn(backend_params)),
                          videoio_bunny_name_printer);



inline static std::ostream &operator<<(std::ostream &out, const Ext_Fourcc_PSNR &p)
{
    out << "FOURCC(" << p.fourcc << "), ." << p.ext << ", " << p.api << ", " << p.PSNR << "dB"; return out;
}

static Ext_Fourcc_PSNR synthetic_params[] = {

#ifdef _WIN32
#if !defined(_M_ARM)
    {"wmv", "WMV1", 30.f, CAP_MSMF},
    {"wmv", "WMV2", 30.f, CAP_MSMF},
#endif
    {"wmv", "WMV3", 30.f, CAP_MSMF},
    {"wmv", "WVC1", 30.f, CAP_MSMF},
    {"mov", "H264", 30.f, CAP_MSMF},
 // {"mov", "HEVC", 30.f, CAP_MSMF},  // excluded due to CI issue: https://github.com/opencv/opencv/pull/23172
#endif

#ifdef HAVE_AVFOUNDATION
   {"mov", "H264", 30.f, CAP_AVFOUNDATION},
   {"mov", "MJPG", 30.f, CAP_AVFOUNDATION},
   {"mp4", "H264", 30.f, CAP_AVFOUNDATION},
   {"mp4", "MJPG", 30.f, CAP_AVFOUNDATION},
   {"m4v", "H264", 30.f, CAP_AVFOUNDATION},
   {"m4v", "MJPG", 30.f, CAP_AVFOUNDATION},
#endif

    {"avi", "XVID", 30.f, CAP_FFMPEG},
    {"avi", "MPEG", 30.f, CAP_FFMPEG},
    {"avi", "IYUV", 30.f, CAP_FFMPEG},
    {"avi", "MJPG", 30.f, CAP_FFMPEG},

    {"mkv", "XVID", 30.f, CAP_FFMPEG},
    {"mkv", "MPEG", 30.f, CAP_FFMPEG},
    {"mkv", "MJPG", 30.f, CAP_FFMPEG},
    {"avi", "FFV1", 30.f, CAP_FFMPEG},
    {"mkv", "FFV1", 30.f, CAP_FFMPEG},

    {"avi", "MPEG", 28.f, CAP_GSTREAMER},
    {"avi", "MJPG", 30.f, CAP_GSTREAMER},
    {"avi", "H264", 30.f, CAP_GSTREAMER},

    {"mkv", "MPEG", 28.f, CAP_GSTREAMER},
    {"mkv", "MJPG", 30.f, CAP_GSTREAMER},
    {"mkv", "H264", 30.f, CAP_GSTREAMER},

    {"avi", "MJPG", 30.f, CAP_OPENCV_MJPEG},
};


Size all_sizes[] = {
    Size(640, 480),
    Size(656, 496)  // row step 1968 is not a multiple of 32: exercises the aligned-copy path in the FFmpeg writer
};

TEST_P(videoio_synthetic, write_read_position) { doTest(); }

inline static std::string videoio_synthetic_name_printer(const testing::TestParamInfo<videoio_synthetic::ParamType>& info)
{
    std::ostringstream os;
    const Size sz = get<0>(info.param);
    const Ext_Fourcc_PSNR & param = get<1>(info.param);
    os << sz.height << "p" << "_"
        << param.ext << "_"
        << param.fourcc << "_"
        << getBackendNameSafe(param.api);
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, videoio_synthetic,
                        testing::Combine(
                            testing::ValuesIn(all_sizes),
                            testing::ValuesIn(synthetic_params)),
                        videoio_synthetic_name_printer);

struct Ext_Fourcc_API
{
    const char* ext;
    const char* fourcc;
    VideoCaptureAPIs api;
};

inline static std::ostream &operator<<(std::ostream &out, const Ext_Fourcc_API &p)
{
    out << "(FOURCC(" << p.fourcc << "), \"" << p.ext << "\", " << p.api << ")"; return out;
}


class Videoio_Writer : public Videoio_Test_Base, public testing::TestWithParam<Ext_Fourcc_API>
{
protected:
    Size frame_size;
    int fourcc;
    double fps;
public:
    Videoio_Writer()
    {
        frame_size = Size(640, 480);
        const Ext_Fourcc_API p = GetParam();
        ext = p.ext;
        fourcc = fourccFromString(p.fourcc);
        if (ext.size() == 3)
            video_file = cv::tempfile((fourccToString(fourcc) + "." + ext).c_str());
        else
            video_file = ext;
        fps = 25.;
        apiPref = p.api;
    }
    void SetUp()
    {
    }
    void TearDown()
    {
        if (ext.size() == 3)
            (void)remove(video_file.c_str());
    }
};

TEST_P(Videoio_Writer, write_nothing)
{
    if (!cv::videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    VideoWriter writer;
    EXPECT_NO_THROW(writer.open(video_file, apiPref, fourcc, fps, frame_size, true));
    ASSERT_TRUE(writer.isOpened());

    EXPECT_EQ(static_cast<double>(cv::VIDEOWRITER_PROP_UNKNOWN), writer.get(CV__CAP_PROP_LATEST));

#if 0  // no frames
    cv::Mat m(frame_size, CV_8UC3, Scalar::all(127));
    writer << m;
#endif
    EXPECT_NO_THROW(writer.release());
}

static vector<Ext_Fourcc_API> generate_Ext_Fourcc_API()
{
    const size_t N = sizeof(synthetic_params)/sizeof(synthetic_params[0]);
    vector<Ext_Fourcc_API> result; result.reserve(N);
    for (size_t i = 0; i < N; i++)
    {
        const Ext_Fourcc_PSNR& src = synthetic_params[i];
        Ext_Fourcc_API e = { src.ext, src.fourcc, src.api };
        result.push_back(e);
    }

    {
        Ext_Fourcc_API e = { "appsrc ! videoconvert ! video/x-raw, format=(string)NV12 ! filesink location=test.nv12", "\0\0\0\0", CAP_GSTREAMER };
        result.push_back(e);
    }
    {
        Ext_Fourcc_API e = { "appsrc ! videoconvert ! video/x-raw, format=(string)I420 ! matroskamux ! filesink location=test.mkv", "\0\0\0\0", CAP_GSTREAMER };
        result.push_back(e);
    }
    return result;
}

inline static std::string Videoio_Writer_name_printer(const testing::TestParamInfo<Videoio_Writer::ParamType>& info)
{
    std::ostringstream os;
    std::string ext(info.param.ext);
    if (info.param.api == CAP_GSTREAMER && info.param.fourcc[0] == '\0') // gstreamer pipeline instead of extension
        os << getExtensionSafe(info.param.ext) << "_" << "NONE";
    else
        os << info.param.ext << "_" << info.param.fourcc;
    os << "_" << getBackendNameSafe(info.param.api);
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, Videoio_Writer, testing::ValuesIn(generate_Ext_Fourcc_API()), Videoio_Writer_name_printer);


TEST(Videoio, exceptions)
{
    VideoCapture cap;

    Mat mat;

    EXPECT_FALSE(cap.grab());
    EXPECT_FALSE(cap.retrieve(mat));
    EXPECT_FALSE(cap.set(CAP_PROP_POS_FRAMES, 1));
    EXPECT_FALSE(cap.open("this_does_not_exist.avi", CAP_OPENCV_MJPEG));

    cap.setExceptionMode(true);

    EXPECT_THROW(cap.grab(), Exception);
    EXPECT_THROW(cap.retrieve(mat), Exception);
    EXPECT_THROW(cap.set(CAP_PROP_POS_FRAMES, 1), Exception);
    EXPECT_THROW(cap.open("this_does_not_exist.avi", CAP_OPENCV_MJPEG), Exception);
}


typedef Videoio_Writer Videoio_Writer_bad_fourcc;

TEST_P(Videoio_Writer_bad_fourcc, nocrash)
{
    if (!isBackendAvailable(apiPref, cv::videoio_registry::getStreamBackends()))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    VideoWriter writer;
    EXPECT_NO_THROW(writer.open(video_file, apiPref, fourcc, fps, frame_size, true));
    ASSERT_FALSE(writer.isOpened());
    EXPECT_NO_THROW(writer.release());
}

static vector<Ext_Fourcc_API> generate_Ext_Fourcc_API_nocrash()
{
    static const Ext_Fourcc_API params[] = {
#ifdef HAVE_MSMF_DISABLED  // MSMF opens writer stream
    {"wmv", "aaaa", CAP_MSMF},
    {"mov", "aaaa", CAP_MSMF},
#endif

#ifdef HAVE_AVFOUNDATION
   {"mov", "aaaa", CAP_AVFOUNDATION},
   {"mp4", "aaaa", CAP_AVFOUNDATION},
   {"m4v", "aaaa", CAP_AVFOUNDATION},
#endif

#ifdef HAVE_FFMPEG
    {"avi", "aaaa", CAP_FFMPEG},
    {"mkv", "aaaa", CAP_FFMPEG},
#endif

#ifdef HAVE_GSTREAMER
    {"avi", "aaaa", CAP_GSTREAMER},
    {"mkv", "aaaa", CAP_GSTREAMER},
#endif
    {"avi", "aaaa", CAP_OPENCV_MJPEG},
};

    const size_t N = sizeof(params)/sizeof(params[0]);
    vector<Ext_Fourcc_API> result; result.reserve(N);
    for (size_t i = 0; i < N; i++)
    {
        const Ext_Fourcc_API& src = params[i];
        Ext_Fourcc_API e = { src.ext, src.fourcc, src.api };
        result.push_back(e);
    }
    return result;
}

INSTANTIATE_TEST_CASE_P(videoio, Videoio_Writer_bad_fourcc, testing::ValuesIn(generate_Ext_Fourcc_API_nocrash()), Videoio_Writer_name_printer);

typedef testing::TestWithParam<VideoCaptureAPIs> safe_capture;

TEST_P(safe_capture, frames_independency)
{
    VideoCaptureAPIs apiPref = GetParam();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    VideoCapture cap;
    String video_file = BunnyParameters::getFilename(String(".avi"));
    EXPECT_NO_THROW(cap.open(video_file, apiPref));
    if (!cap.isOpened())
    {
        std::cout << "SKIP test: backend " << apiPref << " can't open the video: " << video_file << std::endl;
        return;
    }

    Mat frames[10];
    Mat hardCopies[10];
    for(int i = 0; i < 10; i++)
    {
        ASSERT_NO_THROW(cap >> frames[i]);
        EXPECT_FALSE(frames[i].empty());
        hardCopies[i] = frames[i].clone();
    }

    for(int i = 0; i < 10; i++)
        EXPECT_EQ(0, cv::norm(frames[i], hardCopies[i], NORM_INF)) << i;
}

static VideoCaptureAPIs safe_apis[] = {CAP_FFMPEG, CAP_GSTREAMER, CAP_MSMF,CAP_AVFOUNDATION};

inline static std::string safe_capture_name_printer(const testing::TestParamInfo<safe_capture::ParamType>& info)
{
    std::ostringstream os;
    os << getBackendNameSafe(info.param);
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, safe_capture, testing::ValuesIn(safe_apis), safe_capture_name_printer);

//==================================================================================================
// TEST_P(prefetch_capture, ...)

typedef testing::TestWithParam<VideoCaptureAPIs> prefetch_capture;

static void openBunnyOrSkip(VideoCapture& cap, VideoCaptureAPIs apiPref)
{
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    const String video_file = BunnyParameters::getFilename(String(".avi"));
    EXPECT_NO_THROW(cap.open(video_file, apiPref));
    if (!cap.isOpened())
        throw SkipTestException(cv::String("Backend can't open the video: ") + video_file);
}

// retrieve() hands out the queued frame itself, so the Mat shares storage with the
// capture. Each frame gets its own buffer; clone() before modifying one.
TEST_P(prefetch_capture, retrieve_is_repeatable)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    ASSERT_TRUE(cap.grab());

    Mat first;
    ASSERT_TRUE(cap.retrieve(first));
    ASSERT_FALSE(first.empty());
    const Mat reference = first.clone();

    Mat second;
    ASSERT_TRUE(cap.retrieve(second));
    ASSERT_FALSE(second.empty());
    EXPECT_EQ(0, cv::norm(reference, second, NORM_INF));
}

TEST_P(prefetch_capture, retrieve_shares_queued_buffer)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    ASSERT_TRUE(cap.grab());

    Mat shared;
    ASSERT_TRUE(cap.retrieve(shared));
    ASSERT_FALSE(shared.empty());

    // Documented consequence of the zero-copy handoff: no clone(), no isolation.
    shared.setTo(Scalar::all(0));

    Mat again;
    ASSERT_TRUE(cap.retrieve(again));
    ASSERT_FALSE(again.empty());
    EXPECT_EQ(shared.data, again.data);
    EXPECT_EQ(0, cv::norm(again, NORM_INF));
}

// Consecutive frames must not share one recycled buffer, or holding a frame past
// the next read() would corrupt it. A direct capture does reuse one here.
TEST_P(prefetch_capture, frames_do_not_alias_each_other)
{
    const VideoCaptureAPIs apiPref = GetParam();
    const int frame_count = 5;

    VideoCapture direct;
    openBunnyOrSkip(direct, apiPref);

    std::vector<Mat> reference;
    for (int i = 0; i < frame_count; i++)
    {
        Mat frame;
        ASSERT_NO_THROW(direct >> frame);
        ASSERT_FALSE(frame.empty()) << i;
        reference.push_back(frame.clone());
    }

    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    // Deliberately kept without clone(), to catch buffer recycling.
    std::vector<Mat> held;
    Mat frame;
    for (int i = 0; i < frame_count; i++)
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
        held.push_back(frame);
    }

    std::set<const uchar*> buffers;
    for (int i = 0; i < frame_count; i++)
        buffers.insert(held[i].data);
    EXPECT_EQ((size_t)frame_count, buffers.size()) << "queued frames share storage";

    for (int i = 0; i < frame_count; i++)
        EXPECT_EQ(0, cv::norm(reference[i], held[i], NORM_INF)) << i;
}

TEST_P(prefetch_capture, matches_direct_read)
{
    const VideoCaptureAPIs apiPref = GetParam();
    const int frame_count = 10;

    VideoCapture direct;
    openBunnyOrSkip(direct, apiPref);

    std::vector<Mat> expected_frames;
    std::vector<int> expected_positions;
    for (int i = 0; i < frame_count; i++)
    {
        Mat frame;
        ASSERT_NO_THROW(direct >> frame);
        ASSERT_FALSE(frame.empty()) << i;
        expected_frames.push_back(frame);
        expected_positions.push_back((int)direct.get(CAP_PROP_POS_FRAMES));
    }

    VideoCapture prefetched;
    openBunnyOrSkip(prefetched, apiPref);
    ASSERT_TRUE(prefetched.set(CAP_PROP_PREFETCH_FRAMES, 4));

    for (int i = 0; i < frame_count; i++)
    {
        Mat frame;
        ASSERT_NO_THROW(prefetched >> frame);
        ASSERT_FALSE(frame.empty()) << i;
        EXPECT_EQ(0, cv::norm(expected_frames[i], frame, NORM_INF)) << i;
        EXPECT_EQ(expected_positions[i], (int)prefetched.get(CAP_PROP_POS_FRAMES)) << i;
    }
}

TEST_P(prefetch_capture, disable_resumes_direct_read)
{
    const VideoCaptureAPIs apiPref = GetParam();

    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    EXPECT_EQ(4, (int)cap.get(CAP_PROP_PREFETCH_FRAMES));

    Mat frame;
    for (int i = 0; i < 5; i++)
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
    }

    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 0));

    for (int i = 0; i < 5; i++)
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
    }
}

// How many frames this backend actually delivers for the clip. Not always
// BunnyParameters::getCount() - GStreamer reads a couple more than FFMPEG here.
static int countFramesDirect(VideoCaptureAPIs apiPref)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    int n = 0;
    Mat frame;
    while (cap.read(frame))
        n++;
    return n;
}

// Read the whole clip with a consumer slow enough to let the queue fill up.
static int countFramesWithSlowConsumer(VideoCaptureAPIs apiPref, int depth, int drop, int delayMs)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    EXPECT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, depth));
    EXPECT_TRUE(cap.set(CAP_PROP_PREFETCH_DROP, drop));
    EXPECT_EQ(drop, (int)cap.get(CAP_PROP_PREFETCH_DROP));

    int received = 0;
    Mat frame;
    for (;;)
    {
        cap >> frame;
        if (frame.empty())
            break;
        received++;
        std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
    }
    return received;
}

// A fast consumer never lets the queue fill, so it never exercises the policy at
// all - the reader has to be slower than the decoder for either branch to matter.
TEST_P(prefetch_capture, drop_policy_skips_frames_when_behind)
{
    const int total = countFramesDirect(GetParam());
    const int received = countFramesWithSlowConsumer(GetParam(), 2, /*drop*/ 1, /*delayMs*/ 5);
    EXPECT_GT(received, 0);
    EXPECT_LT(received, total) << "drop policy delivered every frame; nothing was dropped";
}

TEST_P(prefetch_capture, block_policy_keeps_every_frame_when_behind)
{
    const int total = countFramesDirect(GetParam());
    const int received = countFramesWithSlowConsumer(GetParam(), 2, /*drop*/ 0, /*delayMs*/ 5);
    EXPECT_EQ(total, received);
}

// The worker decodes ahead, so the backend sits past the consumer's position.
// Reconfiguring the prefetcher must not throw those frames away.
TEST_P(prefetch_capture, reconfigure_does_not_skip_frames)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    Mat frame;
    for (int i = 0; i < 5; i++)
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
    }
    const int before = (int)cap.get(CAP_PROP_POS_FRAMES);

    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 8));

    ASSERT_NO_THROW(cap >> frame);
    ASSERT_FALSE(frame.empty());
    EXPECT_EQ(before + 1, (int)cap.get(CAP_PROP_POS_FRAMES))
        << "queued frames were discarded when the depth changed";
}

TEST_P(prefetch_capture, disable_does_not_skip_frames)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 8));

    int received = 0;
    Mat frame;
    for (;;)
    {
        cap >> frame;
        if (frame.empty())
            break;
        received++;
        if (received == 20)
        {
            ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 0));
        }
    }
    EXPECT_EQ(countFramesDirect(GetParam()), received)
        << "disabling prefetch mid-stream lost the frames still queued";
}

// A seek must discard what the worker read ahead, or it returns pre-seek frames.
TEST_P(prefetch_capture, seek_discards_queued_frames)
{
    const VideoCaptureAPIs apiPref = GetParam();
    const int target = 40;

    VideoCapture direct;
    openBunnyOrSkip(direct, apiPref);
    if (!direct.set(CAP_PROP_POS_FRAMES, target))
        throw SkipTestException("Backend cannot seek");
    Mat expected;
    ASSERT_NO_THROW(direct >> expected);
    ASSERT_FALSE(expected.empty());

    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    Mat frame;
    for (int i = 0; i < 10; i++)   // let the worker run ahead
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
    }

    ASSERT_TRUE(cap.set(CAP_PROP_POS_FRAMES, target));
    ASSERT_NO_THROW(cap >> frame);
    ASSERT_FALSE(frame.empty());
    EXPECT_EQ(0, cv::norm(expected, frame, NORM_INF)) << "stale pre-seek frame returned";
}

TEST_P(prefetch_capture, reenable_after_disable)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    Mat frame;
    for (int i = 0; i < 5; i++)
    {
        ASSERT_NO_THROW(cap >> frame);
        ASSERT_FALSE(frame.empty()) << i;
    }

    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 0));
    EXPECT_EQ(0, (int)cap.get(CAP_PROP_PREFETCH_FRAMES));
    ASSERT_NO_THROW(cap >> frame);
    ASSERT_FALSE(frame.empty());

    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    EXPECT_EQ(4, (int)cap.get(CAP_PROP_PREFETCH_FRAMES));
    const int before = (int)cap.get(CAP_PROP_POS_FRAMES);
    ASSERT_NO_THROW(cap >> frame);
    ASSERT_FALSE(frame.empty());
    EXPECT_EQ(before + 1, (int)cap.get(CAP_PROP_POS_FRAMES));
}

TEST_P(prefetch_capture, reads_after_end_of_stream)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    Mat frame;
    int received = 0;
    while (cap.read(frame))
        received++;
    EXPECT_GT(received, 0);

    // Past the end it must keep saying no, not block or start returning frames.
    for (int i = 0; i < 3; i++)
    {
        EXPECT_FALSE(cap.read(frame)) << i;
        EXPECT_TRUE(frame.empty()) << i;
    }
}

// Documented as incompatible, and enforced - retrieve() only serves channel 0.
TEST_P(prefetch_capture, multi_channel_retrieve_is_rejected)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    ASSERT_TRUE(cap.grab());

    Mat first;
    EXPECT_TRUE(cap.retrieve(first, 0));
    EXPECT_FALSE(first.empty());

    Mat other;
    EXPECT_FALSE(cap.retrieve(other, 1));
}

TEST_P(prefetch_capture, wait_any_is_rejected)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    std::vector<VideoCapture> streams;
    streams.push_back(cap);
    std::vector<int> ready;
    EXPECT_THROW(VideoCapture::waitAny(streams, ready), cv::Exception);
}

// retrieve() hands out a Mat without copying, but an OutputArray that cannot
// share storage still has to work - assign() deep-copies for those.
TEST_P(prefetch_capture, retrieve_into_umat)
{
    const VideoCaptureAPIs apiPref = GetParam();

    VideoCapture direct;
    openBunnyOrSkip(direct, apiPref);
    Mat expected;
    ASSERT_NO_THROW(direct >> expected);
    ASSERT_FALSE(expected.empty());

    VideoCapture cap;
    openBunnyOrSkip(cap, apiPref);
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));

    UMat frame;
    ASSERT_TRUE(cap.read(frame));
    ASSERT_FALSE(frame.empty());
    EXPECT_EQ(0, cv::norm(expected, frame.getMat(ACCESS_READ), NORM_INF));
}

TEST_P(prefetch_capture, negative_depth_is_rejected)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());

    // Rejected before the capture is wrapped ...
    EXPECT_FALSE(cap.set(CAP_PROP_PREFETCH_FRAMES, -1));

    // ... and again once it is, which is a different code path.
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    EXPECT_FALSE(cap.set(CAP_PROP_PREFETCH_FRAMES, -1));
    EXPECT_EQ(4, (int)cap.get(CAP_PROP_PREFETCH_FRAMES));
}

TEST_P(prefetch_capture, raw_mode_is_rejected)
{
    if (GetParam() != CAP_FFMPEG)
        throw SkipTestException("raw mode is FFmpeg only");
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_FORMAT, -1));
    EXPECT_FALSE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    EXPECT_EQ(0, (int)cap.get(CAP_PROP_PREFETCH_FRAMES));
}

TEST_P(prefetch_capture, raw_mode_is_rejected_while_prefetching)
{
    if (GetParam() != CAP_FFMPEG)
        throw SkipTestException("raw mode is FFmpeg only");
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    ASSERT_TRUE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
    EXPECT_FALSE(cap.set(CAP_PROP_FORMAT, -1));
    EXPECT_NE(-1, (int)cap.get(CAP_PROP_FORMAT));
}

TEST_P(prefetch_capture, hw_acceleration_is_rejected)
{
    const VideoCaptureAPIs apiPref = GetParam();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    const String video_file = BunnyParameters::getFilename(String(".mp4"));
    VideoCapture cap;
    EXPECT_NO_THROW(cap.open(video_file, apiPref, {CAP_PROP_HW_ACCELERATION, VIDEO_ACCELERATION_ANY}));
    if (!cap.isOpened())
        throw SkipTestException(cv::String("Backend can't open the video: ") + video_file);
    if ((int)cap.get(CAP_PROP_HW_ACCELERATION) <= VIDEO_ACCELERATION_NONE)
        throw SkipTestException("no hardware decoder for this stream");

    EXPECT_FALSE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
}

static VideoCaptureAPIs thread_affine_apis[] = {CAP_MSMF, CAP_DSHOW, CAP_OBSENSOR, CAP_AVFOUNDATION};

static VideoCaptureAPIs prefetch_apis[] = {CAP_FFMPEG};

typedef testing::TestWithParam<VideoCaptureAPIs> prefetch_unsupported;

TEST_P(prefetch_unsupported, set_is_rejected)
{
    VideoCapture cap;
    openBunnyOrSkip(cap, GetParam());
    EXPECT_FALSE(cap.set(CAP_PROP_PREFETCH_FRAMES, 4));
}

inline static std::string prefetch_unsupported_name_printer(const testing::TestParamInfo<prefetch_unsupported::ParamType>& info)
{
    std::ostringstream os;
    os << getBackendNameSafe(info.param);
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, prefetch_unsupported, testing::ValuesIn(thread_affine_apis), prefetch_unsupported_name_printer);

INSTANTIATE_TEST_CASE_P(videoio, prefetch_capture, testing::ValuesIn(prefetch_apis), safe_capture_name_printer);

//==================================================================================================
// TEST_P(videocapture_acceleration, ...)

struct VideoCaptureAccelerationInput
{
    const char* filename;
    double psnr_threshold;
};

static inline
std::ostream& operator<<(std::ostream& out, const VideoCaptureAccelerationInput& p)
{
    out << p.filename;
    return out;
}

typedef testing::TestWithParam<tuple<VideoCaptureAccelerationInput, VideoCaptureAPIs, VideoAccelerationType, bool>> videocapture_acceleration;

TEST_P(videocapture_acceleration, read)
{
    auto param = GetParam();
    std::string filename = get<0>(param).filename;
#if 0  // FIXIT OpenCV 5.0 putText result
    double psnr_threshold = get<0>(param).psnr_threshold;
#else
    double psnr_threshold = 10;
#endif
    VideoCaptureAPIs backend = get<1>(param);
    VideoAccelerationType va_type = get<2>(param);
    bool use_umat = get<3>(param);
    const int frameNum = 15;

    std::string filepath = cvtest::findDataFile("video/" + filename);

    if (backend == CAP_MSMF && (
        filename == "sample_322x242_15frames.yuv420p.mjpeg.mp4" ||
        filename == "sample_322x242_15frames.yuv420p.libx265.mp4" ||
        filename == "sample_322x242_15frames.yuv420p.libaom-av1.mp4" ||
        filename == "sample_322x242_15frames.yuv420p.mpeg2video.mp4"
    ))
        throw SkipTestException("Format/codec is not supported");


    std::string backend_name = cv::videoio_registry::getBackendName(backend);
    if (!videoio_registry::hasBackend(backend))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + backend_name);


    // HW reader
    std::vector<int> params = { CAP_PROP_HW_ACCELERATION, static_cast<int>(va_type) };
    if (use_umat)
    {
        if (backend != CAP_FFMPEG)
            throw SkipTestException(cv::String("UMat/OpenCL mapping is not supported by current backend: ") + backend_name);
        if (!cv::videoio_registry::isBackendBuiltIn(backend))
            throw SkipTestException(cv::String("UMat/OpenCL mapping is not supported through plugins yet: ") + backend_name);
        params.push_back(CAP_PROP_HW_ACCELERATION_USE_OPENCL);
        params.push_back(1);
    }
    VideoCapture hw_reader(filepath, backend, params);
    if (!hw_reader.isOpened())
    {
        if (use_umat)
        {
            throw SkipTestException(backend_name + " VideoCapture on " + filename + " not supported with HW acceleration + OpenCL/Umat mapping, skipping");
        }
        else if (va_type == VIDEO_ACCELERATION_ANY || va_type == VIDEO_ACCELERATION_NONE)
        {
            // ANY HW acceleration should have fallback to SW codecs
            VideoCapture sw_reader(filepath, backend, {
                    CAP_PROP_HW_ACCELERATION, VIDEO_ACCELERATION_NONE
            });
            if (!sw_reader.isOpened())
                throw SkipTestException(backend_name + " VideoCapture on " + filename + " not supported, skipping");

            ASSERT_TRUE(hw_reader.isOpened()) << "ANY HW acceleration should have fallback to SW codecs";
        }
        else
        {
            throw SkipTestException(backend_name + " VideoCapture on " + filename + " not supported with HW acceleration, skipping");
        }
    }

    VideoAccelerationType actual_va = static_cast<VideoAccelerationType>(static_cast<int>(hw_reader.get(CAP_PROP_HW_ACCELERATION)));
    if (va_type != VIDEO_ACCELERATION_ANY && va_type != VIDEO_ACCELERATION_NONE)
    {
        ASSERT_EQ((int)actual_va, (int)va_type) << "actual_va=" << actual_va << ", va_type=" << va_type;
    }
    std::cout << "VideoCapture " << backend_name << ":" << actual_va << std::endl << std::flush;

    double min_psnr_original = 1000;
    for (int i = 0; i < frameNum; i++)
    {
        SCOPED_TRACE(cv::format("frame=%d", i));
        Mat frame;
        if (use_umat)
        {
            UMat umat;
            bool read_umat_result = hw_reader.read(umat);
            if (!read_umat_result && i == 0)
            {
                if (filename == "sample_322x242_15frames.yuv420p.libvpx-vp9.mp4")
                    throw SkipTestException("Unable to read the first frame with VP9 codec (media stack misconfiguration / bug)");
                // FFMPEG: [av1 @ 0000027ac07d1340] Your platform doesn't support hardware accelerated AV1 decoding.
                if (filename == "sample_322x242_15frames.yuv420p.libaom-av1.mp4")
                    throw SkipTestException("Unable to read the first frame with AV1 codec (missing support)");
            }
#ifdef _WIN32
            if (!read_umat_result && i == 1)
            {
                if (filename == "sample_322x242_15frames.yuv420p.libvpx-vp9.mp4")
                    throw SkipTestException("Unable to read the second frame with VP9 codec (media stack misconfiguration / outdated MSMF version)");
            }
#endif
            EXPECT_TRUE(read_umat_result);
            ASSERT_FALSE(umat.empty());
            umat.copyTo(frame);
        }
        else
        {
            bool read_result = hw_reader.read(frame);
            if (!read_result && i == 0)
            {
                if (filename == "sample_322x242_15frames.yuv420p.libvpx-vp9.mp4")
                    throw SkipTestException("Unable to read the first frame with VP9 codec (media stack misconfiguration / bug)");
                // FFMPEG: [av1 @ 0000027ac07d1340] Your platform doesn't support hardware accelerated AV1 decoding.
                if (filename == "sample_322x242_15frames.yuv420p.libaom-av1.mp4")
                    throw SkipTestException("Unable to read the first frame with AV1 codec (missing support)");
            }
#ifdef _WIN32
            if (!read_result && i == 1)
            {
                if (filename == "sample_322x242_15frames.yuv420p.libvpx-vp9.mp4")
                    throw SkipTestException("Unable to read the second frame with VP9 codec (media stack misconfiguration / outdated MSMF version)");
            }
#endif
            EXPECT_TRUE(read_result);
        }
        ASSERT_FALSE(frame.empty());

        if (cvtest::debugLevel > 0)
        {
            imwrite(cv::format("test_frame%03d.png", i), frame);
        }

        Mat original(frame.size(), CV_8UC3, Scalar::all(0));
        generateFrame(i, frameNum, original);
        double psnr = cvtest::PSNR(frame, original);
        if (psnr < min_psnr_original)
            min_psnr_original = psnr;
    }

    std::ostringstream ss; ss << actual_va;
    std::string actual_va_str = ss.str();
    std::cout << "VideoCapture with acceleration = " << cv::format("%-6s @ %-10s", actual_va_str.c_str(), backend_name.c_str())
            << " on " << filename
            << " with PSNR-original = " << min_psnr_original
            << std::endl << std::flush;
    EXPECT_GE(min_psnr_original, psnr_threshold);
}

static const VideoCaptureAccelerationInput hw_filename[] = {
        { "sample_322x242_15frames.yuv420p.libxvid.mp4", 28.0 },
        { "sample_322x242_15frames.yuv420p.mjpeg.mp4", 20.0 },
        { "sample_322x242_15frames.yuv420p.mpeg2video.mp4", 24.0 },  // GSTREAMER on Ubuntu 18.04
        { "sample_322x242_15frames.yuv420p.libx264.mp4", 20.0 },  // 20 - D3D11 (i7-11800H), 23 - D3D11 on GHA/Windows, GSTREAMER on Ubuntu 18.04
        { "sample_322x242_15frames.yuv420p.libx265.mp4", 20.0 },  // 20 - D3D11 (i7-11800H), 23 - D3D11 on GHA/Windows
        { "sample_322x242_15frames.yuv420p.libvpx-vp9.mp4", 29.0 }, // 29 - MSMF i5-1135G7
        { "sample_322x242_15frames.yuv420p.libaom-av1.mp4", 30.0 }
};

static const VideoCaptureAPIs hw_backends[] = {
        CAP_FFMPEG,
        CAP_GSTREAMER,
#ifdef _WIN32
        CAP_MSMF,
#endif
};

static const VideoAccelerationType hw_types[] = {
        VIDEO_ACCELERATION_NONE,
        VIDEO_ACCELERATION_ANY,
        VIDEO_ACCELERATION_MFX,
#ifdef _WIN32
        VIDEO_ACCELERATION_D3D11,
#else
        VIDEO_ACCELERATION_VAAPI,
        VIDEO_ACCELERATION_DRM,
#endif
};

static bool hw_use_umat[] = {
        false,
        true
};

inline static std::string videocapture_acceleration_name_printer(const testing::TestParamInfo<videocapture_acceleration::ParamType>& info)
{
    std::ostringstream os;
    os << getExtensionSafe(get<0>(info.param).filename) << "_"
        << getBackendNameSafe(get<1>(info.param)) << "_"
        << get<2>(info.param) << "_"
        << (get<3>(info.param) ? "UMAT" : "MAT");
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, videocapture_acceleration, testing::Combine(
    testing::ValuesIn(hw_filename),
    testing::ValuesIn(hw_backends),
    testing::ValuesIn(hw_types),
    testing::ValuesIn(hw_use_umat)
), videocapture_acceleration_name_printer);

////////////////////////////////////////// TEST_P(video_acceleration, write_read)

typedef tuple<Ext_Fourcc_PSNR, VideoAccelerationType, bool> VATestParams;

typedef testing::TestWithParam<VATestParams> videowriter_acceleration;

TEST_P(videowriter_acceleration, write)
{
    auto param = GetParam();
    VideoCaptureAPIs backend = get<0>(param).api;
    std::string codecid = get<0>(param).fourcc;
    std::string extension = get<0>(param).ext;
    double psnr_threshold = get<0>(param).PSNR;
    VideoAccelerationType va_type = get<1>(param);
    bool use_umat = get<2>(param);
    std::string backend_name = cv::videoio_registry::getBackendName(backend);
    if (!videoio_registry::hasBackend(backend))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + backend_name);
#ifdef __linux__
    if (cvtest::skipUnstableTests && backend == CAP_GSTREAMER &&
        (extension == "mkv") && (codecid == "MPEG" || codecid == "H264"))
    {
        throw SkipTestException("Unstable GSTREAMER test");
    }
#endif

    const Size sz(640, 480);
    const int frameNum = 15;
    const double fps = 25;

    std::string filename = tempfile("videowriter_acceleration.") + extension;

    // Write video
    VideoAccelerationType actual_va;
    {
        std::vector<int> params = { VIDEOWRITER_PROP_HW_ACCELERATION, static_cast<int>(va_type) };
        if (use_umat) {
            if (backend != CAP_FFMPEG)
                throw SkipTestException(cv::String("UMat/OpenCL mapping is not supported by current backend: ") + backend_name);
            if (!cv::videoio_registry::isBackendBuiltIn(backend))
                throw SkipTestException(cv::String("UMat/OpenCL mapping is not supported through plugins yet: ") + backend_name);
            params.push_back(VIDEOWRITER_PROP_HW_ACCELERATION_USE_OPENCL);
            params.push_back(1);
        }
        VideoWriter hw_writer(
            filename,
            backend,
            VideoWriter::fourcc(codecid[0], codecid[1], codecid[2], codecid[3]),
            fps,
            sz,
            params
        );

        if (!hw_writer.isOpened())
        {
            if (use_umat)
            {
                throw SkipTestException(backend_name + " VideoWriter on " + filename + " not supported with HW acceleration + OpenCL/Umat mapping, skipping");
            }
            else if (va_type == VIDEO_ACCELERATION_ANY || va_type == VIDEO_ACCELERATION_NONE)
            {
                // ANY HW acceleration should have fallback to SW codecs
                {
                    VideoWriter sw_writer(
                        filename,
                        backend,
                        VideoWriter::fourcc(codecid[0], codecid[1], codecid[2], codecid[3]),
                        fps,
                        sz,
                        {
                            VIDEOWRITER_PROP_HW_ACCELERATION, VIDEO_ACCELERATION_NONE,
                        }
                    );
                    if (!sw_writer.isOpened()) {
                        remove(filename.c_str());
                        throw SkipTestException(backend_name + " VideoWriter on codec " + codecid + " not supported, skipping");
                    }
                }
                remove(filename.c_str());
                ASSERT_TRUE(hw_writer.isOpened()) << "ANY HW acceleration should have fallback to SW codecs";
            } else {
                throw SkipTestException(backend_name + " VideoWriter on " + filename + " not supported with HW acceleration, skipping");
            }
        }

        actual_va = static_cast<VideoAccelerationType>(static_cast<int>(hw_writer.get(VIDEOWRITER_PROP_HW_ACCELERATION)));
        if (va_type != VIDEO_ACCELERATION_ANY && va_type != VIDEO_ACCELERATION_NONE)
        {
            ASSERT_EQ((int)actual_va, (int)va_type) << "actual_va=" << actual_va << ", va_type=" << va_type;
        }
        std::cout << "VideoWriter " << backend_name << ":" << actual_va << std::endl << std::flush;

        Mat frame(sz, CV_8UC3);
        for (int i = 0; i < frameNum; ++i) {
            generateFrame(i, frameNum, frame);
            if (use_umat) {
                UMat umat;
                frame.copyTo(umat);
                hw_writer.write(umat);
            }
            else {
                hw_writer.write(frame);
            }
        }
    }

    std::ifstream ofile(filename, std::ios::binary);
    ofile.seekg(0, std::ios::end);
    int64 fileSize = (int64)ofile.tellg();
    ASSERT_GT(fileSize, 0);
    std::cout << "File size: " << fileSize << std::endl;

    // Read video and check PSNR on every frame
    {
        VideoCapture reader(
            filename,
            CAP_ANY /*backend*/,
            { CAP_PROP_HW_ACCELERATION, VIDEO_ACCELERATION_NONE }
        );
        ASSERT_TRUE(reader.isOpened());
        double min_psnr = 1000;
        Mat reference(sz, CV_8UC3);
        for (int i = 0; i < frameNum; ++i) {
            Mat actual;
            if (use_umat) {
                UMat umat;
                EXPECT_TRUE(reader.read(umat));
                umat.copyTo(actual);
            }
            else {
                EXPECT_TRUE(reader.read(actual));
            }
            EXPECT_FALSE(actual.empty());
            generateFrame(i, frameNum, reference);
            EXPECT_EQ(reference.size(), actual.size());
            EXPECT_EQ(reference.depth(), actual.depth());
            EXPECT_EQ(reference.channels(), actual.channels());
            double psnr = cvtest::PSNR(actual, reference);
            EXPECT_GE(psnr, psnr_threshold) << " frame " << i;
            if (psnr < min_psnr)
                min_psnr = psnr;
        }
        Mat actual;
        EXPECT_FALSE(reader.read(actual));
        {
            std::ostringstream ss; ss << actual_va;
            std::string actual_va_str = ss.str();
            std::cout << "VideoWriter with acceleration = " << cv::format("%-6s @ %-10s", actual_va_str.c_str(), backend_name.c_str())
                    << " on codec=" << codecid << " (." << extension << ")"
                    << ", bitrate = " << fileSize / (frameNum / fps)
                    << ", with PSNR-original = " << min_psnr
                    << std::endl << std::flush;
        }
        remove(filename.c_str());
    }
}

static Ext_Fourcc_PSNR hw_codecs[] = {
        {"mp4", "MPEG", 29.f, CAP_FFMPEG},
        {"mp4", "H264", 29.f, CAP_FFMPEG},
        {"mp4", "HEVC", 29.f, CAP_FFMPEG},
        {"avi", "MJPG", 29.f, CAP_FFMPEG},
        {"avi", "XVID", 29.f, CAP_FFMPEG},
        //{"webm", "VP8", 29.f, CAP_FFMPEG},
        //{"webm", "VP9", 29.f, CAP_FFMPEG},

        {"mkv", "MPEG", 29.f, CAP_GSTREAMER},
        {"mkv", "H264", 29.f, CAP_GSTREAMER},

#ifdef _WIN32
        {"mp4", "MPEG", 29.f, CAP_MSMF},
        {"mp4", "H264", 29.f, CAP_MSMF},
        {"mp4", "HEVC", 29.f, CAP_MSMF},
#endif
};

inline static std::string videowriter_acceleration_name_printer(const testing::TestParamInfo<videowriter_acceleration::ParamType>& info)
{
    std::ostringstream os;
    const Ext_Fourcc_PSNR & param = get<0>(info.param);
    os << extToStringSafe(param.ext) << "_"
        << param.fourcc << "_"
        << getBackendNameSafe(param.api) << "_"
        << get<1>(info.param) << "_"
        << (get<2>(info.param) ? "UMAT" : "MAT");
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, videowriter_acceleration, testing::Combine(
        testing::ValuesIn(hw_codecs),
        testing::ValuesIn(hw_types),
        testing::ValuesIn(hw_use_umat)
), videowriter_acceleration_name_printer);

class BufferStream : public cv::IStreamReader
{
public:
    BufferStream(const std::string& filename)
    {
        Ptr<std::filebuf> file = makePtr<std::filebuf>();
        file->open(filename.c_str(), std::ios::in | std::ios::binary);
        stream = file;
    }

    BufferStream(const Ptr<std::stringbuf>& _stream) : stream(_stream) {}

    long long read(char* buffer, long long size) CV_OVERRIDE
    {
        auto result = stream->sgetn(buffer, size);
        return result;
    }

    long long seek(long long offset, int way) CV_OVERRIDE
    {
        auto result = stream->pubseekoff(offset, way == SEEK_SET ? std::ios_base::beg : (way == SEEK_END ? std::ios_base::end : std::ios_base::cur));
        return result;
    }

private:
    Ptr<std::streambuf> stream;
};

typedef testing::TestWithParam<tuple<std::string, VideoCaptureAPIs>> stream_capture;
TEST_P(stream_capture, read)
{
    std::string ext = get<0>(GetParam());
    VideoCaptureAPIs apiPref = get<1>(GetParam());
    std::vector<VideoCaptureAPIs> supportedAPIs = videoio_registry::getStreamBufferedBackends();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));
    if (std::find(supportedAPIs.begin(), supportedAPIs.end(), apiPref) == supportedAPIs.end())
        throw SkipTestException(cv::String("Backend is not supported: ") + cv::videoio_registry::getBackendName(apiPref));
    if (cvtest::skipUnstableTests && apiPref == CAP_MSMF && (ext == "h264" || ext == "h265" || ext == "mpg"))
        throw SkipTestException("Unstable MSMF test");

    if (!videoio_registry::isBackendBuiltIn(apiPref))
    {
        int pluginABI, pluginAPI;
        videoio_registry::getStreamBufferedBackendPluginVersion(apiPref, pluginABI, pluginAPI);
        if (pluginABI < 1 || (pluginABI == 1 && pluginAPI < 2))
            throw SkipTestException(format("Buffer capture supported since ABI/API = 1/2. %s plugin is %d/%d",
                                           cv::videoio_registry::getBackendName(apiPref).c_str(), pluginABI, pluginAPI));
    }

    VideoCapture cap;
    String video_file = BunnyParameters::getFilename(String(".") + ext);
    ASSERT_TRUE(utils::fs::exists(video_file));
    EXPECT_NO_THROW(cap.open(makePtr<BufferStream>(video_file), apiPref, {}));
    ASSERT_TRUE(cap.isOpened());

    const int numFrames = 10;
    Mat frames[numFrames];
    Mat hardCopies[numFrames];
    for(int i = 0; i < numFrames; i++)
    {
        ASSERT_NO_THROW(cap >> frames[i]);
        EXPECT_FALSE(frames[i].empty());
        hardCopies[i] = frames[i].clone();
    }

    for(int i = 0; i < numFrames; i++)
        EXPECT_EQ(0, cv::norm(frames[i], hardCopies[i], NORM_INF)) << i;
}

inline static std::string stream_capture_name_printer(const testing::TestParamInfo<stream_capture::ParamType>& info)
{
    std::ostringstream os;
    os << extToStringSafe(get<0>(info.param)) << "_"
        << getBackendNameSafe(get<1>(info.param));
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, stream_capture,
                          testing::Combine(
                              testing::ValuesIn(bunny_params),
                              testing::ValuesIn(backend_params)),
                          stream_capture_name_printer);

// This test for stream input for container format (See test_ffmpeg/videoio_container.read test)
typedef testing::TestWithParam<std::string> stream_capture_ffmpeg;
TEST_P(stream_capture_ffmpeg, raw)
{
    std::string ext = GetParam();
    VideoCaptureAPIs apiPref = CAP_FFMPEG;
    std::vector<VideoCaptureAPIs> supportedAPIs = videoio_registry::getStreamBufferedBackends();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));
    if (std::find(supportedAPIs.begin(), supportedAPIs.end(), apiPref) == supportedAPIs.end())
        throw SkipTestException(cv::String("Backend is not supported: ") + cv::videoio_registry::getBackendName(apiPref));

    if (!videoio_registry::isBackendBuiltIn(apiPref))
    {
        int pluginABI, pluginAPI;
        videoio_registry::getStreamBufferedBackendPluginVersion(apiPref, pluginABI, pluginAPI);
        if (pluginABI < 1 || (pluginABI == 1 && pluginAPI < 2))
            throw SkipTestException(format("Buffer capture supported since ABI/API = 1/2. %s plugin is %d/%d",
                                           cv::videoio_registry::getBackendName(apiPref).c_str(), pluginABI, pluginAPI));
    }

    VideoCapture container;
    String video_file = BunnyParameters::getFilename(String(".") + ext);
    ASSERT_TRUE(utils::fs::exists(video_file));
    EXPECT_NO_THROW(container.open(video_file, apiPref, {CAP_PROP_FORMAT, -1}));
    ASSERT_TRUE(container.isOpened());
    ASSERT_EQ(-1.f, container.get(CAP_PROP_FORMAT));

    auto stream = std::make_shared<std::stringbuf>();
    Mat keyFrame;
    while (true)
    {
        container >> keyFrame;
        if (keyFrame.empty())
            break;
        stream->sputn(keyFrame.ptr<char>(), keyFrame.total());
    }

    VideoCapture capRef(video_file);
    VideoCapture capStream;
    EXPECT_NO_THROW(capStream.open(makePtr<BufferStream>(stream), apiPref, {}));
    ASSERT_TRUE(capStream.isOpened());

    const int numFrames = 10;
    Mat frameRef, frame;
    for (int i = 0; i < numFrames; ++i)
    {
        capRef >> frameRef;
        ASSERT_NO_THROW(capStream >> frame);
        EXPECT_FALSE(frame.empty());
        EXPECT_EQ(0, cv::norm(frame, frameRef, NORM_INF)) << i;
    }
}

inline static std::string stream_capture_ffmpeg_name_printer(const testing::TestParamInfo<stream_capture_ffmpeg::ParamType>& info)
{
    std::ostringstream os;
    os << extToStringSafe(info.param);
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, stream_capture_ffmpeg, testing::Values("h264", "h265", "mjpg.avi"), stream_capture_ffmpeg_name_printer);

TEST(Videoio, stream_capture_ffmpeg_read_exception)
{
    VideoCaptureAPIs apiPref = CAP_FFMPEG;
    std::vector<VideoCaptureAPIs> supportedAPIs = videoio_registry::getStreamBufferedBackends();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));
    if (std::find(supportedAPIs.begin(), supportedAPIs.end(), apiPref) == supportedAPIs.end())
        throw SkipTestException(cv::String("Backend is not supported: ") + cv::videoio_registry::getBackendName(apiPref));

    if (!videoio_registry::isBackendBuiltIn(apiPref))
    {
        int pluginABI, pluginAPI;
        videoio_registry::getStreamBufferedBackendPluginVersion(apiPref, pluginABI, pluginAPI);
        if (pluginABI < 1 || (pluginABI == 1 && pluginAPI < 2))
            throw SkipTestException(format("Buffer capture supported since ABI/API = 1/2. %s plugin is %d/%d",
                                           cv::videoio_registry::getBackendName(apiPref).c_str(), pluginABI, pluginAPI));
    }

    class ThrowingStream : public IStreamReader
    {
    public:
        bool readCalled = false;

        long long read(char*, long long) CV_OVERRIDE
        {
            readCalled = true;
            CV_Error(Error::StsError, "stream read failed");
        }

        long long seek(long long, int) CV_OVERRIDE
        {
            return -1;
        }
    };

    Ptr<ThrowingStream> stream = makePtr<ThrowingStream>();
    VideoCapture cap;
    bool opened = true;
    EXPECT_NO_THROW(opened = cap.open(stream, apiPref, {}));
    EXPECT_TRUE(stream->readCalled);
    EXPECT_FALSE(opened);
    EXPECT_FALSE(cap.isOpened());
}

// Seek by frame index must be accurate on non-integer frame rates.
typedef testing::TestWithParam<VideoCaptureAPIs> PreciseSeekingTest;

TEST_P(PreciseSeekingTest, seek_nonInteger_fps_frame_accurate)
{
    VideoCaptureAPIs apiPref = GetParam();
    if (!videoio_registry::hasBackend(apiPref))
        throw SkipTestException(cv::String("Backend is not available/disabled: ") + cv::videoio_registry::getBackendName(apiPref));

    const std::string file = findDataFile("video/sample_23976fps.mp4");

    VideoCapture cap;
    ASSERT_TRUE(cap.open(file, apiPref))
        << "AVFoundation could not open " << file;

    const double fps_num = 24000.0;
    const double fps_den = 1001.0;
    const double frame_period_ms = fps_den * 1000.0 / fps_num;  // ~41.7083
    const double tol_ms = frame_period_ms * 0.5;

    const int targets[] = { 0, 1, 24, 50, 99 };
    for (int N : targets)
    {
        ASSERT_TRUE(cap.set(CAP_PROP_POS_FRAMES, N))
            << "seek to frame " << N << " failed";
        Mat img;
        ASSERT_TRUE(cap.read(img))
            << "read after seek to frame " << N << " failed";
        const double got_ms    = cap.get(CAP_PROP_POS_MSEC);
        const double expect_ms = N * frame_period_ms;
        EXPECT_NEAR(got_ms, expect_ms, tol_ms)
            << "non-integer fps seek drifted at frame N=" << N;
    }
}

VideoCaptureAPIs seekable_backeinds[] = {CAP_FFMPEG, CAP_MSMF, CAP_AVFOUNDATION};

INSTANTIATE_TEST_CASE_P(videoio, PreciseSeekingTest, testing::ValuesIn(seekable_backeinds), safe_capture_name_printer);

// Regression test for heap-buffer-overflow in mjpeg_buffer::put_bits (GitHub issue #29112).
// When len == bits_free the old guard used strict '>' and skipped the resize, causing
// an out-of-bounds write after '++m_pos' advanced past data.size().
TEST(Videoio_MJPEG, put_bits_no_heap_overflow)
{
    const std::string filename = cv::tempfile(".avi");
    cv::Mat frame(1, 1, CV_8UC1, cv::Scalar::all(255));
    int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    {
        cv::VideoWriter writer;
        ASSERT_NO_THROW(writer.open(filename, CAP_OPENCV_MJPEG, fourcc, 25.0, cv::Size(1, 1), false));
        ASSERT_TRUE(writer.isOpened());
        EXPECT_NO_THROW(writer.write(frame));
    }
    remove(filename.c_str());
}

typedef testing::TestWithParam<int> Videoio_MJPEG_Gray;

// Grayscale frames should be read back with the values that were written.
TEST_P(Videoio_MJPEG_Gray, roundtrip)
{
    if (!videoio_registry::hasBackend(CAP_OPENCV_MJPEG))
        throw SkipTestException("CAP_OPENCV_MJPEG is not available");

    // 8 pixel wide stripes with large and small steps between neighbour 8x8 blocks
    Mat frame(24, 32, CV_8UC1, Scalar::all(0));
    frame.colRange(8, 16).setTo(Scalar::all(255));
    frame.colRange(16, 24).setTo(Scalar::all(100));
    frame.colRange(24, 32).setTo(Scalar::all(155));
    frame(Rect(0, 0, 4, 4)).setTo(Scalar::all(255));

    const std::string filename = cv::tempfile(".avi");
    {
        VideoWriter writer(filename, CAP_OPENCV_MJPEG, VideoWriter::fourcc('M', 'J', 'P', 'G'), 25.0, frame.size(), false);
        ASSERT_TRUE(writer.isOpened());
        ASSERT_TRUE(writer.set(VIDEOWRITER_PROP_QUALITY, GetParam()));
        ASSERT_NO_THROW(writer.write(frame));
    }

    Mat decoded;
    {
        VideoCapture cap(filename, CAP_OPENCV_MJPEG);
        ASSERT_TRUE(cap.isOpened());
        ASSERT_TRUE(cap.read(decoded));
    }
    remove(filename.c_str());

    ASSERT_EQ(frame.size(), decoded.size());
    if (decoded.channels() == 3)
        cvtColor(decoded, decoded, COLOR_BGR2GRAY);
    EXPECT_LE(cvtest::norm(frame, decoded, NORM_INF), 16.0);
}

INSTANTIATE_TEST_CASE_P(/**/, Videoio_MJPEG_Gray, testing::Values(75, 90, 100));

} // namespace
