// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/videoio/container_avi.private.hpp"

namespace opencv_test { namespace {

static void requireOpenCvMjpeg()
{
    if (!videoio_registry::hasBackend(CAP_OPENCV_MJPEG))
        throw SkipTestException("CAP_OPENCV_MJPEG is not available");
}

// Smooth gradients so JPEG Q75 round-trip PSNR is dominated by the encoder,
// not by MCU zero-padding of tiny frames or hard 8x8 edges.
static void fillMjpegGradient(Mat& frame, bool rgba)
{
    CV_Assert(frame.depth() == CV_8U);
    const int cn = frame.channels();
    for (int y = 0; y < frame.rows; y++)
    {
        uchar* row = frame.ptr<uchar>(y);
        for (int x = 0; x < frame.cols; x++)
        {
            const int gx = (x * 255) / std::max(frame.cols - 1, 1);
            const int gy = (y * 255) / std::max(frame.rows - 1, 1);
            if (cn == 1)
            {
                row[x] = (uchar)((gx + gy) / 2);
            }
            else if (rgba)
            {
                row[x * cn + 0] = (uchar)gx;             // R
                row[x * cn + 1] = (uchar)gy;             // G
                row[x * cn + 2] = (uchar)((255 - gx + gy) / 2); // B
                row[x * cn + 3] = 255;
            }
            else
            {
                row[x * cn + 0] = (uchar)gx;             // B
                row[x * cn + 1] = (uchar)gy;             // G
                row[x * cn + 2] = (uchar)((255 - gx + gy) / 2); // R
            }
        }
    }
}

static Mat encodeDecodeMjpeg(const Mat& src, Size writerSize, bool isColor,
                             double quality, int nstripes)
{
    const std::string filename = cv::tempfile(".avi");
    const int fourcc = VideoWriter::fourcc('M', 'J', 'P', 'G');
    VideoWriter writer;
    EXPECT_NO_THROW(writer.open(filename, CAP_OPENCV_MJPEG, fourcc, 25.0, writerSize, isColor));
    EXPECT_TRUE(writer.isOpened()) << "failed to open OpenCV MJPEG writer";
    if (quality >= 0)
    {
        EXPECT_TRUE(writer.set(VIDEOWRITER_PROP_QUALITY, quality));
    }
    if (nstripes > 0)
    {
        EXPECT_TRUE(writer.set(VIDEOWRITER_PROP_NSTRIPES, nstripes));
    }

    EXPECT_NO_THROW(writer.write(src));
    EXPECT_NO_THROW(writer.release());

    VideoCapture cap;
    EXPECT_NO_THROW(cap.open(filename, CAP_OPENCV_MJPEG));
    EXPECT_TRUE(cap.isOpened()) << "failed to open OpenCV MJPEG reader: " << filename;

    Mat decoded;
    EXPECT_NO_THROW(cap >> decoded);
    EXPECT_FALSE(decoded.empty());
    EXPECT_EQ(writerSize, decoded.size());
    cap.release();
    EXPECT_EQ(0, remove(filename.c_str()));
    return decoded;
}

typedef tuple<Size, int /*quality*/, int /*nstripes*/> MJPEGAccuracyParam;

class Videoio_MJPEG_Accuracy : public testing::TestWithParam<MJPEGAccuracyParam>
{
};

TEST_P(Videoio_MJPEG_Accuracy, encode_decode)
{
    requireOpenCvMjpeg();

    const Size sz = get<0>(GetParam());
    const int quality = get<1>(GetParam());
    const int nstripes = get<2>(GetParam());

    Mat src(sz, CV_8UC3);
    fillMjpegGradient(src, false);

    const Mat decoded = encodeDecodeMjpeg(src, sz, true, quality, nstripes);
    ASSERT_FALSE(decoded.empty());
    ASSERT_EQ(CV_8UC3, decoded.type());

    const double psnr = cvtest::PSNR(decoded, src);
    // Existing videoio_synthetic MJPEG check is 30 dB. These sizes include
    // leftover MCUs (17/33/641) that hit scalar tails next to the SIMD 16-wide path.
    const double minPsnr = 30.0;
    EXPECT_GT(psnr, minPsnr)
        << "size=" << sz << " Q=" << quality << " stripes=" << nstripes << " PSNR=" << psnr;
}

INSTANTIATE_TEST_CASE_P(
    videoio,
    Videoio_MJPEG_Accuracy,
    testing::Combine(
        testing::Values(
            Size(16, 16),   // exact color MCU (SIMD convertToYUV)
            Size(49, 41),   // SIMD MCU + scalar leftover (not 16-aligned)
            Size(32, 31),   // leftover height
            Size(33, 32),   // leftover width
            Size(64, 48),
            Size(320, 240),
            Size(641, 481)
        ),
        testing::Values(75, 95),
        testing::Values(1, 4)
    )
);

TEST(Videoio_MJPEG, accuracy_constant)
{
    requireOpenCvMjpeg();

    // MCU-aligned so padded 8x8 tails are not mixed with zeros.
    Mat src(Size(96, 64), CV_8UC3, Scalar(12, 180, 240));
    const Mat decoded = encodeDecodeMjpeg(src, src.size(), true, 75, 1);
    ASSERT_EQ(src.size(), decoded.size());
    EXPECT_GT(cvtest::PSNR(decoded, src), 45.0);
    EXPECT_LE(cv::norm(decoded, src, NORM_INF), 4.0);
}

TEST(Videoio_MJPEG, accuracy_rgba)
{
    requireOpenCvMjpeg();

    Mat src(Size(65, 49), CV_8UC4); // leftover MCU; encoder reads RGB from first 3 bytes
    fillMjpegGradient(src, true);
    const Mat decoded = encodeDecodeMjpeg(src, src.size(), true, 75, 1);
    ASSERT_EQ(CV_8UC3, decoded.type());

    Mat expected;
    cvtColor(src, expected, COLOR_RGBA2BGR);
    EXPECT_GT(cvtest::PSNR(decoded, expected), 30.0);
}

TEST(Videoio_MJPEG, accuracy_yuv444p)
{
    requireOpenCvMjpeg();

    const Size frameSize(37, 25); // leftover MCU on YUV444 16-wide SIMD path
    Mat yuv(frameSize.height * 3, frameSize.width, CV_8UC1);
    Mat y = yuv.rowRange(0, frameSize.height);
    Mat u = yuv.rowRange(frameSize.height, frameSize.height * 2);
    Mat v = yuv.rowRange(frameSize.height * 2, frameSize.height * 3);
    for (int r = 0; r < frameSize.height; r++)
    {
        for (int c = 0; c < frameSize.width; c++)
        {
            y.at<uchar>(r, c) = (uchar)((r * 3 + c * 5) & 255);
            u.at<uchar>(r, c) = (uchar)(80 + (c & 31));
            v.at<uchar>(r, c) = (uchar)(160 + (r & 31));
        }
    }

    const Mat decoded = encodeDecodeMjpeg(yuv, frameSize, true, 95, 1);
    ASSERT_EQ(frameSize, decoded.size());
    ASSERT_EQ(CV_8UC3, decoded.type());

    // Color MJPEG is 4:2:0, so chroma is subsampled. Luma should still track the Y plane.
    Mat decodedY;
    cvtColor(decoded, decodedY, COLOR_BGR2GRAY);
    EXPECT_GT(cvtest::PSNR(decodedY, y), 30.0);
}

TEST(Videoio_MJPEG, accuracy_gray_roundtrip)
{
    requireOpenCvMjpeg();

    Mat src(Size(320, 240), CV_8UC1);
    fillMjpegGradient(src, false);
    // One stripe and several stripes share DC prediction, so both must round-trip.
    for (int nstripes : {1, 4})
    {
        const Mat decoded = encodeDecodeMjpeg(src, src.size(), false, 75, nstripes);
        ASSERT_FALSE(decoded.empty()) << "stripes=" << nstripes;
        ASSERT_EQ(src.size(), decoded.size());

        Mat decodedGray;
        if (decoded.channels() == 3)
            cvtColor(decoded, decodedGray, COLOR_BGR2GRAY);
        else
            decodedGray = decoded;

        // Gray samples are level-shifted like luma, so the libjpeg round-trip
        // matches the color gradient check.
        EXPECT_GT(cvtest::PSNR(decodedGray, src), 30.0) << "stripes=" << nstripes;
    }
}

// Every 8x8 block is flat, and neighbouring block levels jump between near-black
// and near-white. Each block then has a large DC delta from its predecessor and no AC
// energy, so a wrong DC predictor (or one not reset per stripe) shows up directly.
static void fillMjpegDcJumps(Mat& frame)
{
    CV_Assert(frame.type() == CV_8UC1);
    static const uchar levels[] = { 16, 240, 48, 208, 128, 0, 255, 96 };
    const int nlevels = (int)(sizeof(levels) / sizeof(levels[0]));
    unsigned state = 12345u;
    for (int by = 0; by < frame.rows; by += 8)
    {
        for (int bx = 0; bx < frame.cols; bx += 8)
        {
            state = state * 1664525u + 1013904223u;
            const uchar v = levels[(state >> 16) % nlevels];
            frame(Rect(bx, by, std::min(8, frame.cols - bx), std::min(8, frame.rows - by))).setTo(v);
        }
    }
    // Force the extreme swing on the first row of blocks regardless of the LCG output.
    for (int bx = 0; bx < frame.cols; bx += 8)
        frame(Rect(bx, 0, std::min(8, frame.cols - bx), std::min(8, frame.rows))).setTo(
            ((bx / 8) & 1) ? 255 : 0);
}

TEST(Videoio_MJPEG, accuracy_gray_dc_jumps)
{
    requireOpenCvMjpeg();

    // 320x240 is 8-aligned, so every block is flat with no padded tails.
    Mat src(Size(320, 240), CV_8UC1);
    fillMjpegDcJumps(src);
    for (int nstripes : {1, 4})
    {
        const Mat decoded = encodeDecodeMjpeg(src, src.size(), false, 95, nstripes);
        ASSERT_FALSE(decoded.empty()) << "stripes=" << nstripes;
        ASSERT_EQ(src.size(), decoded.size());

        Mat decodedGray;
        if (decoded.channels() == 3)
            cvtColor(decoded, decodedGray, COLOR_BGR2GRAY);
        else
            decodedGray = decoded;

        // Flat blocks quantize almost exactly; a drifting DC predictor would
        // offset whole blocks and blow past both limits.
        const double psnr = cvtest::PSNR(decodedGray, src);
        const double maxErr = cv::norm(decodedGray, src, NORM_INF);
        EXPECT_GT(psnr, 40.0) << "stripes=" << nstripes << " PSNR=" << psnr;
        EXPECT_LE(maxErr, 8.0) << "stripes=" << nstripes;
    }
}

TEST(Videoio_MJPEG, accuracy_real_image)
{
    requireOpenCvMjpeg();

    Mat src = imread(cvtest::TS::ptr()->get_data_path() + "../cv/shared/lena.png", IMREAD_COLOR);
    if (src.empty())
        throw SkipTestException("testdata cv/shared/lena.png is not available");

    const Size sizes[] = { Size(128, 128), Size(320, 240), Size(513, 257) };
    for (Size sz : sizes)
    {
        Mat image;
        resize(src, image, sz);
        const Mat decoded = encodeDecodeMjpeg(image, sz, true, 75, 1);
        const double psnr = cvtest::PSNR(decoded, image);
        EXPECT_GT(psnr, 30.0) << "lena " << sz << " PSNR=" << psnr;
    }
}

// Independent scalar replica of Motion JPEG convertToYUV (fixed-point BT.601, 12-bit).
static void mjpegConvertToYUV_ref(int colorspace, int channels, int input_channels,
                                  short* UV_data, short* Y_data, const uchar* pix_data,
                                  int y_limit, int x_limit, int step, int u_plane_ofs, int v_plane_ofs)
{
    const int UV_step = 16;
    const int x_scale = channels > 1 ? 2 : 1;
    const int y_scale = x_scale;
    const int Y_step = x_scale * 8;
    auto descale12 = [](int x) { return (x + (1 << 11)) >> 12; };
    auto yuv_from_rgb = [&](int r, int g, int b, int& Y, int& U, int& V) {
        Y = descale12(r * 1225 + g * 2404 + b * 467) - 128;
        U = descale12(r * -691 + g * -1357 + b * 2048);
        V = descale12(r * 2048 + g * -1715 + b * -333);
    };

    if (channels > 1)
    {
        int i = 0;
        if (colorspace == COLORSPACE_YUV444P)
        {
            for (; i + 2 <= y_limit; i += 2, pix_data += step * 2, Y_data += Y_step * 2, UV_data += UV_step)
            {
                const uchar* pix = pix_data;
                int j = 0;
                for (; j + 2 <= x_limit; j += 2, pix += 2)
                {
                    Y_data[j] = (short)(pix[0] - 128);
                    Y_data[j + 1] = (short)(pix[1] - 128);
                    Y_data[j + Y_step] = (short)(pix[step] - 128);
                    Y_data[j + Y_step + 1] = (short)(pix[step + 1] - 128);
                    UV_data[j >> 1] = (short)(pix[v_plane_ofs] + pix[v_plane_ofs + 1] +
                                              pix[v_plane_ofs + step] + pix[v_plane_ofs + step + 1] - 128 * 4);
                    UV_data[(j >> 1) + 8] = (short)(pix[u_plane_ofs] + pix[u_plane_ofs + 1] +
                                                    pix[u_plane_ofs + step] + pix[u_plane_ofs + step + 1] - 128 * 4);
                }
                for (; j < x_limit; j++, pix += input_channels)
                {
                    Y_data[j] = (short)(pix[0] - 128);
                    Y_data[j + Y_step] = (short)(pix[step] - 128);
                    UV_data[j >> 1] = (short)(UV_data[j >> 1] + pix[v_plane_ofs] + pix[v_plane_ofs + step] - 128 * 2);
                    UV_data[(j >> 1) + 8] = (short)(UV_data[(j >> 1) + 8] + pix[u_plane_ofs] + pix[u_plane_ofs + step] - 128 * 2);
                }
            }
        }
        for (; i < y_limit; i++, pix_data += step, Y_data += Y_step)
        {
            const uchar* pix = pix_data;
            for (int j = 0; j < x_limit; j++, pix += input_channels)
            {
                int y, u, v;
                if (colorspace == COLORSPACE_BGR)
                    yuv_from_rgb(pix[2], pix[1], pix[0], y, u, v);
                else if (colorspace == COLORSPACE_RGBA)
                    yuv_from_rgb(pix[0], pix[1], pix[2], y, u, v);
                else
                {
                    y = pix[0] - 128;
                    u = pix[v_plane_ofs] - 128;
                    v = pix[u_plane_ofs] - 128;
                }
                const int j2 = j >> (x_scale - 1);
                Y_data[j] = (short)y;
                UV_data[j2] = (short)(UV_data[j2] + u);
                UV_data[j2 + 8] = (short)(UV_data[j2 + 8] + v);
            }
            if (((i + 1) & (y_scale - 1)) == 0)
                UV_data += UV_step;
        }
        return;
    }

    for (int i = 0; i < y_limit; i++, pix_data += step, Y_data += Y_step)
    {
        for (int j = 0; j < x_limit; j++)
            Y_data[j] = (short)(pix_data[j] - 128);
    }
}

static void checkConvertToYUV(int colorspace, const Mat& src, int channels, int y_limit, int x_limit)
{
    const int input_channels = src.channels();
    const int x_scale = channels > 1 ? 2 : 1;
    const int Y_step = x_scale * 8;
    const int y_uv = channels > 1 ? (y_limit + 1) / 2 : 0;
    Mat Y(y_limit, Y_step, CV_16SC1, Scalar::all(0));
    Mat UV(std::max(y_uv, 1), 16, CV_16SC1, Scalar::all(0));
    Mat Yref = Y.clone();
    Mat UVref = UV.clone();

    const int u_plane_ofs = (colorspace == COLORSPACE_YUV444P) ? (int)src.step * (src.rows / 3) : 0;
    const int v_plane_ofs = (colorspace == COLORSPACE_YUV444P) ? 2 * u_plane_ofs : 0;

    mjpegConvertToYUV(colorspace, channels, input_channels, UV.ptr<short>(), Y.ptr<short>(),
                      src.ptr<uchar>(), y_limit, x_limit, (int)src.step, u_plane_ofs, v_plane_ofs);
    mjpegConvertToYUV_ref(colorspace, channels, input_channels, UVref.ptr<short>(), Yref.ptr<short>(),
                          src.ptr<uchar>(), y_limit, x_limit, (int)src.step, u_plane_ofs, v_plane_ofs);

    EXPECT_EQ(0, cv::norm(Y, Yref, NORM_INF))
        << "Y mismatch colorspace=" << colorspace << " " << x_limit << "x" << y_limit;
    if (channels > 1)
    {
        EXPECT_EQ(0, cv::norm(UV, UVref, NORM_INF))
            << "UV mismatch colorspace=" << colorspace << " " << x_limit << "x" << y_limit;
    }
}

static const char* mjpegColorspaceName(int colorspace)
{
    switch (colorspace)
    {
    case COLORSPACE_GRAY:    return "GRAY";
    case COLORSPACE_RGBA:    return "RGBA";
    case COLORSPACE_BGR:     return "BGR";
    case COLORSPACE_YUV444P: return "YUV444P";
    default:                 return "UNKNOWN";
    }
}

typedef tuple<Size, int> MJPEG_ConvertToYUV_t;
class Videoio_MJPEG_convertToYUV : public testing::TestWithParam<MJPEG_ConvertToYUV_t> {};

TEST_P(Videoio_MJPEG_convertToYUV, accuracy)
{
    requireOpenCvMjpeg();

    const Size sz = get<0>(GetParam());
    const int colorspace = get<1>(GetParam());

    if (colorspace == COLORSPACE_BGR)
    {
        Mat bgr(sz, CV_8UC3);
        randu(bgr, 0, 256);
        checkConvertToYUV(COLORSPACE_BGR, bgr, 3, sz.height, sz.width);
    }
    else if (colorspace == COLORSPACE_RGBA)
    {
        Mat rgba(sz, CV_8UC4);
        randu(rgba, 0, 256);
        checkConvertToYUV(COLORSPACE_RGBA, rgba, 3, sz.height, sz.width);
    }
    else if (colorspace == COLORSPACE_GRAY)
    {
        Mat gray(Size(std::min(sz.width, 8), sz.height), CV_8UC1);
        randu(gray, 0, 256);
        checkConvertToYUV(COLORSPACE_GRAY, gray, 1, gray.rows, gray.cols);
    }
    else
    {
        Mat yuv(sz.height * 3, sz.width, CV_8UC1);
        randu(yuv, 0, 256);
        checkConvertToYUV(COLORSPACE_YUV444P, yuv, 3, sz.height, sz.width);
    }
}

inline static std::string mjpeg_cvt_name_printer(const testing::TestParamInfo<Videoio_MJPEG_convertToYUV::ParamType>& info)
{
    std::ostringstream os;
    const Size sz = get<0>(info.param);
    os << sz.width << "x" << sz.height << "_" << mjpegColorspaceName(get<1>(info.param));
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, Videoio_MJPEG_convertToYUV,
    testing::Combine(
        testing::Values(
            Size(16, 16), // SIMD 16-wide BGR / YUV444 MCU
            Size(16, 15), // odd leftover row after SIMD pairs
            Size(15, 16), // scalar leftover width
            Size(8, 8),   // gray MCU width; color partial MCU
            Size(7, 3)
        ),
        testing::Values(COLORSPACE_BGR, COLORSPACE_RGBA, COLORSPACE_GRAY, COLORSPACE_YUV444P)
    ),
    mjpeg_cvt_name_printer);

typedef tuple<Size, int /*quality*/, int /*type*/> MJPEG_Encoder_t;
class Videoio_MJPEG_Encoder : public testing::TestWithParam<MJPEG_Encoder_t> {};

TEST_P(Videoio_MJPEG_Encoder, accuracy)
{
    requireOpenCvMjpeg();

    const Size sz = get<0>(GetParam());
    const int quality = get<1>(GetParam());
    const int type = get<2>(GetParam());
    const bool isColor = CV_MAT_CN(type) != 1;

    Mat src(sz, type);
    for (int y = 0; y < sz.height; y++)
    {
        for (int x = 0; x < sz.width; x++)
        {
            const uchar gx = (uchar)((x * 255) / std::max(sz.width - 1, 1));
            const uchar gy = (uchar)((y * 255) / std::max(sz.height - 1, 1));
            const uchar gz = (uchar)(((x + y) * 255) / std::max(sz.width + sz.height - 2, 1));
            if (type == CV_8UC1)
                src.at<uchar>(y, x) = (uchar)((gx + gy) / 2);
            else if (type == CV_8UC4)
                src.at<Vec4b>(y, x) = Vec4b(gx, gy, gz, 255); // RGBA byte order for the encoder
            else
                src.at<Vec3b>(y, x) = Vec3b(gx, gy, gz);
        }
    }

    const Mat one = encodeDecodeMjpeg(src, sz, isColor, quality, 1);
    const Mat many = encodeDecodeMjpeg(src, sz, isColor, quality, 4);
    ASSERT_FALSE(one.empty());
    ASSERT_FALSE(many.empty());
    ASSERT_EQ(sz, one.size());
    ASSERT_EQ(sz, many.size());

    Mat expected = src;
    if (type == CV_8UC1)
        cvtColor(src, expected, COLOR_GRAY2BGR);
    else if (type == CV_8UC4)
        cvtColor(src, expected, COLOR_RGBA2BGR);

    EXPECT_GT(cvtest::PSNR(one, expected), 30.0) << sz << " Q=" << quality;
    EXPECT_GT(cvtest::PSNR(many, expected), 30.0) << sz << " Q=" << quality;
    // Parallel MjpegEncoder stripes share DC prediction; decoded frames must match.
    EXPECT_LE(cv::norm(one, many, NORM_INF), 2.0) << sz << " Q=" << quality;
}

inline static std::string mjpeg_encoder_name_printer(const testing::TestParamInfo<Videoio_MJPEG_Encoder::ParamType>& info)
{
    std::ostringstream os;
    const Size sz = get<0>(info.param);
    const int type = get<2>(info.param);
    os << sz.width << "x" << sz.height << "_Q" << get<1>(info.param) << "_"
       << (type == CV_8UC1 ? "GRAY" : type == CV_8UC4 ? "RGBA" : "BGR");
    return os.str();
}

INSTANTIATE_TEST_CASE_P(videoio, Videoio_MJPEG_Encoder,
    testing::Combine(
        testing::Values(Size(64, 48), Size(320, 240), Size(321, 241)),
        testing::Values(75, 95),
        testing::Values(CV_8UC1, CV_8UC3, CV_8UC4)
    ),
    mjpeg_encoder_name_printer);

}} // namespace
