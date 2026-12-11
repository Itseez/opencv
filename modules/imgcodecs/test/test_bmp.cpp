// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#include "test_precomp.hpp"
#include "test_common.hpp"

#include <vector>

namespace opencv_test { namespace {

// See https://github.com/opencv/opencv/issues/27789
// See https://github.com/opencv/opencv/issues/23233
TEST(Imgcodecs_BMP, encode_decode_over1GB_regression27789)
{
    applyTestTag( CV_TEST_TAG_MEMORY_2GB, CV_TEST_TAG_LONG );

    // Create large Mat over 1GB
    // 20000 px * 18000 px *  24 bpp(3ch) = 1,080,000,000 bytes
    // 1 GiB                              = 1,073,741,824 bytes
    cv::Mat src(20000, 18000, CV_8UC3, cv::Scalar(0,0,0));

    // Encode large BMP file.
    std::vector<uint8_t> buf;
    bool ret = false;
    ASSERT_NO_THROW(ret = cv::imencode(".bmp", src, buf, {}));
    ASSERT_TRUE(ret);

    src.release(); // To reduce usage memory, it is needed.

    // Decode large BMP file.
    cv::Mat dst;
    ASSERT_NO_THROW(dst = cv::imdecode(buf, cv::IMREAD_COLOR));
    ASSERT_FALSE(dst.empty());
}

TEST(Imgcodecs_BMP, write_read_over1GB_regression27789)
{
    // tag CV_TEST_TAG_VERYLONG applied to skip on CI. The test writes ~1GB file.
    applyTestTag( CV_TEST_TAG_MEMORY_2GB, CV_TEST_TAG_VERYLONG );
    string bmpFilename = cv::tempfile(".bmp"); // To remove it, test must use EXPECT_* instead of ASSERT_*.

    // Create large Mat over 1GB
    // 20000 px * 18000 px *  24 bpp(3ch) = 1,080,000,000 bytes
    // 1 GiB                              = 1,073,741,824 bytes
    cv::Mat src(20000, 18000, CV_8UC3, cv::Scalar(0,0,0));

    // Write large BMP file.
    bool ret = false;
    EXPECT_NO_THROW(ret = cv::imwrite(bmpFilename, src, {}));
    EXPECT_TRUE(ret);

    // Read large BMP file.
    cv::Mat dst;
    EXPECT_NO_THROW(dst = cv::imread(bmpFilename, cv::IMREAD_COLOR));
    EXPECT_FALSE(dst.empty());

    remove(bmpFilename.c_str());
}

static void pushU16LE(std::vector<uint8_t>& buf, uint16_t v)
{
    buf.push_back((uint8_t)(v & 0xFF));
    buf.push_back((uint8_t)((v >> 8) & 0xFF));
}

static void pushU32LE(std::vector<uint8_t>& buf, uint32_t v)
{
    buf.push_back((uint8_t)(v & 0xFF));
    buf.push_back((uint8_t)((v >> 8) & 0xFF));
    buf.push_back((uint8_t)((v >> 16) & 0xFF));
    buf.push_back((uint8_t)((v >> 24) & 0xFF));
}

static std::vector<uint8_t> buildBitfieldsBmp(
    int width, int height, int bpp, int dibSize,
    uint32_t rMask, uint32_t gMask, uint32_t bMask, uint32_t aMask,
    const std::vector<uint32_t>& pixelsRowMajor)
{
    const int absH = std::abs(height);
    const int rowBytes = ((width * bpp + 31) / 32) * 4;
    const int maskCount = (dibSize >= 56) ? 4 : 3;
    const uint32_t pixelOffset = 14u + (uint32_t)((dibSize == 40) ? (40 + maskCount * 4) : dibSize);
    const uint32_t fileSize = pixelOffset + (uint32_t)(rowBytes * absH);

    std::vector<uint8_t> buf;
    buf.reserve(fileSize);

    // BITMAPFILEHEADER (14 bytes)
    buf.push_back('B');
    buf.push_back('M');
    pushU32LE(buf, fileSize);
    pushU16LE(buf, 0);
    pushU16LE(buf, 0);
    pushU32LE(buf, pixelOffset);

    // DIB header (first 40 bytes)
    pushU32LE(buf, (uint32_t)dibSize);
    pushU32LE(buf, (uint32_t)width);
    pushU32LE(buf, (uint32_t)height);
    pushU16LE(buf, 1); // planes
    pushU16LE(buf, (uint16_t)bpp);
    pushU32LE(buf, 3); // BI_BITFIELDS
    pushU32LE(buf, (uint32_t)(rowBytes * absH));
    pushU32LE(buf, 2835);
    pushU32LE(buf, 2835);
    pushU32LE(buf, 0); // clrUsed
    pushU32LE(buf, 0); // clrImportant

    // Masks (right after 40-byte header, or inside V2/V3/V4/V5 header)
    pushU32LE(buf, rMask);
    pushU32LE(buf, gMask);
    pushU32LE(buf, bMask);
    if (maskCount == 4)
        pushU32LE(buf, aMask);

    // Remaining V4/V5 header bytes if dibSize > 56
    const int extra = (dibSize > 56) ? (dibSize - 56) : 0;
    for (int i = 0; i < extra; ++i)
        buf.push_back(0);

    CV_Assert((int)buf.size() == (int)pixelOffset);

    // Pixel data (if height > 0, bottom-up; if height < 0, top-down)
    for (int row = 0; row < absH; ++row)
    {
        const int srcRow = (height > 0) ? (absH - 1 - row) : row;
        int written = 0;
        for (int col = 0; col < width; ++col)
        {
            uint32_t px = pixelsRowMajor[(size_t)(srcRow * width + col)];
            if (bpp == 16)
            {
                pushU16LE(buf, (uint16_t)(px & 0xFFFFu));
                written += 2;
            }
            else
            {
                pushU32LE(buf, px);
                written += 4;
            }
        }
        while (written < rowBytes)
        {
            buf.push_back(0);
            ++written;
        }
    }
    return buf;
}

typedef testing::TestWithParam<int> Imgcodecs_BMP_BitfieldsHeaders;

TEST_P(Imgcodecs_BMP_BitfieldsHeaders, bitfields_32bpp_rgba_and_rgb10a2)
{
    const int dibSize = GetParam();
    const int w = 3, h = 2;

    // RGBA8888 order: R=0xFF000000, G=0x00FF0000, B=0x0000FF00, A=0x000000FF
    const std::vector<uint32_t> rgbaPixels = {
        0xFF000080u, 0x00FF00C0u, 0x0000FF40u,
        0x102030FFu, 0xAABBCC00u, 0xFFFFFFFEu
    };
    const std::vector<uint8_t> buf = buildBitfieldsBmp(
        w, h, 32, dibSize,
        0xFF000000u, 0x00FF0000u, 0x0000FF00u, 0x000000FFu,
        rgbaPixels);

    Mat unchanged = cv::imdecode(buf, IMREAD_UNCHANGED);
    ASSERT_FALSE(unchanged.empty());
    ASSERT_EQ(CV_8UC4, unchanged.type());
    ASSERT_EQ(Size(w, h), unchanged.size());

    const uint8_t expectedA00 = (dibSize >= 56) ? 0x80 : 255;
    EXPECT_EQ(Vec4b(0x00, 0x00, 0xFF, expectedA00), unchanged.at<Vec4b>(0, 0));
    EXPECT_EQ(Vec4b(0xFF, 0x00, 0x00, (dibSize >= 56) ? 0x40 : 255), unchanged.at<Vec4b>(0, 2));
    EXPECT_EQ(Vec4b(0x30, 0x20, 0x10, (dibSize >= 56) ? 0xFF : 255), unchanged.at<Vec4b>(1, 0));

    Mat colorBgr = cv::imdecode(buf, IMREAD_COLOR);
    ASSERT_EQ(CV_8UC3, colorBgr.type());
    EXPECT_EQ(Vec3b(0x00, 0x00, 0xFF), colorBgr.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(0xFF, 0x00, 0x00), colorBgr.at<Vec3b>(0, 2));

    Mat colorRgb = cv::imdecode(buf, IMREAD_COLOR_RGB);
    ASSERT_EQ(CV_8UC3, colorRgb.type());
    EXPECT_EQ(Vec3b(0xFF, 0x00, 0x00), colorRgb.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(0x00, 0x00, 0xFF), colorRgb.at<Vec3b>(0, 2));

    Mat gray = cv::imdecode(buf, IMREAD_GRAYSCALE);
    ASSERT_EQ(CV_8UC1, gray.type());
    EXPECT_NEAR(gray.at<uchar>(0, 0), cvRound(0.299 * 255), 1);

    // 10-10-10-2 top-down (height < 0): R=0x3FF, G=0xFFC00, B=0x3FF00000, A=0xC0000000
    const std::vector<uint32_t> rgb10Pixels = {
        0x3FFu,                 // pure R = 255
        (0x3FFu << 10),         // pure G = 255
        (0x3FFu << 20),         // pure B = 255
        0xFFFFFFFFu             // white, A = 255
    };
    const std::vector<uint8_t> buf10 = buildBitfieldsBmp(
        2, -2, 32, dibSize,
        0x000003FFu, 0x000FFC00u, 0x3FF00000u, 0xC0000000u,
        rgb10Pixels);

    Mat m10 = cv::imdecode(buf10, IMREAD_UNCHANGED);
    ASSERT_EQ(CV_8UC4, m10.type());
    EXPECT_EQ(Vec4b(0, 0, 255, (dibSize >= 56) ? 0 : 255), m10.at<Vec4b>(0, 0));
    EXPECT_EQ(Vec4b(0, 255, 0, (dibSize >= 56) ? 0 : 255), m10.at<Vec4b>(0, 1));
    EXPECT_EQ(Vec4b(255, 0, 0, (dibSize >= 56) ? 0 : 255), m10.at<Vec4b>(1, 0));
    EXPECT_EQ(Vec4b(255, 255, 255, 255), m10.at<Vec4b>(1, 1));
}

TEST_P(Imgcodecs_BMP_BitfieldsHeaders, bitfields_16bpp_standard_and_custom_masks)
{
    const int dibSize = GetParam();
    const int w = 3, h = 2; // odd width tests 4-byte scanline padding

    // Standard BGR565: R=0xF800, G=0x07E0, B=0x001F
    const std::vector<uint32_t> bgr565Pixels = {
        0xF800u, 0x07E0u, 0x001Fu,
        0xFFFFu, 0x0000u, 0xF81Fu
    };
    const std::vector<uint8_t> buf565 = buildBitfieldsBmp(
        w, h, 16, dibSize,
        0xF800u, 0x07E0u, 0x001Fu, 0u,
        bgr565Pixels);
    Mat m565 = cv::imdecode(buf565, IMREAD_UNCHANGED);
    ASSERT_EQ(CV_8UC3, m565.type());
    EXPECT_EQ(Vec3b(0, 0, 255), m565.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(0, 255, 0), m565.at<Vec3b>(0, 1));
    EXPECT_EQ(Vec3b(255, 0, 0), m565.at<Vec3b>(0, 2));

    // Standard BGR555: R=0x7C00, G=0x03E0, B=0x001F
    const std::vector<uint32_t> bgr555Pixels = {
        0x7C00u, 0x03E0u, 0x001Fu,
        0x7FFFu, 0x0000u, 0x7C1Fu
    };
    const std::vector<uint8_t> buf555 = buildBitfieldsBmp(
        w, h, 16, dibSize,
        0x7C00u, 0x03E0u, 0x001Fu, 0u,
        bgr555Pixels);
    Mat m555 = cv::imdecode(buf555, IMREAD_UNCHANGED);
    ASSERT_EQ(CV_8UC3, m555.type());
    EXPECT_EQ(Vec3b(0, 0, 255), m555.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(255, 0, 0), m555.at<Vec3b>(0, 2));

    // Custom RGB565 (swapped R and B): R=0x001F, G=0x07E0, B=0xF800
    const std::vector<uint8_t> bufRgb565 = buildBitfieldsBmp(
        w, h, 16, dibSize,
        0x001Fu, 0x07E0u, 0xF800u, 0u,
        bgr565Pixels);
    Mat mRgb565 = cv::imdecode(bufRgb565, IMREAD_COLOR);
    ASSERT_EQ(CV_8UC3, mRgb565.type());
    EXPECT_EQ(Vec3b(255, 0, 0), mRgb565.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(0, 255, 0), mRgb565.at<Vec3b>(0, 1));
    EXPECT_EQ(Vec3b(0, 0, 255), mRgb565.at<Vec3b>(0, 2));

    Mat mRgb565Gray = cv::imdecode(bufRgb565, IMREAD_GRAYSCALE);
    ASSERT_EQ(CV_8UC1, mRgb565Gray.type());
    EXPECT_NEAR(mRgb565Gray.at<uchar>(0, 0), cvRound(0.114 * 255), 1);

    // 16-bit RGBA4444 (top-down): R=0xF000, G=0x0F00, B=0x00F0, A=0x000F
    if (dibSize >= 56)
    {
        const std::vector<uint32_t> rgba4444Pixels = {
            0xF008u, 0x0F0Fu, 0x00F0u,
            0xFFFFu, 0x0000u, 0xF0F5u
        };
        const std::vector<uint8_t> buf4444 = buildBitfieldsBmp(
            w, -h, 16, dibSize,
            0xF000u, 0x0F00u, 0x00F0u, 0x000Fu,
            rgba4444Pixels);
        Mat m4444 = cv::imdecode(buf4444, IMREAD_UNCHANGED);
        ASSERT_EQ(CV_8UC4, m4444.type());
        EXPECT_EQ(Vec4b(0, 0, 255, cvRound(8 * (255.0f / 15.0f))), m4444.at<Vec4b>(0, 0));
        EXPECT_EQ(Vec4b(0, 255, 0, 255), m4444.at<Vec4b>(0, 1));
        EXPECT_EQ(Vec4b(255, 0, 0, 0), m4444.at<Vec4b>(0, 2));
        EXPECT_EQ(Vec4b(255, 255, 255, 255), m4444.at<Vec4b>(1, 0));
    }
}

INSTANTIATE_TEST_CASE_P(Imgcodecs_BMP, Imgcodecs_BMP_BitfieldsHeaders,
    testing::Values(40, 52, 56, 108, 124));

TEST(Imgcodecs_BMP, bitfields_zero_channel_mask_and_invalid_headers)
{
    // 32-bit bitfield with B mask = 0 must apply R/G masks safely without UB
    const std::vector<uint32_t> rgPixels = { 0xFF000000u, 0x00FF0000u };
    const std::vector<uint8_t> bufZeroBlue = buildBitfieldsBmp(
        2, 1, 32, 40,
        0xFF000000u, 0x00FF0000u, 0u, 0u,
        rgPixels);
    Mat mZeroBlue = cv::imdecode(bufZeroBlue, IMREAD_COLOR);
    ASSERT_EQ(CV_8UC3, mZeroBlue.type());
    EXPECT_EQ(Vec3b(0, 0, 255), mZeroBlue.at<Vec3b>(0, 0));
    EXPECT_EQ(Vec3b(0, 255, 0), mZeroBlue.at<Vec3b>(0, 1));

    // 32-bit bitfield with all-zero RGB masks must fall back to plain BGRA
    const std::vector<uint32_t> bgraFallbackPixels = { 0xFF112233u, 0x80445566u };
    const std::vector<uint8_t> bufZeroRgb = buildBitfieldsBmp(
        2, 1, 32, 40,
        0u, 0u, 0u, 0u,
        bgraFallbackPixels);
    Mat mZeroRgb = cv::imdecode(bufZeroRgb, IMREAD_UNCHANGED);
    ASSERT_EQ(CV_8UC4, mZeroRgb.type());
    EXPECT_EQ(Vec4b(0x33, 0x22, 0x11, 0xFF), mZeroRgb.at<Vec4b>(0, 0));
    EXPECT_EQ(Vec4b(0x66, 0x55, 0x44, 0x80), mZeroRgb.at<Vec4b>(0, 1));

    // 16-bit bitfield with all-zero masks must fail cleanly
    const std::vector<uint8_t> bufAllZero = buildBitfieldsBmp(
        2, 1, 16, 40,
        0u, 0u, 0u, 0u,
        { 0u, 0u });
    EXPECT_TRUE(cv::imdecode(bufAllZero, IMREAD_UNCHANGED).empty());
}


}} // namespace
