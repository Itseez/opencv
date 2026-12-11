/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"

namespace opencv_test { namespace {

typedef tuple<string, int> File_Mode;
typedef testing::TestWithParam<File_Mode> Imgcodecs_FileMode;

TEST_P(Imgcodecs_FileMode, regression)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    const string filename = root + get<0>(GetParam());
    const int mode = get<1>(GetParam());

    const Mat single = imread(filename, mode);
    ASSERT_FALSE(single.empty());

    vector<Mat> pages;
    ASSERT_TRUE(imreadmulti(filename, pages, mode));
    ASSERT_FALSE(pages.empty());
    const Mat page = pages[0];
    ASSERT_FALSE(page.empty());

    EXPECT_EQ(page.channels(), single.channels());
    EXPECT_EQ(page.depth(), single.depth());
    EXPECT_EQ(page.size().height, single.size().height);
    EXPECT_EQ(page.size().width, single.size().width);
    EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), page, single);
}

const string all_images[] =
{
#if (defined(HAVE_JASPER) && defined(OPENCV_IMGCODECS_ENABLE_JASPER_TESTS)) \
    || defined(HAVE_OPENJPEG)
    "readwrite/Rome.jp2",
    "readwrite/Bretagne2.jp2",
    "readwrite/Bretagne2.jp2",
    "readwrite/Grey.jp2",
    "readwrite/Grey.jp2",
    "readwrite/balloon.j2c",
#endif

#ifdef HAVE_GDCM
    "readwrite/int16-mono1.dcm",
    "readwrite/uint8-mono2.dcm",
    "readwrite/uint16-mono2.dcm",
    "readwrite/uint8-rgb.dcm",
#endif
#if defined(HAVE_PNG) || defined(HAVE_SPNG)
    "readwrite/color_palette_alpha.png",
#endif
#ifdef HAVE_TIFF
    "readwrite/multipage.tif",
#endif
    "readwrite/ordinary.bmp",
    "readwrite/rle8.bmp",
#ifdef HAVE_JPEG
    "readwrite/test_1_c1.jpg",
#endif
#ifdef HAVE_IMGCODEC_HDR
    "readwrite/rle.hdr"
#endif
};

const int basic_modes[] =
{
    IMREAD_UNCHANGED,
    IMREAD_GRAYSCALE,
    IMREAD_COLOR,
    IMREAD_COLOR_RGB,
    IMREAD_ANYDEPTH,
    IMREAD_ANYCOLOR
};

INSTANTIATE_TEST_CASE_P(All, Imgcodecs_FileMode,
                        testing::Combine(
                            testing::ValuesIn(all_images),
                            testing::ValuesIn(basic_modes)));

// GDAL does not support "hdr", "dcm" and has problems with JPEG2000 files (jp2, j2c)
struct notForGDAL {
    bool operator()(const string &name) const {
        const string &ext = name.substr(name.size() - 3, 3);
        return ext == "hdr" || ext == "dcm" || ext == "jp2" || ext == "j2c" ||
                name.find("rle8.bmp") != std::string::npos;
    }
};

inline vector<string> gdal_images()
{
    vector<string> res;
    std::back_insert_iterator< vector<string> > it(res);
    std::remove_copy_if(all_images, all_images + sizeof(all_images)/sizeof(all_images[0]), it, notForGDAL());
    return res;
}

INSTANTIATE_TEST_CASE_P(GDAL, Imgcodecs_FileMode,
                        testing::Combine(
                            testing::ValuesIn(gdal_images()),
                            testing::Values(IMREAD_LOAD_GDAL)));

//==================================================================================================

typedef tuple<string, Size> Ext_Size;
typedef testing::TestWithParam<Ext_Size> Imgcodecs_ExtSize;

TEST_P(Imgcodecs_ExtSize, write_imageseq)
{
    const string ext = get<0>(GetParam());
    const Size size = get<1>(GetParam());
    const Point2i center = Point2i(size.width / 2, size.height / 2);
    const int radius = std::min(size.height, size.width / 4);

    for (int cn = 1; cn <= 4; cn++)
    {
        SCOPED_TRACE(format("channels %d", cn));
        std::vector<int> parameters;
        if (cn == 2)
            continue;
        if (cn == 4 && ext != ".tiff")
            continue;
        if (cn > 1 && (ext == ".pbm" || ext == ".pgm"))
            continue;
        if (cn != 3 && ext == ".ppm")
            continue;
        if (cn == 1 && ext == ".gif")
            continue;
        if (cn == 1 && ext == ".webp")
            continue;
        string filename = cv::tempfile(format("%d%s", cn, ext.c_str()).c_str());

        Mat img_gt(size, CV_MAKETYPE(CV_8U, cn), Scalar::all(0));
        circle(img_gt, center, radius, Scalar::all(255));

#if 1
        if (ext == ".pbm" || ext == ".pgm" || ext == ".ppm")
        {
            parameters.push_back(IMWRITE_PXM_BINARY);
            parameters.push_back(0);
        }
#endif
        ASSERT_TRUE(imwrite(filename, img_gt, parameters));
        Mat img = imread(filename, IMREAD_UNCHANGED);
        ASSERT_FALSE(img.empty());
        EXPECT_EQ(img_gt.size(), img.size());
        EXPECT_EQ(img_gt.channels(), img.channels());
        if (ext == ".pfm") {
            EXPECT_EQ(img_gt.depth(), CV_8U);
            EXPECT_EQ(img.depth(),    CV_32F);
        } else {
            EXPECT_EQ(img_gt.depth(), img.depth());
        }
        EXPECT_EQ(cn, img.channels());


        if (ext == ".jpg")
        {
            // JPEG format does not provide 100% accuracy
            // using fuzzy image comparison
            double n = cvtest::norm(img, img_gt, NORM_L1);
            double expected = 0.07 * img.size().area();
            EXPECT_LT(n, expected);
            EXPECT_PRED_FORMAT2(cvtest::MatComparator(10, 0), img, img_gt);
        }
        else if (ext == ".pfm")
        {
            img_gt.convertTo(img_gt, CV_MAKETYPE(CV_32F, img.channels()));
            double n = cvtest::norm(img, img_gt, NORM_L2);
            EXPECT_LT(n, 1.);
            EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), img, img_gt);
        }
        else if (ext == ".gif")
        {
            // GIF encoder will reduce the number of colors to 256.
            // It is hard to compare image comparison by pixel unit.
            double n = cvtest::norm(img, img_gt, NORM_L1);
            double expected = 0.03 * img.size().area();
            EXPECT_LT(n, expected);
        }
        else
        {
            double n = cvtest::norm(img, img_gt, NORM_L2);
            EXPECT_LT(n, 1.);
            EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), img, img_gt);
        }

#if 0
        imshow("loaded", img);
        waitKey(0);
#else
        EXPECT_EQ(0, remove(filename.c_str()));
#endif
    }
}

const string all_exts[] =
{
#if defined(HAVE_PNG) || defined(HAVE_SPNG)
    ".png",
#endif
#ifdef HAVE_TIFF
    ".tiff",
#endif
#ifdef HAVE_JPEG
    ".jpg",
#endif
    ".bmp",
#ifdef HAVE_IMGCODEC_PXM
    ".pam",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pnm",
#endif
#ifdef HAVE_IMGCODEC_PFM
    ".pfm",
#endif
#ifdef HAVE_IMGCODEC_GIF
    ".gif",
#endif
#ifdef HAVE_WEBP
    ".webp",
#endif
};

vector<Size> all_sizes()
{
    vector<Size> res;
    for (int k = 1; k <= 5; ++k)
        res.push_back(Size(640 * k, 480 * k));
    return res;
}

INSTANTIATE_TEST_CASE_P(All, Imgcodecs_ExtSize,
                        testing::Combine(
                            testing::ValuesIn(all_exts),
                            testing::ValuesIn(all_sizes())));

#ifdef HAVE_IMGCODEC_PXM
typedef testing::TestWithParam<bool> Imgcodecs_pbm;
TEST_P(Imgcodecs_pbm, write_read)
{
    bool binary = GetParam();
    const String ext = "pbm";
    const string full_name = cv::tempfile(ext.c_str());

    Size size(640, 480);
    const Point2i center = Point2i(size.width / 2, size.height / 2);
    const int radius = std::min(size.height, size.width / 4);
    Mat image(size, CV_8UC1, Scalar::all(0));
    circle(image, center, radius, Scalar::all(255));

    vector<int> pbm_params;
    pbm_params.push_back(IMWRITE_PXM_BINARY);
    pbm_params.push_back(binary);

    imwrite( full_name, image, pbm_params );
    Mat loaded = imread(full_name, IMREAD_UNCHANGED);
    ASSERT_FALSE(loaded.empty());

    EXPECT_EQ(0, cvtest::norm(loaded, image, NORM_INF));

    FILE *f = fopen(full_name.c_str(), "rb");
    ASSERT_TRUE(f != NULL);
    ASSERT_EQ('P', getc(f));
    ASSERT_EQ('1' + (binary ? 3 : 0), getc(f));
    fclose(f);
    EXPECT_EQ(0, remove(full_name.c_str()));
}

INSTANTIATE_TEST_CASE_P(All, Imgcodecs_pbm, testing::Bool());
#endif

// See https://github.com/opencv/opencv/issues/27557
typedef testing::TestWithParam<string> Imgcodecs_invalid_key;

TEST_P(Imgcodecs_invalid_key, encode_regression27557)
{
    const string ext = GetParam();
    const int matType = ((ext == ".pbm") || (ext == ".pgm"))? CV_8UC1 : CV_8UC3;
    Mat src(100, 100, matType, Scalar(0, 255, 0));
    std::vector<uchar> buf;
    bool status = false;
    EXPECT_NO_THROW(status = imencode(ext, src, buf, { -1, -1 }));
    EXPECT_TRUE(status);
}

TEST_P(Imgcodecs_invalid_key, write_regression27557)
{
    const string ext = GetParam();
    string fname = tempfile(ext.c_str());

    const int matType = ((ext == ".pbm") || (ext == ".pgm"))? CV_8UC1 : CV_8UC3;
    Mat src(100, 100, matType, Scalar(0, 255, 0));
    std::vector<uchar> buf;
    bool status = false;
    EXPECT_NO_THROW(status = imwrite(fname, src, { -1, -1 }));
    EXPECT_TRUE(status);
    remove(fname.c_str());
}

INSTANTIATE_TEST_CASE_P(All, Imgcodecs_invalid_key, testing::ValuesIn(all_exts));

//==================================================================================================

TEST(Imgcodecs_Bmp, read_rle8)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    Mat rle = imread(root + "readwrite/rle8.bmp");
    ASSERT_FALSE(rle.empty());
    Mat ord = imread(root + "readwrite/ordinary.bmp");
    ASSERT_FALSE(ord.empty());
    EXPECT_LE(cvtest::norm(rle, ord, NORM_L2), 1.e-10);
    EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), rle, ord);
}

TEST(Imgcodecs_Bmp, read_32bit_rgb)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    const string filenameInput = root + "readwrite/test_32bit_rgb.bmp";

    Mat img;
    ASSERT_NO_THROW(img = cv::imread(filenameInput));
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC3, img.type());

    ASSERT_NO_THROW(img = cv::imread(filenameInput, IMREAD_UNCHANGED));
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC3, img.type());

    ASSERT_NO_THROW(img = cv::imread(filenameInput, IMREAD_COLOR | IMREAD_ANYCOLOR | IMREAD_ANYDEPTH));
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC3, img.type());
}

TEST(Imgcodecs_Bmp, rgba_bit_mask)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    const string filenameInput = root + "readwrite/test_rgba_mask.bmp";

    const Mat img = cv::imread(filenameInput, IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC4, img.type());

    const uchar* data = img.ptr();
    ASSERT_EQ(data[3], 255);
}

TEST(Imgcodecs_Bmp, read_32bit_xrgb)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    const string filenameInput = root + "readwrite/test_32bit_xrgb.bmp";

    const Mat img = cv::imread(filenameInput, IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC4, img.type());

    const uchar* data = img.ptr();
    ASSERT_EQ(data[3], 255);
}

TEST(Imgcodecs_Bmp, rgba_scale)
{
    const string root = cvtest::TS::ptr()->get_data_path();
    const string filenameInput = root + "readwrite/test_rgba_scale.bmp";

    Mat img = cv::imread(filenameInput, IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC4, img.type());

    uchar* data = img.ptr();
    ASSERT_EQ(data[0], 255);
    ASSERT_EQ(data[1], 255);
    ASSERT_EQ(data[2], 255);
    ASSERT_EQ(data[3], 255);

    img = cv::imread(filenameInput, IMREAD_COLOR);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC3, img.type());

    img = cv::imread(filenameInput, IMREAD_COLOR_RGB);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC3, img.type());

    data = img.ptr();
    ASSERT_EQ(data[0], 255);
    ASSERT_EQ(data[1], 255);
    ASSERT_EQ(data[2], 255);

    img = cv::imread(filenameInput, IMREAD_GRAYSCALE);
    ASSERT_FALSE(img.empty());
    ASSERT_EQ(CV_8UC1, img.type());

    data = img.ptr();
    ASSERT_EQ(data[0], 255);
}

typedef testing::TestWithParam<ImwriteBMPCompressionFlags> Imgcodecs_bmp_compress;
TEST_P(Imgcodecs_bmp_compress, rgba32bpp)
{
    const ImwriteBMPCompressionFlags comp = GetParam();

    RNG rng = theRNG();
    Mat src(256, 256, CV_8UC4);
    rng.fill(src, RNG::UNIFORM, Scalar(0,0,0,0), Scalar(255,255,255,255));

    vector<uint8_t> buf;
    bool ret = false;
    ASSERT_NO_THROW(ret = cv::imencode(".bmp", src, buf, {IMWRITE_BMP_COMPRESSION, static_cast<int>(comp)}));
    ASSERT_TRUE(ret);

    ASSERT_EQ(buf[0x0e], comp == IMWRITE_BMP_COMPRESSION_RGB ? 40 : 124 ); // the size of header
    ASSERT_EQ(buf[0x0f],  0);
    ASSERT_EQ(buf[0x1c], 32); // the number of bits per pixel = 32
    ASSERT_EQ(buf[0x1d],  0);
    ASSERT_EQ(buf[0x1e], static_cast<int>(comp)); // the compression method
    ASSERT_EQ(buf[0x1f],  0);
    ASSERT_EQ(buf[0x20],  0);
    ASSERT_EQ(buf[0x21],  0);

    Mat dst;
    ASSERT_NO_THROW(dst = cv::imdecode(buf, IMREAD_UNCHANGED));
    ASSERT_FALSE(dst.empty());

    if(comp == IMWRITE_BMP_COMPRESSION_RGB)
    {
        // If BI_RGB is used, output BMP file stores RGB image.
        ASSERT_EQ(CV_8UC3, dst.type());
        Mat srcBGR;
        cv::cvtColor(src, srcBGR, cv::COLOR_BGRA2BGR);
        EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), srcBGR, dst);
    }
    else
    {
        // If BI_BITFIELDS is used, output BMP file stores RGBA image.
        ASSERT_EQ(CV_8UC4, dst.type());
        EXPECT_PRED_FORMAT2(cvtest::MatComparator(0, 0), src, dst);
    }

}
INSTANTIATE_TEST_CASE_P(All,
    Imgcodecs_bmp_compress,
    testing::Values(
        IMWRITE_BMP_COMPRESSION_RGB,
        IMWRITE_BMP_COMPRESSION_BITFIELDS));

#ifdef HAVE_IMGCODEC_HDR
TEST(Imgcodecs_Hdr, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "/readwrite/";
    string name_rle = folder + "rle.hdr";
    string name_no_rle = folder + "no_rle.hdr";
    Mat img_rle = imread(name_rle, -1);
    ASSERT_FALSE(img_rle.empty()) << "Could not open " << name_rle;
    Mat img_no_rle = imread(name_no_rle, -1);
    ASSERT_FALSE(img_no_rle.empty()) << "Could not open " << name_no_rle;

    EXPECT_EQ(cvtest::norm(img_rle, img_no_rle, NORM_INF), 0.0);

    string tmp_file_name = tempfile(".hdr");
    vector<int> param(2);
    param[0] = IMWRITE_HDR_COMPRESSION;
    for(int i = 0; i < 2; i++) {
        param[1] = i;
        imwrite(tmp_file_name, img_rle, param);
        Mat written_img = imread(tmp_file_name, -1);
        EXPECT_EQ(cvtest::norm(written_img, img_rle, NORM_INF), 0.0);
    }
    remove(tmp_file_name.c_str());
}

TEST(Imgcodecs_Hdr, regression_imencode)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "/readwrite/";
    string name = folder + "rle.hdr";
    Mat img_ref = imread(name, -1);
    ASSERT_FALSE(img_ref.empty()) << "Could not open " << name;

    vector<int> params(2);
    params[0] = IMWRITE_HDR_COMPRESSION;
    {
        vector<uchar> buf;
        params[1] = IMWRITE_HDR_COMPRESSION_NONE;
        imencode(".hdr", img_ref, buf, params);
        Mat img = imdecode(buf, -1);
        EXPECT_EQ(cvtest::norm(img_ref, img, NORM_INF), 0.0);
    }
    {
        vector<uchar> buf;
        params[1] = IMWRITE_HDR_COMPRESSION_RLE;
        imencode(".hdr", img_ref, buf, params);
        Mat img = imdecode(buf, -1);
        EXPECT_EQ(cvtest::norm(img_ref, img, NORM_INF), 0.0);
    }
}

#endif

#ifdef HAVE_IMGCODEC_PXM
TEST(Imgcodecs_Pam, read_write)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "readwrite/";
    string filepath = folder + "lena.pam";

    cv::Mat img = cv::imread(filepath);
    ASSERT_FALSE(img.empty());

    std::vector<int> params;
    params.push_back(IMWRITE_PAM_TUPLETYPE);
    params.push_back(IMWRITE_PAM_FORMAT_RGB);

    string writefile = cv::tempfile(".pam");
    EXPECT_NO_THROW(cv::imwrite(writefile, img, params));
    cv::Mat reread = cv::imread(writefile);

    string writefile_no_param = cv::tempfile(".pam");
    EXPECT_NO_THROW(cv::imwrite(writefile_no_param, img));
    cv::Mat reread_no_param = cv::imread(writefile_no_param);

    EXPECT_EQ(0, cvtest::norm(reread, reread_no_param, NORM_INF));
    EXPECT_EQ(0, cvtest::norm(img, reread, NORM_INF));

    remove(writefile.c_str());
    remove(writefile_no_param.c_str());
}

// PAM files written without IMWRITE_PAM_TUPLETYPE have no TUPLTYPE line;
// the reader must still accept 4-channel and 16-bit ones
TEST(Imgcodecs_Pam, read_write_without_tupltype)
{
    for (int type : {CV_8UC4, CV_16UC1, CV_16UC3, CV_16UC4})
    {
        Mat img(4, 5, type);
        randu(img, 0, CV_MAT_DEPTH(type) == CV_8U ? 256 : 65536);

        std::vector<uchar> buf;
        ASSERT_TRUE(imencode(".pam", img, buf)) << typeToString(type);
        Mat decoded = imdecode(buf, IMREAD_UNCHANGED);

        ASSERT_FALSE(decoded.empty()) << typeToString(type);
        EXPECT_EQ(type, decoded.type());
        EXPECT_EQ(0, cvtest::norm(img, decoded, NORM_INF)) << typeToString(type);
    }
}

// PAM stores 3 and 4 channel samples as RGB(A). imread must return OpenCV's
// BGR(A) order (RGB with IMREAD_COLOR_RGB) and imwrite must store RGB(A).
static std::vector<uchar> makePamBuffer(int depth, int maxval, const char* tupltype,
                                        const std::vector<uchar>& pixel)
{
    std::string header = cv::format("P7\nWIDTH 1\nHEIGHT 1\nDEPTH %d\nMAXVAL %d\n", depth, maxval);
    if (tupltype)
        header += cv::format("TUPLTYPE %s\n", tupltype);
    header += "ENDHDR\n";
    std::vector<uchar> buf(header.begin(), header.end());
    buf.insert(buf.end(), pixel.begin(), pixel.end());
    return buf;
}

TEST(Imgcodecs_Pam, decode_rgb_channel_order)
{
    // red = 10, green = 20, blue = 30
    const std::vector<uchar> rgb = makePamBuffer(3, 255, "RGB", {10, 20, 30});
    for (int flags : {IMREAD_COLOR, IMREAD_UNCHANGED})
    {
        Mat m = imdecode(rgb, flags);
        ASSERT_FALSE(m.empty());
        ASSERT_EQ(CV_8UC3, m.type());
        EXPECT_EQ(Vec3b(30, 20, 10), m.at<Vec3b>(0, 0)) << "flags=" << flags;
    }
    {
        Mat m = imdecode(rgb, IMREAD_COLOR_RGB);
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec3b(10, 20, 30), m.at<Vec3b>(0, 0));
    }

    const std::vector<uchar> rgba = makePamBuffer(4, 255, "RGB_ALPHA", {10, 20, 30, 40});
    {
        Mat m = imdecode(rgba, IMREAD_UNCHANGED);
        ASSERT_FALSE(m.empty());
        ASSERT_EQ(CV_8UC4, m.type());
        EXPECT_EQ(Vec4b(30, 20, 10, 40), m.at<Vec4b>(0, 0));
    }
    {
        Mat m = imdecode(rgba, IMREAD_COLOR);
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec3b(30, 20, 10), m.at<Vec3b>(0, 0));
    }
    {
        Mat m = imdecode(rgba, IMREAD_COLOR_RGB);
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec3b(10, 20, 30), m.at<Vec3b>(0, 0));
    }

    // 16-bit samples are big endian: red = 0x0100, green = 0x0200, blue = 0x0300
    const std::vector<uchar> rgb16 = makePamBuffer(3, 65535, "RGB", {1, 0, 2, 0, 3, 0});
    {
        Mat m = imdecode(rgb16, IMREAD_UNCHANGED);
        ASSERT_FALSE(m.empty());
        ASSERT_EQ(CV_16UC3, m.type());
        EXPECT_EQ(Vec3w(768, 512, 256), m.at<Vec3w>(0, 0));
    }
    {
        Mat m = imdecode(rgb16, IMREAD_COLOR);  // 16 bit -> 8 bit
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec3b(3, 2, 1), m.at<Vec3b>(0, 0));
    }
}

// Files without a TUPLTYPE line were written by older OpenCV versions, which
// stored the samples in BGR(A) order. They keep being read as before.
TEST(Imgcodecs_Pam, decode_without_tupltype_keeps_stored_order)
{
    {
        Mat m = imdecode(makePamBuffer(4, 255, NULL, {30, 20, 10, 40}), IMREAD_UNCHANGED);
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec4b(30, 20, 10, 40), m.at<Vec4b>(0, 0));
    }
    {
        Mat m = imdecode(makePamBuffer(3, 255, NULL, {30, 20, 10}), IMREAD_COLOR);
        ASSERT_FALSE(m.empty());
        EXPECT_EQ(Vec3b(30, 20, 10), m.at<Vec3b>(0, 0));
    }
}

TEST(Imgcodecs_Pam, encode_rgb_channel_order)
{
    const std::string endhdr = "ENDHDR\n";
    struct Case { Mat img; std::vector<uchar> payload; const char* tupltype; };
    std::vector<Case> cases;
    cases.push_back({Mat(1, 1, CV_8UC3, Scalar(30, 20, 10)), {10, 20, 30}, "TUPLTYPE RGB\n"});
    cases.push_back({Mat(1, 1, CV_8UC4, Scalar(30, 20, 10, 40)), {10, 20, 30, 40}, "TUPLTYPE RGB_ALPHA\n"});
    cases.push_back({Mat(1, 1, CV_16UC3, Scalar(768, 512, 256)), {1, 0, 2, 0, 3, 0}, "TUPLTYPE RGB\n"});
    for (const Case& c : cases)
    {
        std::vector<uchar> buf;
        ASSERT_TRUE(imencode(".pam", c.img, buf)) << typeToString(c.img.type());
        const std::string s(buf.begin(), buf.end());
        const size_t pos = s.find(endhdr);
        ASSERT_NE(std::string::npos, pos);
        EXPECT_NE(std::string::npos, s.find(c.tupltype)) << typeToString(c.img.type());
        const std::vector<uchar> payload(buf.begin() + pos + endhdr.size(), buf.end());
        EXPECT_EQ(c.payload, payload) << typeToString(c.img.type());

        Mat decoded = imdecode(buf, IMREAD_UNCHANGED);
        ASSERT_FALSE(decoded.empty());
        EXPECT_EQ(c.img.type(), decoded.type());
        EXPECT_EQ(0, cvtest::norm(c.img, decoded, NORM_INF)) << typeToString(c.img.type());
    }

    // single channel images are not affected
    std::vector<uchar> buf;
    ASSERT_TRUE(imencode(".pam", Mat(1, 1, CV_8UC1, Scalar(7)), buf));
    const std::string s(buf.begin(), buf.end());
    EXPECT_EQ(std::string::npos, s.find("TUPLTYPE"));
    EXPECT_EQ(7, buf.back());
}

// Regression test: a 2-channel (GRAYSCALE_ALPHA) PAM decoded as single channel
// used to overflow the output row in basic_conversion() (3 bytes written per
// source pixel into a 1-channel row). Verify it decodes safely and correctly.
TEST(Imgcodecs_Pam, decode_graya_as_gray)
{
    const int width = 9, height = 3;  // odd width to expose off-by-row overflow
    std::string header = cv::format(
        "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 2\nMAXVAL 255\n"
        "TUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n", width, height);

    std::vector<uchar> buf(header.begin(), header.end());
    Mat gray_ref(height, width, CV_8UC1);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            uchar gray  = (uchar)((y * width + x) * 7 + 1);
            uchar alpha = (uchar)(255 - gray);
            gray_ref.at<uchar>(y, x) = gray;
            buf.push_back(gray);   // channel 0: gray
            buf.push_back(alpha);  // channel 1: alpha (must be ignored)
        }

    Mat decoded;
    ASSERT_NO_THROW(decoded = imdecode(buf, IMREAD_GRAYSCALE));
    ASSERT_FALSE(decoded.empty());
    EXPECT_EQ(width, decoded.cols);
    EXPECT_EQ(height, decoded.rows);
    EXPECT_EQ(1, decoded.channels());
    EXPECT_EQ(0, cvtest::norm(gray_ref, decoded, NORM_INF));
}
#endif

#ifdef HAVE_IMGCODEC_PFM
typedef testing::TestWithParam<tuple<int, int> > Imgcodecs_Pfm_ReadMode;

TEST_P(Imgcodecs_Pfm_ReadMode, channel_conversion)
{
    const int channels = get<0>(GetParam());
    const int flags = get<1>(GetParam());
    Mat image(3, 5, CV_MAKETYPE(CV_32F, channels));
    RNG& rng = theRNG();
    rng.fill(image, RNG::UNIFORM, 0, 255);

    const int outputChannels = flags == IMREAD_UNCHANGED || (flags & IMREAD_ANYCOLOR)
        ? channels : (flags & (IMREAD_COLOR | IMREAD_COLOR_RGB)) ? 3 : 1;
    const int outputDepth = flags == IMREAD_UNCHANGED || (flags & IMREAD_ANYDEPTH)
        ? CV_32F : CV_8U;
    Mat expected;
    if (channels == 3 && outputChannels == 1)
        cvtColor(image, expected, COLOR_BGR2GRAY);
    else if (channels == 1 && outputChannels == 3)
        cvtColor(image, expected, COLOR_GRAY2BGR);
    else if (channels == 3 && flags != IMREAD_UNCHANGED && (flags & IMREAD_COLOR_RGB))
        cvtColor(image, expected, COLOR_BGR2RGB);
    else
        image.copyTo(expected);
    expected.convertTo(expected, outputDepth);

    vector<uchar> encoded;
    ASSERT_TRUE(imencode(".pfm", image, encoded));
    Mat decoded(expected.size(), expected.type());
    const uchar* originalData = decoded.data;
    Mat result = imdecode(encoded, flags, &decoded);
    EXPECT_EQ(originalData, decoded.data);
    EXPECT_EQ(decoded.data, result.data);

    ASSERT_FALSE(decoded.empty());
    ASSERT_EQ(expected.type(), decoded.type());
    ASSERT_EQ(expected.size(), decoded.size());
    EXPECT_EQ(0, cvtest::norm(expected, decoded, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(All, Imgcodecs_Pfm_ReadMode, testing::Combine(
    testing::Values(1, 3),
    testing::Values(IMREAD_UNCHANGED, IMREAD_GRAYSCALE, IMREAD_COLOR, IMREAD_COLOR_RGB,
                    IMREAD_ANYDEPTH | IMREAD_GRAYSCALE, IMREAD_ANYDEPTH | IMREAD_COLOR,
                    IMREAD_ANYDEPTH | IMREAD_COLOR_RGB, IMREAD_ANYDEPTH | IMREAD_ANYCOLOR)));

TEST(Imgcodecs_Pfm, read_write)
{
  Mat img = imread(findDataFile("readwrite/lena.pam"));
  ASSERT_FALSE(img.empty());
  img.convertTo(img, CV_32F, 1/255.0f);

  std::vector<int> params;
  string writefile = cv::tempfile(".pfm");
  EXPECT_NO_THROW(cv::imwrite(writefile, img, params));
  cv::Mat reread = cv::imread(writefile, IMREAD_UNCHANGED);

  string writefile_no_param = cv::tempfile(".pfm");
  EXPECT_NO_THROW(cv::imwrite(writefile_no_param, img));
  cv::Mat reread_no_param = cv::imread(writefile_no_param, IMREAD_UNCHANGED);

  EXPECT_EQ(0, cvtest::norm(reread, reread_no_param, NORM_INF));
  EXPECT_EQ(0, cvtest::norm(img, reread, NORM_INF));

  EXPECT_EQ(0, remove(writefile.c_str()));
  EXPECT_EQ(0, remove(writefile_no_param.c_str()));
}
#endif

TEST(Imgcodecs, write_parameter_type)
{
    cv::Mat m(10, 10, CV_8UC1, cv::Scalar::all(0));
    cv::Mat1b m_type = cv::Mat1b::zeros(10, 10);
    string tmp_file = cv::tempfile(".bmp");
    EXPECT_NO_THROW(cv::imwrite(tmp_file, cv::Mat(m * 2))) << "* Failed with cv::Mat";
    EXPECT_NO_THROW(cv::imwrite(tmp_file, m * 2)) << "* Failed with cv::MatExpr";
    EXPECT_NO_THROW(cv::imwrite(tmp_file, m_type)) << "* Failed with cv::Mat_";
    EXPECT_NO_THROW(cv::imwrite(tmp_file, m_type * 2)) << "* Failed with cv::MatExpr(Mat_)";
    cv::Matx<uchar, 10, 10> matx;
    EXPECT_NO_THROW(cv::imwrite(tmp_file, matx)) << "* Failed with cv::Matx";
    EXPECT_EQ(0, remove(tmp_file.c_str()));
}

TEST(Imgcodecs, imdecode_user_buffer)
{
    cv::Mat encoded = cv::Mat::zeros(1, 1024, CV_8UC1);
    cv::Mat user_buffer(1, 1024, CV_8UC1);
    cv::Mat result = cv::imdecode(encoded, IMREAD_ANYCOLOR, &user_buffer);
    EXPECT_TRUE(result.empty());
    // the function does not release user-provided buffer
    EXPECT_FALSE(user_buffer.empty());

    result = cv::imdecode(encoded, IMREAD_ANYCOLOR);
    EXPECT_TRUE(result.empty());
}

#ifdef HAVE_IMGCODEC_PXM
typedef testing::TestWithParam<tuple<int, int, int> > Imgcodecs_Pxm_Maxval;

TEST_P(Imgcodecs_Pxm_Maxval, binary_matches_ascii_maxval)
{
    const int channels = get<0>(GetParam());
    const int maxval = get<1>(GetParam());
    const int mode = get<2>(GetParam());

    // The final sample exceeds maxval where an 8-bit value permits it.
    const int samples[] = {0, maxval / 2, maxval, std::min(maxval + 1, 255)};
    const uchar midpoint = maxval == 1 ? 0 : maxval == 15 ? 119 : 127;
    const uchar expected[] = {0, midpoint, 255, 255};
    const std::string header = cv::format("\n4 1\n%d\n", maxval);
    std::string ascii = std::string(channels == 1 ? "P2" : "P3") + header;
    const std::string binaryHeader = std::string(channels == 1 ? "P5" : "P6") + header;
    std::vector<uchar> binary(binaryHeader.begin(), binaryHeader.end());

    for (int x = 0; x < 4; ++x)
    {
        for (int c = 0; c < channels; ++c)
        {
            ascii += cv::format("%d ", samples[x]);
            binary.push_back(static_cast<uchar>(samples[x]));
        }
    }

    const std::vector<uchar> plain(ascii.begin(), ascii.end());
    const Mat decoded[] = {imdecode(plain, mode), imdecode(binary, mode)};
    const int outputChannels = mode == IMREAD_UNCHANGED ? channels :
                               mode == IMREAD_GRAYSCALE ? 1 : 3;
    for (int encoding = 0; encoding < 2; ++encoding)
    {
        SCOPED_TRACE(encoding == 0 ? "ASCII" : "binary");
        const Mat& image = decoded[encoding];
        ASSERT_FALSE(image.empty());
        ASSERT_EQ(CV_MAKETYPE(CV_8U, outputChannels), image.type());
        ASSERT_EQ(Size(4, 1), image.size());
        for (int x = 0; x < 4; ++x)
            for (int c = 0; c < outputChannels; ++c)
                EXPECT_EQ(expected[x], image.ptr<uchar>(0)[x * outputChannels + c])
                    << "x=" << x << " channel=" << c;
    }
}

INSTANTIATE_TEST_CASE_P(Encodings, Imgcodecs_Pxm_Maxval,
    testing::Combine(testing::Values(1, 3), testing::Values(1, 15, 100, 255),
                     testing::Values(IMREAD_UNCHANGED, IMREAD_GRAYSCALE,
                                     IMREAD_COLOR, IMREAD_COLOR_RGB)));

TEST(Imgcodecs_Pxm, ascii_without_trailing_newline)
{
    // The last sample is the last byte of the file.
    const std::string pgm = "P2\n3 2\n255\n1 2 3\n4 5 6";
    const std::string ppm = "P3\n2 1\n255\n1 2 3 4 5 6";

    Mat gray = imdecode(std::vector<uchar>(pgm.begin(), pgm.end()), IMREAD_UNCHANGED);
    ASSERT_FALSE(gray.empty());
    ASSERT_EQ(CV_8UC1, gray.type());
    ASSERT_EQ(Size(3, 2), gray.size());
    const uchar grayRef[] = {1, 2, 3, 4, 5, 6};
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(grayRef[i], gray.ptr<uchar>(i / 3)[i % 3]) << "i=" << i;

    Mat color = imdecode(std::vector<uchar>(ppm.begin(), ppm.end()), IMREAD_UNCHANGED);
    ASSERT_FALSE(color.empty());
    ASSERT_EQ(CV_8UC3, color.type());
    ASSERT_EQ(Size(2, 1), color.size());
    const uchar colorRef[] = {3, 2, 1, 6, 5, 4};  // BGR order
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(colorRef[i], color.ptr<uchar>(0)[i]) << "i=" << i;
}

TEST(Imgcodecs_Pxm, ascii_truncated_still_fails)
{
    // Fewer samples than the header promises must still be rejected.
    const std::string pgm = "P2\n3 2\n255\n1 2 3\n4 5";
    Mat img = imdecode(std::vector<uchar>(pgm.begin(), pgm.end()), IMREAD_UNCHANGED);
    EXPECT_TRUE(img.empty());
}

#endif

}} // namespace

#if defined(HAVE_OPENEXR) && defined(OPENCV_IMGCODECS_ENABLE_OPENEXR_TESTS)
#include "test_exr.impl.hpp"
#endif
