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
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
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

void loadImage(string path, Mat &img)
{
    img = imread(path, -1);
    ASSERT_FALSE(img.empty()) << "Could not load input image " << path;
}

void checkEqual(Mat img0, Mat img1, double threshold, const string& name)
{
    double max = 1.0;
    minMaxLoc(abs(img0 - img1), NULL, &max);
    ASSERT_FALSE(max > threshold) << "max=" << max << " threshold=" << threshold << " method=" << name;
}

static vector<float> DEFAULT_VECTOR;
void loadExposureSeq(String path, vector<Mat>& images, vector<float>& times = DEFAULT_VECTOR)
{
    std::ifstream list_file((path + "list.txt").c_str());
    ASSERT_TRUE(list_file.is_open());
    string name;
    float val;
    while(list_file >> name >> val) {
        Mat img = imread(path + name);
        ASSERT_FALSE(img.empty()) << "Could not load input image " << path + name;
        images.push_back(img);
        times.push_back(1 / val);
    }
    list_file.close();
}

void loadResponseCSV(String path, Mat& response)
{
    response = Mat(256, 1, CV_32FC3);
    std::ifstream resp_file(path.c_str());
    for(int i = 0; i < 256; i++) {
        for(int c = 0; c < 3; c++) {
            resp_file >> response.at<Vec3f>(i)[c];
            resp_file.ignore(1);
        }
    }
    resp_file.close();
}

TEST(Photo_Tonemap, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/tonemap/";

    Mat img, expected, result;
    loadImage(test_path + "image.hdr", img);
    float gamma = 2.2f;

    Ptr<Tonemap> linear = createTonemap(gamma);
    linear->process(img, result);
    loadImage(test_path + "linear.png", expected);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(result, expected, 3, "Simple");

    Ptr<TonemapDrago> drago = createTonemapDrago(gamma);
    drago->process(img, result);
    loadImage(test_path + "drago.png", expected);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(result, expected, 3, "Drago");

    Ptr<TonemapReinhard> reinhard = createTonemapReinhard(gamma);
    reinhard->process(img, result);
    loadImage(test_path + "reinhard.png", expected);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(result, expected, 3, "Reinhard");

    Ptr<TonemapMantiuk> mantiuk = createTonemapMantiuk(gamma);
    mantiuk->process(img, result);
    loadImage(test_path + "mantiuk.png", expected);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(result, expected, 3, "Mantiuk");
}

TEST(Photo_Tonemap, reinhard_preserves_intensity)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/tonemap/";

    Mat img, first, second;
    loadImage(test_path + "image.hdr", img);
    Mat original = img.clone();

    Ptr<TonemapReinhard> tonemap = createTonemapReinhard(1.0f, 0.0f, 1.0f, 0.0f);
    EXPECT_FLOAT_EQ(0.0f, tonemap->getIntensity());

    tonemap->process(img, first);
    EXPECT_FLOAT_EQ(0.0f, tonemap->getIntensity());

    tonemap->process(img, second);
    EXPECT_FLOAT_EQ(0.0f, tonemap->getIntensity());

    checkEqual(first, second, 0, "Reinhard repeated process");
    checkEqual(img, original, 0, "Reinhard input preservation");
}

TEST(Photo_AlignMTB, regression)
{
    const int TESTS_COUNT = 100;
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "shared/";

    string file_name = folder + "lena.png";
    Mat img;
    loadImage(file_name, img);
    cvtColor(img, img, COLOR_RGB2GRAY);

    int max_bits = 5;
    int max_shift = 32;
    srand(static_cast<unsigned>(time(0)));
    int errors = 0;

    Ptr<AlignMTB> align = createAlignMTB(max_bits);
    RNG rng = theRNG();

    for(int i = 0; i < TESTS_COUNT; i++) {
        Point shift(rng.uniform(0, max_shift), rng.uniform(0, max_shift));
        Mat res;
        align->shiftMat(img, res, shift);
        Point calc = align->calculateShift(img, res);
        errors += (calc != -shift);
    }
    ASSERT_TRUE(errors < 5) << errors << " errors";
}

TEST(Photo_MergeMertens, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    loadExposureSeq((test_path + "exposures/").c_str() , images);

    Ptr<MergeMertens> merge = createMergeMertens();

    Mat result, expected;
    loadImage(test_path + "merge/mertens.png", expected);
    merge->process(images, result);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(expected, result, 3, "Mertens");

    Mat uniform(100, 100, CV_8UC3);
    uniform = Scalar(0, 255, 0);

    images.clear();
    images.push_back(uniform);

    merge->process(images, result);
    result.convertTo(result, CV_8UC3, 255);
    checkEqual(uniform, result, 1e-2f, "Mertens");
}

TEST(Photo_MergeDebevec, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    vector<float> times;
    Mat response;
    loadExposureSeq(test_path + "exposures/", images, times);
    loadResponseCSV(test_path + "exposures/response.csv", response);

    Ptr<MergeDebevec> merge = createMergeDebevec();

    Mat result, expected;
    loadImage(test_path + "merge/debevec.hdr", expected);
    merge->process(images, result, times, response);
    Ptr<Tonemap> map = createTonemap();
    map->process(result, result);
    map->process(expected, expected);
    checkEqual(expected, result, 1e-2f, "Debevec");
}

TEST(Photo_MergeRobertson, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    vector<float> times;
    loadExposureSeq(test_path + "exposures/", images, times);
    Ptr<MergeRobertson> merge = createMergeRobertson();
    Mat result, expected;
    loadImage(test_path + "merge/robertson.hdr", expected);
    merge->process(images, result, times);

    const float eps = 6.f;
    checkEqual(expected, result, eps, "MergeRobertson");
}

TEST(Photo_MergeDebevec, regression_depth_consistency)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images8;
    vector<float> times;
    loadExposureSeq(test_path + "exposures/", images8, times);

    vector<Mat> images16(images8.size()), images32(images8.size());
    for (size_t i = 0; i < images8.size(); ++i)
    {
        images8[i].convertTo(images16[i], CV_16UC3, 257.0);
        images8[i].convertTo(images32[i], CV_32FC3, 1.0 / 255.0);
    }

    Ptr<MergeDebevec> merge = createMergeDebevec();
    Ptr<Tonemap> map = createTonemap();

    Mat hdr8, hdr16, hdr32;
    merge->process(images8,  hdr8,  times);
    merge->process(images16, hdr16, times);
    merge->process(images32, hdr32, times);

    map->process(hdr8,  hdr8);
    map->process(hdr16, hdr16);
    map->process(hdr32, hdr32);

    checkEqual(hdr8, hdr16, 2e-2f, "Debevec realdata 16U vs 8U");
    checkEqual(hdr8, hdr32, 2e-2f, "Debevec realdata 32F vs 8U");
}

TEST(Photo_MergeRobertson, regression_depth_consistency)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images8;
    vector<float> times;
    loadExposureSeq(test_path + "exposures/", images8, times);

    vector<Mat> images16(images8.size()), images32(images8.size());
    for (size_t i = 0; i < images8.size(); ++i)
    {
        images8[i].convertTo(images16[i], CV_16UC3, 257.0);
        images8[i].convertTo(images32[i], CV_32FC3, 1.0 / 255.0);
    }

    Ptr<MergeRobertson> merge = createMergeRobertson();
    Ptr<Tonemap> map = createTonemap();

    Mat hdr8, hdr16, hdr32;
    merge->process(images8,  hdr8,  times);
    merge->process(images16, hdr16, times);
    merge->process(images32, hdr32, times);

    map->process(hdr8,  hdr8);
    map->process(hdr16, hdr16);
    map->process(hdr32, hdr32);

    checkEqual(hdr8, hdr16, 3e-2f, "Robertson realdata 16U vs 8U");
    checkEqual(hdr8, hdr32, 3e-2f, "Robertson realdata 32F vs 8U");
}

TEST(Photo_CalibrateDebevec, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    vector<float> times;
    Mat response, expected;
    loadExposureSeq(test_path + "exposures/", images, times);
    loadResponseCSV(test_path + "calibrate/debevec.csv", expected);
    Ptr<CalibrateDebevec> calibrate = createCalibrateDebevec();
    calibrate->process(images, response, times);
    Mat diff = abs(response - expected);
    diff = diff.mul(1.0f / response);
    double max;
    minMaxLoc(diff, NULL, &max);
    ASSERT_LT(max, 0.15);
}

TEST(Photo_CalibrateDebevec, middle_value_is_fixed)
{
    // the response is normalized by g(LDR_SIZE / 2) = 0, i.e. response(128) == 1
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    vector<float> times;
    Mat response;
    loadExposureSeq(test_path + "exposures/", images, times);
    Ptr<CalibrateDebevec> calibrate = createCalibrateDebevec();
    calibrate->process(images, response, times);
    Vec3f middle = response.at<Vec3f>(128);
    for(int c = 0; c < 3; c++) {
        EXPECT_NEAR(1.0f, middle[c], 1e-3f) << "channel=" << c;
    }
}

TEST(Photo_CalibrateRobertson, regression)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";

    vector<Mat> images;
    vector<float> times;
    Mat response, expected;
    loadExposureSeq(test_path + "exposures/", images, times);
    loadResponseCSV(test_path + "calibrate/robertson.csv", expected);

    Ptr<CalibrateRobertson> calibrate = createCalibrateRobertson();
    calibrate->process(images, response, times);
    checkEqual(expected, response, 1e-1f, "CalibrateRobertson");
}

TEST(Photo_CalibrateRobertson, bug_18180)
{
    vector<Mat> images;
    vector<cv::String> fn;
    string test_path = cvtest::TS::ptr()->get_data_path() + "hdr/exposures/bug_18180/";
    for(int i = 1; i <= 4; ++i)
        images.push_back(imread(test_path + std::to_string(i) + ".jpg"));
    vector<float> times {15.0f, 2.5f, 0.25f, 0.33f};
    Mat response, expected;
    Ptr<CalibrateRobertson> calibrate = createCalibrateRobertson(2, 0.01f);
    calibrate->process(images, response, times);
    Mat response_no_nans = response.clone();
    patchNaNs(response_no_nans);
    // since there should be no NaNs, original response vs. response with NaNs patched should be identical
    EXPECT_EQ(0.0, cv::norm(response, response_no_nans, NORM_L2));
}

TEST(Photo_CalibrateDebevec, bug_24966)
{
    string test_path = string(cvtest::TS::ptr()->get_data_path()) + "hdr/";
    vector<Mat> all_images;
    vector<float> all_times;
    loadExposureSeq(test_path + "exposures/", all_images, all_times);
    vector<Mat> images;
    vector<float> times;
    for (int idx : {1, 2, 3, 4, 5}) {
        images.push_back(all_images[idx]);
        times.push_back(all_times[idx]);
    }
    Ptr<CalibrateDebevec> calibrate = createCalibrateDebevec();
    Mat response, response_ext;
    calibrate->process(images, response, times);

    // #24966: pixels at 0 and 255 get (almost) zero weight, so a fully saturated and a fully black
    // exposure only add zero-weight equations and must not change the response.
    images.push_back(Mat(images[0].size(), images[0].type(), Scalar::all(255)));
    times.push_back(times.front() * 2);
    images.push_back(Mat(images[0].size(), images[0].type(), Scalar::all(0)));
    times.push_back(times[4] / 2);
    calibrate->process(images, response_ext, times);

    double max_diff = cvtest::norm(response.rowRange(15, 240), response_ext.rowRange(15, 240), NORM_INF);
    EXPECT_LT(max_diff, 0.5);
}

static void makeSyntheticExposureSeq(Size sz, int depth, int channels,
                                     std::vector<Mat>& images, std::vector<float>& times)
{
    Mat rad(sz, CV_32FC1);
    theRNG().fill(rad, RNG::UNIFORM, 0.05f, 4.0f);
    times = { 0.25f, 1.0f, 4.0f };
    images.resize(times.size());

    for (size_t i = 0; i < times.size(); ++i)
    {
        Mat ldr32;
        cv::min(rad * times[i], 1.0f, ldr32);
        Mat chImg;
        if (depth == CV_8U)
            ldr32.convertTo(chImg, CV_8UC1, 255.0);
        else if (depth == CV_16U)
            ldr32.convertTo(chImg, CV_16UC1, 65535.0);
        else
            chImg = ldr32;

        if (channels == 1)
        {
            images[i] = chImg;
        }
        else
        {
            std::vector<Mat> ch(channels, chImg);
            cv::merge(ch, images[i]);
        }
    }
}

typedef testing::TestWithParam<int> Photo_HDR_SingleChannel;

TEST_P(Photo_HDR_SingleChannel, merge_debevec_and_robertson_1ch_matches_3ch)
{
    const int depth = GetParam();
    const Size sz(20, 16);
    std::vector<Mat> imgs1, imgs3;
    std::vector<float> times;
    makeSyntheticExposureSeq(sz, depth, 1, imgs1, times);

    imgs3.resize(imgs1.size());
    for (size_t i = 0; i < imgs1.size(); ++i)
    {
        std::vector<Mat> ch(3, imgs1[i]);
        cv::merge(ch, imgs3[i]);
    }

    Ptr<MergeDebevec> debevec = createMergeDebevec();
    Mat hdrDeb1(sz, CV_32FC1, Scalar::all(-999.f)), hdrDeb3;
    debevec->process(imgs1, hdrDeb1, times);
    debevec->process(imgs3, hdrDeb3, times);
    ASSERT_EQ(CV_32FC1, hdrDeb1.type());
    ASSERT_EQ(sz, hdrDeb1.size());
    EXPECT_TRUE(cv::checkRange(hdrDeb1));

    std::vector<Mat> deb3Ch;
    cv::split(hdrDeb3, deb3Ch);
    EXPECT_LE(cvtest::norm(hdrDeb1, deb3Ch[0], NORM_INF), 1e-4);

    Ptr<MergeRobertson> robertson = createMergeRobertson();
    Mat hdrRob1(sz, CV_32FC1, Scalar::all(-999.f)), hdrRob3;
    robertson->process(imgs1, hdrRob1, times);
    robertson->process(imgs3, hdrRob3, times);
    ASSERT_EQ(CV_32FC1, hdrRob1.type());
    ASSERT_EQ(sz, hdrRob1.size());
    EXPECT_TRUE(cv::checkRange(hdrRob1));

    std::vector<Mat> rob3Ch;
    cv::split(hdrRob3, rob3Ch);
    EXPECT_LE(cvtest::norm(hdrRob1, rob3Ch[0], NORM_INF), 1e-4);
}

INSTANTIATE_TEST_CASE_P(Photo_HDR, Photo_HDR_SingleChannel,
    testing::Values(CV_8U, CV_16U, CV_32F));

TEST(Photo_HDR_SingleChannel, calibrate_1ch_noncontinuous_roi_no_nans)
{
    const Size parentSz(40, 36);
    const Rect roiRect(5, 4, 24, 24);
    std::vector<Mat> parent1, rois1, rois3;
    std::vector<float> times;
    makeSyntheticExposureSeq(parentSz, CV_8U, 1, parent1, times);

    for (size_t i = 0; i < parent1.size(); ++i)
    {
        Mat r1 = parent1[i](roiRect);
        ASSERT_FALSE(r1.isContinuous());
        rois1.push_back(r1);
        std::vector<Mat> ch(3, r1);
        Mat r3;
        cv::merge(ch, r3);
        rois3.push_back(r3);
    }

    Ptr<CalibrateRobertson> calRob = createCalibrateRobertson(5, 0.01f);
    Mat respRob1(256, 1, CV_32FC1, Scalar::all(-999.f)), respRob3;
    ASSERT_NO_THROW(calRob->process(rois1, respRob1, times));
    calRob->process(rois3, respRob3, times);

    ASSERT_EQ(CV_32FC1, respRob1.type());
    ASSERT_EQ(Size(1, 256), respRob1.size());
    EXPECT_TRUE(cv::checkRange(respRob1));

    std::vector<Mat> robCh;
    cv::split(respRob3, robCh);
    EXPECT_LE(cvtest::norm(respRob1, robCh[0], NORM_INF), 1e-4);

    Ptr<CalibrateDebevec> calDeb = createCalibrateDebevec(30, 10.f, false);
    Mat respDeb1;
    ASSERT_NO_THROW(calDeb->process(parent1, respDeb1, times));
    ASSERT_EQ(CV_32FC1, respDeb1.type());
    ASSERT_EQ(Size(1, 256), respDeb1.size());
    EXPECT_TRUE(cv::checkRange(respDeb1));
}

TEST(Photo_HDR_TimesValidation, accepts_double_times_and_rejects_invalid_times)
{
    const Size sz(16, 16);
    std::vector<Mat> imgs;
    std::vector<float> timesF;
    makeSyntheticExposureSeq(sz, CV_8U, 1, imgs, timesF);
    std::vector<double> timesD(timesF.begin(), timesF.end());

    Mat debF, debD, robF, robD, calRobF, calRobD, calDebF, calDebD;
    createMergeDebevec()->process(imgs, debF, timesF);
    createMergeDebevec()->process(imgs, debD, timesD);
    EXPECT_LE(cvtest::norm(debF, debD, NORM_INF), 1e-5);

    createMergeRobertson()->process(imgs, robF, timesF);
    createMergeRobertson()->process(imgs, robD, timesD);
    EXPECT_LE(cvtest::norm(robF, robD, NORM_INF), 1e-5);

    createCalibrateRobertson(3, 0.01f)->process(imgs, calRobF, timesF);
    createCalibrateRobertson(3, 0.01f)->process(imgs, calRobD, timesD);
    EXPECT_LE(cvtest::norm(calRobF, calRobD, NORM_INF), 1e-5);

    createCalibrateDebevec(20, 10.f, false)->process(imgs, calDebF, timesF);
    createCalibrateDebevec(20, 10.f, false)->process(imgs, calDebD, timesD);
    EXPECT_LE(cvtest::norm(calDebF, calDebD, NORM_INF), 1e-5);

    std::vector<float> zeroTimes = { 0.0f, 1.0f, 2.0f };
    Mat out;
    EXPECT_THROW(createMergeDebevec()->process(imgs, out, zeroTimes), cv::Exception);
    EXPECT_THROW(createMergeRobertson()->process(imgs, out, zeroTimes), cv::Exception);
    EXPECT_THROW(createCalibrateDebevec()->process(imgs, out, zeroTimes), cv::Exception);
    EXPECT_THROW(createCalibrateRobertson()->process(imgs, out, zeroTimes), cv::Exception);

    std::vector<float> negTimes = { -1.0f, 1.0f, 2.0f };
    EXPECT_THROW(createMergeRobertson()->process(imgs, out, negTimes), cv::Exception);

    // Preserve 2-channel and 4-channel support in Debevec merge/calibrate
    for (int chCount : { 2, 4 })
    {
        std::vector<Mat> multiImgs;
        std::vector<float> multiTimes;
        makeSyntheticExposureSeq(sz, CV_8U, chCount, multiImgs, multiTimes);

        Mat multiResp, multiHdr;
        ASSERT_NO_THROW(createCalibrateDebevec(20, 10.f, false)->process(multiImgs, multiResp, multiTimes));
        EXPECT_EQ(CV_MAKETYPE(CV_32F, chCount), multiResp.type());
        EXPECT_TRUE(cv::checkRange(multiResp));

        ASSERT_NO_THROW(createMergeDebevec()->process(multiImgs, multiHdr, multiTimes, multiResp));
        EXPECT_EQ(CV_MAKETYPE(CV_32F, chCount), multiHdr.type());
        EXPECT_TRUE(cv::checkRange(multiHdr));
    }
}
}} // namespace
