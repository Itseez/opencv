// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include "npy_blob.hpp"
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/opencl/ocl_defs.hpp>
#include <opencv2/dnn/layer.details.hpp>  // CV_DNN_REGISTER_LAYER_CLASS
#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <atomic>
#include <cstring>

namespace opencv_test { namespace {

TEST(blobRectToImageRect, DNN_PMODE_NULL)
{
    Size inputSize(50 + (rand() % 100) / 4 * 4, 50 + (rand() % 100) / 4 * 4);
    Size imgSize(200 + (rand() % 100) / 4 * 4, 200 + (rand() % 100) / 4 * 4);
    Rect rBlob(inputSize.width / 2 - inputSize.width / 4, inputSize.height / 2 - inputSize.height / 4, inputSize.width / 2, inputSize.height / 2);
    Image2BlobParams paramNet;
    paramNet.scalefactor = Scalar::all(1.f);
    paramNet.size = inputSize;
    paramNet.ddepth = CV_32F;
    paramNet.mean = Scalar();
    paramNet.swapRB = false;
    paramNet.datalayout = DNN_LAYOUT_NHWC;
    paramNet.paddingmode = DNN_PMODE_NULL;
    Rect rOri = paramNet.blobRectToImageRect(rBlob, imgSize);
    Rect rImg = Rect(rBlob.x * (float)imgSize.width / inputSize.width, rBlob.y * (float)imgSize.height / inputSize.height,
        rBlob.width * (float)imgSize.width / inputSize.width, rBlob.height * (float)imgSize.height / inputSize.height);
    ASSERT_EQ(rImg, rOri);
}

TEST(blobRectToImageRect, DNN_PMODE_CROP_CENTER)
{
    Size inputSize(50 + (rand() % 100) / 4 * 4, 50 + (rand() % 100) / 4 * 4);
    Size imgSize(200 + (rand() % 100) / 4 * 4, 200 + (rand() % 100) / 4 * 4);
    Rect rBlob(inputSize.width / 2 - inputSize.width / 4, inputSize.height / 2 - inputSize.height / 4, inputSize.width / 2, inputSize.height / 2);
    Image2BlobParams paramNet;
    paramNet.scalefactor = Scalar::all(1.f);
    paramNet.size = inputSize;
    paramNet.ddepth = CV_32F;
    paramNet.mean = Scalar();
    paramNet.swapRB = false;
    paramNet.datalayout = DNN_LAYOUT_NHWC;
    paramNet.paddingmode = DNN_PMODE_CROP_CENTER;
    Rect rOri = paramNet.blobRectToImageRect(rBlob, imgSize);
    float resizeFactor = std::max(inputSize.width / (float)imgSize.width,
        inputSize.height / (float)imgSize.height);
    Rect rImg = Rect((rBlob.x + 0.5 * (imgSize.width * resizeFactor - inputSize.width)) / resizeFactor, (rBlob.y + 0.5 * (imgSize.height * resizeFactor - inputSize.height)) / resizeFactor,
        rBlob.width / resizeFactor, rBlob.height / resizeFactor);
    ASSERT_EQ(rImg, rOri);
}

TEST(blobRectToImageRect, DNN_PMODE_LETTERBOX)
{
    Size inputSize(50 + (rand() % 100) / 4 * 4, 50 + (rand() % 100) / 4 * 4);
    Size imgSize(200 + (rand() % 100) / 4 * 4, 200 + (rand() % 100) / 4 * 4);
    Rect rBlob(inputSize.width / 2 - inputSize.width / 4, inputSize.height / 2 - inputSize.height / 4, inputSize.width / 2, inputSize.height / 2);
    Image2BlobParams paramNet;
    paramNet.scalefactor = Scalar::all(1.f);
    paramNet.size = inputSize;
    paramNet.ddepth = CV_32F;
    paramNet.mean = Scalar();
    paramNet.swapRB = false;
    paramNet.datalayout = DNN_LAYOUT_NHWC;
    paramNet.paddingmode = DNN_PMODE_LETTERBOX;
    Rect rOri = paramNet.blobRectToImageRect(rBlob, imgSize);
    float resizeFactor = std::min(inputSize.width / (float)imgSize.width,
        inputSize.height / (float)imgSize.height);
    int rh = int(imgSize.height * resizeFactor);
    int rw = int(imgSize.width * resizeFactor);

    int top = (inputSize.height - rh) / 2;
    int left = (inputSize.width - rw) / 2;
    Rect rImg = Rect((rBlob.x - left) / resizeFactor, (rBlob.y - top) / resizeFactor, rBlob.width / resizeFactor, rBlob.height / resizeFactor);
    ASSERT_EQ(rImg, rOri);
}

TEST(blobRectToImageRect, no_resize)
{
    Size imgSize(64, 48);
    Mat img(imgSize, CV_8UC1), img32f;
    randu(img, 0, 256);
    img.convertTo(img32f, CV_32F);
    Rect rBlob(10, 20, 30, 15);
    const ImagePaddingMode modes[] = { DNN_PMODE_NULL, DNN_PMODE_CROP_CENTER, DNN_PMODE_LETTERBOX };
    for (ImagePaddingMode mode : modes)
    {
        // Blob size equal to the image size, or left empty: no resize, crop or padding is applied
        for (const Size& size : { imgSize, Size() })
        {
            SCOPED_TRACE(cv::format("paddingmode=%d size=%dx%d", (int)mode, size.width, size.height));
            Image2BlobParams paramNet;
            paramNet.size = size;
            paramNet.paddingmode = mode;
            Mat blob = blobFromImageWithParams(img, paramNet);
            ASSERT_EQ(0, cvtest::norm(Mat(imgSize, CV_32F, blob.ptr<float>()), img32f, NORM_INF));
            EXPECT_EQ(rBlob, paramNet.blobRectToImageRect(rBlob, imgSize));
        }
    }
}


TEST(blobFromImage_4ch, Regression)
{
    Mat ch[4];
    for (int i = 0; i < 4; i++)
        ch[i] = Mat::ones(10, 10, CV_8U) * i;

    Mat img;
    merge(ch, 4, img);
    Mat blob = dnn::blobFromImage(img, 1., Size(), Scalar(), false, false);

    for (int i = 0; i < 4; i++)
    {
        ch[i] = Mat(img.rows, img.cols, CV_32F, blob.ptr(0, i));
        ASSERT_DOUBLE_EQ(cvtest::norm(ch[i], cv::NORM_INF), i);
    }
}

TEST(blobFromImage, allocated)
{
    int size[] = { 1, 3, 4, 5 };
    Mat img(size[2], size[3], CV_32FC(size[1]));
    Mat blob(4, size, CV_32F);
    void* blobData = blob.data;
    dnn::blobFromImage(img, blob, 1.0 / 255, Size(), Scalar(), false, false);
    ASSERT_EQ(blobData, blob.data);
}

// depth, channels, swapRB, blob depth.
typedef testing::TestWithParam<tuple<int, int, bool, int> > blobFromImage_NCHW_SIMD;

// Non-contiguous image (ROI with odd width) to exercise SIMD tails and row strides.
static void testBlobFromImageNCHW(int depth, int nch, bool swapRB, int ddepth, int rows, int cols)
{
    const Scalar mean = ddepth == CV_32F ? Scalar(1.25, 2.5, 3.75, 5.0) : Scalar();
    const Scalar scale = ddepth == CV_32F ? Scalar(0.5, 0.25, 0.125, 0.0625) : Scalar::all(1.0);

    Mat storage(rows + 2, cols + 3, CV_MAKETYPE(depth, nch));
    randu(storage, depth == CV_8U ? Scalar::all(0) : Scalar::all(-10),
                   depth == CV_8U ? Scalar::all(255) : Scalar::all(10));
    Mat image = storage(Rect(1, 1, cols, rows));

    Image2BlobParams param(scale, Size(), mean, swapRB, ddepth, DNN_LAYOUT_NCHW);
    Mat blob = blobFromImageWithParams(image, param);

    ASSERT_EQ(4, blob.dims);
    ASSERT_EQ(nch, blob.size[1]);
    ASSERT_EQ(ddepth, blob.depth());
    for (int c = 0; c < nch; ++c)
    {
        const int srcChannel = swapRB && nch > 2 ? (c == 0 ? 2 : (c == 2 ? 0 : c)) : c;
        for (int y = 0; y < rows; ++y)
        {
            for (int x = 0; x < cols; ++x)
            {
                const float value = depth == CV_8U
                        ? (float)image.ptr<uchar>(y)[x * nch + srcChannel]
                        : image.ptr<float>(y)[x * nch + srcChannel];
                if (ddepth == CV_32F)
                {
                    const float expected = (value - (float)mean[c]) * (float)scale[c];
                    ASSERT_FLOAT_EQ(expected, blob.ptr<float>(0, c)[y * cols + x])
                            << "c=" << c << " y=" << y << " x=" << x;
                }
                else
                {
                    ASSERT_EQ((uchar)value, blob.ptr<uchar>(0, c)[y * cols + x])
                            << "c=" << c << " y=" << y << " x=" << x;
                }
            }
        }
    }
}

TEST_P(blobFromImage_NCHW_SIMD, TailsAndStrides)
{
    testBlobFromImageNCHW(get<0>(GetParam()), get<1>(GetParam()), get<2>(GetParam()),
                          get<3>(GetParam()), 5, 67);
}

// Large enough to be split into several parallel stripes.
TEST_P(blobFromImage_NCHW_SIMD, ParallelStripes)
{
    testBlobFromImageNCHW(get<0>(GetParam()), get<1>(GetParam()), get<2>(GetParam()),
                          get<3>(GetParam()), 257, 389);
}

INSTANTIATE_TEST_CASE_P(/**/, blobFromImage_NCHW_SIMD,
    testing::Values(
        make_tuple(CV_8U, 1, false, CV_32F),
        make_tuple(CV_8U, 1, true, CV_32F),
        make_tuple(CV_8U, 3, false, CV_32F),
        make_tuple(CV_8U, 3, true, CV_32F),
        make_tuple(CV_8U, 4, false, CV_32F),
        make_tuple(CV_8U, 4, true, CV_32F),
        make_tuple(CV_32F, 1, false, CV_32F),
        make_tuple(CV_32F, 1, true, CV_32F),
        make_tuple(CV_32F, 3, false, CV_32F),
        make_tuple(CV_32F, 3, true, CV_32F),
        make_tuple(CV_32F, 4, false, CV_32F),
        make_tuple(CV_32F, 4, true, CV_32F),
        make_tuple(CV_8U, 1, false, CV_8U),
        make_tuple(CV_8U, 1, true, CV_8U),
        make_tuple(CV_8U, 3, false, CV_8U),
        make_tuple(CV_8U, 3, true, CV_8U),
        make_tuple(CV_8U, 4, false, CV_8U),
        make_tuple(CV_8U, 4, true, CV_8U)
    )
);

// Default mean/scale must reproduce the input values exactly (no normalization shortcut needed).
typedef testing::TestWithParam<tuple<int, int> > blobFromImage_NCHW_Default;

TEST_P(blobFromImage_NCHW_Default, ExactCopy)
{
    const int depth = get<0>(GetParam());
    const int nch = get<1>(GetParam());
    const int rows = 5, cols = 67;

    Mat image(rows, cols, CV_MAKETYPE(depth, nch));
    randu(image, depth == CV_8U ? Scalar::all(0) : Scalar::all(-10),
                 depth == CV_8U ? Scalar::all(255) : Scalar::all(10));

    Mat blob = blobFromImage(image);

    ASSERT_EQ(CV_32F, blob.depth());
    std::vector<Mat> planes;
    split(image, planes);
    for (int c = 0; c < nch; ++c)
    {
        Mat plane(rows, cols, CV_32F, blob.ptr<float>(0, c));
        Mat expected;
        planes[c].convertTo(expected, CV_32F);
        EXPECT_EQ(0, cvtest::norm(plane, expected, NORM_INF)) << "c=" << c;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, blobFromImage_NCHW_Default,
    testing::Combine(testing::Values(CV_8U, CV_32F), testing::Values(1, 3, 4)));

// Depths without a dedicated SIMD kernel go through the generic packing path; it must produce
// the same layout and normalization as the SIMD ones, also across parallel stripes and batches.
typedef testing::TestWithParam<tuple<int, int, bool, int> > blobFromImages_GenericDepth;

TEST_P(blobFromImages_GenericDepth, MatchesReference)
{
    const int depth = get<0>(GetParam());
    const int nch = get<1>(GetParam());
    const bool swapRB = get<2>(GetParam());
    const int ddepth = get<3>(GetParam());
    const Scalar mean = ddepth == CV_32F ? Scalar(1.25, 2.5, 3.75, 5.0) : Scalar();
    const Scalar scale = ddepth == CV_32F ? Scalar(0.5, 0.25, 0.125, 0.0625) : Scalar::all(1.0);
    const int rows = 131, cols = 67;

    std::vector<Mat> images;
    for (int k = 0; k < 3; ++k)
    {
        // Odd-sized ROI of a larger buffer: non-continuous rows.
        // Integral values so that 8U blobs are exact for every input depth.
        Mat ints(rows + 2, cols + 3, CV_MAKETYPE(CV_32S, nch)), storage;
        randu(ints, Scalar::all(0), Scalar::all(100));
        ints.convertTo(storage, CV_MAKETYPE(depth, nch));
        images.push_back(storage(Rect(1, 1, cols, rows)));
    }

    Image2BlobParams param(scale, Size(), mean, swapRB, ddepth, DNN_LAYOUT_NCHW);
    Mat blob = blobFromImagesWithParams(images, param);

    ASSERT_EQ(4, blob.dims);
    ASSERT_EQ((int)images.size(), blob.size[0]);
    ASSERT_EQ(nch, blob.size[1]);
    ASSERT_EQ(ddepth, blob.depth());

    for (int k = 0; k < (int)images.size(); ++k)
    {
        std::vector<Mat> planes;
        split(images[k], planes);
        for (int c = 0; c < nch; ++c)
        {
            const int srcChannel = swapRB && nch > 2 ? (c == 0 ? 2 : (c == 2 ? 0 : c)) : c;
            Mat expected;
            planes[srcChannel].convertTo(expected, CV_32F);
            expected = (expected - mean[c]) * scale[c];
            expected.convertTo(expected, ddepth);
            Mat plane(rows, cols, ddepth, blob.ptr(k, c));
            EXPECT_EQ(0, cvtest::norm(plane, expected, NORM_INF)) << "k=" << k << " c=" << c;
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, blobFromImages_GenericDepth,
    testing::Combine(testing::Values(CV_8S, CV_16U, CV_16S, CV_32S, CV_64F),
                     testing::Values(1, 3, 4), testing::Values(false, true),
                     testing::Values(CV_32F, CV_8U)));

// A batch is one parallel range over all rows of all images, so stripes can cross image
// boundaries. Each image of the batch must match the single-image result exactly.
typedef testing::TestWithParam<tuple<int, int, bool, int> > blobFromImages_CrossBoundary;

TEST_P(blobFromImages_CrossBoundary, MatchesSingleImage)
{
    const int depth = get<0>(GetParam());
    const int nch = get<1>(GetParam());
    const bool swapRB = get<2>(GetParam());
    const int ddepth = get<3>(GetParam());
    const Scalar mean = ddepth == CV_32F ? Scalar(1.25, 2.5, 3.75, 5.0) : Scalar();
    const Scalar scale = ddepth == CV_32F ? Scalar(0.5, 0.25, 0.125, 0.0625) : Scalar::all(1.0);
    // Equal sizes are required within a batch. 3 x 257 x 389 gives several stripes, and
    // 257 rows per image is not a multiple of the stripe height, so stripes cross boundaries.
    std::vector<Mat> images;
    for (int k = 0; k < 3; ++k)
    {
        Mat img(257, 389, CV_MAKETYPE(depth, nch));
        randu(img, depth == CV_8U ? Scalar::all(0) : Scalar::all(-10),
                   depth == CV_8U ? Scalar::all(255) : Scalar::all(10));
        images.push_back(img);
    }

    Image2BlobParams param(scale, Size(), mean, swapRB, ddepth, DNN_LAYOUT_NCHW);
    Mat batch = blobFromImagesWithParams(images, param);
    ASSERT_EQ((int)images.size(), batch.size[0]);

    const size_t imageBytes = (size_t)nch * batch.size[2] * batch.size[3] * batch.elemSize1();
    for (size_t k = 0; k < images.size(); ++k)
    {
        Mat single = blobFromImageWithParams(images[k], param);
        ASSERT_EQ(0, memcmp(single.data, batch.data + k * imageBytes, imageBytes))
            << "image " << k << " (" << images[k].rows << " rows)";
    }
}

INSTANTIATE_TEST_CASE_P(/**/, blobFromImages_CrossBoundary,
    testing::Combine(testing::Values(CV_8U, CV_32F), testing::Values(1, 3, 4),
                     testing::Values(false, true), testing::Values(CV_32F, CV_8U)));

TEST(imagesFromBlob, Regression)
{
    int nbOfImages = 8;

    std::vector<cv::Mat> inputImgs(nbOfImages);
    for (int i = 0; i < nbOfImages; i++)
    {
        inputImgs[i] = cv::Mat::ones(100, 100, CV_32FC3);
        cv::randu(inputImgs[i], cv::Scalar::all(0), cv::Scalar::all(1));
    }

    cv::Mat blob = cv::dnn::blobFromImages(inputImgs, 1., cv::Size(), cv::Scalar(), false, false);
    std::vector<cv::Mat> outputImgs;
    cv::dnn::imagesFromBlob(blob, outputImgs);

    for (int i = 0; i < nbOfImages; i++)
    {
        EXPECT_EQ(0, cvtest::norm(inputImgs[i], outputImgs[i], NORM_INF))
            << "i=" << i
            << " inputImgs[i]=" << inputImgs[i].size
            << " outputImgs[i]=" << outputImgs[i].size;
    }
}

TEST(blobFromImageWithParams_4ch, NHWC_scalar_scale)
{
    Mat img(10, 10, CV_8UC4, cv::Scalar(0, 1, 2, 3));
    std::vector<double> factorVec = { 0.1, 0.2, 0.3, 0.4 };

    Scalar scalefactor(factorVec[0], factorVec[1], factorVec[2], factorVec[3]);

    Image2BlobParams param;
    param.scalefactor = scalefactor;
    param.datalayout = DNN_LAYOUT_NHWC;
    Mat blob = dnn::blobFromImageWithParams(img, param); // [1, 10, 10, 4]

    float* blobPtr = blob.ptr<float>(0);
    std::vector<float> targetVec = { (float)factorVec[0] * 0, (float)factorVec[1] * 1, (float)factorVec[2] * 2, (float)factorVec[3] * 3 }; // Target Value.
    for (int hi = 0; hi < 10; hi++)
    {
        for (int wi = 0; wi < 10; wi++)
        {
            float* hwPtr = blobPtr + hi * 10 * 4 + wi * 4;

            // Check equal
            EXPECT_NEAR(hwPtr[0], targetVec[0], 1e-5);
            EXPECT_NEAR(hwPtr[1], targetVec[1], 1e-5);
            EXPECT_NEAR(hwPtr[2], targetVec[2], 1e-5);
            EXPECT_NEAR(hwPtr[3], targetVec[3], 1e-5);
        }
    }
}

TEST(blobFromImageWithParams_CustomPadding, letter_box)
{
    Mat img(40, 20, CV_8UC4, Scalar(0, 1, 2, 3));

    // Custom padding value that you have added
    Scalar customPaddingValue(5, 6, 7, 8); // Example padding value

    Size targetSize(20, 20);

    Mat targetImg = img.clone();

    cv::copyMakeBorder(
        targetImg, targetImg, 0, 0,
        targetSize.width / 2,
        targetSize.width / 2,
        BORDER_CONSTANT,
        customPaddingValue);

    // Set up Image2BlobParams with your new functionality
    Image2BlobParams param;
    param.size = targetSize;
    param.paddingmode = DNN_PMODE_LETTERBOX;
    param.borderValue = customPaddingValue; // Use your new feature here

    // Create blob with custom padding
    Mat blob = dnn::blobFromImageWithParams(img, param);

    // Create target blob for comparison
    Mat targetBlob = dnn::blobFromImage(targetImg, 1.0, targetSize);

    EXPECT_EQ(0, cvtest::norm(targetBlob, blob, NORM_INF));
}

TEST(blobFromImageWithParams_4ch, letter_box)
{
    Mat img(40, 20, CV_8UC4, cv::Scalar(0, 1, 2, 3));

    // Construct target mat.
    Mat targetCh[4];
    // The letterbox will add zero at the left and right of output blob.
    // After the letterbox, every row data would have same value showing as valVec.
    std::vector<uint8_t> valVec = { 0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0 };
    Mat rowM(1, 20, CV_8UC1, valVec.data());

    for (int i = 0; i < 4; i++)
    {
        targetCh[i] = rowM * i;
    }

    Mat targetImg;
    merge(targetCh, 4, targetImg);
    Size targeSize(20, 20);

    Image2BlobParams param;
    param.size = targeSize;
    param.paddingmode = DNN_PMODE_LETTERBOX;
    Mat blob = dnn::blobFromImageWithParams(img, param);
    Mat targetBlob = dnn::blobFromImage(targetImg, 1.0, targeSize); // only convert data from uint8 to float32.
    EXPECT_EQ(0, cvtest::norm(targetBlob, blob, NORM_INF));
}

TEST(blobFromImagesWithParams_4ch, multi_image)
{
    Mat img(10, 10, CV_8UC4, cv::Scalar(0, 1, 2, 3));
    Scalar scalefactor(0.1, 0.2, 0.3, 0.4);

    Image2BlobParams param;
    param.scalefactor = scalefactor;
    param.datalayout = DNN_LAYOUT_NHWC;

    Mat blobs = blobFromImagesWithParams(std::vector<Mat> { img, 2 * img }, param);
    vector<Range> ranges;
    ranges.push_back(Range(0, 1));
    ranges.push_back(Range(0, blobs.size[1]));
    ranges.push_back(Range(0, blobs.size[2]));
    ranges.push_back(Range(0, blobs.size[3]));
    Mat blob0 = blobs(ranges);
    ranges[0] = Range(1, 2);
    Mat blob1 = blobs(ranges);

    EXPECT_EQ(0, cvtest::norm(2 * blob0, blob1, NORM_INF));
}

TEST(readNet, Regression)
{
    Net net = readNet(findDataFile("dnn/onnx/models/squeezenet.onnx", false));
    EXPECT_FALSE(net.empty());
    net = readNet(findDataFile("dnn/onnx/models/ssd_mobilenet_v1_coco.onnx", false));
    EXPECT_FALSE(net.empty());
}

TEST(readNet, do_not_call_setInput)  // https://github.com/opencv/opencv/issues/16618
{
    // 1. load network
    Net net = readNet(findDataFile("dnn/onnx/models/squeezenet.onnx", false));

    // 2. mistake: no inputs are specified through .setInput()

    // 3. try inference
    Mat res;
    EXPECT_THROW(
    {
        res = net.forward();  // no inputs after loading => should fail
    }, cv::Exception);
    EXPECT_TRUE(res.empty()) << res.size;
}

TEST(Net, empty_forward_18392)
{
    cv::dnn::Net net;
    Mat image(Size(512, 512), CV_8UC3, Scalar::all(0));
    Mat inputBlob = cv::dnn::blobFromImage(image, 1.0, Size(512, 512), Scalar(0,0,0), true, false);
    net.setInput(inputBlob);
    EXPECT_ANY_THROW(Mat output = net.forward());
}

#ifdef HAVE_INF_ENGINE
static
void test_readNet_IE_do_not_call_setInput(Backend backendId)
{
    const Target targetId = DNN_TARGET_CPU;

    const std::string& model = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& proto = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net net = readNet(model, proto);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);

    // 2. mistake: no inputs are specified through .setInput()

    // 3. try inference
    Mat res;
    EXPECT_THROW(
    {
        res = net.forward();  // no inputs after loading => should fail
    }, cv::Exception);
    EXPECT_TRUE(res.empty()) << res.size;
}

#ifdef HAVE_DNN_IE_NN_BUILDER_2019
TEST(readNet, do_not_call_setInput_IE_NN_BUILDER_2019)
{
    test_readNet_IE_do_not_call_setInput(DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019);
}
#endif
#ifdef HAVE_DNN_NGRAPH
TEST(readNet, do_not_call_setInput_IE_NGRAPH)
{
    test_readNet_IE_do_not_call_setInput(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH);
}
#endif
#endif  // HAVE_INF_ENGINE

typedef testing::TestWithParam<tuple<Backend, Target> > dump;
TEST_P(dump, Regression)
{
    const int backend  = get<0>(GetParam());
    const int target   = get<1>(GetParam());
    Net net = readNet(findDataFile("dnn/onnx/models/squeezenet.onnx", false));

    int size[] = {1, 3, 227, 227};
    Mat input = cv::Mat::ones(4, size, CV_32F);
    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    EXPECT_FALSE(net.dump().empty());
    net.forward();
    EXPECT_FALSE(net.dump().empty());
}

INSTANTIATE_TEST_CASE_P(/**/, dump, dnnBackendsAndTargets());

class FirstCustomLayer CV_FINAL : public Layer
{
public:
    FirstCustomLayer(const LayerParams &params) : Layer(params) {}

    static Ptr<Layer> create(LayerParams& params)
    {
        return Ptr<Layer>(new FirstCustomLayer(params));
    }

    void forward(InputArrayOfArrays, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> outputs;
        outputs_arr.getMatVector(outputs);
        outputs[0].setTo(1);
    }
};

class SecondCustomLayer CV_FINAL : public Layer
{
public:
    SecondCustomLayer(const LayerParams &params) : Layer(params) {}

    static Ptr<Layer> create(LayerParams& params)
    {
        return Ptr<Layer>(new SecondCustomLayer(params));
    }

    void forward(InputArrayOfArrays, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> outputs;
        outputs_arr.getMatVector(outputs);
        outputs[0].setTo(2);
    }
};

TEST(LayerFactory, custom_layers)
{
    LayerParams lp;
    lp.name = "name";
    lp.type = "CustomType";

    Mat inp(1, 1, CV_32FC1);
    for (int i = 0; i < 3; ++i)
    {
        if (i == 0)      { CV_DNN_REGISTER_LAYER_CLASS(CustomType, FirstCustomLayer); }
        else if (i == 1) { CV_DNN_REGISTER_LAYER_CLASS(CustomType, SecondCustomLayer); }
        else if (i == 2) { LayerFactory::unregisterLayer("CustomType"); }

        Net net;
        net.addLayerToPrev(lp.name, lp.type, lp);

        net.setInput(inp);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        Mat output = net.forward();

        if (i == 0)      { EXPECT_EQ(output.at<float>(0), 1); }
        else if (i == 1) { EXPECT_EQ(output.at<float>(0), 2); }
        else if (i == 2) { EXPECT_EQ(output.at<float>(0), 1); }
    }
    LayerFactory::unregisterLayer("CustomType");
}

typedef testing::TestWithParam<tuple<float, Vec3f, int, tuple<Backend, Target> > > setInput;
TEST_P(setInput, normalization)
{
    const float kScale = get<0>(GetParam());
    const Scalar kMean = get<1>(GetParam());
    const int dtype    = get<2>(GetParam());
    const int backend  = get<0>(get<3>(GetParam()));
    const int target   = get<1>(get<3>(GetParam()));
    const bool kSwapRB = true;

    if(backend == DNN_BACKEND_CUDA)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA);
    if (backend == DNN_BACKEND_OPENCV && target == DNN_TARGET_OPENCL_FP16 && dtype != CV_32F)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_OPENCL_FP16);
    if (backend == DNN_BACKEND_VKCOM && dtype != CV_32F)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_VULKAN);

    Mat inp(5, 5, CV_8UC3);
    randu(inp, 0, 255);
    Mat ref = blobFromImage(inp, kScale, Size(), kMean, kSwapRB, /*crop*/false);

    LayerParams lp;
    Net net;
    net.addLayerToPrev("testLayer", "Identity", lp);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat blob = blobFromImage(inp, 1.0, Size(), Scalar(), kSwapRB, /*crop*/false, dtype);
    ASSERT_EQ(blob.type(), dtype);
    net.setInput(blob, "", kScale, kMean);
    Mat out = net.forward();
    ASSERT_EQ(out.type(), CV_32F);
    normAssert(ref, out, "", 4e-4, 1e-3);
}

INSTANTIATE_TEST_CASE_P(/**/, setInput, Combine(
  Values(1.0f, 1.0 / 127.5),
  Values(Vec3f(), Vec3f(50, 50, 50), Vec3f(10, 50, 140)),
  Values(CV_32F),
  dnnBackendsAndTargets()
));

class CustomLayerWithDeprecatedForward CV_FINAL : public Layer
{
public:
    CustomLayerWithDeprecatedForward(const LayerParams &params) : Layer(params) {}

    static Ptr<Layer> create(LayerParams& params)
    {
        return Ptr<Layer>(new CustomLayerWithDeprecatedForward(params));
    }

    virtual void forward(std::vector<Mat*> &inputs, std::vector<Mat> &outputs, std::vector<Mat> &internals) CV_OVERRIDE
    {
        CV_Assert_N(inputs[0]->depth() == CV_32F, outputs[0].depth() == CV_32F);
        cv::add(*inputs[0], 0.5f, outputs[0]);
    }
};

class CustomLayerWithDeprecatedForwardAndFallback CV_FINAL : public Layer
{
public:
    CustomLayerWithDeprecatedForwardAndFallback(const LayerParams &params) : Layer(params) {}

    static Ptr<Layer> create(LayerParams& params)
    {
        return Ptr<Layer>(new CustomLayerWithDeprecatedForwardAndFallback(params));
    }

    void forward(InputArrayOfArrays inputs, OutputArrayOfArrays outputs, OutputArrayOfArrays internals) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        CV_OCL_RUN(preferableTarget == DNN_TARGET_OPENCL || preferableTarget == DNN_TARGET_OPENCL_FP16,
                   forward_ocl(inputs, outputs, internals));

        Layer::forward_fallback(inputs, outputs, internals);
    }

    virtual void forward(std::vector<Mat*> &inputs, std::vector<Mat> &outputs, std::vector<Mat> &internals) CV_OVERRIDE
    {
        CV_Assert_N(inputs[0]->depth() == CV_32F, outputs[0].depth() == CV_32F);
        cv::add(*inputs[0], 0.5f, outputs[0]);
    }

#ifdef HAVE_OPENCL
    bool forward_ocl(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr)
    {
        if (inputs_arr.depth() != CV_32F)
            return false;

        std::vector<UMat> inputs;
        std::vector<UMat> outputs;
        inputs_arr.getUMatVector(inputs);
        outputs_arr.getUMatVector(outputs);
        cv::add(inputs[0], 0.5f, outputs[0]);
        return true;
    }
#endif
};

typedef testing::TestWithParam<tuple<Backend, Target> > DeprecatedForward;
TEST_P(DeprecatedForward, CustomLayer)
{
    const int backend  = get<0>(GetParam());
    const int target   = get<1>(GetParam());

    Mat inp(5, 5, CV_32FC1);
    randu(inp, -1.0f, 1.0f);
    inp = blobFromImage(inp);

    CV_DNN_REGISTER_LAYER_CLASS(CustomType, CustomLayerWithDeprecatedForward);
    try
    {
        LayerParams lp;
        Net net;
        net.addLayerToPrev("testLayer", "CustomType", lp);
        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        net.setInput(inp);
        Mat out = net.forward();
        normAssert(out, inp + 0.5f, "", 2e-4, 7e-4);
    }
    catch (...)
    {
        LayerFactory::unregisterLayer("CustomType");
        throw;
    }
    LayerFactory::unregisterLayer("CustomType");
}

TEST_P(DeprecatedForward, CustomLayerWithFallback)
{
    const int backend  = get<0>(GetParam());
    const int target   = get<1>(GetParam());

    Mat inp(5, 5, CV_32FC1);
    randu(inp, -1.0f, 1.0f);
    inp = blobFromImage(inp);

    CV_DNN_REGISTER_LAYER_CLASS(CustomType, CustomLayerWithDeprecatedForwardAndFallback);
    try
    {
        LayerParams lp;
        Net net;
        net.addLayerToPrev("testLayer", "CustomType", lp);
        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        net.setInput(inp);
        Mat out = net.forward();
        normAssert(out, inp + 0.5f, "", 2e-4, 7e-4);
    }
    catch (...)
    {
        LayerFactory::unregisterLayer("CustomType");
        throw;
    }
    LayerFactory::unregisterLayer("CustomType");
}

INSTANTIATE_TEST_CASE_P(/**/, DeprecatedForward, dnnBackendsAndTargets());

TEST(Net, forwardAndRetrieve)
{
    LayerParams lpSlice;
    lpSlice.name = "testLayer";
    lpSlice.type = "Slice";
    lpSlice.set("axis", 0);
    Mat slicePoint = Mat_<int>({1, 1}, {2});
    lpSlice.set("slice_point", DictValue::arrayInt<int*>((int*)slicePoint.data, 1));

    Net net;
    int sliceId = net.addLayer(lpSlice.name, lpSlice.type, lpSlice);
    net.connect(0, 0, sliceId, 0);

    net.setPreferableBackend(DNN_BACKEND_OPENCV);

    Mat inp(4, 5, CV_32F);
    randu(inp, -1, 1);
    net.setInput(inp);

    std::vector<String> outNames;
    outNames.push_back("testLayer");
    std::vector<std::vector<Mat> > outBlobs;

    if (net.getMainGraph())
    {
        // Issue: https://github.com/opencv/opencv/issues/26349
        outBlobs.push_back({});
        net.forward(outBlobs[0]);
    }
    else
        net.forward(outBlobs, outNames);

    EXPECT_EQ(outBlobs.size(), 1);
    EXPECT_EQ(outBlobs[0].size(), 2);
    normAssert(outBlobs[0][0], inp.rowRange(0, 2), "first part");
    normAssert(outBlobs[0][1], inp.rowRange(2, 4), "second part");
}

static void testForwardOutputsArePrivate(EngineType engine)
{
    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/top_k.onnx"), engine);
    Mat inp = readTensorFromONNX(findDataFile("dnn/onnx/data/input_top_k.pb"));
    const std::vector<String> names = {"values", "indices"};

    net.setInput(inp);
    std::vector<Mat> first, ref;
    net.forward(first, names);
    for (const Mat& m : first) ref.push_back(m.clone());

    // a later forward() must not overwrite earlier results
    Mat inp2;
    inp.convertTo(inp2, -1, -1.0);
    net.setInput(inp2);
    std::vector<Mat> second;
    net.forward(second, names);
    EXPECT_GT(cvtest::norm(ref[0], second[0], NORM_INF), 0);
    for (size_t i = 0; i < ref.size(); i++)
        normAssert(ref[i], first[i]);

    // a preallocated buffer of matching size and type is filled in place
    std::vector<Mat> prealloc(1, ref[0].clone());
    const void* data0 = prealloc[0].data;
    net.forward(prealloc, std::vector<String>(1, names[0]));
    EXPECT_EQ(data0, (const void*)prealloc[0].data);
    normAssert(second[0], prealloc[0]);

    // the same output requested twice gets two buffers
    std::vector<Mat> dup;
    net.forward(dup, std::vector<String>(2, names[0]));
    ASSERT_EQ(dup.size(), 2u);
    EXPECT_NE((const void*)dup[0].data, (const void*)dup[1].data);
    normAssert(dup[0], dup[1]);
}

typedef testing::TestWithParam<tuple<Backend, Target> > Net_CudaGraphCoherence;
TEST_P(Net_CudaGraphCoherence, SetParamInvalidatesCapturedGraph)
{
    if (static_cast<EngineType>(utils::getConfigurationParameterSizeT(
            "OPENCV_FORCE_DNN_ENGINE", ENGINE_AUTO)) == ENGINE_ORT)
        throw SkipTestException("ENGINE_ORT does not expose OpenCV graph params for setParam()");

    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());
    const bool supported =
        (backendId == DNN_BACKEND_OPENCV && targetId == DNN_TARGET_CPU) ||
        (backendId == DNN_BACKEND_CUDA && (targetId == DNN_TARGET_CUDA || targetId == DNN_TARGET_CUDA_FP16));
    if (!supported)
        throw SkipTestException("Tests mainGraph setParam weight refresh on CPU and CUDA targets");

    double l1 = 0.0, lInf = 0.0;
    DNNTestLayer::getDefaultThresholds(backendId, targetId, &l1, &lInf);

    // Reference: a fresh CPU net from the same model, with the weight set before its first forward()
    auto cpuRef = [](const std::string& model, const Mat& inp, const Mat& w) {
        Net refNet = readNetFromONNX(model, ENGINE_OPENCV);
        refNet.setPreferableBackend(DNN_BACKEND_OPENCV);
        refNet.setPreferableTarget(DNN_TARGET_CPU);
        if (!w.empty())
            refNet.setParam("Y", 0, w);
        refNet.setInput(inp);
        return refNet.forward().clone();
    };

    // Y = X * W + B with X [M, K], W [K, N], B [N]
    const std::string gemmModel = findDataFile("dnn/onnx/models/gemm_setparam.onnx");
    const int M = 4, K = 8, N = 6;
    Mat W2(K, N, CV_32F), W3(K, N, CV_32F);
    randu(W2, -1.f, 1.f);
    randu(W3, -1.f, 1.f);

    Net net = readNetFromONNX(gemmModel, ENGINE_OPENCV);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);

    Mat X(M, K, CV_32F);
    randu(X, -1.f, 1.f);
    net.setInput(X);
    const Mat refW1 = cpuRef(gemmModel, X, Mat());
    const Mat refW2 = cpuRef(gemmModel, X, W2);
    const Mat refW3 = cpuRef(gemmModel, X, W3);
    ASSERT_GT(cvtest::norm(refW1, refW2, NORM_INF), 0.1)
        << "the reference does not see W2 set by setParam()";
    ASSERT_GT(cvtest::norm(refW2, refW3, NORM_INF), 0.1)
        << "W2 and W3 are too close to distinguish";

    // Call 1 (eager), then setParam BEFORE Call 2 (which would otherwise capture initCUDA's cudaMalloc)
    normAssert(refW1, net.forward(), "call1_W1", l1, lInf);
    net.setParam("Y", 0, W2);
    normAssert(refW2, net.forward(), "call2_after_setParam_W2", l1, lInf);
    normAssert(refW2, net.forward(), "call3_record_W2", l1, lInf);
    normAssert(refW2, net.forward(), "call4_replay_W2", l1, lInf);

    // Now setParam AFTER graph replay is active (via layer ID overload, Call 4 replayed W2)
    const int gemmLayerId = net.getLayerId("gemm_setparam");
    ASSERT_GE(gemmLayerId, 0);
    net.setParam(gemmLayerId, 0, W3);
    normAssert(refW3, net.forward(), "call5_after_replay_setParam_W3", l1, lInf);
    normAssert(refW3, net.forward(), "call6_record_W3", l1, lInf);
    normAssert(refW3, net.forward(), "call7_replay_W3", l1, lInf);

    // Also check Conv2 setParam before and after CUDA Graph capture and replay
    const std::string convModel = findDataFile("dnn/onnx/models/conv_setparam.onnx");
    Mat cW2({4, 3, 3, 3}, CV_32F), cW3({4, 3, 3, 3}, CV_32F);
    randu(cW2, -0.5f, 0.5f);
    randu(cW3, -0.5f, 0.5f);

    Net convNet = readNetFromONNX(convModel, ENGINE_OPENCV);
    convNet.setPreferableBackend(backendId);
    convNet.setPreferableTarget(targetId);

    Mat cX({1, 3, 6, 6}, CV_32F);
    randu(cX, -1.f, 1.f);
    convNet.setInput(cX);
    const Mat refConv1 = cpuRef(convModel, cX, Mat());
    const Mat refConv2 = cpuRef(convModel, cX, cW2);
    const Mat refConv3 = cpuRef(convModel, cX, cW3);
    ASSERT_GT(cvtest::norm(refConv1, refConv2, NORM_INF), 0.1)
        << "the reference does not see cW2 set by setParam()";
    ASSERT_GT(cvtest::norm(refConv2, refConv3, NORM_INF), 0.1)
        << "cW2 and cW3 are too close to distinguish";

    normAssert(refConv1, convNet.forward(), "conv_call1", l1, lInf);
    convNet.setParam("Y", 0, cW2);
    normAssert(refConv2, convNet.forward(), "conv_call2_W2", l1, lInf);
    normAssert(refConv2, convNet.forward(), "conv_call3_record_W2", l1, lInf);
    normAssert(refConv2, convNet.forward(), "conv_call4_replay_W2", l1, lInf);

    const int convLayerId = convNet.getLayerId("conv_setparam");
    ASSERT_GE(convLayerId, 0);
    convNet.setParam(convLayerId, 0, cW3);
    normAssert(refConv3, convNet.forward(), "conv_call5_W3", l1, lInf);
    normAssert(refConv3, convNet.forward(), "conv_call6_record_W3", l1, lInf);
    normAssert(refConv3, convNet.forward(), "conv_call7_replay_W3", l1, lInf);
}

TEST_P(Net_CudaGraphCoherence, ClassicNetSetParamRebuildsBackendNode)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_OPENCV && backendId != DNN_BACKEND_CUDA)
        throw SkipTestException("Tests classic Net setParam weight refresh on OpenCV and CUDA backends");
    if (targetId == DNN_TARGET_OPENCL_FP16)
        throw SkipTestException("Gemm layer does not accept CV_16F inputs on OpenCL FP16");

    double l1 = 0.0, lInf = 0.0;
    DNNTestLayer::getDefaultThresholds(backendId, targetId, &l1, &lInf);

    const int M = 3, K = 8, N = 6;
    Mat W1(K, N, CV_32F), W2(K, N, CV_32F), W3(K, N, CV_32F), B(std::vector<int>{N}, CV_32F);
    randu(W1, -1.f, 1.f);
    randu(W2, -1.f, 1.f);
    randu(W3, -1.f, 1.f);
    randu(B, -0.5f, 0.5f);

    LayerParams lp;
    lp.type = "Gemm";
    lp.name = "classic_gemm";
    lp.set("transA", false);
    lp.set("transB", false);
    lp.set("constB", true);
    lp.set("constC", true);
    lp.set("have_bias", true);
    lp.set("real_ndims_C", 1);
    lp.blobs.push_back(W1.clone());
    lp.blobs.push_back(B.clone());

    Net net;
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);

    Mat X(M, K, CV_32F);
    randu(X, -1.f, 1.f);
    auto evalRef = [&](const Mat& W) {
        Mat ref = X * W;
        for (int r = 0; r < M; ++r)
            ref.row(r) += B.reshape(1, 1);
        return ref;
    };

    const Mat ref1 = evalRef(W1), ref2 = evalRef(W2), ref3 = evalRef(W3);
    ASSERT_GT(cvtest::norm(ref1, ref2, NORM_INF), 0.1);
    ASSERT_GT(cvtest::norm(ref2, ref3, NORM_INF), 0.1);

    net.setInput(X);
    normAssert(ref1, net.forward(), "classic_W1", l1, lInf);

    net.setParam(id, 0, W2.clone());
    normAssert(ref2, net.forward(), "classic_W2", l1, lInf);

    net.setParam(lp.name, 0, W3.clone());
    normAssert(ref3, net.forward(), "classic_W3", l1, lInf);

    // Replace bias with a scalar [1] bias: Gemm flips from CUDA-supported to CPU fallback.
    // initCUDABackend() must drop the stale CUDABackendNode rather than re-running old weights.
    const float scalarBias = 2.5f;
    Mat B4(std::vector<int>{1}, CV_32F, Scalar(scalarBias));
    const Mat ref4 = X * W3 + scalarBias;
    ASSERT_GT(cvtest::norm(ref3, ref4, NORM_INF), 0.1);
    net.setParam(id, 1, B4);
    normAssert(ref4, net.forward(), "classic_W3_scalar_bias_fallback", l1, lInf);
}
INSTANTIATE_TEST_CASE_P(/**/, Net_CudaGraphCoherence, dnnBackendsAndTargets());

typedef testing::TestWithParam<EngineType> Net_ForwardOutputsArePrivate;
TEST_P(Net_ForwardOutputsArePrivate, Accuracy)
{
    testForwardOutputsArePrivate(GetParam());
}
static std::vector<EngineType> forwardOutputsEngines()
{
    std::vector<EngineType> engines = {ENGINE_OPENCV};
#ifdef HAVE_ONNXRUNTIME
    engines.push_back(ENGINE_ORT);
#endif
    return engines;
}
INSTANTIATE_TEST_CASE_P(/**/, Net_ForwardOutputsArePrivate, testing::ValuesIn(forwardOutputsEngines()));

static std::atomic<int> unsupportedTargetWarnings(0);
static void countUnsupportedTargetWarnings(cv::utils::logging::LogLevel level, const char*, const char*, int,
                                           const char*, const char* message)
{
    if (level == cv::utils::logging::LOG_LEVEL_WARNING && message &&
        std::strstr(message, "Targets are not supported by the new graph engine"))
        unsupportedTargetWarnings++;
}

struct UnsupportedTargetWarningCounter
{
    cv::utils::logging::LogLevel prevLevel;
    UnsupportedTargetWarningCounter()
    {
        prevLevel = cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);
        unsupportedTargetWarnings = 0;
        cv::utils::logging::internal::replaceWriteLogMessageEx(countUnsupportedTargetWarnings);
    }
    ~UnsupportedTargetWarningCounter()
    {
        cv::utils::logging::internal::replaceWriteLogMessageEx(nullptr);
        cv::utils::logging::setLogLevel(prevLevel);
    }
};

// https://github.com/opencv/opencv/issues/30806
TEST(Net, setPreferableTarget_CPU_no_warning_new_engine)
{
    if (static_cast<EngineType>(cv::utils::getConfigurationParameterSizeT(
            "OPENCV_FORCE_DNN_ENGINE", ENGINE_AUTO)) == ENGINE_ORT)
        throw SkipTestException("Test requires OpenCV new graph engine (not ENGINE_ORT)");

    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/top_k.onnx"), ENGINE_OPENCV);
    ASSERT_FALSE(net.getMainGraph().empty());

    UnsupportedTargetWarningCounter counter;

    net.setPreferableTarget(DNN_TARGET_CPU);
    net.setPreferableTarget(DNN_TARGET_CPU);
    EXPECT_EQ(0, unsupportedTargetWarnings.load());

    // non-CPU, non-CUDA targets are still reported as unsupported
    net.setPreferableTarget(DNN_TARGET_OPENCL);
    EXPECT_EQ(1, unsupportedTargetWarnings.load());
}

#ifdef HAVE_INF_ENGINE
static const std::chrono::milliseconds async_timeout(10000);

// This test runs network in synchronous mode for different inputs and then
// runs the same model asynchronously for the same inputs.
typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Async;
TEST_P(Async, model_optimizer_pipeline_set_and_forward_single)
{
    const int dtype = get<0>(GetParam());
    const Backend backendId = get<0>(get<1>(GetParam()));
    const Target targetId = get<1>(get<1>(GetParam()));

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    if (backendId != DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && backendId != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        throw SkipTestException("No support for async forward");

    const std::string& model = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& proto = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net netSync = readNet(model, proto);
    netSync.setPreferableBackend(backendId);
    netSync.setPreferableTarget(targetId);

    Net netAsync = readNet(model, proto);
    netAsync.setPreferableBackend(backendId);
    netAsync.setPreferableTarget(targetId);

    // Generate inputs.
    const int numInputs = 10;
    std::vector<Mat> inputs(numInputs);
    int blobSize[] = {2, 6, 75, 113};
    for (int i = 0; i < numInputs; ++i)
    {
        inputs[i].create(4, &blobSize[0], dtype);
        randu(inputs[i], 0, 255);
    }

    // Run synchronously.
    std::vector<Mat> refs(numInputs);
    for (int i = 0; i < numInputs; ++i)
    {
        netSync.setInput(inputs[i]);
        refs[i] = netSync.forward().clone();
    }

    // Run asynchronously. To make test more robust, process inputs in the reversed order.
    for (int i = numInputs - 1; i >= 0; --i)
    {
        netAsync.setInput(inputs[i]);

        AsyncArray out = netAsync.forwardAsync();
        ASSERT_TRUE(out.valid());
        Mat result;
        EXPECT_TRUE(out.get(result, async_timeout));
        normAssert(refs[i], result, format("Index: %d", i).c_str(), 0, 0);
    }
}

TEST_P(Async, model_optimizer_pipeline_set_and_forward_all)
{
    const int dtype = get<0>(GetParam());
    const Backend backendId = get<0>(get<1>(GetParam()));
    const Target targetId = get<1>(get<1>(GetParam()));

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    if (backendId != DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && backendId != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        throw SkipTestException("No support for async forward");

    const std::string& model = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& proto = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net netSync = readNet(model, proto);
    netSync.setPreferableBackend(backendId);
    netSync.setPreferableTarget(targetId);

    Net netAsync = readNet(model, proto);
    netAsync.setPreferableBackend(backendId);
    netAsync.setPreferableTarget(targetId);

    // Generate inputs.
    const int numInputs = 10;
    std::vector<Mat> inputs(numInputs);
    int blobSize[] = {2, 6, 75, 113};
    for (int i = 0; i < numInputs; ++i)
    {
        inputs[i].create(4, &blobSize[0], dtype);
        randu(inputs[i], 0, 255);
    }

    // Run synchronously.
    std::vector<Mat> refs(numInputs);
    for (int i = 0; i < numInputs; ++i)
    {
        netSync.setInput(inputs[i]);
        refs[i] = netSync.forward().clone();
    }

    // Run asynchronously. To make test more robust, process inputs in the reversed order.
    std::vector<AsyncArray> outs(numInputs);
    for (int i = numInputs - 1; i >= 0; --i)
    {
        netAsync.setInput(inputs[i]);
        outs[i] = netAsync.forwardAsync();
    }

    for (int i = numInputs - 1; i >= 0; --i)
    {
        ASSERT_TRUE(outs[i].valid());
        Mat result;
        EXPECT_TRUE(outs[i].get(result, async_timeout));
        normAssert(refs[i], result, format("Index: %d", i).c_str(), 0, 0);
    }
}

TEST_P(Async, create_layer_pipeline_set_and_forward_all)
{
    const int dtype = get<0>(GetParam());
    const Backend backendId = get<0>(get<1>(GetParam()));
    const Target targetId = get<1>(get<1>(GetParam()));

    if (backendId != DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && backendId != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        throw SkipTestException("No support for async forward");

    // Exception: Default implementation fallbacks in asynchronous mode
    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && dtype == CV_8U)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net netSync;
    Net netAsync;
    {
        int inChannels = 4;
        int outChannels = 12;
        int group = 3;
        Size inSize(113, 75);
        Size kernel(4, 5);
        Size stride(2, 3);
        Size pad(0, 1);
        Size dilation(1, 1);
        bool hasBias = true;

        int sz[] = {outChannels, inChannels / group, kernel.height, kernel.width};
        Mat weights(4, &sz[0], CV_32F);
        randu(weights, -1.0f, 1.0f);

        LayerParams lp;
        lp.set("kernel_w", kernel.width);
        lp.set("kernel_h", kernel.height);
        lp.set("pad_w", pad.width);
        lp.set("pad_h", pad.height);
        lp.set("stride_w", stride.width);
        lp.set("stride_h", stride.height);
        lp.set("dilation_w", dilation.width);
        lp.set("dilation_h", dilation.height);
        lp.set("num_output", outChannels);
        lp.set("group", group);
        lp.set("bias_term", hasBias);
        lp.type = "Convolution";
        lp.name = "testLayer";
        lp.blobs.push_back(weights);
        if (hasBias)
        {
            Mat bias(1, outChannels, CV_32F);
            randu(bias, -1.0f, 1.0f);
            lp.blobs.push_back(bias);
        }
        int inpSz[] = {1, inChannels, inSize.height, inSize.width};
        Mat input(4, &inpSz[0], CV_32F);

        netSync.addLayerToPrev(lp.name, lp.type, lp);

        netAsync.addLayerToPrev(lp.name, lp.type, lp);
    }

    netSync.setPreferableBackend(backendId);
    netSync.setPreferableTarget(targetId);

    netAsync.setPreferableBackend(backendId);
    netAsync.setPreferableTarget(targetId);

    // Generate inputs.
    const int numInputs = 10;
    std::vector<Mat> inputs(numInputs);
    int blobSize[] = {1, 4, 75, 113};
    for (int i = 0; i < numInputs; ++i)
    {
        inputs[i].create(4, &blobSize[0], dtype);
        randu(inputs[i], 0, 255);
    }

    // Run synchronously.
    std::vector<Mat> refs(numInputs);
    for (int i = 0; i < numInputs; ++i)
    {
        netSync.setInput(inputs[i]);
        refs[i] = netSync.forward().clone();
    }

    // Run asynchronously. To make test more robust, process inputs in the reversed order.
    std::vector<AsyncArray> outs(numInputs);
    for (int i = numInputs - 1; i >= 0; --i)
    {
        netAsync.setInput(inputs[i]);
        outs[i] = netAsync.forwardAsync();
    }

    for (int i = numInputs - 1; i >= 0; --i)
    {
        ASSERT_TRUE(outs[i].valid());
        Mat result;
        EXPECT_TRUE(outs[i].get(result, async_timeout));
        normAssert(refs[i], result, format("Index: %d", i).c_str(), 0, 0);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Async, Combine(
    Values(CV_32F),
    dnnBackendsAndTargetsIE()
));

typedef testing::TestWithParam<tuple<Backend, Target> > Test_Model_Optimizer;
TEST_P(Test_Model_Optimizer, forward_two_nets)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    const std::string& model = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& proto = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net net0 = readNet(model, proto);
    net0.setPreferableTarget(targetId);

    Net net1 = readNet(model, proto);
    net1.setPreferableTarget(targetId);

    // Generate inputs.
    int blobSize[] = {2, 6, 75, 113};
    Mat input(4, &blobSize[0], CV_32F);
    randu(input, 0, 255);

    net0.setInput(input);
    Mat ref0 = net0.forward().clone();

    net1.setInput(input);
    Mat ref1 = net1.forward();

    net0.setInput(input);
    Mat ref2 = net0.forward();

    normAssert(ref0, ref2, 0, 0);
}

TEST_P(Test_Model_Optimizer, readFromBuffer)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    if (backendId != DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && backendId != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        throw SkipTestException("No support for async forward");

    const std::string& weightsFile = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& modelFile = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net net1 = readNetFromModelOptimizer(modelFile, weightsFile);
    net1.setPreferableBackend(backendId);
    net1.setPreferableTarget(targetId);


    std::vector<char> modelConfig;
    readFileContent(modelFile, modelConfig);
    std::vector<char> weights;
    readFileContent(weightsFile, weights);

    Net net2 = readNetFromModelOptimizer(
            (const uchar*)modelConfig.data(), modelConfig.size(),
            (const uchar*)weights.data(), weights.size()
    );
    net2.setPreferableBackend(backendId);
    net2.setPreferableTarget(targetId);

    int blobSize[] = {2, 6, 75, 113};
    Mat input(4, &blobSize[0], CV_32F);
    randu(input, 0, 255);

    Mat ref, actual;
    {
        net1.setInput(input);
        ref = net1.forward();
    }
    {
        net2.setInput(input);
        actual = net2.forward();
    }

    normAssert(ref, actual, "", 0, 0);
}

TEST_P(Test_Model_Optimizer, flexible_inputs)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019 && targetId == DNN_TARGET_MYRIAD)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NN_BUILDER);

    const std::string& model = findDataFile("dnn/layers/layer_convolution.bin");
    const std::string& proto = findDataFile("dnn/layers/layer_convolution.xml");

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    Net net0 = readNet(model, proto);
    net0.setPreferableTarget(targetId);

    Net net1 = readNet(model, proto);
    net1.setPreferableTarget(targetId);

    // Generate inputs.
    int blobSize0[] = {2, 6, 75, 113};
    Mat input0(4, &blobSize0[0], CV_32F);
    randu(input0, 0, 255);

    net0.setInput(input0);
    Mat ref = net0.forward().clone();

    int blobSize1[] = {1, 6, 10, 9};
    Mat input1(4, &blobSize1[0], CV_32F);
    randu(input1, 0, 255);

    net1.setInput(input1);
    Mat out = net1.forward();
    EXPECT_NE(out.size, ref.size);

    net1.setInput(input0);
    out = net1.forward();
    normAssert(ref, out, 0, 0);
}

TEST_P(Test_Model_Optimizer, readONNX)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());

    ASSERT_EQ(DNN_BACKEND_INFERENCE_ENGINE_NGRAPH, backendId);

    const std::string& model = findDataFile("dnn/onnx/models/convolution.onnx");

    std::vector<Net> nets = {
        // Old API
        readNetFromModelOptimizer(model, ""),
        readNet("", model, "dldt"),
        // New API
        readNetFromModelOptimizer(model),
        readNet(model, "", "openvino")
    };

    Mat inp = blobFromNPY(findDataFile("dnn/onnx/data/input_convolution.npy"));
    Mat ref = blobFromNPY(findDataFile("dnn/onnx/data/output_convolution.npy"));

    for (int i = 0; i < nets.size(); ++i) {
        nets[i].setPreferableTarget(targetId);
        nets[i].setInput(inp);
        Mat out = nets[i].forward();
        normAssert(out, ref, format("Index: %d", i).c_str());
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Model_Optimizer,
    dnnBackendsAndTargetsIE()
);

#endif  // HAVE_INF_ENGINE

typedef testing::TestWithParam<tuple<MatDepth, MatDepth, tuple<Backend, Target> > > Test_two_inputs;
TEST_P(Test_two_inputs, basic)
{
    static const float kScale = 0.5f;
    static const float kScaleInv = 1.0f / kScale;

    Backend backendId = get<0>(get<2>(GetParam()));
    Target targetId = get<1>(get<2>(GetParam()));

    int type1 = get<0>(GetParam());
    int type2 = get<1>(GetParam());

    if (backendId == DNN_BACKEND_VKCOM && !(type1 == CV_32F && type2 == CV_32F))
        applyTestTag(CV_TEST_TAG_DNN_SKIP_VULKAN);

    Net net;
    LayerParams lp;
    lp.type = "Eltwise";
    lp.name = "testLayer";
    lp.set("operation", "sum");
    int eltwiseId = net.addLayerToPrev(lp.name, lp.type, lp);  // connect to a first input
    net.connect(0, 1, eltwiseId, 1);  // connect to a second input

    int inpSize[] = {1, 2, 3, 4};
    Mat firstInp(4, &inpSize[0], type1);
    Mat secondInp(4, &inpSize[0], type2);
    randu(firstInp, 0, 100);
    randu(secondInp, 0, 100);

    std::vector<String> input_names;
    input_names.push_back("data");
    input_names.push_back("second_input");
    net.setInputsNames(input_names);
    net.setInput(firstInp, "data", kScale);
    net.setInput(secondInp, "second_input", kScaleInv);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    Mat out = net.forward();

    Mat ref;
    addWeighted(firstInp, kScale, secondInp, kScaleInv, 0, ref, CV_32F);

    double l1 = (targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD || targetId == DNN_TARGET_CUDA_FP16) ? 0.06 : 1e-6;
    double lInf = (targetId == DNN_TARGET_OPENCL_FP16 || targetId == DNN_TARGET_MYRIAD || targetId == DNN_TARGET_CUDA_FP16) ? 0.3 : 1e-5;

    normAssert(out, ref, "", l1, lInf);

    if (cvtest::debugLevel > 0 || HasFailure())
    {
        std::cout << "input1 scale=" << kScale << " input2 scale=" << kScaleInv << std::endl;
        std::cout << "input1: " << firstInp.size << " " << firstInp.reshape(1, 1) << std::endl;
        std::cout << "input2: " << secondInp.size << " " << secondInp.reshape(1, 1) << std::endl;
        std::cout << "ref: " << ref.reshape(1, 1) << std::endl;
        std::cout << "out: " << out.reshape(1, 1) << std::endl;
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Test_two_inputs, Combine(
    Values(CV_32F),
    Values(CV_32F),
    dnnBackendsAndTargets()
));

TEST(Net, ShapeUtils_total_no_int32_overflow)
{
    cv::MatShape shape = cv::dnn::shape(1920, 1478656);

    size_t t = cv::dnn::total(shape);
    EXPECT_EQ(t, 2839019520llu);
}

}} // namespace
