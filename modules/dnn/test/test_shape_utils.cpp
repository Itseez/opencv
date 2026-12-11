// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/shape_utils.hpp>
#include <climits>

namespace opencv_test { namespace {

static void expectTotalOutOfRange(const MatShape& s, int start = -1, int end = -1)
{
    try
    {
        (void)cv::dnn::total(s, start, end);
        FAIL() << "Expected Error::StsOutOfRange from cv::dnn::total(MatShape)";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_EQ(e.code, cv::Error::StsOutOfRange) << e.what();
    }
}

static void expectMatTotalOutOfRange(const Mat& m, int start = -1, int end = -1)
{
    try
    {
        (void)cv::dnn::total(m, start, end);
        FAIL() << "Expected Error::StsOutOfRange from cv::dnn::total(Mat)";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_EQ(e.code, cv::Error::StsOutOfRange) << e.what();
    }
}

static void runReshapeLayer(const Mat& inp, const MatShape& mask,
                            std::vector<Mat>& outBlobs,
                            int axis = 0, int numAxes = -1)
{
    LayerParams params;
    params.set("axis", axis);
    params.set("num_axes", numAxes);
    if (!mask.empty())
    {
        params.set("dim", DictValue::arrayInt<int*>(const_cast<int*>(&mask[0]), (int)mask.size()));
    }

    Ptr<Layer> layer = LayerFactory::createLayerInstance("Reshape", params);
    std::vector<Mat> inpBlobs(1, inp.clone()), outp, intp;
    std::vector<MatShape> inputs(1, cv::dnn::shape(inpBlobs[0])), outputs, internals;

    layer->getMemoryShapes(inputs, 0, outputs, internals);
    for (size_t i = 0; i < outputs.size(); i++)
    {
        outp.push_back(Mat(outputs[i], CV_32F));
    }
    for (size_t i = 0; i < internals.size(); i++)
    {
        intp.push_back(Mat(internals[i], CV_32F));
    }

    layer->finalize(inpBlobs, outp);
    layer->forward(inpBlobs, outp, intp);
    outBlobs = outp;
}


// cv::dnn::total() used to accumulate the element count of a shape in a signed
// int, so a mask whose product crossed INT_MAX or INT_MIN either overflowed
// (UB) or wrapped around to a value a caller would then accept.
TEST(Net, ShapeUtils_total_rejects_int32_overflow)
{
    // Benign shapes keep their exact element counts, including sub-ranges and
    // shapes with a zero or a negative dimension.
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(2, 3, 4)), 24);
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(2, 3, 4), 1), 12);
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(2, 3, 4), 0, 2), 6);
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(2, 3, 4), 2, 2), 1);
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(0, 3)), 0);
    MatShape negativeDims;
    negativeDims.push_back(-1);
    negativeDims.push_back(3);
    EXPECT_EQ(cv::dnn::total(negativeDims), -3);
    EXPECT_EQ(cv::dnn::total(MatShape()), 0);

    Mat inp(2, 3, CV_32F);
    EXPECT_EQ(cv::dnn::total(inp), 6);
    EXPECT_EQ(cv::dnn::total(inp, 1), 3);
    EXPECT_EQ(cv::dnn::total(Mat()), 0);

    // Any zero factor in the selected range makes the exact product 0
    // regardless of dimension order or overflowing positive/negative prefixes.
    const MatShape zeroShapes[] = {
        MatShape{0, 100000, 100000},
        MatShape{100000, 0, 100000},
        MatShape{100000, 100000, 0},
        MatShape{0, -100000, 100000},
        MatShape{-100000, 0, 100000},
        MatShape{-100000, 100000, 0},
        MatShape{0, -100000, -100000},
        MatShape{-100000, 0, -100000},
        MatShape{-100000, -100000, 0},
        MatShape{INT_MIN, -1, 0},
        MatShape{INT_MAX, INT_MAX, INT_MAX, 0}
    };
    for (size_t i = 0; i < sizeof(zeroShapes) / sizeof(zeroShapes[0]); i++)
    {
        SCOPED_TRACE(cv::dnn::toString(zeroShapes[i]));
        EXPECT_EQ(cv::dnn::total(zeroShapes[i]), 0);
    }

    // Sub-ranges respect only the selected dimensions and still validate start/end.
    const MatShape trailingZeroShape(zeroShapes[2]);
    expectTotalOutOfRange(trailingZeroShape, 0, 2);
    EXPECT_EQ(cv::dnn::total(trailingZeroShape, 1, 3), 0);
    EXPECT_EQ(cv::dnn::total(trailingZeroShape, 2, 2), 1);
    EXPECT_THROW((void)cv::dnn::total(trailingZeroShape, 2, 1), cv::Exception);
    EXPECT_THROW((void)cv::dnn::total(trailingZeroShape, 0, 4), cv::Exception);

    // Products that fit within [INT_MIN, INT_MAX] are accepted regardless of factor order.
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(32768, 65535)), 2147450880);
    const int intMaxOne[] = {INT_MAX};
    EXPECT_EQ(cv::dnn::total(MatShape(intMaxOne, intMaxOne + 1)), INT_MAX);
    const int intMinOne[] = {INT_MIN};
    EXPECT_EQ(cv::dnn::total(MatShape(intMinOne, intMinOne + 1)), INT_MIN);
    const int intMinProd[] = {-32768, 65536};
    EXPECT_EQ(cv::dnn::total(MatShape(intMinProd, intMinProd + 2)), INT_MIN);
    const int intMinPermLead[] = {-1, 32768, 65536};
    const int intMinPermMid[] = {32768, -1, 65536};
    const int intMinPermTrail[] = {32768, 65536, -1};
    const int intMinDoubleNeg[] = {INT_MIN, -1, -1};
    EXPECT_EQ(cv::dnn::total(MatShape(intMinPermLead, intMinPermLead + 3)), INT_MIN);
    EXPECT_EQ(cv::dnn::total(MatShape(intMinPermMid, intMinPermMid + 3)), INT_MIN);
    EXPECT_EQ(cv::dnn::total(MatShape(intMinPermTrail, intMinPermTrail + 3)), INT_MIN);
    EXPECT_EQ(cv::dnn::total(MatShape(intMinDoubleNeg, intMinDoubleNeg + 3)), INT_MIN);

    // Every non-zero product that leaves the int range (positive or negative)
    // is reported with StsOutOfRange instead of wrapping around.
    std::vector<MatShape> overflowShapes;
    overflowShapes.push_back(cv::dnn::shape(1, INT_MAX, 65280, 1));       // INT_MAX * 65280
    overflowShapes.push_back(cv::dnn::shape(48912491, 736597059, 512));  // 2^64 + 512
    overflowShapes.push_back(cv::dnn::shape(384773, 429509837, 111620)); // 2^64 + 4
    overflowShapes.push_back(cv::dnn::shape(32768, 65536));              // +2^31 > INT_MAX
    MatShape deep;
    deep.push_back(2);
    deep.push_back(3);
    deep.push_back(4);
    deep.push_back(5);
    deep.push_back(1000000000);
    overflowShapes.push_back(deep);
    const int intMinNegOne[] = {INT_MIN, -1};                            // +2^31 > INT_MAX
    overflowShapes.push_back(MatShape(intMinNegOne, intMinNegOne + 2));
    const int intMinNegOneTwo[] = {INT_MIN, -1, 2};                      // +2^32 > INT_MAX
    overflowShapes.push_back(MatShape(intMinNegOneTwo, intMinNegOneTwo + 3));
    const int intMinSqTwo[] = {INT_MIN, INT_MIN, 2};                     // +2^62 then * 2
    overflowShapes.push_back(MatShape(intMinSqTwo, intMinSqTwo + 3));
    const int negOverflow[] = {-46341, 46341};                           // -2147488281 < INT_MIN
    overflowShapes.push_back(MatShape(negOverflow, negOverflow + 2));
    const int negBoundary[] = {-32769, 65536};                           // -2147549184 < INT_MIN
    overflowShapes.push_back(MatShape(negBoundary, negBoundary + 2));

    for (size_t i = 0; i < overflowShapes.size(); i++)
    {
        SCOPED_TRACE(i);
        expectTotalOutOfRange(overflowShapes[i]);
    }
    // A sub-range of an overflowing shape is still checked accurately.
    expectTotalOutOfRange(cv::dnn::shape(1, INT_MAX, 65280, 1), 1);
    EXPECT_EQ(cv::dnn::total(cv::dnn::shape(32768, 65536), 1), 65536);

    // The Mat overload rejects headers whose element count does not fit into int
    // (both > maxAbs in-loop and exact +2^31 post-loop), while accepting in-range
    // headers, in-range sub-ranges, and zero-sized headers.
    const int bigDims[] = {46341, 46341};  // 2147488281 > INT_MAX
    float placeholder = 0.f;
    Mat big(2, bigDims, CV_32F, &placeholder);
    expectMatTotalOutOfRange(big);
    expectMatTotalOutOfRange(big, 0, 2);
    EXPECT_EQ(cv::dnn::total(big, 0, 1), 46341);

    const int boundaryOverflowDims[] = {32768, 65536};  // +2^31 > INT_MAX
    Mat boundaryOverflow(2, boundaryOverflowDims, CV_32F, &placeholder);
    expectMatTotalOutOfRange(boundaryOverflow);

    const int boundaryValidDims[] = {32768, 65535};     // 2147450880 <= INT_MAX
    Mat boundaryValid(2, boundaryValidDims, CV_32F, &placeholder);
    EXPECT_EQ(cv::dnn::total(boundaryValid), 2147450880);

    const int zeroLeadingMatDims[] = {0, 100000, 100000};
    const int zeroMiddleMatDims[] = {100000, 0, 100000};
    const int zeroTrailingMatDims[] = {100000, 100000, 0};
    Mat zeroLeadingMat(3, zeroLeadingMatDims, CV_32F);
    Mat zeroMiddleMat(3, zeroMiddleMatDims, CV_32F);
    Mat zeroTrailingMat(3, zeroTrailingMatDims, CV_32F);
    EXPECT_EQ(cv::dnn::total(zeroLeadingMat), 0);
    EXPECT_EQ(cv::dnn::total(zeroMiddleMat), 0);
    EXPECT_EQ(cv::dnn::total(zeroTrailingMat), 0);
}

// A Reshape mask whose true element count does not fit into int used to wrap in
// cv::dnn::total(): the wrapped mask total matched the wrapped source total, the
// output Mat was created with a wrapped (too small) allocation, and
// ReshapeLayerImpl::forward() then copied a whole plane past its end.
TEST(Layer_Test_Reshape, WrappedMaskTotalRejected)
{
    const int srcDims[] = {512};
    Mat inp(1, srcDims, CV_32F);

    std::vector<MatShape> rejected;
    const int wrap64Dims[] = {48912491, 736597059, 512};    // 2^64 + 512 elements
    rejected.push_back(MatShape(wrap64Dims, wrap64Dims + 3));
    const int intMaxDims[] = {1, INT_MAX, 65280, 1};         // INT_MAX * 65280
    rejected.push_back(MatShape(intMaxDims, intMaxDims + 4));
    const int prefixDims[] = {512, 48912491, 736597059};    // matching prefix, overflowing product
    rejected.push_back(MatShape(prefixDims, prefixDims + 3));
    const int negDims[] = {-1, 48912491, 736597059};        // inferred dim, overflowing product
    rejected.push_back(MatShape(negDims, negDims + 3));
    const int copyOverflowDims[] = {0, 48912491, 736597059}; // copy dim, overflowing product
    rejected.push_back(MatShape(copyOverflowDims, copyOverflowDims + 3));

    for (size_t i = 0; i < rejected.size(); i++)
    {
        std::vector<Mat> outVec;
        try
        {
            runReshapeLayer(inp, rejected[i], outVec);
            FAIL() << "Reshape mask " << i << " with an out-of-range element count was accepted";
        }
        catch (const cv::Exception& e)
        {
            EXPECT_EQ(e.code, cv::Error::StsOutOfRange) << e.what();
        }
    }

    // Benign masks on the same layer still reshape cleanly.
    const int benignMask[] = {2, 256};
    const MatShape expected2x256(benignMask, benignMask + 2);
    std::vector<Mat> outVec;
    runReshapeLayer(inp, expected2x256, outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);
    EXPECT_EQ(cv::dnn::shape(outVec[0]), expected2x256);

    const int twoD[] = {2, 256};
    Mat inp2d(2, twoD, CV_32F);
    const int copyMask[] = {0, 256};
    runReshapeLayer(inp2d, MatShape(copyMask, copyMask + 2), outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);
    EXPECT_EQ(cv::dnn::shape(outVec[0]), expected2x256);

    const int inferMask[] = {-1, 128};
    const int expected4x128[] = {4, 128};
    runReshapeLayer(inp2d, MatShape(inferMask, inferMask + 2), outVec);
    ASSERT_EQ(outVec.size(), (size_t)1);
    EXPECT_EQ(cv::dnn::shape(outVec[0]), MatShape(expected4x128, expected4x128 + 2));

    // Two-input ReshapeLayerImpl::getMemoryShapes accepts matching zero-sized shapes
    // even when leading dimensions exceed INT_MAX when multiplied alone.
    LayerParams emptyParams;
    Ptr<Layer> reshapeLayer = LayerFactory::createLayerInstance("Reshape", emptyParams);
    const int zTrail[] = {100000, 100000, 0};
    const int zMid[] = {100000, 0, 100000};
    std::vector<MatShape> twoInputs;
    twoInputs.push_back(MatShape(zTrail, zTrail + 3));
    twoInputs.push_back(MatShape(zMid, zMid + 3));
    std::vector<MatShape> twoOutputs, twoInternals;
    EXPECT_TRUE(reshapeLayer->getMemoryShapes(twoInputs, 1, twoOutputs, twoInternals));
    ASSERT_EQ(twoOutputs.size(), (size_t)1);
    EXPECT_EQ(twoOutputs[0], MatShape(zMid, zMid + 3));
}


}} // namespace
