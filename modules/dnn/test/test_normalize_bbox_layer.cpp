// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/ocl.hpp>
#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test { namespace {

class Layer_Test_NormalizeBBox : public ::testing::Test
{
protected:
    Layer_Test_NormalizeBBox()
        : continuityError("inputs[0].isContinuous() && outputs[0].isContinuous()"),
          elementCountError("NormalizeBBox: input has more than INT_MAX elements") {}

    // Messages of the layer's continuity check and of its element-count bound.
    const std::string continuityError;
    const std::string elementCountError;

    // 2147418113 * 1718039348 * 5 = 2^64 + 4. Mat computes its continuity flag from a uint64
    // product of the dimensions that is not checked for overflow, so a header with these
    // dimensions is continuous and has total() == 4.
    static std::vector<int> uint64WrappedDims()
    {
        return std::vector<int>{2147418113, 1718039348, 5};
    }

    static std::string onnxDataFile(const char* filename)
    {
        return findDataFile(std::string("dnn/normalize_bbox/") + filename);
    }

    static Ptr<Layer> makeLayer(int startAxis = 1, int endAxis = 1)
    {
        LayerParams lp;
        lp.name = "test_normalize_bbox";
        lp.type = "NormalizeBBox";
        lp.set("p", 2.0f);
        lp.set("eps", 0.0f);
        lp.set("start_axis", startAxis);
        lp.set("end_axis", endAxis);
        return NormalizeBBoxLayer::create(lp);
    }

    static void runLayer(Ptr<Layer> layer, std::vector<Mat>& inpBlobs, std::vector<Mat>& outBlobs)
    {
        size_t ninputs = inpBlobs.size();
        std::vector<Mat> inp(ninputs), outp, intp;
        std::vector<MatShape> inputs, outputs, internals;

        for (size_t i = 0; i < ninputs; i++)
        {
            inp[i] = inpBlobs[i].clone();
            inputs.push_back(shape(inp[i]));
        }

        layer->getMemoryShapes(inputs, 0, outputs, internals);
        for (size_t i = 0; i < outputs.size(); i++)
            outp.push_back(Mat(outputs[i], CV_32F));
        for (size_t i = 0; i < internals.size(); i++)
            intp.push_back(Mat(internals[i], CV_32F));

        layer->finalize(inp, outp);
        layer->forward(inp, outp, intp);

        size_t noutputs = outp.size();
        outBlobs.resize(noutputs);
        for (size_t i = 0; i < noutputs; i++)
            outBlobs[i] = outp[i];
    }

    // Header-only CV_32F tensor over caller-provided storage that is smaller than the
    // shape. The layer must reject the shape before reading data. The byte size of these
    // shapes does not fit a 32-bit size_t, so the cases need a 64-bit platform.
    static Mat headerOnly(const std::vector<int>& dims, float* storage)
    {
        if (sizeof(size_t) < 8)
            throw SkipTestException("Oversized tensor headers need a 64-bit size_t");
        return Mat(dims, CV_32F, storage);
    }

    static void expectForwardError(const Ptr<Layer>& layer, std::vector<Mat>& inputs,
                                   std::vector<Mat>& outputs, std::vector<Mat>& internals,
                                   const std::string& expected)
    {
        try
        {
            layer->forward(inputs, outputs, internals);
        }
        catch (const cv::Exception& e)
        {
            EXPECT_NE(e.err.find(expected), std::string::npos) << e.what();
            return;
        }
        ADD_FAILURE() << "forward() did not throw, expected: " << expected;
    }

    // Counts Mat::getUMat() mappings of a Mat that uses it. Only forward_ocl() maps
    // its inputs to UMat, so the count shows whether the OpenCL path reached them.
    class MappingCounter : public MatAllocator
    {
    public:
        explicit MappingCounter(bool allowMapping) : allowMapping_(allowMapping), count(0) {}

        UMatData* allocate(int dims, const int* sizes, int type, void* data, size_t* step,
                           AccessFlag flags, UMatUsageFlags usageFlags) const CV_OVERRIDE
        {
            ++count;
            if (!allowMapping_)
                CV_Error(Error::StsError, "unexpected UMat mapping");
            return Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags, usageFlags);
        }
        bool allocate(UMatData* u, AccessFlag flags, UMatUsageFlags usageFlags) const CV_OVERRIDE
        {
            return Mat::getStdAllocator()->allocate(u, flags, usageFlags);
        }
        void deallocate(UMatData* u) const CV_OVERRIDE
        {
            Mat::getStdAllocator()->deallocate(u);
        }

        const bool allowMapping_;
        mutable int count;
    };
};

TEST_F(Layer_Test_NormalizeBBox, onnx_fused_subgraph_valid_control)
{
    // Benign control: valid ONNX ir_version=7, opset=11 ReduceL2->Clip->Shape->Expand->Div
    // subgraph fused into Normalize with input shape [1, 2, 2] and axis=1.
    Net net = readNetFromONNX(onnxDataFile("valid_fused_normalize.onnx"));
    ASSERT_FALSE(net.empty());
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);
    float inpData[] = {3.f, 0.f, 4.f, 0.f};
    float expectedData[] = {0.6f, 0.f, 0.8f, 0.f};
    Mat inp(std::vector<int>{1, 2, 2}, CV_32F, inpData);
    Mat expected(std::vector<int>{1, 2, 2}, CV_32F, expectedData);
    net.setInput(inp.clone(), "x");
    Mat out = net.forward("y");
    ASSERT_EQ(shape(out), shape(1, 2, 2));
    normAssert(expected, out, "valid_fused_normalize_onnx", 1e-5, 1e-5);
}

TEST_F(Layer_Test_NormalizeBBox, onnx_scalar_fused_input_rejected)
{
    // Crafted ONNX ReduceL2->Clip->Shape->Expand->Div fused to Normalize on a 0-D scalar input:
    // previously triggered a null pointer dereference in NormalizeBBoxLayerImpl::getMemoryShapes
    // at internals[0][0] = 1.
    EXPECT_THROW(readNetFromONNX(onnxDataFile("scalar_fused_normalize.onnx")), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, onnx_scalar_direct_input_rejected)
{
    // Crafted ONNX direct Normalize node with a 0-D scalar input.
    EXPECT_THROW(readNetFromONNX(onnxDataFile("scalar_direct_normalize.onnx")), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, onnx_int8_scale_rejected)
{
    // Crafted ONNX direct Normalize node with a 1-byte INT8 scale initializer:
    // must be rejected instead of being read as CV_32F in scale.at<float>(0, 0).
    EXPECT_THROW(readNetFromONNX(onnxDataFile("int8_scale_direct_normalize.onnx")), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, getMemoryShapes_valid_control)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    std::vector<MatShape> outputs, internals;
    EXPECT_TRUE(layer->getMemoryShapes({MatShape{2, 3, 4}}, 0, outputs, internals));
    ASSERT_EQ(outputs.size(), static_cast<size_t>(1));
    ASSERT_EQ(internals.size(), static_cast<size_t>(1));
    EXPECT_EQ(outputs[0], shape(2, 3, 4));
    EXPECT_EQ(internals[0], shape(1, 3, 4));
}

TEST_F(Layer_Test_NormalizeBBox, getMemoryShapes_replaces_prepopulated_internals)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    // Pre-populated empty inner shape in internals must be overwritten rather than dereferenced.
    std::vector<MatShape> outputs;
    std::vector<MatShape> preEmpty(1);
    EXPECT_TRUE(layer->getMemoryShapes({MatShape{2, 3, 4}}, 0, outputs, preEmpty));
    ASSERT_EQ(preEmpty.size(), static_cast<size_t>(1));
    EXPECT_EQ(preEmpty[0], shape(1, 3, 4));

    // Pre-populated stale shape in internals must be replaced with the current input shape.
    std::vector<MatShape> preStale{MatShape{9, 9}};
    EXPECT_TRUE(layer->getMemoryShapes({MatShape{2, 3, 4}}, 0, outputs, preStale));
    ASSERT_EQ(preStale.size(), static_cast<size_t>(1));
    EXPECT_EQ(preStale[0], shape(1, 3, 4));
}

TEST_F(Layer_Test_NormalizeBBox, getMemoryShapes_rejects_empty_input_shape)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    std::vector<MatShape> outputs, internals;
    EXPECT_THROW(layer->getMemoryShapes({MatShape{}}, 0, outputs, internals), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, getMemoryShapes_rejects_wrong_input_counts)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    std::vector<MatShape> outputs, internals;
    EXPECT_THROW(layer->getMemoryShapes({}, 0, outputs, internals), cv::Exception);
    EXPECT_THROW(layer->getMemoryShapes({MatShape{1, 2}, MatShape{1, 2}}, 0, outputs, internals),
                 cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_scalar_scale_valid_control)
{
    float inpData[] = {3.f, 6.f, 4.f, 8.f};
    Mat inp(std::vector<int>{1, 2, 2}, CV_32F, inpData);

    LayerParams lp;
    lp.name = "norm_scalar_scale";
    lp.type = "NormalizeBBox";
    lp.set("p", 2.0f);
    lp.set("eps", 0.0f);
    lp.set("start_axis", 1);
    lp.set("end_axis", 1);
    lp.blobs.push_back(Mat(1, 1, CV_32F, Scalar(2.0f)));
    Ptr<Layer> layer = NormalizeBBoxLayer::create(lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs{inp.clone()}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), static_cast<size_t>(1));
    float expScalar[] = {1.2f, 1.2f, 1.6f, 1.6f};
    normAssert(outputs[0], Mat(std::vector<int>{1, 2, 2}, CV_32F, expScalar), "", 1e-5, 1e-5);
}

TEST_F(Layer_Test_NormalizeBBox, forward_channel_scale_valid_control)
{
    float inpData[] = {3.f, 6.f, 4.f, 8.f};
    Mat inp(std::vector<int>{1, 2, 2}, CV_32F, inpData);

    LayerParams lp;
    lp.name = "norm_chan_scale";
    lp.type = "NormalizeBBox";
    lp.set("p", 2.0f);
    lp.set("eps", 0.0f);
    lp.set("start_axis", 1);
    lp.set("end_axis", 1);
    float chanScales[] = {2.0f, 3.0f};
    lp.blobs.push_back(Mat(2, 1, CV_32F, chanScales).clone());
    Ptr<Layer> layer = NormalizeBBoxLayer::create(lp);
    ASSERT_TRUE(layer);

    std::vector<Mat> inputs{inp.clone()}, outputs;
    runLayer(layer, inputs, outputs);
    ASSERT_EQ(outputs.size(), static_cast<size_t>(1));
    float expChan[] = {1.2f, 1.2f, 2.4f, 2.4f};
    normAssert(outputs[0], Mat(std::vector<int>{1, 2, 2}, CV_32F, expChan), "", 1e-5, 1e-5);
}

TEST_F(Layer_Test_NormalizeBBox, create_rejects_multiple_scale_blobs)
{
    LayerParams lp;
    lp.name = "norm_two_blobs";
    lp.type = "NormalizeBBox";
    lp.blobs.push_back(Mat(1, 1, CV_32F, Scalar(1.0f)));
    lp.blobs.push_back(Mat(1, 1, CV_32F, Scalar(1.0f)));
    EXPECT_THROW(NormalizeBBoxLayer::create(lp), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, create_rejects_empty_scale_blob)
{
    LayerParams lp;
    lp.name = "norm_empty_blob";
    lp.type = "NormalizeBBox";
    lp.blobs.push_back(Mat());
    EXPECT_THROW(NormalizeBBoxLayer::create(lp), cv::Exception);
    lp.blobs[0] = Mat(0, 2, CV_32F);
    EXPECT_THROW(NormalizeBBoxLayer::create(lp), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, create_rejects_wrong_scale_type)
{
    std::vector<int8_t> oneS8(1, 1);
    std::vector<uint8_t> oneU8(1, 1);
    std::vector<uint16_t> oneF16(1, 0x3c00);
    const std::vector<Mat> badScaleTypes = {
        Mat(1, 1, CV_8S, oneS8.data()),
        Mat(1, 1, CV_8U, oneU8.data()),
        Mat(1, 1, CV_16F, oneF16.data()),
        Mat(1, 1, CV_32S, Scalar(1)),
        Mat(1, 1, CV_64F, Scalar(1.0)),
        Mat(1, 1, CV_32FC3, Scalar(1.f, 1.f, 1.f)),
    };
    for (const Mat& bad : badScaleTypes)
    {
        LayerParams lp;
        lp.name = "norm_bad_scale_type";
        lp.type = "NormalizeBBox";
        lp.blobs.push_back(bad);
        EXPECT_THROW(NormalizeBBoxLayer::create(lp), cv::Exception);
    }
}

TEST_F(Layer_Test_NormalizeBBox, create_rejects_noncontinuous_scale)
{
    Mat backing(4, 4, CV_32F, Scalar(1.0f));
    Mat nonContigScale = backing(Rect(0, 0, 2, 2));
    ASSERT_FALSE(nonContigScale.isContinuous());

    LayerParams lp;
    lp.name = "norm_noncontig_scale";
    lp.type = "NormalizeBBox";
    lp.blobs.push_back(nonContigScale);
    EXPECT_THROW(NormalizeBBoxLayer::create(lp), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_empty_internals)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat validIn(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
    Mat validOut(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{validIn.clone()}, out{validOut.clone()}, emptyInt;
    EXPECT_THROW(layer->forward(in, out, emptyInt), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_non_f32_input)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat validBuf(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{Mat(std::vector<int>{1, 2, 2}, CV_8U, Scalar(1))};
    std::vector<Mat> out{Mat(std::vector<int>{1, 2, 2}, CV_32F)};
    std::vector<Mat> buf{validBuf.clone()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_non_f32_output)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat validIn(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
    Mat validBuf(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{validIn.clone()};
    std::vector<Mat> out{Mat(std::vector<int>{1, 2, 2}, CV_8U, Scalar(0))};
    std::vector<Mat> buf{validBuf.clone()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_noncontinuous_input)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat big(4, 4, CV_32F, Scalar(1.0f));
    Mat roi = big(Rect(0, 0, 2, 2));
    ASSERT_FALSE(roi.isContinuous());
    Mat ok2x2(2, 2, CV_32F, Scalar(1.0f));
    std::vector<Mat> in{roi}, out{ok2x2.clone()}, buf{ok2x2.clone()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_noncontinuous_output)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat big(4, 4, CV_32F, Scalar(1.0f));
    Mat ok2x2(2, 2, CV_32F, Scalar(1.0f));
    std::vector<Mat> in{ok2x2.clone()}, out{ok2x2.clone()}, buf{ok2x2.clone()};
    out[0] = big(Rect(1, 1, 2, 2));
    ASSERT_FALSE(out[0].isContinuous());
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_empty_input)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat validBuf(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{Mat()}, out{Mat()}, buf{validBuf.clone()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_inverted_axes)
{
    Ptr<Layer> layer = makeLayer(2, -2);
    ASSERT_TRUE(layer);

    Mat validIn(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
    Mat validOut(std::vector<int>{1, 2, 2}, CV_32F);
    Mat validBuf(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{validIn.clone()}, out{validOut.clone()}, buf{validBuf.clone()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_mutated_scale_blobs)
{
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);

    Mat validIn(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
    Mat validOut(std::vector<int>{1, 2, 2}, CV_32F);
    Mat validBuf(std::vector<int>{1, 2, 2}, CV_32F);
    std::vector<Mat> in{validIn.clone()}, out{validOut.clone()}, buf{validBuf.clone()};

    std::vector<int8_t> oneS8(1, 1);
    layer->blobs = {Mat(1, 1, CV_8S, oneS8.data())};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);

    layer->blobs = {Mat()};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);

    Mat big(4, 4, CV_32F, Scalar(1.0f));
    layer->blobs = {big(Rect(0, 0, 2, 2))};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);

    layer->blobs = {Mat(1, 1, CV_32F, Scalar(1.0f)), Mat(1, 1, CV_32F, Scalar(1.0f))};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);

    layer->blobs = {Mat(3, 1, CV_32F, Scalar(1.0f))};
    EXPECT_THROW(layer->forward(in, out, buf), cv::Exception);
    layer->blobs.clear();
}

TEST_F(Layer_Test_NormalizeBBox, forward_passes_int_max_element_input_to_factorization)
{
    // INT_MAX leading elements are continuous and within the element-count bound, so the
    // factors come out as num = INT_MAX, numPlanes = 1, planeSize = 1 without wrapping. A
    // scale blob of the wrong size stops the first iteration, which touches a single
    // element, before the one-float storage is left.
    Ptr<Layer> layer = makeLayer(1, 1);
    ASSERT_TRUE(layer);

    float inpStorage = 0.f, outStorage = 0.f;
    std::vector<Mat> in{headerOnly({2147483647, 1}, &inpStorage)};
    std::vector<Mat> out{headerOnly({2147483647, 1}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    ASSERT_TRUE(in[0].isContinuous());
    layer->blobs = {Mat(3, 1, CV_32F, Scalar(1.0f))};
    expectForwardError(layer, in, out, buf, "scale.total() == static_cast<size_t>(numPlanes)");
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_num_above_int_max)
{
    // 65536 * 32768 = 2^31 = INT_MAX + 1 leading elements before start_axis = 2. The
    // header is not continuous, so the layer rejects it before num is computed in int.
    Ptr<Layer> layer = makeLayer(2, 2);
    ASSERT_TRUE(layer);

    float inpStorage = 0.f, outStorage = 0.f;
    std::vector<Mat> in{headerOnly({65536, 32768, 1}, &inpStorage)};
    std::vector<Mat> out{headerOnly({65536, 32768, 1}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, continuityError);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_num_planes_above_int_max)
{
    // Normalized axes 1..2 span 65536 * 32768 = 2^31 planes, which is not continuous.
    Ptr<Layer> layer = makeLayer(1, 2);
    ASSERT_TRUE(layer);

    float inpStorage = 0.f, outStorage = 0.f;
    std::vector<Mat> in{headerOnly({1, 65536, 32768}, &inpStorage)};
    std::vector<Mat> out{headerOnly({1, 65536, 32768}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, continuityError);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_plane_size_above_int_max)
{
    // Trailing axes 2..3 give a plane of 65536 * 32768 = 2^31 elements, which is not
    // continuous.
    Ptr<Layer> layer = makeLayer(1, 1);
    ASSERT_TRUE(layer);

    float inpStorage = 0.f, outStorage = 0.f;
    std::vector<Mat> in{headerOnly({1, 1, 65536, 32768}, &inpStorage)};
    std::vector<Mat> out{headerOnly({1, 1, 65536, 32768}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, continuityError);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_int_wrapped_dims_product)
{
    // 163840 * 32768 = 5 * 2^30. Accumulated in int this wraps to 2^30, which still
    // divides the element count exactly (plane size 5), so the former int total() accepted
    // the shape. The header is not continuous, so the layer rejects it before any product.
    Ptr<Layer> layer = makeLayer(2, 2);
    ASSERT_TRUE(layer);

    float inpStorage = 0.f, outStorage = 0.f;
    std::vector<Mat> in{headerOnly({163840, 32768, 1}, &inpStorage)};
    std::vector<Mat> out{headerOnly({163840, 32768, 1}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, continuityError);
}

TEST_F(Layer_Test_NormalizeBBox, forward_rejects_uint64_wrapped_dims_product)
{
    // A continuous header with 2^64 + 4 elements over 4-float buffers. Each axis range
    // splits the shape differently, so the element-count bound must stop the running
    // product inside planeSize, numPlanes and num respectively.
    std::vector<float> inpData(4, 1.f), outData(4, 0.f);
    std::vector<Mat> in{headerOnly(uint64WrappedDims(), inpData.data())};
    std::vector<Mat> out{headerOnly(uint64WrappedDims(), outData.data())};
    ASSERT_TRUE(in[0].isContinuous());
    ASSERT_EQ(in[0].total(), static_cast<size_t>(4));
    for (int axis = 0; axis < 3; ++axis)
    {
        SCOPED_TRACE(cv::format("start_axis = end_axis = %d", axis));
        Ptr<Layer> layer = makeLayer(axis, axis);
        ASSERT_TRUE(layer);
        std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
        expectForwardError(layer, in, out, buf, elementCountError);
    }
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_valid_control)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;

    float inpData[] = {3.f, 6.f, 4.f, 8.f};
    MappingCounter counter(true);
    Mat inp(std::vector<int>{1, 2, 2}, CV_32F, inpData);
    inp.allocator = &counter;
    std::vector<Mat> in{inp};
    std::vector<Mat> out{Mat(std::vector<int>{1, 2, 2}, CV_32F, Scalar(0))};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 2, 2}, CV_32F)};
    layer->forward(in, out, buf);

    EXPECT_GT(counter.count, 0) << "the OpenCL path did not map the input";
    float expectedData[] = {0.6f, 0.6f, 0.8f, 0.8f};
    normAssert(out[0], Mat(std::vector<int>{1, 2, 2}, CV_32F, expectedData), "", 1e-5, 1e-5);
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_rejects_element_count_above_int_max)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer(2, 2);
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;

    // The OpenCL path must reject 2^31 elements before mapping the input to a UMat. Its
    // exception is caught by CV_OCL_RUN, and the CPU path then rejects the same input.
    float inpStorage = 0.f, outStorage = 0.f;
    MappingCounter counter(false);
    Mat inp = headerOnly({65536, 32768, 1}, &inpStorage);
    inp.allocator = &counter;
    std::vector<Mat> in{inp};
    std::vector<Mat> out{headerOnly({65536, 32768, 1}, &outStorage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, continuityError);
    EXPECT_EQ(counter.count, 0) << "the OpenCL path mapped an input with more than INT_MAX elements";
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_rejects_uint64_wrapped_dims_product)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer(1, 1);
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;

    // The OpenCL path must reject the continuous 2^64 + 4 element header with the
    // element-count bound before mapping it to a UMat.
    std::vector<float> inpData(4, 1.f), outData(4, 0.f);
    MappingCounter counter(false);
    Mat inp = headerOnly(uint64WrappedDims(), inpData.data());
    ASSERT_TRUE(inp.isContinuous());
    inp.allocator = &counter;
    std::vector<Mat> in{inp};
    std::vector<Mat> out{headerOnly(uint64WrappedDims(), outData.data())};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 1, 1}, CV_32F)};
    expectForwardError(layer, in, out, buf, elementCountError);
    EXPECT_EQ(counter.count, 0) << "the OpenCL path mapped an input with more than INT_MAX elements";
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_rejects_zero_dim_input)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;

    // A {0, 2, 2} header is empty. The OpenCL path checks the shape before mapping and
    // before its own empty check, so it must reject the zero dimension before the
    // element-count bound divides by the running product. The CPU path then reports the
    // empty input.
    float storage = 0.f;
    MappingCounter counter(false);
    Mat inp(std::vector<int>{0, 2, 2}, CV_32F, &storage);
    inp.allocator = &counter;
    std::vector<Mat> in{inp};
    std::vector<Mat> out{Mat(std::vector<int>{0, 2, 2}, CV_32F, &storage)};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 2, 2}, CV_32F)};
    expectForwardError(layer, in, out, buf, "NormalizeBBox: input tensor must not be empty");
    EXPECT_EQ(counter.count, 0) << "the OpenCL path mapped an empty input";
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_rejects_mutated_scale_blob)
{
    // The OpenCL path reads the scale blob itself, so it must validate it before the
    // first multiply(); otherwise a 1-byte INT8 blob is read as a 4-byte float.
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;
    std::vector<int8_t> oneS8(1, 1);
    layer->blobs = {Mat(1, 1, CV_8S, oneS8.data())};

    float inpData[] = {3.f, 6.f, 4.f, 8.f};
    MappingCounter counter(true);
    Mat inp(std::vector<int>{1, 2, 2}, CV_32F, inpData);
    inp.allocator = &counter;
    std::vector<Mat> in{inp};
    std::vector<Mat> out{Mat(std::vector<int>{1, 2, 2}, CV_32F, Scalar(0))};
    std::vector<Mat> buf{Mat(std::vector<int>{1, 2, 2}, CV_32F)};
    expectForwardError(layer, in, out, buf, "NormalizeBBox: scale blob must be CV_32F");
    EXPECT_GT(counter.count, 0) << "the OpenCL path did not map the input";
}

TEST_F(Layer_Test_NormalizeBBox, forward_ocl_rejects_noncontinuous_output)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");
    Ptr<Layer> layer = makeLayer();
    ASSERT_TRUE(layer);
    layer->preferableTarget = DNN_TARGET_OPENCL;

    float inpData[] = {3.f, 6.f, 4.f, 8.f};
    Mat big(4, 4, CV_32F, Scalar(0.f));
    Mat ok2x2(2, 2, CV_32F);
    std::vector<Mat> in{Mat(std::vector<int>{1, 2, 2}, CV_32F, inpData)};
    std::vector<Mat> out{big(Rect(1, 1, 2, 2))};
    ASSERT_FALSE(out[0].isContinuous());
    std::vector<Mat> buf{ok2x2};
    expectForwardError(layer, in, out, buf, continuityError);
}

}} // namespace
