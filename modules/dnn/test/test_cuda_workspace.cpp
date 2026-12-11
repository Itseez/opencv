// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/cuda.hpp>

#if defined(CV_CUDA4DNN) && CV_CUDA4DNN
#include "../src/cuda4dnn/csl/workspace.hpp"
#include <limits>
#endif

namespace opencv_test { namespace {

#if defined(CV_CUDA4DNN) && CV_CUDA4DNN

#define EXPECT_CV_ERROR_CODE(expr, expected_code) \
    do { \
        bool caught = false; \
        try { \
            (void)(expr); \
        } catch (const cv::Exception& e) { \
            caught = true; \
            EXPECT_EQ(e.code, (expected_code)) << "Unexpected cv::Exception: " << e.what(); \
        } \
        EXPECT_TRUE(caught) << "Expected cv::Exception(" #expected_code ") for: " #expr; \
    } while (false)

TEST(CUDA_Workspace, TensorSpanSizeTOverflow)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    using namespace cv::dnn::cuda4dnn::csl;
    Workspace ws;
    ws.require(256);

    // Valid 256-byte allocation succeeds.
    {
        const std::vector<int> valid_shape{16, 16};
        WorkspaceAllocator alloc(ws);
        auto span = alloc.get_tensor_span<std::int8_t>(valid_shape.begin(), valid_shape.end());
        EXPECT_EQ(span.size(), std::size_t{256});

        // Sibling OOB checks in TensorSpan::subspan and TensorView::subview must not wrap 65536*65536 to 0.
        EXPECT_CV_ERROR_CODE(span.subspan(0, 65536, 65536), cv::Error::StsBadArg);
        TensorView<std::int8_t> view(span);
        EXPECT_CV_ERROR_CODE(view.subview(0, 65536, 65536), cv::Error::StsBadArg);
    }

    // (1<<30) * (1<<30) * 4 = 2^62 fits in 64-bit size_t, but multiplying by sizeof(float) wraps to 0.
    {
        const std::vector<int> byte_wrap_shape{1 << 30, 1 << 30, 4};
        WorkspaceAllocator alloc(ws);
        EXPECT_CV_ERROR_CODE(alloc.get_tensor_span<float>(byte_wrap_shape.begin(), byte_wrap_shape.end()), cv::Error::StsNoMem);
        WorkspaceInstance inst = alloc.get_instance(256);
        EXPECT_CV_ERROR_CODE(inst.get_tensor_span<float>(byte_wrap_shape.begin(), byte_wrap_shape.end()), cv::Error::StsNoMem);
    }

    // get_span must also reject counts whose count * sizeof(float) wraps size_t.
    {
        const std::size_t wrap_count = (std::numeric_limits<std::size_t>::max() / sizeof(float)) + 1;
        WorkspaceAllocator alloc(ws);
        EXPECT_CV_ERROR_CODE(alloc.get_span<float>(wrap_count), cv::Error::StsNoMem);
        WorkspaceInstance inst = alloc.get_instance(256);
        EXPECT_CV_ERROR_CODE(inst.get_span<float>(wrap_count), cv::Error::StsNoMem);
    }

    // Non-positive, empty, and over-rank shapes must fail without mutating WorkspaceAllocator state.
    {
        const std::vector<int> zero_shape{0, 1};
        const std::vector<int> empty_shape;
        const std::vector<int> over_rank_shape(CSL_MAX_TENSOR_RANK + 1, 1);
        const std::vector<int> valid_shape{16, 16};
        WorkspaceAllocator alloc(ws);
        EXPECT_CV_ERROR_CODE(alloc.get_tensor_span<std::int8_t>(zero_shape.begin(), zero_shape.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(alloc.get_tensor_span<std::int8_t>(empty_shape.begin(), empty_shape.end()), cv::Error::StsAssert);
        EXPECT_CV_ERROR_CODE(alloc.get_tensor_span<std::int8_t>(over_rank_shape.begin(), over_rank_shape.end()), cv::Error::StsAssert);
        auto span = alloc.get_tensor_span<std::int8_t>(valid_shape.begin(), valid_shape.end());
        EXPECT_EQ(span.size(), std::size_t{256});
    }
}

// 65536 * 65536 = 2^32 wraps 32-bit int to 0 (silent OOB on release builds);
// 46341 * 46341 overflows signed int32 (UB under UBSan);
// (1<<30) * (1<<30) * 16 = 2^64 wraps 64-bit size_t to 0.
typedef testing::TestWithParam<std::vector<int> > CUDA_Workspace_BadByteShape;
TEST_P(CUDA_Workspace_BadByteShape, TensorSpanSizeTOverflow)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    using namespace cv::dnn::cuda4dnn::csl;
    Workspace ws;
    ws.require(256);
    const std::vector<int>& bad_shape = GetParam();
    {
        WorkspaceAllocator alloc(ws);
        EXPECT_CV_ERROR_CODE(alloc.get_tensor_span<std::int8_t>(bad_shape.begin(), bad_shape.end()), cv::Error::StsNoMem);
    }
    {
        WorkspaceAllocator alloc(ws);
        WorkspaceInstance inst = alloc.get_instance(256);
        EXPECT_CV_ERROR_CODE(inst.get_tensor_span<std::int8_t>(bad_shape.begin(), bad_shape.end()), cv::Error::StsNoMem);
    }
}
INSTANTIATE_TEST_CASE_P(/**/, CUDA_Workspace_BadByteShape, testing::Values(
    std::vector<int>{65536, 65536}, std::vector<int>{46341, 46341}, std::vector<int>{1 << 30, 1 << 30, 16}));

TEST(CUDA_Workspace, TensorResizeAndManagedPtrOverflow)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    using namespace cv::dnn::cuda4dnn::csl;

    // 2147418113 * 1718039348 * 5 = 2^64 + 4: wraps both 64-bit and 32-bit size_t to 4.
    const std::vector<int> wrap_to_4{2147418113, 1718039348, 5};
    // (1<<30) * (1<<30) * 16 = 2^64: wraps 64-bit size_t to 0.
    const std::vector<int> wrap_to_0{1 << 30, 1 << 30, 16};
    // Valid positive shape whose product exceeds SIZE_MAX; must fail with StsBadArg before cudaMalloc.
    const std::vector<int> int_max_overflow{
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 5
    };
    // 2147418113 * 429509837 * 5 = 2^62 + 1: fits in 64-bit size_t, but * sizeof(float) wraps to 4 bytes.
    const std::vector<int> float_byte_wrap_to_4{2147418113, 429509837, 5};
    const std::vector<int> float_byte_wrap_to_0{1 << 30, 1 << 30, 4};

    // Fresh Tensor construction must reject element-count and byte-size overflows with StsBadArg before cudaMalloc.
    EXPECT_CV_ERROR_CODE((Tensor<std::int8_t>(wrap_to_4.begin(), wrap_to_4.end())), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE((Tensor<std::int8_t>(wrap_to_0.begin(), wrap_to_0.end())), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE((Tensor<std::int8_t>(int_max_overflow.begin(), int_max_overflow.end())), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE((Tensor<float>(float_byte_wrap_to_4.begin(), float_byte_wrap_to_4.end())), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE((Tensor<float>(float_byte_wrap_to_0.begin(), float_byte_wrap_to_0.end())), cv::Error::StsBadArg);

    // Existing Tensor::resize must reject overflows and non-positive extents without mutating state.
    {
        const std::vector<std::size_t> orig_shape{16, 16};
        const std::vector<int> zero_shape{0, 1};
        const std::vector<int> neg_shape{-1, 4};
        const std::vector<int> neg_pair{-1, -1};
        Tensor<std::int8_t> tensor(16, 16);
        EXPECT_CV_ERROR_CODE(tensor.resize(wrap_to_4.begin(), wrap_to_4.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(wrap_to_0.begin(), wrap_to_0.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(int_max_overflow.begin(), int_max_overflow.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(0, 1), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(-1, 4), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(-1, -1), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(std::numeric_limits<std::uint64_t>::max()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(zero_shape.begin(), zero_shape.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(neg_shape.begin(), neg_shape.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(neg_pair.begin(), neg_pair.end()), cv::Error::StsBadArg);
        EXPECT_EQ(tensor.shape_as_vector(), orig_shape);
        EXPECT_EQ(tensor.size(), std::size_t{256});
    }
    {
        const std::vector<std::size_t> orig_shape{4, 4};
        Tensor<float> tensor(4, 4);
        EXPECT_CV_ERROR_CODE(tensor.resize(float_byte_wrap_to_4.begin(), float_byte_wrap_to_4.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(float_byte_wrap_to_0.begin(), float_byte_wrap_to_0.end()), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE(tensor.resize(std::numeric_limits<std::size_t>::max()), cv::Error::StsBadArg);
        EXPECT_EQ(tensor.shape_as_vector(), orig_shape);
        EXPECT_EQ(tensor.size(), std::size_t{16});
    }

    // ManagedPtr must reject byte-size wraps and zero-element resets (both unique and aliased).
    {
        const std::size_t wrap_float_count = (std::numeric_limits<std::size_t>::max() / sizeof(float)) + 1;
        EXPECT_CV_ERROR_CODE((ManagedPtr<float>(wrap_float_count)), cv::Error::StsNoMem);
        ManagedPtr<float> ptr(4);
        EXPECT_CV_ERROR_CODE(ptr.reset(wrap_float_count), cv::Error::StsNoMem);
        EXPECT_CV_ERROR_CODE(ptr.reset(0), cv::Error::StsBadArg);
        EXPECT_EQ(ptr.size(), std::size_t{4});
        ManagedPtr<float> alias(ptr);
        EXPECT_CV_ERROR_CODE(ptr.reset(wrap_float_count), cv::Error::StsNoMem);
        EXPECT_CV_ERROR_CODE(ptr.reset(0), cv::Error::StsBadArg);
        EXPECT_EQ(ptr.size(), std::size_t{4});
        EXPECT_EQ(alias.size(), std::size_t{4});
    }

    // Direct TensorSpan / TensorView constructors must reject overflowing shapes with StsBadArg.
    {
        Tensor<std::int8_t> backing(16, 16);
        EXPECT_CV_ERROR_CODE((TensorSpan<std::int8_t>(backing.get(), wrap_to_4.begin(), wrap_to_4.end())), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE((TensorSpan<std::int8_t>(backing.get(), int_max_overflow.begin(), int_max_overflow.end())), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE((TensorView<std::int8_t>(backing.get(), wrap_to_4.begin(), wrap_to_4.end())), cv::Error::StsBadArg);
        EXPECT_CV_ERROR_CODE((TensorView<std::int8_t>(backing.get(), int_max_overflow.begin(), int_max_overflow.end())), cv::Error::StsBadArg);
    }

    // WorkspaceBuilder::require must accept 0 and reject byte-alignment and cumulative overflows.
    {
        WorkspaceBuilder builder;
        builder.require<std::int8_t>(0);
        EXPECT_EQ(builder.required_workspace_size(), std::size_t{0});

        const std::size_t wrap_float_count = (std::numeric_limits<std::size_t>::max() / sizeof(float)) + 1;
        EXPECT_CV_ERROR_CODE(builder.require<float>(wrap_float_count), cv::Error::StsNoMem);
        EXPECT_CV_ERROR_CODE(builder.require<std::int8_t>(std::numeric_limits<std::size_t>::max()), cv::Error::StsNoMem);

        const std::size_t half_max = (std::numeric_limits<std::size_t>::max() / 2) & ~std::size_t{255};
        builder.require<std::int8_t>(half_max);
        builder.require<std::int8_t>(half_max);
        EXPECT_CV_ERROR_CODE(builder.require<std::int8_t>(512), cv::Error::StsNoMem);
    }
}

template <class TensorLike>
void checkReshapeGuards(TensorLike& obj)
{
    // 2147418113 * 1718039348 * 5 = 2^64 + 4: wraps int64_t and size_t to 4 (matching a 1x1x2x2 tensor).
    const std::vector<int> wrap_to_4{2147418113, 1718039348, 5};
    const std::vector<int> deduce_wrap_to_neg4{-1, 2147418113, 1718039348, 5};
    const std::vector<int> int_max_overflow{
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 5
    };
    const std::vector<std::int64_t> wide_wrap_32{(std::int64_t{1} << 32) + 4};
    const std::vector<std::size_t> orig_shape{1, 1, 2, 2};
    const std::size_t size_max = std::numeric_limits<std::size_t>::max();

    EXPECT_CV_ERROR_CODE(obj.reshape(wrap_to_4.begin(), wrap_to_4.end()), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(2147418113, 1718039348, 5), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(deduce_wrap_to_neg4.begin(), deduce_wrap_to_neg4.end()), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(-1, 2147418113, 1718039348, 5), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(int_max_overflow.begin(), int_max_overflow.end()), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(wide_wrap_32.begin(), wide_wrap_32.end()), cv::Error::StsBadArg);
    // Unsigned SIZE_MAX passed to variadic reshape must not convert to -1 and trigger deduction.
    EXPECT_CV_ERROR_CODE(obj.reshape(size_max), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(obj.reshape(1, 1, 2, size_max), cv::Error::StsBadArg);
    try {
        obj.reshape(size_max);
    } catch (const cv::Exception& e) {
        EXPECT_NE(e.err.find("exceeds the int64 range"), std::string::npos) << e.what();
    }
    EXPECT_EQ(obj.shape_as_vector(), orig_shape);

    // Valid reshapes (positive, deduced -1, and unsigned iterator) remain accepted.
    obj.reshape(1, 1, 1, 4);
    EXPECT_EQ(obj.shape_as_vector(), (std::vector<std::size_t>{1, 1, 1, 4}));
    obj.reshape(1, 1, -1, 2);
    EXPECT_EQ(obj.shape_as_vector(), orig_shape);
    const std::vector<std::size_t> unsigned_shape{1, 1, 4, 1};
    obj.reshape(unsigned_shape.begin(), unsigned_shape.end());
    EXPECT_EQ(obj.shape_as_vector(), unsigned_shape);
    obj.reshape(1, 1, 2, 2);
    EXPECT_EQ(obj.shape_as_vector(), orig_shape);
}

TEST(CUDA_Workspace, TensorSizeAboveIntMax)
{
    using namespace cv::dnn::cuda4dnn::csl;

    // size() and size_range() of 2^33 elements; an int accumulator would wrap to 0. No device memory is used.
    const std::vector<int> shape{2, 65536, 65536};
    const std::size_t total = std::size_t{1} << 33;

    TensorSpan<std::int8_t> span(DevicePtr<std::int8_t>(nullptr), shape.begin(), shape.end());
    EXPECT_EQ(span.size(), total);
    EXPECT_EQ(span.size_range(0, 3), total);
    EXPECT_EQ(span.size_range(1, 3), total / 2);

    TensorView<std::int8_t> view(DevicePtr<const std::int8_t>(nullptr), shape.begin(), shape.end());
    EXPECT_EQ(view.size(), total);
    EXPECT_EQ(view.size_range(0, 3), total);
    EXPECT_EQ(view.size_range(1, 3), total / 2);
}

TEST(CUDA_Workspace, TensorReshapeOverflow)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    using namespace cv::dnn::cuda4dnn::csl;

    // Rank 4 so TensorSpan::reshape's rank() >= new_rank precondition passes and tests the product guard.
    Tensor<std::int8_t> tensor(1, 1, 2, 2);
    TensorSpan<std::int8_t> span(tensor);
    TensorView<std::int8_t> view(tensor);

    checkReshapeGuards(tensor);
    checkReshapeGuards(span);
    checkReshapeGuards(view);

    // Over-rank iterator reshapes must fail with StsAssert rather than overflowing static shape storage.
    std::vector<int> over_rank(CSL_MAX_TENSOR_RANK + 1, 1);
    over_rank.back() = 4;
    const std::vector<std::size_t> orig_shape{1, 1, 2, 2};
    EXPECT_CV_ERROR_CODE(tensor.reshape(over_rank.begin(), over_rank.end()), cv::Error::StsAssert);
    EXPECT_CV_ERROR_CODE(span.reshape(over_rank.begin(), over_rank.end()), cv::Error::StsAssert);
    EXPECT_CV_ERROR_CODE(view.reshape(over_rank.begin(), over_rank.end()), cv::Error::StsAssert);
    EXPECT_EQ(tensor.shape_as_vector(), orig_shape);
    EXPECT_EQ(span.shape_as_vector(), orig_shape);
    EXPECT_EQ(view.shape_as_vector(), orig_shape);

    // subspan and subview must reject wrap-to-4 and unsigned SIZE_MAX extents.
    const std::size_t size_max = std::numeric_limits<std::size_t>::max();
    EXPECT_CV_ERROR_CODE(span.subspan(0, 2147418113, 1718039348, 5), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(view.subview(0, 2147418113, 1718039348, 5), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(span.subspan(0, size_max), cv::Error::StsBadArg);
    EXPECT_CV_ERROR_CODE(view.subview(0, size_max), cv::Error::StsBadArg);
}

#undef EXPECT_CV_ERROR_CODE
#endif

}} // namespace
