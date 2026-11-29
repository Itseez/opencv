// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/cuda.hpp>

#ifdef HAVE_CUDA
#include "../src/cuda4dnn/csl/workspace.hpp"
#include <limits>
#endif

namespace opencv_test { namespace {

#ifdef HAVE_CUDA
TEST(CUDA_Workspace, TensorSpanSizeTOverflow)
{
    if (!cv::cuda::getCudaEnabledDeviceCount())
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
        EXPECT_THROW(span.subspan(0, 65536, 65536), cv::Exception);
        TensorView<std::int8_t> view(span);
        EXPECT_THROW(view.subview(0, 65536, 65536), cv::Exception);
    }

    // 65536 * 65536 = 2^32 wraps 32-bit int to 0 (silent OOB on release builds);
    // 46341 * 46341 overflows signed int32 (UB under UBSan);
    // (1<<30) * (1<<30) * 16 = 2^64 wraps 64-bit size_t to 0.
    const std::vector<std::vector<int>> bad_byte_shapes{
        {65536, 65536},
        {46341, 46341},
        {1 << 30, 1 << 30, 16}
    };
    for (const auto& bad_shape : bad_byte_shapes)
    {
        {
            WorkspaceAllocator alloc(ws);
            EXPECT_THROW(alloc.get_tensor_span<std::int8_t>(bad_shape.begin(), bad_shape.end()), cv::Exception);
        }
        {
            WorkspaceAllocator alloc(ws);
            WorkspaceInstance inst = alloc.get_instance(256);
            EXPECT_THROW(inst.get_tensor_span<std::int8_t>(bad_shape.begin(), bad_shape.end()), cv::Exception);
        }
    }

    // (1<<30) * (1<<30) * 4 = 2^62 fits in 64-bit size_t, but multiplying by sizeof(float) wraps to 0.
    {
        const std::vector<int> byte_wrap_shape{1 << 30, 1 << 30, 4};
        WorkspaceAllocator alloc(ws);
        EXPECT_THROW(alloc.get_tensor_span<float>(byte_wrap_shape.begin(), byte_wrap_shape.end()), cv::Exception);
        WorkspaceInstance inst = alloc.get_instance(256);
        EXPECT_THROW(inst.get_tensor_span<float>(byte_wrap_shape.begin(), byte_wrap_shape.end()), cv::Exception);
    }

    // get_span must also reject counts whose count * sizeof(float) wraps size_t.
    {
        const std::size_t wrap_count = (std::numeric_limits<std::size_t>::max() / sizeof(float)) + 1;
        WorkspaceAllocator alloc(ws);
        EXPECT_THROW(alloc.get_span<float>(wrap_count), cv::Exception);
        WorkspaceInstance inst = alloc.get_instance(256);
        EXPECT_THROW(inst.get_span<float>(wrap_count), cv::Exception);
    }

    // Non-positive dimensions must fail with StsBadArg without mutating WorkspaceAllocator state.
    {
        const std::vector<int> zero_shape{0, 1};
        const std::vector<int> valid_shape{16, 16};
        WorkspaceAllocator alloc(ws);
        EXPECT_THROW(alloc.get_tensor_span<std::int8_t>(zero_shape.begin(), zero_shape.end()), cv::Exception);
        auto span = alloc.get_tensor_span<std::int8_t>(valid_shape.begin(), valid_shape.end());
        EXPECT_EQ(span.size(), std::size_t{256});
    }
}
#endif

}} // namespace
