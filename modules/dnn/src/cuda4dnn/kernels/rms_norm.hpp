// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_KERNELS_RMS_NORM_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_KERNELS_RMS_NORM_HPP

#include "../csl/stream.hpp"
#include "../csl/span.hpp"

#include <cstddef>

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    template <class T>
    void fused_rmsnorm(const csl::Stream& stream, csl::Span<T> output, csl::View<T> input,
                       csl::View<T> scale, std::size_t loops, std::size_t norm_size, float eps);

}}}} // namespace cv::dnn::cuda4dnn::kernels

#endif // OPENCV_DNN_SRC_CUDA4DNN_KERNELS_RMS_NORM_HPP
