// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#ifndef OPENCV_DNN_SRC_CUDA4DNN_KERNELS_SOFTMAX_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_KERNELS_SOFTMAX_HPP

#include "../csl/stream.hpp"
#include "../csl/span.hpp"

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

template <class T>
void softmax(const csl::Stream& stream,
    csl::Span<T> output, csl::View<T> input,
    int axis_size, int outer_size, int inner_size, bool log_softmax);

template <class T>
void scatter_attention_ctx_tile(const csl::Stream& stream,
    csl::Span<T> output, csl::View<T> ctx_tile,
    int B, int N, int S_q, int q_start, int qlen, int dV);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_KERNELS_SOFTMAX_HPP */
