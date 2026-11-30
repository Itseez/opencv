// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owner

#ifndef OPENCV_DNN_CUDA4DNN_CSL_CUDNN_GRAPH_HPP
#define OPENCV_DNN_CUDA4DNN_CSL_CUDNN_GRAPH_HPP

#include "cudnn.hpp"

#include "../pointer.hpp"
#include "../workspace.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <cstdint>
#include <algorithm>
#include <array>
#include <type_traits>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn { namespace csl { namespace cudnn {

    struct SDPAGraphParams {
        int64_t B = 0;
        int64_t H = 0;
        int64_t S_q = 0;
        int64_t S_kv = 0;
        int64_t D_qk = 0;
        int64_t D_v = 0;
        std::array<int64_t, 4> q_stride = {0, 0, 0, 1}; // for [B, H, S_q, D_qk]
        std::array<int64_t, 4> k_stride = {0, 0, 0, 1}; // for [B, H, S_kv, D_qk] (transposed to KT internally)
        std::array<int64_t, 4> v_stride = {0, 0, 0, 1}; // for [B, H, S_kv, D_v]
        std::array<int64_t, 4> o_stride = {0, 0, 0, 1}; // for [B, H, S_q, D_v]
        float scale = 1.0f;
    };

#if defined(HAVE_CUDNNJIT) || (defined(HAVE_CUDNN) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 90000))

    /** RAII wrapper for a cuDNN Graph-API backend descriptor */
    class BackendDescriptor {
    public:
        BackendDescriptor() noexcept : descriptor{ nullptr } { }
        BackendDescriptor(const BackendDescriptor&) = delete;
        BackendDescriptor(BackendDescriptor&& other) noexcept : descriptor{ other.descriptor } {
            other.descriptor = nullptr;
        }

        BackendDescriptor(cudnnBackendDescriptorType_t type) {
            CUDA4DNN_CHECK_CUDNN(cudnnBackendCreateDescriptor(type, &descriptor));
        }

        ~BackendDescriptor() noexcept {
            if (descriptor != nullptr)
                cudnnBackendDestroyDescriptor(descriptor);
        }

        BackendDescriptor& operator=(const BackendDescriptor&) = delete;
        BackendDescriptor& operator=(BackendDescriptor&& other) noexcept {
            if (&other != this) {
                if (descriptor != nullptr)
                    cudnnBackendDestroyDescriptor(descriptor);
                descriptor = other.descriptor;
                other.descriptor = nullptr;
            }
            return *this;
        }

        void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type, int64_t count, const void* value) {
            CUDA4DNN_CHECK_CUDNN(cudnnBackendSetAttribute(descriptor, name, type, count, const_cast<void*>(value)));
        }

        void finalize() {
            CUDA4DNN_CHECK_CUDNN(cudnnBackendFinalize(descriptor));
        }

        cudnnBackendDescriptor_t get() const noexcept { return descriptor; }
        explicit operator bool() const noexcept { return descriptor != nullptr; }

    private:
        cudnnBackendDescriptor_t descriptor;
    };

    inline BackendDescriptor makeTensorDescriptor(
        int64_t uid, cudnnDataType_t dtype,
        int64_t rank, const int64_t* dim, const int64_t* stride,
        int64_t alignment = 16, bool is_virtual = false, bool is_by_value = false)
    {
        BackendDescriptor desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        desc.set(CUDNN_ATTR_TENSOR_DATA_TYPE,      CUDNN_TYPE_DATA_TYPE, 1, &dtype);
        desc.set(CUDNN_ATTR_TENSOR_DIMENSIONS,     CUDNN_TYPE_INT64, rank, dim);
        desc.set(CUDNN_ATTR_TENSOR_STRIDES,        CUDNN_TYPE_INT64, rank, stride);
        desc.set(CUDNN_ATTR_TENSOR_UNIQUE_ID,      CUDNN_TYPE_INT64, 1, &uid);
        desc.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
        if (is_virtual)
            desc.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL,  CUDNN_TYPE_BOOLEAN, 1, &is_virtual);
        if (is_by_value)
            desc.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &is_by_value);
        desc.finalize();
        return desc;
    }

    template <class T>
    BackendDescriptor makeTensorDescriptor(int64_t uid, const std::vector<int64_t>& dim, const std::vector<int64_t>& stride) {
        return makeTensorDescriptor(
            uid, detail::get_data_type<T>(),
            static_cast<int64_t>(dim.size()), dim.data(), stride.data());
    }

    /** channel-last strides for a tensor whose dims stay in [N, C, spatial...] order */
    inline std::vector<int64_t> channelLastStrides(const std::vector<int64_t>& shape) {
        const int64_t rank = static_cast<int64_t>(shape.size());
        CV_Assert(rank >= 3);
        std::vector<int64_t> stride(rank);
        stride[1] = 1;
        int64_t running = shape[1];
        for (int64_t k = rank - 1; k >= 2; k--) {
            stride[k] = running;
            running *= shape[k];
        }
        stride[0] = running;
        return stride;
    }

    /** packed strides for a tensor in [N, C, spatial...] order, i.e. the NCHW layout the engine keeps */
    inline std::vector<int64_t> packedStrides(const std::vector<int64_t>& shape) {
        const int64_t rank = static_cast<int64_t>(shape.size());
        CV_Assert(rank >= 3);
        std::vector<int64_t> stride(rank);
        int64_t running = 1;
        for (int64_t k = rank - 1; k >= 0; k--) {
            stride[k] = running;
            running *= shape[k];
        }
        return stride;
    }

    /** wraps finalized ops in an op graph and keeps the first heuristic engine config whose plan compiles
     *
     * With \p strictFP32 set, engines that run FP32 on tensor cores (TF32) are skipped; the fallback heuristic
     * is tried next, and TF32 is used (with a one-time warning) only when no exact FP32 engine exists.
     */
    inline void buildExecutionPlan(const Handle& handle, const std::vector<cudnnBackendDescriptor_t>& ops,
                                   const char* what, bool strictFP32,
                                   BackendDescriptor& opGraph, BackendDescriptor& engineConfig,
                                   BackendDescriptor& executionPlan, int64_t& workspace_size)
    {
        CV_Assert(!ops.empty());
        opGraph = BackendDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        {
            cudnnHandle_t h = handle.get();
            opGraph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &h);
            opGraph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                        static_cast<int64_t>(ops.size()), ops.data());
            opGraph.finalize();
        }

        /* keep the first engine config whose plan finalizes (i.e. compiles) */
        auto pick = [&](cudnnBackendHeurMode_t mode, bool strict) {
            BackendDescriptor heuristics(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
            cudnnBackendDescriptor_t g = opGraph.get();
            heuristics.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &g);
            heuristics.set(CUDNN_ATTR_ENGINEHEUR_MODE,            CUDNN_TYPE_HEUR_MODE,          1, &mode);
            if (cudnnBackendFinalize(heuristics.get()) != CUDNN_STATUS_SUCCESS)
                return false;

            constexpr int max_configs = 32;
            std::vector<BackendDescriptor> configs;
            configs.reserve(max_configs);
            std::array<cudnnBackendDescriptor_t, max_configs> configHandles{};
            for (int c = 0; c < max_configs; c++) {
                configs.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
                configHandles[c] = configs.back().get();
            }

            int64_t returned = 0;
            if (cudnnBackendGetAttribute(heuristics.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                         max_configs, &returned, configHandles.data()) != CUDNN_STATUS_SUCCESS)
                return false;

            const int64_t count = std::min<int64_t>(returned, static_cast<int64_t>(max_configs));
            for (int64_t c = 0; c < count; c++) {
                if (strict) {
                    BackendDescriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
                    cudnnBackendDescriptor_t e = engine.get();
                    int64_t n = 0;
                    CUDA4DNN_CHECK_CUDNN(cudnnBackendGetAttribute(
                        configHandles[c], CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &e));
                    std::array<cudnnBackendNumericalNote_t, CUDNN_NUMERICAL_NOTE_TYPE_COUNT> notes{};
                    CUDA4DNN_CHECK_CUDNN(cudnnBackendGetAttribute(
                        e, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE, notes.size(), &n, notes.data()));
                    if (std::find(notes.begin(), notes.begin() + n, CUDNN_NUMERICAL_NOTE_TENSOR_CORE) != notes.begin() + n)
                        continue;
                }

                BackendDescriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
                cudnnHandle_t h = handle.get();
                plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE,        CUDNN_TYPE_HANDLE,             1, &h);
                plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &configHandles[c]);
                if (cudnnBackendFinalize(plan.get()) == CUDNN_STATUS_SUCCESS) {
                    engineConfig = std::move(configs[c]);
                    executionPlan = std::move(plan);
                    return true;
                }
            }
            return false;
        };

        bool found = pick(CUDNN_HEUR_MODE_A, strictFP32) || pick(CUDNN_HEUR_MODE_FALLBACK, strictFP32);
        if (!found && strictFP32 && pick(CUDNN_HEUR_MODE_A, false))
            CV_LOG_ONCE_WARNING(NULL, "DNN/CUDA: cuDNN JIT has no exact FP32 engine for some " << what << " layers, using TF32 for them");

        if (!executionPlan)
            CV_Error(cv::Error::GpuApiCallError, cv::format("cuDNN did not produce an execution plan for the %s.", what));

        int64_t count = 0;
        CUDA4DNN_CHECK_CUDNN(cudnnBackendGetAttribute(
            executionPlan.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
            1, &count, &workspace_size));
    }

    inline void buildExecutionPlan(const Handle& handle, const BackendDescriptor& op, const char* what, bool strictFP32,
                                   BackendDescriptor& opGraph, BackendDescriptor& engineConfig,
                                   BackendDescriptor& executionPlan, int64_t& workspace_size)
    {
        std::vector<cudnnBackendDescriptor_t> ops = { op.get() };
        buildExecutionPlan(handle, ops, what, strictFP32, opGraph, engineConfig, executionPlan, workspace_size);
    }

    /** Cached cuDNN variant pack: rebuilt only when the bound pointers or workspace change. */
    template <std::size_t MaxPtrs>
    class VariantPackCache {
    public:
        VariantPackCache() = default;
        VariantPackCache(const VariantPackCache&) = delete;
        VariantPackCache(VariantPackCache&&) = default;
        VariantPackCache& operator=(const VariantPackCache&) = delete;
        VariantPackCache& operator=(VariantPackCache&&) = default;

        void reset() noexcept {
            variantPack = BackendDescriptor();
            cachedPointers.fill(nullptr);
            cachedWorkspace = nullptr;
            cachedCount = 0;
        }

        cudnnBackendDescriptor_t get(int64_t n, void* const* ptrs, const int64_t* uids, void* workspace) {
            CV_Assert(n >= 0 && static_cast<std::size_t>(n) <= MaxPtrs);
            bool match = static_cast<bool>(variantPack) && cachedCount == n && cachedWorkspace == workspace;
            for (int64_t i = 0; match && i < n; ++i)
                match = (cachedPointers[static_cast<std::size_t>(i)] == ptrs[i]);

            if (!match) {
                BackendDescriptor newVariantPack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
                newVariantPack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, n, ptrs);
                newVariantPack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,    CUDNN_TYPE_INT64,    n, uids);
                newVariantPack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE,     CUDNN_TYPE_VOID_PTR, 1, &workspace);
                newVariantPack.finalize();

                variantPack = std::move(newVariantPack);
                cachedPointers.fill(nullptr);
                for (int64_t i = 0; i < n; ++i)
                    cachedPointers[static_cast<std::size_t>(i)] = ptrs[i];
                cachedWorkspace = workspace;
                cachedCount = n;
            }
            return variantPack.get();
        }

    private:
        BackendDescriptor variantPack;
        std::array<void*, MaxPtrs> cachedPointers{};
        void* cachedWorkspace = nullptr;
        int64_t cachedCount = 0;
    };

    /** cuDNN graph convolution (NCHW data and OIHW filter, or NHWC/KRSC with channels_last); the plan is built once at construction */
    template <class T>
    class ConvolutionGraph {
    public:
        struct params_type {
            std::vector<int64_t> input_shape;   /* N, C, spatial... */
            std::vector<int64_t> output_shape;  /* N, C, spatial... */
            std::vector<int64_t> filter_shape;  /* OC, IC, kernel... */
            std::vector<int64_t> padding_pre, padding_post, stride, dilation; /* one entry per spatial dim */
            bool channels_last = false;          /* NHWC data and KRSC filter instead of NCHW/OIHW */
        };

        ConvolutionGraph() = default;
        ConvolutionGraph(const ConvolutionGraph&) = delete;
        ConvolutionGraph(ConvolutionGraph&&) = default;
        ConvolutionGraph& operator=(const ConvolutionGraph&) = delete;
        ConvolutionGraph& operator=(ConvolutionGraph&&) = default;

        ConvolutionGraph(const Handle& handle, const params_type& params) {
            const auto& i = params.input_shape;
            const auto& o = params.output_shape;
            const auto& f = params.filter_shape;

            const int64_t rank = static_cast<int64_t>(i.size());
            CV_Assert(o.size() == static_cast<std::size_t>(rank));
            CV_Assert(f.size() == static_cast<std::size_t>(rank));

            const int64_t spatial_dims = rank - 2;
            CV_Assert(params.padding_pre.size() == static_cast<std::size_t>(spatial_dims));
            CV_Assert(params.padding_post.size() == static_cast<std::size_t>(spatial_dims));
            CV_Assert(params.stride.size() == static_cast<std::size_t>(spatial_dims));
            CV_Assert(params.dilation.size() == static_cast<std::size_t>(spatial_dims));

            /* packed strides read the engine's NCHW buffers and OIHW weights in place */
            auto strides = params.channels_last ? channelLastStrides : packedStrides;
            const std::vector<int64_t> xStride = strides(i);
            const std::vector<int64_t> yStride = strides(o);
            const std::vector<int64_t> wStride = strides(f);

            xDesc = makeTensorDescriptor<T>('x', i, xStride);
            yDesc = makeTensorDescriptor<T>('y', o, yStride);
            wDesc = makeTensorDescriptor<T>('w', f, wStride);

            convDesc = BackendDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
            {
                cudnnDataType_t comp = CUDNN_DATA_FLOAT;
                cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
                convDesc.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE,      CUDNN_TYPE_DATA_TYPE,        1, &comp);
                convDesc.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE,      CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode);
                convDesc.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,   CUDNN_TYPE_INT64, 1, &spatial_dims);
                convDesc.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,   CUDNN_TYPE_INT64, spatial_dims, params.padding_pre.data());
                convDesc.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,  CUDNN_TYPE_INT64, spatial_dims, params.padding_post.data());
                convDesc.set(CUDNN_ATTR_CONVOLUTION_DILATIONS,      CUDNN_TYPE_INT64, spatial_dims, params.dilation.data());
                convDesc.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, spatial_dims, params.stride.data());
                convDesc.finalize();
            }

            convOp = BackendDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
            {
                float alpha = 1.0f, beta = 0.0f;
                cudnnBackendDescriptor_t x = xDesc.get(), w = wDesc.get(), y = yDesc.get(), c = convDesc.get();
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x);
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &w);
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y);
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c);
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,     CUDNN_TYPE_FLOAT, 1, &alpha);
                convOp.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,      CUDNN_TYPE_FLOAT, 1, &beta);
                convOp.finalize();
            }

            const bool strictFP32 = std::is_same<T, float>::value && !handle.allowTF32();
            buildExecutionPlan(handle, convOp, "convolution", strictFP32, opGraph, engineConfig, executionPlan, workspace_size);
        }

        std::size_t get_workspace_size() const noexcept { return static_cast<std::size_t>(workspace_size); }

        void convolve(
            const Handle& handle,
            DevicePtr<const T> input,
            DevicePtr<const T> filter,
            DevicePtr<T> output,
            WorkspaceInstance scratchpad)
        {
            CV_Assert(executionPlan);

            void* pointers[3] = { const_cast<T*>(input.get()), const_cast<T*>(filter.get()), output.get() };
            const int64_t uids[3] = { 'x', 'w', 'y' };
            void* workspace = static_cast<void*>(scratchpad.get());
            cudnnBackendDescriptor_t pack = variantPackCache.get(3, pointers, uids, workspace);
            CUDA4DNN_CHECK_CUDNN(cudnnBackendExecute(handle.get(), executionPlan.get(), pack));
        }

    private:
        /* the plan references this chain; all of it must outlive the plan */
        BackendDescriptor xDesc, yDesc, wDesc;
        BackendDescriptor convDesc, convOp, opGraph;
        BackendDescriptor engineConfig, executionPlan;
        int64_t workspace_size = 0;

        VariantPackCache<3> variantPackCache;
    };

    namespace sdpa_detail {

        inline int64_t tensorAlignment(const std::array<int64_t, 4>& dim,
                                       const std::array<int64_t, 4>& stride,
                                       int64_t elem_bytes) noexcept {
            int64_t align = 16;
            for (int i = 0; i < 4; ++i) {
                if (dim[i] > 1 && stride[i] != 1) {
                    const int64_t sb = stride[i] * elem_bytes;
                    while (align > elem_bytes && (sb % align) != 0)
                        align /= 2;
                }
            }
            return align;
        }

        inline cudnnBackendDescriptor_t addMatmulOp(std::vector<BackendDescriptor>& descs,
                                                    cudnnBackendDescriptor_t aDesc,
                                                    cudnnBackendDescriptor_t bDesc,
                                                    cudnnBackendDescriptor_t cDesc) {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            descs.emplace_back(CUDNN_BACKEND_MATMUL_DESCRIPTOR);
            BackendDescriptor& matmulDesc = descs.back();
            matmulDesc.set(CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp);
            matmulDesc.finalize();

            cudnnBackendDescriptor_t mm = matmulDesc.get();
            descs.emplace_back(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR);
            BackendDescriptor& opDesc = descs.back();
            opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &aDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_DESC,  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &mm);
            opDesc.finalize();
            return opDesc.get();
        }

        inline cudnnBackendDescriptor_t addPointwiseOp(std::vector<BackendDescriptor>& descs,
                                                       cudnnPointwiseMode_t mode,
                                                       cudnnBackendDescriptor_t xDesc,
                                                       cudnnBackendDescriptor_t bDesc,
                                                       cudnnBackendDescriptor_t yDesc) {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            descs.emplace_back(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
            BackendDescriptor& pwDesc = descs.back();
            pwDesc.set(CUDNN_ATTR_POINTWISE_MODE,      CUDNN_TYPE_POINTWISE_MODE, 1, &mode);
            pwDesc.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE,      1, &comp);
            pwDesc.finalize();

            cudnnBackendDescriptor_t pw = pwDesc.get();
            const float alpha1 = 1.0f;
            const float alpha2 = 1.0f;
            descs.emplace_back(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
            BackendDescriptor& opDesc = descs.back();
            opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pw);
            opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &xDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &yDesc);
            if (bDesc != nullptr)
                opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_BDESC,     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,        CUDNN_TYPE_FLOAT, 1, &alpha1);
            if (bDesc != nullptr)
                opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,    CUDNN_TYPE_FLOAT, 1, &alpha2);
            opDesc.finalize();
            return opDesc.get();
        }

        inline cudnnBackendDescriptor_t addReductionOp(std::vector<BackendDescriptor>& descs,
                                                       cudnnReduceTensorOp_t redOp,
                                                       cudnnBackendDescriptor_t xDesc,
                                                       cudnnBackendDescriptor_t yDesc) {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            descs.emplace_back(CUDNN_BACKEND_REDUCTION_DESCRIPTOR);
            BackendDescriptor& redDesc = descs.back();
            redDesc.set(CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE,            1, &comp);
            redDesc.set(CUDNN_ATTR_REDUCTION_OPERATOR,  CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &redOp);
            redDesc.finalize();

            cudnnBackendDescriptor_t rd = redDesc.get();
            descs.emplace_back(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR);
            BackendDescriptor& opDesc = descs.back();
            opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_DESC,  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rd);
            opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &xDesc);
            opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &yDesc);
            opDesc.finalize();
            return opDesc.get();
        }

    } /* namespace sdpa_detail */

    /** cuDNN 9+ Graph-API FlashAttention SDPA execution plan (FP16 Tensor Cores, O(S) memory).
     *
     * Builds the composite FMHA operation graph once during initCUDA() and caches the compiled
     * execution plan and variant pack. If the current GPU, cuDNN runtime, or head dim is not
     * supported by cuDNN FlashAttention, tryBuild() catches any cuDNN error and returns false
     * so the caller falls back cleanly.
     */
    template <class T>
    class SDPAGraph {
    public:
        SDPAGraph() = default;
        SDPAGraph(const SDPAGraph&) = delete;
        SDPAGraph(SDPAGraph&&) = delete;
        SDPAGraph& operator=(const SDPAGraph&) = delete;
        SDPAGraph& operator=(SDPAGraph&&) = delete;

        bool valid() const noexcept { return static_cast<bool>(executionPlan); }
        std::size_t get_workspace_size() const noexcept { return static_cast<std::size_t>(workspace_size); }

        bool tryBuild(const Handle& handle, const SDPAGraphParams& p) {
            reset();
            if (!std::is_same<T, half>::value || !handle)
                return false;

            const std::size_t runtime_ver = cudnnGetVersion();
            // cuDNN 9.10.0 / 9.10.1 had Fused Flash Attention fprop hang/deadlock issues fixed in 9.10.2:
            // https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html#cudnn-9-10-2
            // Decline 9.10.0 / 9.10.1 and fall back cleanly; remove once cuDNN < 9.10.2 is dropped.
            if (runtime_ver < 90000 || runtime_ver == 91000 || runtime_ver == 91001)
                return false;

            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                major < 8)
                return false;

            if (p.B <= 0 || p.H <= 0 || p.S_q <= 0 || p.S_kv <= 0 || p.D_qk <= 0 || p.D_v <= 0)
                return false;
            if ((p.D_qk % 8) != 0 || (p.D_v % 8) != 0)
                return false;
            if (p.q_stride[3] != 1 || p.k_stride[3] != 1 || p.v_stride[3] != 1 || p.o_stride[3] != 1)
                return false;

            try {
                scaleVal = p.scale;
                hasScale = (p.scale != 1.0f);

                constexpr int64_t kUidQ = 1;
                constexpr int64_t kUidK = 2;
                constexpr int64_t kUidV = 3;
                constexpr int64_t kUidO = 4;
                constexpr int64_t kUidScale = 5;

                int64_t nextVirtualUid = 100;
                descs.reserve(64);

                const std::array<int64_t, 4> qDim = {p.B, p.H, p.S_q, p.D_qk};
                const std::array<int64_t, 4> ktDim = {p.B, p.H, p.D_qk, p.S_kv};
                const std::array<int64_t, 4> ktStride = {p.k_stride[0], p.k_stride[1], p.k_stride[3], p.k_stride[2]};
                const std::array<int64_t, 4> vDim = {p.B, p.H, p.S_kv, p.D_v};
                const std::array<int64_t, 4> oDim = {p.B, p.H, p.S_q, p.D_v};

                const std::array<int64_t, 4> scoreDim = {p.B, p.H, p.S_q, p.S_kv};
                const std::array<int64_t, 4> scoreStride = {p.H * p.S_q * p.S_kv, p.S_q * p.S_kv, p.S_kv, 1};
                const std::array<int64_t, 4> statDim = {p.B, p.H, p.S_q, 1};
                const std::array<int64_t, 4> statStride = {p.H * p.S_q, p.S_q, 1, 1};
                const std::array<int64_t, 4> scalarDim = {1, 1, 1, 1};
                const std::array<int64_t, 4> scalarStride = {1, 1, 1, 1};

                const cudnnDataType_t ioType = detail::get_data_type<T>();
                const int64_t elemBytes = static_cast<int64_t>(sizeof(T));

                auto addTensor = [&](int64_t uid, cudnnDataType_t dtype,
                                     const std::array<int64_t, 4>& dim,
                                     const std::array<int64_t, 4>& stride,
                                     int64_t alignment, bool is_virtual, bool is_by_value)
                    -> cudnnBackendDescriptor_t {
                    descs.emplace_back(makeTensorDescriptor(
                        uid, dtype, 4, dim.data(), stride.data(), alignment, is_virtual, is_by_value));
                    return descs.back().get();
                };

                cudnnBackendDescriptor_t qRaw = addTensor(
                    kUidQ, ioType, qDim, p.q_stride,
                    sdpa_detail::tensorAlignment(qDim, p.q_stride, elemBytes), false, false);
                cudnnBackendDescriptor_t ktRaw = addTensor(
                    kUidK, ioType, ktDim, ktStride,
                    sdpa_detail::tensorAlignment(ktDim, ktStride, elemBytes), false, false);
                cudnnBackendDescriptor_t vRaw = addTensor(
                    kUidV, ioType, vDim, p.v_stride,
                    sdpa_detail::tensorAlignment(vDim, p.v_stride, elemBytes), false, false);
                cudnnBackendDescriptor_t oRaw = addTensor(
                    kUidO, ioType, oDim, p.o_stride,
                    sdpa_detail::tensorAlignment(oDim, p.o_stride, elemBytes), false, false);

                std::vector<cudnnBackendDescriptor_t> ops;
                ops.reserve(12);

                // 1. BMM1: Q @ KT -> bmm1_out (virtual FLOAT)
                cudnnBackendDescriptor_t curScore = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
                ops.push_back(sdpa_detail::addMatmulOp(descs, qRaw, ktRaw, curScore));

                // 2. Optional scale: curScore * scale -> scaledOut
                if (hasScale) {
                    cudnnBackendDescriptor_t scaleRaw = addTensor(
                        kUidScale, CUDNN_DATA_FLOAT, scalarDim, scalarStride, 4, false, true);
                    cudnnBackendDescriptor_t scaledRaw = addTensor(
                        nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
                    ops.push_back(sdpa_detail::addPointwiseOp(
                        descs, CUDNN_POINTWISE_MUL, curScore, scaleRaw, scaledRaw));
                    curScore = scaledRaw;
                }

                // 3. Composite softmax (required by cuDNN 9+ FMHA pattern matcher):
                //    Max -> Sub -> Exp -> Sum -> (Log + Add -> virtual Stats) + Div -> P (HALF)
                cudnnBackendDescriptor_t maxRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
                ops.push_back(sdpa_detail::addReductionOp(descs, CUDNN_REDUCE_TENSOR_MAX, curScore, maxRaw));

                cudnnBackendDescriptor_t subRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
                ops.push_back(sdpa_detail::addPointwiseOp(descs, CUDNN_POINTWISE_SUB, curScore, maxRaw, subRaw));

                cudnnBackendDescriptor_t expRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
                ops.push_back(sdpa_detail::addPointwiseOp(descs, CUDNN_POINTWISE_EXP, subRaw, nullptr, expRaw));

                cudnnBackendDescriptor_t sumRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
                ops.push_back(sdpa_detail::addReductionOp(descs, CUDNN_REDUCE_TENSOR_ADD, expRaw, sumRaw));

                cudnnBackendDescriptor_t logRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
                ops.push_back(sdpa_detail::addPointwiseOp(descs, CUDNN_POINTWISE_LOG, sumRaw, nullptr, logRaw));

                cudnnBackendDescriptor_t statsRaw = addTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
                ops.push_back(sdpa_detail::addPointwiseOp(descs, CUDNN_POINTWISE_ADD, maxRaw, logRaw, statsRaw));

                cudnnBackendDescriptor_t probRaw = addTensor(
                    nextVirtualUid++, ioType, scoreDim, scoreStride, 16, true, false);
                ops.push_back(sdpa_detail::addPointwiseOp(descs, CUDNN_POINTWISE_DIV, expRaw, sumRaw, probRaw));

                // 4. BMM2: probOut @ V -> O
                ops.push_back(sdpa_detail::addMatmulOp(descs, probRaw, vRaw, oRaw));

                buildExecutionPlan(handle, ops, "SDPA", false, opGraph, engineConfig, executionPlan, workspace_size);

                CV_LOG_DEBUG(NULL, "DNN/CUDA: cuDNN FlashAttention SDPA plan built (B=" << p.B
                             << " H=" << p.H << " Sq=" << p.S_q << " Skv=" << p.S_kv
                             << " Dqk=" << p.D_qk << " Dv=" << p.D_v
                             << " ws=" << workspace_size << ")");
                return true;
            } catch (const cv::Exception&) {
                reset();
                return false;
            }
        }

        void execute(const Handle& handle,
                     DevicePtr<const T> Q,
                     DevicePtr<const T> K,
                     DevicePtr<const T> V,
                     DevicePtr<T> O,
                     void* workspace) {
            CV_Assert(executionPlan);

            void* ptrs[5];
            int64_t uids[5];
            int64_t n = 0;
            ptrs[n] = const_cast<T*>(Q.get()); uids[n] = 1; ++n;
            ptrs[n] = const_cast<T*>(K.get()); uids[n] = 2; ++n;
            ptrs[n] = const_cast<T*>(V.get()); uids[n] = 3; ++n;
            ptrs[n] = O.get();                 uids[n] = 4; ++n;
            if (hasScale) {
                ptrs[n] = &scaleVal;           uids[n] = 5; ++n;
            }

            cudnnBackendDescriptor_t pack = variantPackCache.get(n, ptrs, uids, workspace);
            CUDA4DNN_CHECK_CUDNN(cudnnBackendExecute(handle.get(), executionPlan.get(), pack));
        }

    private:
        void reset() noexcept {
            variantPackCache.reset();
            executionPlan = BackendDescriptor();
            engineConfig = BackendDescriptor();
            opGraph = BackendDescriptor();
            descs.clear();
            workspace_size = 0;
            hasScale = false;
        }

        std::vector<BackendDescriptor> descs;
        BackendDescriptor opGraph, engineConfig, executionPlan;
        VariantPackCache<5> variantPackCache;
        int64_t workspace_size = 0;
        float scaleVal = 1.0f;
        bool hasScale = false;
    };

#else

    template <class T>
    class SDPAGraph {
    public:
        SDPAGraph() = default;
        SDPAGraph(const SDPAGraph&) = delete;
        SDPAGraph(SDPAGraph&&) = delete;
        SDPAGraph& operator=(const SDPAGraph&) = delete;
        SDPAGraph& operator=(SDPAGraph&&) = delete;

        bool valid() const noexcept { return false; }
        std::size_t get_workspace_size() const noexcept { return 0; }
        bool tryBuild(const Handle&, const SDPAGraphParams&) { return false; }
        void execute(const Handle&, DevicePtr<const T>, DevicePtr<const T>, DevicePtr<const T>,
                     DevicePtr<T>, void*) {
            CV_Error(Error::StsNotImplemented, "cuDNN 9+ SDPA not available");
        }
    };

#endif /* HAVE_CUDNNJIT || (HAVE_CUDNN && CUDNN_VERSION >= 90000) */

}}}}} /* namespace cv::dnn::cuda4dnn::csl::cudnn */

#endif /* OPENCV_DNN_CUDA4DNN_CSL_CUDNN_GRAPH_HPP */
