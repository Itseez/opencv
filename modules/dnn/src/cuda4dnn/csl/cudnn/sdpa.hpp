// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_CUDA4DNN_CSL_CUDNN_SDPA_HPP
#define OPENCV_DNN_CUDA4DNN_CSL_CUDNN_SDPA_HPP

#include "cudnn.hpp"
#include "../pointer.hpp"
#include "../workspace.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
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

#if (defined(HAVE_CUDNN) || defined(HAVE_CUDNNJIT)) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 90000)

    namespace sdpa_detail {

        class BackendDesc {
        public:
            BackendDesc() noexcept : desc(nullptr) {}
            BackendDesc(const BackendDesc&) = delete;
            BackendDesc(BackendDesc&& o) noexcept : desc(o.desc) { o.desc = nullptr; }

            ~BackendDesc() noexcept {
                if (desc != nullptr)
                    cudnnBackendDestroyDescriptor(desc);
            }

            BackendDesc& operator=(const BackendDesc&) = delete;
            BackendDesc& operator=(BackendDesc&& o) noexcept {
                if (this != &o) {
                    if (desc != nullptr)
                        cudnnBackendDestroyDescriptor(desc);
                    desc = o.desc;
                    o.desc = nullptr;
                }
                return *this;
            }

            bool create(cudnnBackendDescriptorType_t type) noexcept {
                if (desc != nullptr) {
                    cudnnBackendDestroyDescriptor(desc);
                    desc = nullptr;
                }
                if (cudnnBackendCreateDescriptor(type, &desc) != CUDNN_STATUS_SUCCESS) {
                    desc = nullptr;
                    return false;
                }
                return true;
            }

            bool set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
                     int64_t count, const void* value) noexcept {
                return cudnnBackendSetAttribute(desc, name, type, count, const_cast<void*>(value)) == CUDNN_STATUS_SUCCESS;
            }

            bool finalize() noexcept {
                return cudnnBackendFinalize(desc) == CUDNN_STATUS_SUCCESS;
            }

            cudnnBackendDescriptor_t get() const noexcept { return desc; }
            explicit operator bool() const noexcept { return desc != nullptr; }

        private:
            cudnnBackendDescriptor_t desc;
        };

        inline bool makeTensorDesc(BackendDesc& out, int64_t uid, cudnnDataType_t dtype,
                                   const std::array<int64_t, 4>& dim,
                                   const std::array<int64_t, 4>& stride,
                                   int64_t alignment, bool is_virtual, bool is_by_value) noexcept {
            if (!out.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)) return false;
            if (!out.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype)) return false;
            if (!out.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dim.data())) return false;
            if (!out.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, stride.data())) return false;
            if (!out.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid)) return false;
            if (!out.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment)) return false;
            if (is_virtual) {
                if (!out.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &is_virtual)) return false;
            }
            if (is_by_value) {
                if (!out.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &is_by_value)) return false;
            }
            return out.finalize();
        }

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

        inline bool makeMatmulOp(BackendDesc& matmulDesc, BackendDesc& opDesc,
                                 cudnnBackendDescriptor_t aDesc,
                                 cudnnBackendDescriptor_t bDesc,
                                 cudnnBackendDescriptor_t cDesc) noexcept {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            if (!matmulDesc.create(CUDNN_BACKEND_MATMUL_DESCRIPTOR)) return false;
            if (!matmulDesc.set(CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp)) return false;
            if (!matmulDesc.finalize()) return false;

            cudnnBackendDescriptor_t mm = matmulDesc.get();
            if (!opDesc.create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &aDesc)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bDesc)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cDesc)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_MATMUL_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &mm)) return false;
            return opDesc.finalize();
        }

        inline bool makePointwiseOp(BackendDesc& pwDesc, BackendDesc& opDesc,
                                    cudnnPointwiseMode_t mode,
                                    cudnnBackendDescriptor_t xDesc,
                                    cudnnBackendDescriptor_t bDesc,
                                    cudnnBackendDescriptor_t yDesc) noexcept {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            if (!pwDesc.create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR)) return false;
            if (!pwDesc.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &mode)) return false;
            if (!pwDesc.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &comp)) return false;
            if (!pwDesc.finalize()) return false;

            cudnnBackendDescriptor_t pw = pwDesc.get();
            const float alpha1 = 1.0f;
            const float alpha2 = 1.0f;
            if (!opDesc.create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pw)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &xDesc)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &yDesc)) return false;
            if (bDesc != nullptr) {
                if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bDesc)) return false;
            }
            if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, CUDNN_TYPE_FLOAT, 1, &alpha1)) return false;
            if (bDesc != nullptr) {
                if (!opDesc.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2, CUDNN_TYPE_FLOAT, 1, &alpha2)) return false;
            }
            return opDesc.finalize();
        }

        inline bool makeReductionOp(BackendDesc& redDesc, BackendDesc& opDesc,
                                    cudnnReduceTensorOp_t redOp,
                                    cudnnBackendDescriptor_t xDesc,
                                    cudnnBackendDescriptor_t yDesc) noexcept {
            cudnnDataType_t comp = CUDNN_DATA_FLOAT;
            if (!redDesc.create(CUDNN_BACKEND_REDUCTION_DESCRIPTOR)) return false;
            if (!redDesc.set(CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp)) return false;
            if (!redDesc.set(CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &redOp)) return false;
            if (!redDesc.finalize()) return false;

            cudnnBackendDescriptor_t rd = redDesc.get();
            if (!opDesc.create(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rd)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &xDesc)) return false;
            if (!opDesc.set(CUDNN_ATTR_OPERATION_REDUCTION_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &yDesc)) return false;
            return opDesc.finalize();
        }

    } /* namespace sdpa_detail */

    /** cuDNN 9+ Graph-API FlashAttention SDPA execution plan (FP16 Tensor Cores, O(S) memory).
     *
     * Builds the composite FMHA operation graph once during initCUDA() and caches the compiled
     * execution plan and variant pack. If the current GPU, cuDNN runtime, head dim, or mask layout
     * is not supported by cuDNN FlashAttention, tryBuild() cleanly returns false so the caller
     * falls back without throwing.
     */
    template <class T>
    class SDPAGraph {
    public:
        SDPAGraph() = default;
        SDPAGraph(const SDPAGraph&) = delete;
        SDPAGraph& operator=(const SDPAGraph&) = delete;

        SDPAGraph(SDPAGraph&& other) noexcept
            : descs(std::move(other.descs)),
              opGraph(std::move(other.opGraph)),
              engineConfig(std::move(other.engineConfig)),
              executionPlan(std::move(other.executionPlan)),
              workspace_size(other.workspace_size),
              scaleVal(other.scaleVal),
              hasScale(other.hasScale)
        {
            // Invalidate cached variantPack on move because scaleVal address changes
            other.workspace_size = 0;
        }

        SDPAGraph& operator=(SDPAGraph&& other) noexcept {
            if (this != &other) {
                descs = std::move(other.descs);
                opGraph = std::move(other.opGraph);
                engineConfig = std::move(other.engineConfig);
                executionPlan = std::move(other.executionPlan);
                variantPack = sdpa_detail::BackendDesc();
                cachedPointers.fill(nullptr);
                workspace_size = other.workspace_size;
                scaleVal = other.scaleVal;
                hasScale = other.hasScale;
                other.workspace_size = 0;
            }
            return *this;
        }

        bool valid() const noexcept { return static_cast<bool>(executionPlan); }
        std::size_t get_workspace_size() const noexcept { return static_cast<std::size_t>(workspace_size); }

        bool tryBuild(const Handle& handle, const SDPAGraphParams& p) {
            reset();
            if (!std::is_same<T, half>::value || !handle)
                return false;

            const size_t runtime_ver = cudnnGetVersion();
            // cuDNN 9.10.0 / 9.10.1 have a known FMHA inference graph regression with
            // strided BSHD outputs; decline those runtimes and fall back cleanly.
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

            scaleVal = p.scale;
            hasScale = (p.scale != 1.0f);

            constexpr int64_t kUidQ = 1;
            constexpr int64_t kUidK = 2;
            constexpr int64_t kUidV = 3;
            constexpr int64_t kUidO = 4;
            constexpr int64_t kUidScale = 5;

            int64_t nextVirtualUid = 100;
            descs.reserve(64);

            auto pushDesc = [&]() -> sdpa_detail::BackendDesc& {
                descs.emplace_back();
                return descs.back();
            };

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

            auto makeTensor = [&](int64_t uid, cudnnDataType_t dtype,
                                  const std::array<int64_t, 4>& dim,
                                  const std::array<int64_t, 4>& stride,
                                  int64_t alignment, bool is_virtual, bool is_by_value) noexcept
                -> cudnnBackendDescriptor_t {
                auto& d = pushDesc();
                if (!sdpa_detail::makeTensorDesc(d, uid, dtype, dim, stride, alignment, is_virtual, is_by_value))
                    return nullptr;
                return d.get();
            };

            cudnnBackendDescriptor_t qRaw = makeTensor(
                kUidQ, ioType, qDim, p.q_stride,
                sdpa_detail::tensorAlignment(qDim, p.q_stride, elemBytes), false, false);
            cudnnBackendDescriptor_t ktRaw = makeTensor(
                kUidK, ioType, ktDim, ktStride,
                sdpa_detail::tensorAlignment(ktDim, ktStride, elemBytes), false, false);
            cudnnBackendDescriptor_t vRaw = makeTensor(
                kUidV, ioType, vDim, p.v_stride,
                sdpa_detail::tensorAlignment(vDim, p.v_stride, elemBytes), false, false);
            cudnnBackendDescriptor_t oRaw = makeTensor(
                kUidO, ioType, oDim, p.o_stride,
                sdpa_detail::tensorAlignment(oDim, p.o_stride, elemBytes), false, false);
            if (!qRaw || !ktRaw || !vRaw || !oRaw)
                return fail();

            std::vector<cudnnBackendDescriptor_t> ops;
            ops.reserve(12);

            // 1. BMM1: Q @ KT -> bmm1_out (virtual FLOAT)
            cudnnBackendDescriptor_t curScore = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
            if (!curScore)
                return fail();
            {
                auto& mmDesc = pushDesc();
                auto& opDesc = pushDesc();
                if (!sdpa_detail::makeMatmulOp(mmDesc, opDesc, qRaw, ktRaw, curScore))
                    return fail();
                ops.push_back(opDesc.get());
            }

            // 2. Optional scale: curScore * scale -> scaledOut
            if (hasScale) {
                cudnnBackendDescriptor_t scaleRaw = makeTensor(
                    kUidScale, CUDNN_DATA_FLOAT, scalarDim, scalarStride, 4, false, true);
                cudnnBackendDescriptor_t scaledRaw = makeTensor(
                    nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
                if (!scaleRaw || !scaledRaw)
                    return fail();
                auto& pwDesc = pushDesc();
                auto& opDesc = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pwDesc, opDesc, CUDNN_POINTWISE_MUL,
                                                  curScore, scaleRaw, scaledRaw))
                    return fail();
                ops.push_back(opDesc.get());
                curScore = scaledRaw;
            }

            // 3. Composite softmax (required by cuDNN 9.0..9.20 FMHA pattern matcher):
            //    Max -> Sub -> Exp -> Sum -> (Log + Add -> virtual Stats) + Div -> P (HALF)
            cudnnBackendDescriptor_t maxRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
            if (!maxRaw)
                return fail();
            {
                auto& rd = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makeReductionOp(rd, op, CUDNN_REDUCE_TENSOR_MAX, curScore, maxRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t subRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
            if (!subRaw)
                return fail();
            {
                auto& pw = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pw, op, CUDNN_POINTWISE_SUB, curScore, maxRaw, subRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t expRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, scoreDim, scoreStride, 16, true, false);
            if (!expRaw)
                return fail();
            {
                auto& pw = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pw, op, CUDNN_POINTWISE_EXP, subRaw, nullptr, expRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t sumRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
            if (!sumRaw)
                return fail();
            {
                auto& rd = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makeReductionOp(rd, op, CUDNN_REDUCE_TENSOR_ADD, expRaw, sumRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t logRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
            if (!logRaw)
                return fail();
            {
                auto& pw = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pw, op, CUDNN_POINTWISE_LOG, sumRaw, nullptr, logRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t statsRaw = makeTensor(
                nextVirtualUid++, CUDNN_DATA_FLOAT, statDim, statStride, 16, true, false);
            if (!statsRaw)
                return fail();
            {
                auto& pw = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pw, op, CUDNN_POINTWISE_ADD, maxRaw, logRaw, statsRaw))
                    return fail();
                ops.push_back(op.get());
            }

            cudnnBackendDescriptor_t probRaw = makeTensor(
                nextVirtualUid++, ioType, scoreDim, scoreStride, 16, true, false);
            if (!probRaw)
                return fail();
            {
                auto& pw = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makePointwiseOp(pw, op, CUDNN_POINTWISE_DIV, expRaw, sumRaw, probRaw))
                    return fail();
                ops.push_back(op.get());
            }

            // 5. BMM2: probOut @ V -> O
            {
                auto& mm = pushDesc();
                auto& op = pushDesc();
                if (!sdpa_detail::makeMatmulOp(mm, op, probRaw, vRaw, oRaw))
                    return fail();
                ops.push_back(op.get());
            }

            // Build operation graph
            if (!opGraph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR))
                return fail();
            cudnnHandle_t rawHandle = handle.get();
            if (!opGraph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &rawHandle) ||
                !opGraph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                             static_cast<int64_t>(ops.size()), ops.data()) ||
                !opGraph.finalize())
                return fail();

            auto pick = [&](cudnnBackendHeurMode_t mode) -> bool {
                sdpa_detail::BackendDesc heur;
                cudnnBackendDescriptor_t g = opGraph.get();
                if (!heur.create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR) ||
                    !heur.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &g) ||
                    !heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &mode) ||
                    !heur.finalize())
                    return false;

                constexpr int kMaxConfigs = 16;
                std::array<sdpa_detail::BackendDesc, kMaxConfigs> configs;
                std::array<cudnnBackendDescriptor_t, kMaxConfigs> cfgHandles{};
                for (int i = 0; i < kMaxConfigs; ++i) {
                    if (!configs[i].create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR))
                        return false;
                    cfgHandles[i] = configs[i].get();
                }

                int64_t returned = 0;
                if (cudnnBackendGetAttribute(heur.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                             CUDNN_TYPE_BACKEND_DESCRIPTOR, kMaxConfigs,
                                             &returned, cfgHandles.data()) != CUDNN_STATUS_SUCCESS)
                    return false;

                const int64_t count = std::min<int64_t>(returned, static_cast<int64_t>(kMaxConfigs));
                for (int64_t i = 0; i < count; ++i) {
                    sdpa_detail::BackendDesc plan;
                    if (!plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR))
                        continue;
                    if (!plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &rawHandle) ||
                        !plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfgHandles[i]))
                        continue;
                    if (plan.finalize()) {
                        int64_t ws = 0, cnt = 0;
                        if (cudnnBackendGetAttribute(plan.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                                     CUDNN_TYPE_INT64, 1, &cnt, &ws) != CUDNN_STATUS_SUCCESS)
                            continue;
                        engineConfig = std::move(configs[i]);
                        executionPlan = std::move(plan);
                        workspace_size = ws;
                        return true;
                    }
                }
                return false;
            };

            if (!pick(CUDNN_HEUR_MODE_A) && !pick(CUDNN_HEUR_MODE_FALLBACK))
                return fail();

            CV_LOG_DEBUG(NULL, "DNN/CUDA: cuDNN FlashAttention SDPA plan built (B=" << p.B
                         << " H=" << p.H << " Sq=" << p.S_q << " Skv=" << p.S_kv
                         << " Dqk=" << p.D_qk << " Dv=" << p.D_v
                         << " ws=" << workspace_size << ")");
            return true;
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

            bool match = static_cast<bool>(variantPack) && cachedPointers[5] == workspace;
            for (int64_t i = 0; match && i < n; ++i)
                match = (cachedPointers[i] == ptrs[i]);

            if (!match) {
                sdpa_detail::BackendDesc vp;
                CV_Assert(vp.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR));
                CV_Assert(vp.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, n, ptrs));
                CV_Assert(vp.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, n, uids));
                CV_Assert(vp.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace));
                CV_Assert(vp.finalize());
                variantPack = std::move(vp);
                cachedPointers.fill(nullptr);
                for (int64_t i = 0; i < n; ++i)
                    cachedPointers[i] = ptrs[i];
                cachedPointers[5] = workspace;
            }

            CUDA4DNN_CHECK_CUDNN(cudnnBackendExecute(handle.get(), executionPlan.get(), variantPack.get()));
        }

    private:
        void reset() noexcept {
            variantPack = sdpa_detail::BackendDesc();
            executionPlan = sdpa_detail::BackendDesc();
            engineConfig = sdpa_detail::BackendDesc();
            opGraph = sdpa_detail::BackendDesc();
            descs.clear();
            cachedPointers.fill(nullptr);
            workspace_size = 0;
            hasScale = false;
        }

        bool fail() noexcept {
            reset();
            return false;
        }

        std::vector<sdpa_detail::BackendDesc> descs;
        sdpa_detail::BackendDesc opGraph, engineConfig, executionPlan;
        sdpa_detail::BackendDesc variantPack;
        std::array<void*, 6> cachedPointers{};
        int64_t workspace_size = 0;
        float scaleVal = 1.0f;
        bool hasScale = false;
    };

#else

    template <class T>
    class SDPAGraph {
    public:
        bool valid() const noexcept { return false; }
        std::size_t get_workspace_size() const noexcept { return 0; }
        bool tryBuild(const Handle&, const SDPAGraphParams&) { return false; }
        void execute(const Handle&, DevicePtr<const T>, DevicePtr<const T>, DevicePtr<const T>,
                     DevicePtr<T>, void*) {
            CV_Error(Error::StsNotImplemented, "cuDNN 9+ SDPA not available");
        }
    };

#endif

}}}}} /* namespace cv::dnn::cuda4dnn::csl::cudnn */

#endif /* OPENCV_DNN_CUDA4DNN_CSL_CUDNN_SDPA_HPP */
