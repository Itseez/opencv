// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "../net_impl.hpp"
#include "layers_common.hpp"

// ONNX operator: STFT
// Spec: https://onnx.ai/onnx/operators/onnx__STFT.html
// Supported opsets: 17 (float and double signals)

namespace cv {
namespace dnn {

class STFTLayerImpl CV_FINAL : public STFTLayer
{
public:
    bool onesided;

    STFTLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        onesided = params.get<int>("onesided", 1) != 0;
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool hasInput(size_t i) const
    {
        return this->inputs.size() > i && this->inputs[i].idx > 0;
    }

    // frame_step and frame_length set the output shape, so it is only known at forward time
    // unless both are constants
    bool dynamicOutputShapes() const CV_OVERRIDE
    {
        Net::Impl* netimpl_ = getNetImpl(this);
        CV_Assert(netimpl_);
        CV_CheckGE((int)this->inputs.size(), 2, "STFT: signal and frame_step are required");
        return !netimpl_->isConstArg(this->inputs[1]) ||
               (hasInput(3) && !netimpl_->isConstArg(this->inputs[3]));
    }

    struct Params
    {
        int batch, signalLength, frameStep, frameLength, nframes, nbins;
        bool complexInput;
    };

    // frameLength is -1 when the frame_length input is missing
    Params getParams(const MatShape& signal, const MatShape& window, int64_t frameStep, int64_t frameLength) const
    {
        CV_CheckEQ(signal.dims, 3, "STFT: signal must be [batch, signal_length, 1] or [batch, signal_length, 2]");
        CV_Check(signal[2], signal[2] == 1 || signal[2] == 2,
                 "STFT: the last signal dimension must be 1 (real) or 2 (complex)");
        if (frameStep <= 0 || frameStep > INT_MAX)
            CV_Error(Error::StsOutOfRange, "STFT: frame_step must be positive");

        Params p;
        p.batch = signal[0];
        p.signalLength = signal[1];
        p.complexInput = signal[2] == 2;
        p.frameStep = (int)frameStep;

        if (!window.empty())
        {
            CV_CheckEQ(window.dims, 1, "STFT: window must be 1D");
            if (frameLength >= 0 && frameLength != window[0])
                CV_Error(Error::StsBadSize, "STFT: window length must be equal to frame_length");
            frameLength = window[0];
        }
        else if (frameLength < 0)
            frameLength = p.signalLength;
        if (frameLength <= 0 || frameLength > p.signalLength)
            CV_Error(Error::StsOutOfRange, "STFT: frame_length must be positive and not larger than the signal length");

        if (p.complexInput && onesided)
            CV_Error(Error::StsBadArg, "STFT: onesided=1 is not supported for a complex signal, set onesided=0");

        p.frameLength = (int)frameLength;
        p.nframes = (p.signalLength - p.frameLength) / p.frameStep + 1;
        p.nbins = onesided ? p.frameLength / 2 + 1 : p.frameLength;
        return p;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs,
                         const int requiredOutputs,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>& internals) const CV_OVERRIDE
    {
        CV_Assert(!dynamicOutputShapes());
        Net::Impl* netimpl_ = getNetImpl(this);

        int64_t frameStep = tensorToScalar<int64_t>(netimpl_->argTensor(this->inputs[1]));
        int64_t frameLength = hasInput(3) ? tensorToScalar<int64_t>(netimpl_->argTensor(this->inputs[3])) : -1;
        MatShape window = hasInput(2) ? inputs[2] : MatShape();

        Params p = getParams(inputs[0], window, frameStep, frameLength);
        outputs.assign(requiredOutputs, MatShape({p.batch, p.nframes, p.nbins, 2}));
        internals.clear();
        return true;
    }

    void getTypes(const std::vector<MatType>& inputs,
                  const int requiredOutputs,
                  const int requiredInternals,
                  std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckGE((int)inputs.size(), 2, "STFT: signal and frame_step are required");
        CV_CheckType(inputs[0], inputs[0] == CV_32F || inputs[0] == CV_64F, "STFT: only float and double signals are supported");
        CV_CheckType(inputs[1], inputs[1] == CV_32S || inputs[1] == CV_64S, "STFT: frame_step must be int32 or int64");
        if (hasInput(2))
            CV_CheckTypeEQ(inputs[2], inputs[0], "STFT: window must have the same type as the signal");
        outputs.assign(requiredOutputs, inputs[0]);
        internals.assign(requiredInternals, inputs[0]);
    }

    template <typename T>
    void run(const Mat& signal, const Mat& window, const Params& p, Mat& out) const
    {
        const int N = p.frameLength, C = p.complexInput ? 2 : 1;
        const int depth = std::is_same<T, float>::value ? CV_32F : CV_64F;
        const int nrows = p.batch * p.nframes;
        const T* sig = signal.ptr<T>();

        // the window repeated for each channel, so a frame is one elementwise multiply
        std::vector<T> win(N * C, T(1));
        if (!window.empty())
        {
            const T* w = window.ptr<T>();
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++)
                    win[n * C + c] = w[n];
        }

        // the frames go into one matrix, one row per frame, and each block of rows is
        // transformed with a single row-wise dft, so the plan is built once per block
        Mat frames(nrows, N, CV_MAKETYPE(depth, C));
        Mat dst(nrows, p.nbins, CV_MAKETYPE(depth, 2), out.ptr<T>());
        const int flags = DFT_ROWS | (p.complexInput ? 0 : DFT_COMPLEX_OUTPUT);
        double nstripes = std::max(1, std::min(getNumThreads(), nrows));
        parallel_for_(Range(0, nrows), [&](const Range& r) {
            for (int idx = r.start; idx < r.end; idx++)
            {
                int b = idx / p.nframes, f = idx % p.nframes;
                const T* src = sig + ((size_t)b * p.signalLength + (size_t)f * p.frameStep) * C;
                T* fr = frames.ptr<T>(idx);
                for (int i = 0; i < N * C; i++)
                    fr[i] = src[i] * win[i];
            }
            Mat block = frames.rowRange(r.start, r.end), dstBlock = dst.rowRange(r.start, r.end);
            if (p.nbins == N)
                cv::dft(block, dstBlock, flags);
            else
            {
                Mat spectrum;
                cv::dft(block, spectrum, flags);
                spectrum.colRange(0, p.nbins).copyTo(dstBlock);
            }
            CV_Assert(dstBlock.data == dst.ptr(r.start));
        }, nstripes);
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        int ninputs = (int)inputs_arr.size().area();
        CV_CheckGE(ninputs, 2, "STFT: signal and frame_step are required");
        Mat signal = inputs_arr.getMat(0);
        int64_t frameStep = tensorToScalar<int64_t>(inputs_arr.getMat(1));
        Mat window = ninputs > 2 ? inputs_arr.getMat(2) : Mat();
        Mat frameLengthTensor = ninputs > 3 ? inputs_arr.getMat(3) : Mat();
        int64_t frameLength = frameLengthTensor.empty() ? -1 : tensorToScalar<int64_t>(frameLengthTensor);

        Params p = getParams(signal.shape(), window.empty() ? MatShape() : window.shape(), frameStep, frameLength);
        MatShape outShape({p.batch, p.nframes, p.nbins, 2});
        int type = signal.type();
        // getTypes() is not called when the output shape is dynamic, so check the type here too
        CV_CheckType(type, type == CV_32F || type == CV_64F, "STFT: only float and double signals are supported");
        if (!window.empty())
            CV_CheckTypeEQ(window.type(), type, "STFT: window must have the same type as the signal");

        signal = signal.isContinuous() ? signal : signal.clone();
        if (!window.empty() && !window.isContinuous())
            window = window.clone();

        auto kind = outputs_arr.kind();
        Mat out;
        if (kind == _InputArray::STD_VECTOR_MAT)
        {
            std::vector<Mat>& outs = outputs_arr.getMatVecRef();
            outs.resize(1);
            outs[0].fit(outShape, type);
            out = outs[0];
        }
        else
            out.create(outShape, type);
        CV_Assert(out.isContinuous());

        if (out.total() > 0)
        {
            if (type == CV_32F)
                run<float>(signal, window, p, out);
            else
                run<double>(signal, window, p, out);
        }

        if (kind == _InputArray::STD_VECTOR_UMAT)
        {
            std::vector<UMat>& outs = outputs_arr.getUMatVecRef();
            outs.resize(1);
            outs[0].fit(outShape, type);
            out.copyTo(outs[0]);
        }
    }
};

Ptr<STFTLayer> STFTLayer::create(const LayerParams& params)
{
    return Ptr<STFTLayer>(new STFTLayerImpl(params));
}

}}  // namespace cv::dnn
