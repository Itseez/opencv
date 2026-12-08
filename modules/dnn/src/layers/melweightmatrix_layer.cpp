// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"

namespace cv {
namespace dnn {

/*
    MelWeightMatrix layer, as defined in ONNX specification:
    https://onnx.ai/onnx/operators/onnx__MelWeightMatrix.html

    Opset 17 is covered.

    Inputs: num_mel_bins, dft_length, sample_rate (integer scalars),
            lower_edge_hertz, upper_edge_hertz (floating-point scalars).
    Output: [dft_length/2 + 1, num_mel_bins] matrix of triangular mel filters,
            of type output_datatype (float by default).
*/

class MelWeightMatrixLayerImpl CV_FINAL : public MelWeightMatrixLayer
{
public:
    MelWeightMatrixLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        outputType = outputTypeFromOnnx(params.get<int>("output_datatype", 1));
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    // the output shape depends on the values of num_mel_bins and dft_length
    bool dynamicOutputShapes() const CV_OVERRIDE
    {
        Net::Impl* netimpl_ = getNetImpl(this);
        CV_Assert(netimpl_);
        CV_Assert(this->inputs.size() == 5);
        return !netimpl_->isConstArg(this->inputs[0]) ||
               !netimpl_->isConstArg(this->inputs[1]);
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs,
                         const int /*requiredOutputs*/,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>& internals) const CV_OVERRIDE
    {
        CV_Assert(!dynamicOutputShapes());
        CV_CheckEQ(inputs.size(), (size_t)5, "MelWeightMatrix: five inputs are required");
        Net::Impl* netimpl_ = getNetImpl(this);

        int64_t numMelBins = readCount(netimpl_->argTensor(this->inputs[0]), "num_mel_bins");
        int64_t dftLength = readCount(netimpl_->argTensor(this->inputs[1]), "dft_length");

        outputs.assign(1, outputShape(numMelBins, dftLength));
        internals.clear();
        return true;
    }

    void getTypes(const std::vector<MatType>& /*inputs*/,
                  const int requiredOutputs,
                  const int requiredInternals,
                  std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        outputs.assign(requiredOutputs, MatType(outputType));
        internals.assign(requiredInternals, MatType(-1));
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays /*internals_arr*/) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        CV_CheckEQ(inputs_arr.size().area(), 5, "MelWeightMatrix: five inputs are required");

        int64_t numMelBins = readCount(inputs_arr.getMat(0), "num_mel_bins");
        int64_t dftLength = readCount(inputs_arr.getMat(1), "dft_length");
        int64_t sampleRate = readCount(inputs_arr.getMat(2), "sample_rate");
        double lowerEdgeHertz = readScalar(inputs_arr.getMat(3), "lower_edge_hertz");
        double upperEdgeHertz = readScalar(inputs_arr.getMat(4), "upper_edge_hertz");

        // Check the edges before anything is computed from them; the negated comparisons
        // also reject NaN. The spec puts no upper limit on upper_edge_hertz: fillWeights()
        // checks that the filters fit into the output instead.
        if (!(lowerEdgeHertz >= 0.))
            CV_Error_(Error::StsOutOfRange, ("MelWeightMatrix: lower_edge_hertz must be >= 0, got %g", lowerEdgeHertz));
        if (!std::isfinite(upperEdgeHertz))
            CV_Error_(Error::StsOutOfRange, ("MelWeightMatrix: upper_edge_hertz must be finite, got %g", upperEdgeHertz));
        if (!(lowerEdgeHertz <= upperEdgeHertz))
            CV_Error_(Error::StsOutOfRange, ("MelWeightMatrix: lower_edge_hertz (%g) must not exceed upper_edge_hertz (%g)",
                                             lowerEdgeHertz, upperEdgeHertz));

        MatShape shape = outputShape(numMelBins, dftLength);
        Mat weights(shape, CV_64F, Scalar(0));
        fillWeights(weights, (int)numMelBins, dftLength, sampleRate, lowerEdgeHertz, upperEdgeHertz);

        // The reference casts with numpy's astype(), which truncates, while convertTo() rounds.
        // The weights are in [0, 1], so truncating is floor(): only full weights of 1 stay.
        if (CV_MAT_DEPTH(outputType) != CV_32F && CV_MAT_DEPTH(outputType) != CV_64F &&
            CV_MAT_DEPTH(outputType) != CV_16F && CV_MAT_DEPTH(outputType) != CV_16BF)
        {
            for (auto it = weights.begin<double>(); it != weights.end<double>(); ++it)
                *it = std::floor(*it);
        }

        auto kind = outputs_arr.kind();
        if (kind == _InputArray::STD_VECTOR_MAT) {
            std::vector<Mat>& outs = outputs_arr.getMatVecRef();
            outs.resize(1);
            outs[0].fit(shape, outputType);
            weights.convertTo(outs[0], outputType);
        } else if (kind == _InputArray::STD_VECTOR_UMAT) {
            std::vector<UMat>& outs = outputs_arr.getUMatVecRef();
            outs.resize(1);
            outs[0].fit(shape, outputType);
            Mat temp;
            weights.convertTo(temp, outputType);
            temp.copyTo(outs[0]);
        } else {
            CV_Error(Error::StsNotImplemented, "MelWeightMatrix: unsupported output kind");
        }
    }

private:
    // Maps output_datatype to an OpenCV depth. The spec allows any numeric type (T3):
    // floating-point and 8/16/32/64-bit signed or unsigned integers. The codes are the ONNX
    // TensorProto ones; onnxDataTypeToCV() is not used, as it maps unknown types to CV_32F.
    static int outputTypeFromOnnx(int onnxType)
    {
        switch (onnxType)
        {
        case 1:  return CV_32F;   // FLOAT
        case 2:  return CV_8U;    // UINT8
        case 3:  return CV_8S;    // INT8
        case 4:  return CV_16U;   // UINT16
        case 5:  return CV_16S;   // INT16
        case 6:  return CV_32S;   // INT32
        case 7:  return CV_64S;   // INT64
        case 10: return CV_16F;   // FLOAT16
        case 11: return CV_64F;   // DOUBLE
        case 12: return CV_32U;   // UINT32
        case 13: return CV_64U;   // UINT64
        case 16: return CV_16BF;  // BFLOAT16
        default:
            CV_Error_(Error::StsNotImplemented, ("MelWeightMatrix: output_datatype must be a numeric ONNX type, got %d", onnxType));
        }
    }

    static int64_t readCount(const Mat& tensor, const char* inputName)
    {
        CV_Assert(!tensor.empty());
        if (tensor.total() != 1)
            CV_Error_(Error::StsBadArg, ("MelWeightMatrix: %s must be a scalar", inputName));
        int64_t value = tensorToScalar<int64_t>(tensor);
        if (value <= 0 || value > INT_MAX)
            CV_Error_(Error::StsOutOfRange, ("MelWeightMatrix: %s must be in [1, INT_MAX], got %lld",
                                             inputName, (long long)value));
        return value;
    }

    static double readScalar(const Mat& tensor, const char* inputName)
    {
        CV_Assert(!tensor.empty());
        if (tensor.total() != 1)
            CV_Error_(Error::StsBadArg, ("MelWeightMatrix: %s must be a scalar", inputName));
        return tensorToScalar<double>(tensor);
    }

    static MatShape outputShape(int64_t numMelBins, int64_t dftLength)
    {
        MatShape shape(2);
        shape[0] = (int)(dftLength / 2 + 1);
        shape[1] = (int)numMelBins;
        return shape;
    }

    // log1p() and expm1() as in the ONNX reference, which are more precise near zero
    // than log10(1 + x) and pow(10, y) - 1.
    static double hertzToMel(double hz)
    {
        return 2595. * std::log1p(hz / 700.) / std::log(10.);
    }

    static double melToHertz(double mel)
    {
        return 700. * std::expm1(mel / 2595. * std::log(10.));
    }

    // Follows the ONNX reference implementation: num_mel_bins + 2 points evenly spaced
    // on the mel scale are mapped to spectrogram bins, and filter i is a triangle that
    // rises from bin[i] to bin[i + 1] and falls to bin[i + 2].
    static void fillWeights(Mat& weights, int numMelBins, int64_t dftLength, int64_t sampleRate,
                            double lowerEdgeHertz, double upperEdgeHertz)
    {
        const int64_t numSpectrogramBins = weights.size[0];
        const int64_t numPoints = (int64_t)numMelBins + 2;  // int64 so that INT_MAX bins don't overflow

        const double lowMel = hertzToMel(lowerEdgeHertz);
        const double highMel = hertzToMel(upperEdgeHertz);
        const double melStep = (highMel - lowMel) / (double)numPoints;

        std::vector<double> binsF((size_t)numPoints);
        for (int64_t i = 0; i < numPoints; i++)
        {
            double hz = melToHertz((double)i * melStep + lowMel);
            binsF[i] = std::floor((double)(dftLength + 1) * hz / (double)sampleRate);
        }
        // The bins do not decrease, so only the ends need a check, done before the cast to an
        // integer. The rows written are bins[0] .. bins[numMelBins] (the last center) and
        // up to bins[numMelBins + 1] - 1 (the last falling edge), so the last bin may equal
        // dft_length / 2 + 1, as in the ONNX reference.
        if (!(binsF[0] >= 0 && binsF[numPoints - 2] < (double)numSpectrogramBins &&
              binsF[numPoints - 1] <= (double)numSpectrogramBins))
            CV_Error(Error::StsOutOfRange, "MelWeightMatrix: the mel filters do not fit into dft_length / 2 + 1 bins");
        std::vector<int64_t> bins((size_t)numPoints);
        for (int64_t i = 0; i < numPoints; i++)
            bins[i] = (int64_t)binsF[i];

        for (int i = 0; i < numMelBins; i++)
        {
            const int64_t lower = bins[i], center = bins[i + 1], upper = bins[i + 2];

            const int64_t lowToCenter = center - lower;
            if (lowToCenter == 0) {
                weights.at<double>((int)center, i) = 1.;
            } else {
                for (int64_t j = lower; j <= center; j++)
                    weights.at<double>((int)j, i) = (double)(j - lower) / (double)lowToCenter;
            }

            const int64_t centerToHigh = upper - center;
            for (int64_t j = center; j < upper; j++)
                weights.at<double>((int)j, i) = (double)(upper - j) / (double)centerToHigh;
        }
    }

    int outputType;
};

Ptr<MelWeightMatrixLayer> MelWeightMatrixLayer::create(const LayerParams& params)
{
    return Ptr<MelWeightMatrixLayer>(new MelWeightMatrixLayerImpl(params));
}

}} // namespace cv::dnn
