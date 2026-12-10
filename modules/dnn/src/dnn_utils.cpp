// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

// Copyright (C) 2026, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "hal_replacement.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "dnn_utils.simd.hpp"
#include "dnn_utils.simd_declarations.hpp"


namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN

static void blobFromImage32FDispatch(const float* src, size_t srcstep, float* const dst[4],
                                     int rows, int cols, int nch,
                                     const float mean[4], const float scale[4])
{
    CV_CPU_DISPATCH(blobFromImage32F_, (src, srcstep, dst, rows, cols, nch, mean, scale),
                    CV_CPU_DISPATCH_MODES_ALL);
}

static void blobFromImage8U32FDispatch(const uchar* src, size_t srcstep, float* const dst[4],
                                       int rows, int cols, int nch,
                                       const float mean[4], const float scale[4])
{
    CV_CPU_DISPATCH(blobFromImage8U32F_, (src, srcstep, dst, rows, cols, nch, mean, scale),
                    CV_CPU_DISPATCH_MODES_ALL);
}

Image2BlobParams::Image2BlobParams():scalefactor(Scalar::all(1.0)), size(Size()), mean(Scalar()), swapRB(false), ddepth(CV_32F),
                           datalayout(DNN_LAYOUT_NCHW), paddingmode(DNN_PMODE_NULL), interpolation(cv::INTER_LINEAR)
{}

Image2BlobParams::Image2BlobParams(const Scalar& scalefactor_, const Size& size_, const Scalar& mean_, bool swapRB_,
    int ddepth_, DataLayout datalayout_, ImagePaddingMode mode_, Scalar borderValue_, int _interpolation):
    scalefactor(scalefactor_), size(size_), mean(mean_), swapRB(swapRB_), ddepth(ddepth_),
    datalayout(datalayout_), paddingmode(mode_), borderValue(borderValue_), interpolation(_interpolation)
{}

void getVector(InputArrayOfArrays images_, std::vector<Mat>& images) {
    images_.getMatVector(images);
}

void getVector(InputArrayOfArrays images_, std::vector<UMat>& images) {
    images_.getUMatVector(images);
}

void getMat(UMat& blob, InputArray blob_, AccessFlag flag) {
    if(blob_.kind() == _InputArray::UMAT)
        blob = blob_.getUMat();
    else if(blob_.kind() == _InputArray::MAT) {
        blob = blob_.getUMat();
    }
}

void getMat(Mat& blob, InputArray blob_, AccessFlag flag) {
    if(blob_.kind() == _InputArray::UMAT)
        blob = blob_.getMat();
    else if(blob_.kind() == _InputArray::MAT) {
        blob = blob_.getMat();
    }
}

void getChannelFromBlob(Mat& m, InputArray blob, int i, int j, int rows, int cols, int type) {
    m = Mat(rows, cols, type, blob.getMat().ptr(i, j));
}

void getChannelFromBlob(UMat& m, InputArray blob, int i, int j, int rows, int cols, int type) {
    UMat ublob = blob.getUMat();
    int offset = (i * ublob.step.p[0] + j * ublob.step.p[1]) / ublob.elemSize();
    int length = 1;
    for(int i = 0; i < ublob.dims; ++i) {
        length *= ublob.size[i];
    }

    const int newShape[1] { length };
    UMat reshaped = ublob.reshape(1, 1, newShape);
    UMat roi = reshaped(Rect(offset, 0, rows * cols, 1));
    m = roi.reshape(CV_MAT_CN(type), rows);
}

Mat blobFromImage(InputArray image, const double scalefactor, const Size& size,
        const Scalar& mean, bool swapRB, bool crop, int ddepth, int interpolation)
{
    CV_TRACE_FUNCTION();
    Mat blob;
    blobFromImage(image, blob, scalefactor, size, mean, swapRB, crop, ddepth, interpolation);
    return blob;
}

void blobFromImage(InputArray image, OutputArray blob, double scalefactor,
        const Size& size, const Scalar& mean, bool swapRB, bool crop, int ddepth, int interpolation)
{
    CV_TRACE_FUNCTION();
    if (image.kind() == _InputArray::UMAT) {
        std::vector<UMat> images(1, image.getUMat());
        blobFromImages(images, blob, scalefactor, size, mean, swapRB, crop, ddepth, interpolation);
    } else {
        std::vector<Mat> images(1, image.getMat());
        blobFromImages(images, blob, scalefactor, size, mean, swapRB, crop, ddepth, interpolation);
    }
}

Mat blobFromImages(InputArrayOfArrays images, double scalefactor, Size size,
        const Scalar& mean, bool swapRB, bool crop, int ddepth, int interpolation)
{
    CV_TRACE_FUNCTION();
    Mat blob;
    blobFromImages(images, blob, scalefactor, size, mean, swapRB, crop, ddepth, interpolation);
    return blob;
}

void blobFromImages(InputArrayOfArrays images_, OutputArray blob_, double scalefactor,
        Size size, const Scalar& mean_, bool swapRB, bool crop, int ddepth, int interpolation)
{
    CV_TRACE_FUNCTION();
    if (images_.kind() != _InputArray::STD_VECTOR_UMAT  && images_.kind() != _InputArray::STD_VECTOR_MAT && images_.kind() != _InputArray::STD_ARRAY_MAT &&
        images_.kind() != _InputArray::STD_VECTOR_VECTOR) {
        String error_message = "The data is expected as vectors of vectors, vectors of Mats or vectors of UMats.";
        CV_Error(Error::StsBadArg, error_message);
    }
    Image2BlobParams param(Scalar::all(scalefactor), size, mean_, swapRB, ddepth);
    param.interpolation = interpolation;
    if (crop)
        param.paddingmode = DNN_PMODE_CROP_CENTER;
    blobFromImagesWithParams(images_, blob_, param);
}

Mat blobFromImageWithParams(InputArray image, const Image2BlobParams& param)
{
    CV_TRACE_FUNCTION();
    Mat blob;
    blobFromImageWithParams(image, blob, param);
    return blob;
}

Mat blobFromImagesWithParams(InputArrayOfArrays images, const Image2BlobParams& param)
{
    CV_TRACE_FUNCTION();
    Mat blob;
    blobFromImagesWithParams(images, blob, param);
    return blob;
}

// Portable fallback for depth pairs without a dedicated SIMD kernel: de-interleaves `rows`
// rows of an HWC image into the NCHW planes dst[0..nch) (each already offset to the first
// row) and, for float blobs, applies (x - mean) * scale. mean/scale are indexed by source
// channel (the caller has already swapped them together with dst for R/B swapping).
template<typename Tinp, typename Tout>
static void blobFromRowsGeneric(const Tinp* src, size_t srcstep1, Tout* const dst[4],
                                int rows, int cols, int nch,
                                const float mean[4], const float scale[4])
{
    for (int y = 0; y < rows; ++y)
    {
        const Tinp* s = src + (size_t)y * srcstep1;
        for (int c = 0; c < nch; ++c)
        {
            Tout* d = dst[c] + (size_t)y * cols;
            if constexpr (std::is_same<Tout, float>::value)
            {
                const float m = mean[c], sc = scale[c];
                for (int x = 0; x < cols; ++x)
                    d[x] = ((float)s[(size_t)x * nch + c] - m) * sc;
            }
            else
            {
                for (int x = 0; x < cols; ++x)
                    d[x] = (Tout)s[(size_t)x * nch + c];
            }
        }
    }
}

template<typename Tinp, typename Tout>
void blobFromImagesNCHWImpl(const std::vector<Mat>& images, Mat& blob_, const Image2BlobParams& param)
{
    int w = images[0].cols;
    int h = images[0].rows;
    int wh = w * h;
    int nch = images[0].channels();
    CV_Assert(nch == 1 || nch == 3 || nch == 4);
    for (size_t k = 0; k < images.size(); ++k)
    {
        CV_Assert(images[k].depth() == images[0].depth());
        CV_Assert(images[k].channels() == images[0].channels());
        CV_Assert(images[k].size() == images[0].size());
    }
    int sz[] = { (int)images.size(), nch, h, w};
    blob_.create(4, sz, param.ddepth);

    float mean[4] = {
        (float)param.mean[0], (float)param.mean[1],
        (float)param.mean[2], (float)param.mean[3]
    };
    float scale[4] = {
        (float)param.scalefactor[0], (float)param.scalefactor[1],
        (float)param.scalefactor[2], (float)param.scalefactor[3]
    };
    const bool swapRB = param.swapRB && nch > 2;
    if (swapRB)
    {
        std::swap(mean[0], mean[2]);
        std::swap(scale[0], scale[2]);
    }

    // Rows of all images form one range. A stripe may cover the end of one image and the
    // start of the next; each piece is one kernel call on contiguous rows of one image.
    const int nimages = (int)images.size();
    parallel_for_(Range(0, nimages * h), [&](const Range& r)
    {
        for (int row = r.start; row < r.end; )
        {
            const int k = row / h, y = row - k * h;
            const int rows = std::min(r.end - row, h - y);
            const Mat& image = images[k];

            Tout* p = blob_.ptr<Tout>() + (size_t)k * nch * wh + (size_t)y * w;
            Tout* dst[4] = { p, p + wh, p + 2 * wh, p + 3 * wh };
            if (swapRB)
                std::swap(dst[0], dst[2]);

            if constexpr (std::is_same<Tinp, float>::value && std::is_same<Tout, float>::value)
            {
                blobFromImage32FDispatch(image.ptr<float>(y), image.step1(), dst,
                                         rows, w, nch, mean, scale);
            }
            else if constexpr (std::is_same<Tinp, uint8_t>::value && std::is_same<Tout, float>::value)
            {
                blobFromImage8U32FDispatch(image.ptr<uchar>(y), image.step, dst,
                                           rows, w, nch, mean, scale);
            }
            else if constexpr (std::is_same<Tinp, uint8_t>::value && std::is_same<Tout, uint8_t>::value)
            {
                // uint8 -> uint8 is a plain channel split into the blob planes.
                Mat planes[4];
                for (int c = 0; c < nch; ++c)
                    planes[c] = Mat(rows, w, CV_8U, dst[c]);
                split(image.rowRange(y, y + rows), planes);
            }
            else
            {
                blobFromRowsGeneric<Tinp, Tout>(image.ptr<Tinp>(y), image.step1(), dst,
                                                rows, w, nch, mean, scale);
            }
            row += rows;
        }
    }, (double)nimages * wh / (1 << 16));
}

template<typename Tout>
void blobFromImagesNCHW(const std::vector<Mat>& images, Mat& blob_, const Image2BlobParams& param)
{
    if (images[0].depth() == CV_8U)
        blobFromImagesNCHWImpl<uint8_t, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_8S)
        blobFromImagesNCHWImpl<int8_t, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_16U)
        blobFromImagesNCHWImpl<uint16_t, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_16S)
        blobFromImagesNCHWImpl<int16_t, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_32S)
        blobFromImagesNCHWImpl<int32_t, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_32F)
        blobFromImagesNCHWImpl<float, Tout>(images, blob_, param);
    else if (images[0].depth() == CV_64F)
        blobFromImagesNCHWImpl<double, Tout>(images, blob_, param);
    else
        CV_Error(Error::BadDepth, "Unsupported input image depth for blobFromImagesNCHW");
}

template<typename Tout>
void blobFromImagesNCHW(const std::vector<UMat>& images, UMat& blob_, const Image2BlobParams& param)
{
    CV_Error(Error::StsNotImplemented, "blobFromImagesNCHW is not implemented for UMat inputs");
}

// How an image of the batch is mapped to its image in the blob: the image is resized to `rsize` as
// resize(image, resized, Size(), inv_scale_x, inv_scale_y) does, and the resized image is placed at `offset` in the blob
// image. A negative offset crops the resized image (DNN_PMODE_CROP_CENTER), the blob pixels it doesn't cover are padded
// with the border value (DNN_PMODE_LETTERBOX).
struct BlobImageGeometry
{
    Size rsize;
    double inv_scale_x, inv_scale_y;
    Point offset;

    // The part of the resized image that is in the blob image of size dsize
    Rect visible(const Size& dsize) const { return Rect(-offset, dsize) & Rect(Point(), rsize); }
};

static BlobImageGeometry getBlobImageGeometry(const Size& imgSize, const Size& dsize, ImagePaddingMode paddingmode)
{
    if (imgSize.empty())
        return BlobImageGeometry();  // all zeros: there are no pixels to map, and the scales below would divide by 0
    BlobImageGeometry g;
    if (paddingmode == DNN_PMODE_CROP_CENTER)
    {
        float resizeFactor = std::max(dsize.width / (float)imgSize.width,
                                      dsize.height / (float)imgSize.height);
        g.inv_scale_x = g.inv_scale_y = resizeFactor;
        g.rsize = Size(saturate_cast<int>(imgSize.width * g.inv_scale_x),
                       saturate_cast<int>(imgSize.height * g.inv_scale_y));
        g.offset = -Point((int)(0.5 * (g.rsize.width - dsize.width)),
                          (int)(0.5 * (g.rsize.height - dsize.height)));
    }
    else if (paddingmode == DNN_PMODE_LETTERBOX)
    {
        float resizeFactor = std::min(dsize.width / (float)imgSize.width,
                                      dsize.height / (float)imgSize.height);
        g.rsize = Size(int(imgSize.width * resizeFactor), int(imgSize.height * resizeFactor));
        g.inv_scale_x = (double)g.rsize.width / imgSize.width;
        g.inv_scale_y = (double)g.rsize.height / imgSize.height;
        g.offset = Point((dsize.width - g.rsize.width) / 2, (dsize.height - g.rsize.height) / 2);
    }
    else
    {
        g.rsize = dsize;
        g.inv_scale_x = (double)dsize.width / imgSize.width;
        g.inv_scale_y = (double)dsize.height / imgSize.height;
        g.offset = Point();
    }
    return g;
}

template<class Tmat>
void blobFromImagesWithParamsImpl(InputArrayOfArrays images_, Tmat& blob_, const Image2BlobParams& param)
{
    CV_TRACE_FUNCTION();
    if(!std::is_same<Tmat, UMat>::value && !std::is_same<Tmat, Mat>::value) {
        String error_message = "The template parameter is expected to be either a cv::Mat or a cv::UMat";
        CV_Error(Error::StsBadArg, error_message);
    }

    CV_CheckType(param.ddepth, param.ddepth == CV_32F || param.ddepth == CV_8U,
                 "Blob depth should be CV_32F or CV_8U");
    Size size = param.size;

    std::vector<Tmat> images;
    getVector(images_, images);

    CV_Assert(!images.empty());

    if (param.ddepth == CV_8U)
    {
        CV_Assert(param.scalefactor == Scalar::all(1.0) && "Scaling is not supported for CV_8U blob depth");
        CV_Assert(param.mean == Scalar() && "Mean subtraction is not supported for CV_8U blob depth");
    }

    if constexpr (std::is_same<Tmat, Mat>::value)
    {
        // The HAL takes a single size and type, so a single geometry, for the whole batch.
        // An image that is padded without a resize is a part of a bigger image if it's a submatrix: copyMakeBorder()
        // pads it with the pixels around it, the HAL can't know them.
        const Mat& image0 = images[0];
        const Size bsize = size == Size() ? image0.size() : size;
        const BlobImageGeometry g = getBlobImageGeometry(image0.size(), bsize, param.paddingmode);
        const bool padsWithoutResize = g.rsize == image0.size() && g.visible(bsize).size() != bsize;
        if (std::all_of(images.begin(), images.end(), [&](const Mat& image) {
                return image.dims == 2 && image.type() == image0.type() && image.size() == image0.size() &&
                       !(padsWithoutResize && image.isSubmatrix()); }))
        {
            const int n = (int)images.size(), cn = image0.channels();
            const bool nhwc = param.datalayout == DNN_LAYOUT_NHWC;
            blob_.create({ n, nhwc ? bsize.height : cn, nhwc ? bsize.width : bsize.height, nhwc ? cn : bsize.width }, param.ddepth);
            std::vector<const uchar*> src_data;
            std::vector<size_t> src_step;
            for (const Mat& image : images)
            {
                src_data.push_back(image.ptr());
                src_step.push_back(image.step);
            }
            CALL_HAL(dnn_blobFromImages, cv_hal_dnn_blobFromImages, src_data.data(), src_step.data(), n,
                     image0.cols, image0.rows, image0.type(), param.ddepth, param.swapRB, bsize.width, bsize.height,
                     g.rsize.width, g.rsize.height, g.inv_scale_x, g.inv_scale_y, g.offset.x, g.offset.y,
                     param.borderValue.val, param.mean.val, param.scalefactor.val,
                     blob_.ptr(), blob_.step.p, param.datalayout, param.interpolation);
        }
    }

    int nch = images[0].channels();
    Scalar scalefactor = param.scalefactor;
    Scalar mean = param.mean;

    for (size_t i = 0; i < images.size(); i++)
    {
        Size imgSize = images[i].size();
        if (size == Size())
            size = imgSize;
        if (size != imgSize)
        {
            if (param.paddingmode == DNN_PMODE_CROP_CENTER)
            {
                float resizeFactor = std::max(size.width / (float)imgSize.width,
                                              size.height / (float)imgSize.height);
                resize(images[i], images[i], Size(), resizeFactor, resizeFactor, param.interpolation);
                Rect crop(Point(0.5 * (images[i].cols - size.width),
                                0.5 * (images[i].rows - size.height)),
                          size);
                images[i] = images[i](crop);
            }
            else if (param.paddingmode == DNN_PMODE_LETTERBOX)
            {
                float resizeFactor = std::min(size.width / (float)imgSize.width,
                                              size.height / (float)imgSize.height);
                int rh = int(imgSize.height * resizeFactor);
                int rw = int(imgSize.width * resizeFactor);
                resize(images[i], images[i], Size(rw, rh), 0, 0, param.interpolation);

                int top = (size.height - rh)/2;
                int bottom = size.height - top - rh;
                int left = (size.width - rw)/2;
                int right = size.width - left - rw;
                copyMakeBorder(images[i], images[i], top, bottom, left, right, BORDER_CONSTANT, param.borderValue);
            }
            else
            {
                resize(images[i], images[i], size, 0, 0, param.interpolation);
            }
        }
    }

    size_t nimages = images.size();
    Tmat image0 = images[0];
    CV_Assert(image0.dims == 2);

    if (std::is_same<Tmat, Mat>::value && param.datalayout == DNN_LAYOUT_NCHW)
    {
        // Fast implementation for HWC cv::Mat images -> NCHW cv::Mat blob
        if (param.ddepth == CV_8U)
            blobFromImagesNCHW<uint8_t>(images, blob_, param);
        else
            blobFromImagesNCHW<float>(images, blob_, param);
        return;
    }

    if (param.swapRB)
    {
        if (nch > 2)
        {
            std::swap(mean[0], mean[2]);
            std::swap(scalefactor[0], scalefactor[2]);
        }
        else
        {
            CV_LOG_WARNING(NULL, "Red/blue color swapping requires at least three image channels.");
        }
    }

    if (param.datalayout == DNN_LAYOUT_NCHW)
    {
        if (nch == 3 || nch == 4)
        {
            int sz[] = { (int)nimages, nch, image0.rows, image0.cols };
            blob_.create(4, sz, param.ddepth);
            std::vector<Tmat> ch(4);

            for (size_t i = 0; i < nimages; i++)
            {
                Tmat& image = images[i];
                if (image.depth() == CV_8U && param.ddepth == CV_32F)
                    image.convertTo(image, CV_32F);
                if (mean != Scalar())
                    subtract(image, mean, image);
                if (scalefactor != Scalar::all(1.0))
                    multiply(image, scalefactor, image);

                CV_Assert(image.depth() == blob_.depth());
                nch = image.channels();
                CV_Assert(image.dims == 2 && (nch == 3 || nch == 4));
                CV_Assert(image.size() == image0.size());

                for (int j = 0; j < nch; j++) {
                    getChannelFromBlob(ch[j], blob_, i, j ,image.rows, image.cols, param.ddepth);
                }
                if (param.swapRB)
                    std::swap(ch[0], ch[2]);

                split(image, ch);
            }
        }
        else
        {
            CV_Assert(nch == 1);
            int sz[] = { (int)nimages, 1, image0.rows, image0.cols };
            blob_.create(4, sz, param.ddepth);
            Mat blob;
            getMat(blob, blob_, ACCESS_RW);

            for (size_t i = 0; i < nimages; i++)
            {
                Tmat& image = images[i];
                if (image.depth() == CV_8U && param.ddepth == CV_32F)
                    image.convertTo(image, CV_32F);
                if (mean != Scalar())
                    subtract(image, mean, image);
                if (scalefactor != Scalar::all(1.0))
                    multiply(image, scalefactor, image);

                CV_Assert(image.depth() == blob_.depth());
                nch = image.channels();
                CV_Assert(image.dims == 2 && (nch == 1));
                CV_Assert(image.size() == image0.size());

                image.copyTo(Mat(image.rows, image.cols, param.ddepth, blob.ptr((int)i, 0)));
            }
        }
    }
    else if (param.datalayout == DNN_LAYOUT_NHWC)
    {
        int sz[] = { (int)nimages, image0.rows, image0.cols, nch};
        blob_.create(4, sz, param.ddepth);
        Mat blob;
        getMat(blob, blob_, ACCESS_RW);
        int subMatType = CV_MAKETYPE(param.ddepth, nch);
        for (size_t i = 0; i < nimages; i++)
        {
            Tmat& image = images[i];
            if (image.depth() == CV_8U && param.ddepth == CV_32F)
                image.convertTo(image, CV_32F);
            if (mean != Scalar())
                subtract(image, mean, image);
            if (scalefactor != Scalar::all(1.0))
                multiply(image, scalefactor, image);

            CV_Assert(image.depth() == blob_.depth());
            CV_Assert(image.channels() == image0.channels());
            CV_Assert(image.size() == image0.size());
            if (nch > 2 && param.swapRB)
            {
                Mat tmpRB;
                cvtColor(image, tmpRB, nch == 4 ? COLOR_BGRA2RGBA : COLOR_BGR2RGB);
                tmpRB.copyTo(Mat(tmpRB.rows, tmpRB.cols, subMatType, blob.ptr((int)i, 0)));
            }
            else
            {
                image.copyTo(Mat(image.rows, image.cols, subMatType, blob.ptr((int)i, 0)));
            }
        }
    }
    else
    {
        CV_Error(Error::StsUnsupportedFormat, "Unsupported data layout in blobFromImagesWithParams function.");
    }
    CV_Assert(blob_.total());
}

void blobFromImagesWithParams(InputArrayOfArrays images, OutputArray blob, const Image2BlobParams& param) {
    CV_TRACE_FUNCTION();

    if (images.kind() == _InputArray::STD_VECTOR_UMAT) {
        if(blob.kind() == _InputArray::UMAT) {
            UMat& u = blob.getUMatRef();
            blobFromImagesWithParamsImpl<cv::UMat>(images, u, param);
            return;
        } else if(blob.kind() == _InputArray::MAT) {
            UMat u = blob.getMatRef().getUMat(ACCESS_WRITE);
            blobFromImagesWithParamsImpl<cv::UMat>(images, u, param);
            u.copyTo(blob);
            return;
        }
    } else if (images.kind() == _InputArray::STD_VECTOR_MAT) {
        if(blob.kind() == _InputArray::UMAT) {
            Mat m = blob.getUMatRef().getMat(ACCESS_WRITE);
            blobFromImagesWithParamsImpl<cv::Mat>(images, m, param);
            m.copyTo(blob);
            return;
        } else if(blob.kind() == _InputArray::MAT) {
            Mat& m = blob.getMatRef();
            blobFromImagesWithParamsImpl<cv::Mat>(images, m, param);
            return;
        }
    }

    CV_Error(Error::StsBadArg, "Images are expected to be a vector of either a Mat or UMat and Blob is expected to be either a Mat or UMat");
}

void blobFromImageWithParams(InputArray image, OutputArray blob, const Image2BlobParams& param)
{
    CV_TRACE_FUNCTION();

    if (image.kind() == _InputArray::UMAT) {
        if(blob.kind() == _InputArray::UMAT) {
            UMat& u = blob.getUMatRef();
            std::vector<UMat> images(1, image.getUMat());
            blobFromImagesWithParamsImpl<cv::UMat>(images, u, param);
            return;
        } else if(blob.kind() == _InputArray::MAT) {
            UMat u = blob.getMatRef().getUMat(ACCESS_RW);
            std::vector<UMat> images(1, image.getUMat());
            blobFromImagesWithParamsImpl<cv::UMat>(images, u, param);
            u.copyTo(blob);
            return;
        }
    } else if (image.kind() == _InputArray::MAT) {
        if(blob.kind() == _InputArray::UMAT) {
            Mat m = blob.getUMatRef().getMat(ACCESS_RW);
            std::vector<Mat> images(1, image.getMat());
            blobFromImagesWithParamsImpl<cv::Mat>(images, m, param);
            m.copyTo(blob);
            return;
        } else if(blob.kind() == _InputArray::MAT) {
            Mat& m = blob.getMatRef();
            std::vector<Mat> images(1, image.getMat());
            blobFromImagesWithParamsImpl<cv::Mat>(images, m, param);
            return;
        }
    }

    CV_Error(Error::StsBadArg, "Image an Blob are expected to be either a Mat or UMat");
}

void imagesFromBlob(const cv::Mat& blob_, OutputArrayOfArrays images_)
{
    CV_TRACE_FUNCTION();

    // A blob is a 4 dimensional matrix in floating point precision
    // blob_[0] = batchSize = nbOfImages
    // blob_[1] = nbOfChannels
    // blob_[2] = height
    // blob_[3] = width
    CV_Assert(blob_.depth() == CV_32F);
    CV_Assert(blob_.dims == 4);

    images_.create(cv::Size(1, blob_.size[0]), blob_.depth());

    std::vector<Mat> vectorOfChannels(blob_.size[1]);
    for (int n = 0; n < blob_.size[0]; ++n)
    {
        for (int c = 0; c < blob_.size[1]; ++c)
        {
            vectorOfChannels[c] = getPlane(blob_, n, c);
        }
        cv::merge(vectorOfChannels, images_.getMatRef(n));
    }
}

Rect Image2BlobParams::blobRectToImageRect(const Rect &r, const Size &oriImage)
{
    CV_Assert(!oriImage.empty());
    std::vector<Rect> rImg, rBlob;
    rBlob.push_back(Rect(r));
    rImg.resize(1);
    this->blobRectsToImageRects(rBlob, rImg, oriImage);
    return Rect(rImg[0]);
}

void Image2BlobParams::blobRectsToImageRects(const std::vector<Rect> &rBlob, std::vector<Rect>& rImg, const Size& imgSize)
{
    Size size = this->size;
    if (size == Size())
        size = imgSize;
    rImg.resize(rBlob.size());
    if (size != imgSize)
    {
        if (this->paddingmode == DNN_PMODE_CROP_CENTER)
        {
            float resizeFactor = std::max(size.width / (float)imgSize.width,
                size.height / (float)imgSize.height);
            for (int i = 0; i < rBlob.size(); i++)
            {
                rImg[i] = Rect((rBlob[i].x + 0.5 * (imgSize.width * resizeFactor - size.width)) / resizeFactor,
                               (rBlob[i].y + 0.5 * (imgSize.height * resizeFactor - size.height)) / resizeFactor,
                               rBlob[i].width / resizeFactor,
                               rBlob[i].height / resizeFactor);
            }
        }
        else if (this->paddingmode == DNN_PMODE_LETTERBOX)
        {
            float resizeFactor = std::min(size.width / (float)imgSize.width,
                size.height / (float)imgSize.height);
            int rh = int(imgSize.height * resizeFactor);
            int rw = int(imgSize.width * resizeFactor);

            int top = (size.height - rh) / 2;
            int left = (size.width - rw) / 2;
            for (int i = 0; i < rBlob.size(); i++)
            {
                rImg[i] = Rect((rBlob[i].x - left) / resizeFactor,
                               (rBlob[i].y - top) / resizeFactor,
                               rBlob[i].width / resizeFactor,
                               rBlob[i].height / resizeFactor);
            }
        }
        else if (this->paddingmode == DNN_PMODE_NULL)
        {
            for (int i = 0; i < rBlob.size(); i++)
            {
                rImg[i] = Rect(rBlob[i].x * (float)imgSize.width / size.width,
                               rBlob[i].y * (float)imgSize.height / size.height,
                               rBlob[i].width * (float)imgSize.width / size.width,
                               rBlob[i].height * (float)imgSize.height / size.height);
            }
        }
        else
            CV_Error(cv::Error::StsBadArg, "Unknown padding mode");
    }
    else
    {
        // blobFromImagesWithParams() does not resize, crop or pad the image in this case
        rImg = rBlob;
    }
}


CV__DNN_INLINE_NS_END
}}  // namespace cv::dnn
