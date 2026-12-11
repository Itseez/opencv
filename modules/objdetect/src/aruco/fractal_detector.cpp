// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "../precomp.hpp"

#include <opencv2/geometry.hpp>

#include "opencv2/objdetect/fractal_detector.hpp"
#include "predefined_fractal_dictionaries.hpp"

#include <cmath>
#include <iterator>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace cv
{
namespace aruco
{

struct FractalArucoMarker::FractalMarkerImpl
{
    int id;
    std::vector<cv::KeyPoint> keypts;
    cv::Mat _M;
    cv::Mat _mask;
    std::vector<int> _submarkers;

    int nBits() const;
    cv::Mat getBits() const;
    cv::Mat mask() const;
    std::vector<int> subMarkers() const;
    void addSubFractalMarker(const FractalArucoMarker& submarker);
    float getMarkerSize() const;
    std::vector<cv::KeyPoint> getKeypoints();
    void draw(cv::InputOutputArray img, const std::vector<Point2f>& detected_points, const cv::Scalar color);
};

struct FractalMarkerDictionary::FractalMarkerDictionaryImpl
{
    FractalMarkerDictionaryImpl() = default;
    FractalMarkerDictionaryImpl(const FractalMarkerDictionaryImpl& other)
        : mInfoType(other.mInfoType), idExternal(other.idExternal),
          fractalMarkerCollection(other.fractalMarkerCollection), bits_ids(other.bits_ids)
    {
        for (auto& entry : fractalMarkerCollection)
        {
            auto& marker = entry.second;
            marker.impl = makePtr<FractalArucoMarker::FractalMarkerImpl>(*marker.impl);
            marker.impl->_M = marker.impl->_M.clone();
            marker.impl->_mask = marker.impl->_mask.clone();
        }
    }

    int mInfoType = 0;
    int idExternal = -1;
    std::map<int, FractalArucoMarker> fractalMarkerCollection;
    std::map<int, std::vector<int>> bits_ids;
    void convertToMeters(float size);
};

CV_WRAP FractalArucoMarker FractalMarkerDictionary::getMarker(int id) const
{
    auto marker = impl->fractalMarkerCollection.lower_bound(id);
    CV_Assert(marker != impl->fractalMarkerCollection.end() && marker->first == id);
    return marker->second;
}

struct FractalDetector::FractalDetectorImpl
{
    FractalMarkerDictionary fractalMarkerDictionary;
    int minInternalDistSq;

    static std::vector<cv::Point2f> sort(const std::vector<cv::Point2f>& marker);
    static float getSubpixelValue(const cv::Mat& im_grey, const cv::Point2f& p);
    static int getMarkerId(const cv::Mat& bits, int& nrotations, const std::vector<int>& markersId,
                           const FractalMarkerDictionary& markerSet, bool recovery);
    static int perimeter(const std::vector<cv::Point2f>& a);
    void kfilter(std::vector<cv::KeyPoint>& kpoints);
};

FractalArucoMarker::FractalArucoMarker(int markerId, cv::InputArray m, const std::vector<cv::Point3f>& corners,
                                       const std::vector<int>& id_submarkers)
    : impl(makePtr<FractalMarkerImpl>())
{
    CV_Assert(!m.empty() && m.type() == CV_8UC1 && m.rows() == m.cols());
    CV_Assert(corners.size() == 4);
    CV_Assert(cv::norm(corners[0] - corners[1]) > 0);
    impl->id = markerId;
    impl->_M = m.getMat();
    for (auto pt : corners)
    {
        CV_Assert(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z));
        impl->keypts.push_back(cv::KeyPoint(pt.x, pt.y, -1, -1, -1, -1, 0));
    }
    impl->_submarkers = id_submarkers;
    impl->_mask = cv::Mat::ones(m.size(), CV_8UC1);
}

FractalArucoMarker::FractalArucoMarker() : impl(makePtr<FractalMarkerImpl>())
{
    impl->id = -1;
    impl->_mask = cv::Mat::ones(1, 1, CV_8UC1);
}

int FractalArucoMarker::FractalMarkerImpl::nBits() const
{
    return (int)_M.total();
}

cv::Mat FractalArucoMarker::FractalMarkerImpl::getBits() const
{
    return _M;
}

cv::Mat FractalArucoMarker::FractalMarkerImpl::mask() const
{
    return _mask;
}

std::vector<int> FractalArucoMarker::FractalMarkerImpl::subMarkers() const
{
    return _submarkers;
}

void FractalArucoMarker::FractalMarkerImpl::addSubFractalMarker(const FractalArucoMarker& submarker)
{
    int nBitsSqrt = (int)std::sqrt(nBits());
    float bitSize = getMarkerSize() / (nBitsSqrt + 2.0f);
    float nsubBits = submarker.impl->getMarkerSize() / bitSize;

    double left = round(submarker.impl->keypts[0].pt.x / bitSize + nBitsSqrt / 2);
    double top = round(-submarker.impl->keypts[0].pt.y / bitSize + nBitsSqrt / 2);
    CV_Assert(left >= 0 && top >= 0 && nsubBits > 0);
    CV_Assert(left + nsubBits <= _mask.cols && top + nsubBits <= _mask.rows);
    int x_min = int(left), x_max = int(x_min + nsubBits);
    int y_min = int(top), y_max = int(y_min + nsubBits);

    for (int y = y_min; y < y_max; y++)
    {
        for (int x = x_min; x < x_max; x++)
        {
            _mask.at<uchar>(y, x) = 0;
        }
    }
}

float FractalArucoMarker::FractalMarkerImpl::getMarkerSize() const
{
    CV_Assert(keypts.size() >= 4);
    return static_cast<float>(cv::norm(keypts[0].pt - keypts[1].pt));
}

std::vector<cv::KeyPoint> FractalArucoMarker::FractalMarkerImpl::getKeypoints()
{
    if (keypts.empty() || keypts.size() > 4)
        return keypts;

    int nBitsSquared = int(std::sqrt(getBits().total()));
    float bitSize = getMarkerSize() / (nBitsSquared + 2);

    // Set submarker pixels (=1) and add border
    cv::Mat marker;
    getBits().copyTo(marker);
    marker += -1 * (mask() - 1);
    cv::Mat markerBorder;
    copyMakeBorder(marker, markerBorder, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);

    // Get inner corners
    for (int y = 0; y < markerBorder.rows - 1; y++)
    {
        for (int x = 0; x < markerBorder.cols - 1; x++)
        {
            int sum = markerBorder.at<uchar>(y, x) + markerBorder.at<uchar>(y, x + 1) +
                      markerBorder.at<uchar>(y + 1, x) + markerBorder.at<uchar>(y + 1, x + 1);

            if (sum == 1)
                keypts.push_back(cv::KeyPoint(cv::Point2f(x - nBitsSquared / 2.f, -(y - nBitsSquared / 2.f)) * bitSize,
                                              -1, -1, -1, -1, 1));
            else if (sum == 3)
                keypts.push_back(cv::KeyPoint(cv::Point2f(x - nBitsSquared / 2.f, -(y - nBitsSquared / 2.f)) * bitSize,
                                              -1, -1, -1, -1, 0));
            else if (sum == 2)
            {
                if ((markerBorder.at<uchar>(y, x) == markerBorder.at<uchar>(y + 1, x + 1)) &&
                    (markerBorder.at<uchar>(y, x + 1) == markerBorder.at<uchar>(y + 1, x)))
                    keypts.push_back(cv::KeyPoint(
                        cv::Point2f(x - nBitsSquared / 2.f, -(y - nBitsSquared / 2.f)) * bitSize, -1, -1, -1, -1, 2));
            }
        }
    }

    return keypts;
}

void FractalArucoMarker::addSubFractalMarker(const FractalArucoMarker& submarker)
{
    return impl->addSubFractalMarker(submarker);
}

std::vector<cv::KeyPoint> FractalArucoMarker::getKeypoints()
{
    return impl->getKeypoints();
}

cv::Mat FractalArucoMarker::getBits() const
{
    return impl->getBits();
}

cv::Mat FractalArucoMarker::getMask() const
{
    return impl->mask();
}

std::vector<int> FractalArucoMarker::getSubMarkers() const
{
    return impl->subMarkers();
}

int FractalArucoMarker::getId() const
{
    return impl->id;
}

void drawDetectedFractalMarkers(InputOutputArray image, InputArrayOfArrays corners, InputArray ids, Scalar color)
{
    CV_Assert(image.getMat().total() != 0 && (image.getMat().channels() == 1 || image.getMat().channels() == 3));
    CV_Assert((corners.total() == ids.total()) || ids.total() == 0);
    Mat markerIds = ids.getMat();
    CV_Assert(markerIds.empty() || markerIds.checkVector(1, CV_32S) == int(corners.total()));

    float flineWidth = std::max(1.f, std::min(5.f, float(image.cols()) / 500.f));
    int lineWidth = (int)round(flineWidth);

    size_t nMarkers = corners.total();
    for (size_t m = 0; m < nMarkers; m++)
    {
        Mat currentMarker = corners.getMat(m);
        CV_Assert(currentMarker.checkVector(2, CV_32F) == 4);
        cv::Point2f* detected_points = currentMarker.ptr<cv::Point2f>();

        for (int i = 0; i < 4; i++)
            cv::line(image, detected_points[i], detected_points[(i + 1) % 4], color, lineWidth);

        cv::Point2f p2(2.f * static_cast<float>(lineWidth), 2.f * static_cast<float>(lineWidth));
        cv::rectangle(image, detected_points[0] - p2, detected_points[0] + p2, cv::Scalar(0, 0, 255, 255), -1);
        cv::rectangle(image, detected_points[1] - p2, detected_points[1] + p2, cv::Scalar(0, 255, 0, 255), lineWidth);
        cv::rectangle(image, detected_points[2] - p2, detected_points[2] + p2, cv::Scalar(255, 0, 0, 255), lineWidth);

        if (!markerIds.empty())
        {
            std::string idLabel = format("id=%d", markerIds.ptr<int>()[m]);
            cv::Point textPos = detected_points[0];
            textPos.x += 8;
            textPos.y += 16;
            cv::putText(image, idLabel, textPos, FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
        }
    }
}

FractalMarkerDictionary::FractalMarkerDictionary() : impl(makePtr<FractalMarkerDictionaryImpl>())
{
    impl->mInfoType = -1;
    impl->idExternal = -1;
}

FractalMarkerDictionary::FractalMarkerDictionary(InputArray compressed) : impl(makePtr<FractalMarkerDictionaryImpl>())
{
    Mat bytes = compressed.getMat();
    CV_Assert(!bytes.empty() && bytes.type() == CV_8UC1 && bytes.rows == 1 && bytes.isContinuous());
    const uchar* data = bytes.ptr<uchar>();
    size_t remaining = bytes.total();
    auto read = [&](void* destination, size_t count)
    {
        CV_Assert(count <= remaining);
        std::memcpy(destination, data, count);
        data += count;
        remaining -= count;
    };
    read(&impl->mInfoType, sizeof(impl->mInfoType));
    CV_Assert(impl->mInfoType >= 0 && impl->mInfoType <= 2);
    int markerCount;
    read(&markerCount, sizeof(markerCount));
    read(&impl->idExternal, sizeof(impl->idExternal));
    CV_Assert(markerCount > 0 && size_t(markerCount) <= remaining / sizeof(int));
    for (int i = 0; i < markerCount; ++i)
    {
        int id, bitCount;
        read(&id, sizeof(id));
        read(&bitCount, sizeof(bitCount));
        CV_Assert(id >= 0 && impl->fractalMarkerCollection.count(id) == 0);
        CV_Assert(bitCount > 0 && size_t(bitCount) <= remaining);
        int side = int(std::sqrt(bitCount));
        CV_Assert(side * side == bitCount);

        std::vector<Point3f> corners(4);
        read(corners.data(), sizeof(Point3f) * corners.size());
        Mat bits(side, side, CV_8UC1);
        read(bits.data, bits.total());

        int submarkerCount;
        read(&submarkerCount, sizeof(submarkerCount));
        CV_Assert(submarkerCount >= 0 && size_t(submarkerCount) <= remaining / sizeof(int));
        std::vector<int> submarkers(submarkerCount);
        if (!submarkers.empty())
            read(submarkers.data(), sizeof(int) * submarkers.size());
        impl->fractalMarkerCollection.emplace(id, FractalArucoMarker(id, bits, corners, submarkers));
    }
    CV_Assert(impl->fractalMarkerCollection.count(impl->idExternal) != 0);

    // Mask nested marker regions before extracting model keypoints.
    for (auto& id_marker : impl->fractalMarkerCollection)
    {
        FractalArucoMarker& marker = id_marker.second;
        for (auto id : id_marker.second.getSubMarkers())
            marker.addSubFractalMarker(getMarker(id));
        marker.getKeypoints();

        impl->bits_ids[marker.impl->nBits()].push_back(marker.getId());
    }
}

void FractalMarkerDictionary::FractalMarkerDictionaryImpl::convertToMeters(float size)
{
    CV_Assert(mInfoType >= 0 && mInfoType <= 2);
    CV_Assert(std::isfinite(size) && size > 0);
    mInfoType = 1;
    // Calculate pixel size in meters and rescale markers
    float pixSizeM = size / float(fractalMarkerCollection[idExternal].impl->getMarkerSize());
    for (auto& pair : fractalMarkerCollection)
    {
        auto& marker = pair.second;
        for (auto& kpt : marker.impl->keypts)
        {
            kpt.pt *= pixSizeM;
        }
    }
}

FractalMarkerDictionary getPredefinedFractalArucoDictionary(PredefinedFractalDictionaryType name)
{
    switch (name)
    {
    case FRACTAL_2L_6:
        return FractalMarkerDictionary(cv::Mat(1, sizeof(_conf_2L_6), CV_8UC1, _conf_2L_6));
    case FRACTAL_3L_6:
        return FractalMarkerDictionary(cv::Mat(1, sizeof(_conf_3L_6), CV_8UC1, _conf_3L_6));
    case FRACTAL_4L_6:
        return FractalMarkerDictionary(cv::Mat(1, sizeof(_conf_4L_6), CV_8UC1, _conf_4L_6));
    case FRACTAL_5L_6:
        return FractalMarkerDictionary(cv::Mat(1, sizeof(_conf_5L_6), CV_8UC1, _conf_5L_6));
    default:
        CV_Error(cv::Error::StsBadArg, "Predefined Fractal Dictionary not valid");
    }
}

FractalDetector::FractalDetector(const FractalMarkerDictionary& dictionary, int minInternalDistSq, float markerSize)
    : impl(makePtr<FractalDetectorImpl>())
{
    CV_Assert(minInternalDistSq >= 0);
    CV_Assert(!dictionary.impl->fractalMarkerCollection.empty());
    impl->fractalMarkerDictionary.impl =
        makePtr<FractalMarkerDictionary::FractalMarkerDictionaryImpl>(*dictionary.impl);
    impl->minInternalDistSq = minInternalDistSq;
    if (markerSize != -1)
    {
        impl->fractalMarkerDictionary.impl->convertToMeters(markerSize);
    }
}

void FractalDetector::setParams(int minInternalDistSq_, float markerSize)
{
    CV_Assert(minInternalDistSq_ >= 0);
    if (markerSize != -1)
    {
        impl->fractalMarkerDictionary.impl->convertToMeters(markerSize);
    }
    impl->minInternalDistSq = minInternalDistSq_;
}

// Independently locate a Shi-Tomasi corner near an ambiguous observation.
static bool observedImageCorner(const cv::Mat& grayImage, cv::Point2f q)
{
    const cv::Rect roi(cvRound(q.x) - 10, cvRound(q.y) - 10, 21, 21);
    if ((roi & cv::Rect(0, 0, grayImage.cols, grayImage.rows)) != roi)
        return false;
    float strength[21][21];
    uchar patch[23][23];
    for (int y = 0; y < 23; ++y)
    {
        int row = y == 0 ? 1 : (y == 22 ? 19 : y - 1);
        const uchar* src = grayImage.ptr(roi.y + row) + roi.x;
        std::copy(src, src + 21, patch[y] + 1);
        patch[y][0] = src[1];
        patch[y][22] = src[19];
    }
    cv::Vec3f horizontal[21][21];
    for (int y = 0; y < 21; ++y)
    {
        cv::Vec3f products[21];
        const uchar* a = patch[y], *b = patch[y + 1], *c = patch[y + 2];
        for (int x = 0; x < 21; ++x)
        {
            float dx = float(a[x + 2] - a[x] + 2 * (b[x + 2] - b[x]) + c[x + 2] - c[x]);
            float dy = float(c[x] - a[x] + 2 * (c[x + 1] - a[x + 1]) + c[x + 2] - a[x + 2]);
            products[x] = cv::Vec3f(dx * dx, dx * dy, dy * dy);
        }
        for (int x = 0; x < 21; ++x)
            horizontal[y][x] = products[x == 0 ? 1 : x - 1] + products[x] + products[x == 20 ? 19 : x + 1];
    }
    float maximum = 0;
    for (int y = 0; y < 21; ++y)
        for (int x = 0; x < 21; ++x)
        {
            cv::Vec3f g = horizontal[y == 0 ? 1 : y - 1][x] + horizontal[y][x] + horizontal[y == 20 ? 19 : y + 1][x];
            float diff = g[0] - g[2];
            strength[y][x] = g[0] + g[2] - std::sqrt(diff * diff + 4 * g[1] * g[1]);
            maximum = std::max(maximum, strength[y][x]);
        }
    float threshold = 0.01f * maximum;
    std::vector<std::pair<float, int>> peaks;
    for (int y = 1; y < 20; ++y)
        for (int x = 1; x < 20; ++x)
        {
            float v = strength[y][x];
            if (v <= threshold)
                continue;
            if (v >= strength[y - 1][x - 1] && v >= strength[y - 1][x] && v >= strength[y - 1][x + 1] &&
                v >= strength[y][x - 1] && v >= strength[y][x + 1] &&
                v >= strength[y + 1][x - 1] && v >= strength[y + 1][x] && v >= strength[y + 1][x + 1])
                peaks.emplace_back(v, 21 * y + x);
        }
    // The linear pixel index breaks response ties in the same order as goodFeaturesToTrack.
    std::sort(peaks.rbegin(), peaks.rend());
    bool occupied[21][21] = {};
    std::vector<cv::Point2f> features;
    int count = 0;
    for (const auto& peak : peaks)
    {
        int y = peak.second / 21, x = peak.second % 21;
        if (occupied[y][x])
            continue;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i)
                occupied[y + j][x + i] = true;
        cv::Point2f p(float(roi.x + x), float(roi.y + y));
        if (cv::norm(p - q) <= 4)
            features.push_back(p);
        if (++count == 24)
            break;
    }
    if (features.empty())
        return false;
    cv::cornerSubPix(grayImage, features, cv::Size(4, 4), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, .005));
    return std::any_of(features.begin(), features.end(), [&](cv::Point2f p) { return cv::norm(p - q) <= 2; });
}

template <class ImageCorner>
static std::vector<bool> consistentPoints(const std::vector<cv::Point3f>& object, const std::vector<cv::Point2f>& image,
                                          const cv::Mat& decodedPlane, const std::vector<bool>& centerSupported,
                                          ImageCorner hasImageCorner)
{
    std::vector<bool> result(image.size(), true);
    if (image.size() < 16)
        return result;
    std::vector<cv::Point2f> model, predicted;
    for (auto p : object)
        model.emplace_back(p.x, p.y);
    // Only use a global plane when the majority agrees to within one pixel.
    cv::perspectiveTransform(model, predicted, decodedPlane);
    auto supportedPlane = [&]()
    {
        size_t inliers = 0;
        for (size_t i = 0; i < image.size(); ++i)
            inliers += cv::norm(predicted[i] - image[i]) <= 1;
        return inliers > image.size() / 2;
    };
    if (!supportedPlane())
    {
        // Fit a correction in pixel coordinates, including for small metric dictionaries.
        cv::Mat correction = cv::findHomography(predicted, image, cv::USAC_FAST, 2);
        if (correction.empty())
            return result;
        cv::perspectiveTransform(predicted, predicted, correction);
        if (!supportedPlane())
            return result;
    }
    auto localSupport = [&](const std::vector<size_t>& indices, size_t target)
    {
        std::vector<cv::Point2f> src, dst, fitted;
        for (size_t j : indices)
        {
            src.push_back(predicted[j]);
            dst.push_back(image[j]);
        }
        cv::Mat correction = cv::findHomography(src, dst, cv::USAC_FAST, 1, cv::noArray(), 96);
        if (correction.empty())
            return false;
        src.push_back(predicted[target]);
        cv::perspectiveTransform(src, fitted, correction);
        if (cv::norm(fitted.back() - image[target]) > 4)
            return false;
        size_t inliers = 0;
        for (size_t j = 0; j < dst.size(); ++j)
            inliers += cv::norm(fitted[j] - dst[j]) <= 1;
        return inliers > dst.size() / 2;
    };
    for (size_t i = 0; i < image.size(); ++i)
    {
        if (cv::norm(predicted[i] - image[i]) <= 4)
            continue;
        result[i] = false;
        std::vector<std::pair<float, size_t>> neighbours;
        for (size_t j = 0; j < model.size(); ++j)
            if (i != j)
            {
                auto d = model[j] - model[i];
                neighbours.emplace_back(d.dot(d), j);
            }
        std::sort(neighbours.begin(), neighbours.end());
        // Surround the point; a dense child on one side must not certify an extrapolated seed.
        int counts[4] = {0, 0, 0, 0};
        std::vector<size_t> local;
        for (auto neighbour : neighbours)
        {
            size_t j = neighbour.second;
            auto d = model[j] - model[i];
            int quadrant = (d.x >= 0 ? 1 : 0) + (d.y >= 0 ? 2 : 0);
            if (counts[quadrant] >= 4)
                continue;
            ++counts[quadrant];
            local.push_back(j);
            if (local.size() == 16)
                break;
        }
        if (local.size() >= 8 && counts[0] && counts[1] && counts[2] && counts[3])
            result[i] = localSupport(local, i);
    }
    // Recover an observed image corner under local distortion. Only previously verified
    // neighbours can support it; recovered observations cannot certify each other.
    std::vector<size_t> trusted;
    for (size_t i = 0; i < image.size(); ++i)
        if (result[i] && centerSupported[i])
            trusted.push_back(i);
    if (trusted.size() >= 8)
    {
        for (size_t i = 0; i < image.size(); ++i)
        {
            if (result[i] || !centerSupported[i] || !hasImageCorner(image[i]))
                continue;
            std::vector<std::pair<float, size_t>> nearest;
            for (size_t j : trusted)
            {
                auto d = model[j] - model[i];
                nearest.emplace_back(d.dot(d), j);
            }
            size_t count = std::min(size_t(16), nearest.size());
            std::partial_sort(nearest.begin(), nearest.begin() + count, nearest.end());
            std::vector<size_t> local;
            for (size_t j = 0; j < count; ++j)
                local.push_back(nearest[j].second);
            result[i] = localSupport(local, i);
        }
    }
    return result;
}

static bool refineBorder(const cv::Mat& image, std::vector<cv::Point2f>& corners)
{
    auto sample = [&](cv::Point2f p)
    {
        int x = cvFloor(p.x), y = cvFloor(p.y);
        if (x < 0 || y < 0 || x >= image.cols - 1 || y >= image.rows - 1)
            return -1.f;
        float dx = p.x - x, dy = p.y - y;
        auto value = [&](int column, int row) { return image.at<uchar>(row, column) / 255.f; };
        return (1 - dy) * ((1 - dx) * value(x, y) + dx * value(x + 1, y)) +
               dy * ((1 - dx) * value(x, y + 1) + dx * value(x + 1, y + 1));
    };
    cv::Point2f center;
    for (auto p : corners)
        center += p;
    center *= .25f;
    cv::Vec4f lines[4];
    for (int e = 0; e < 4; ++e)
    {
        cv::Point2f a = corners[e], b = corners[(e + 1) % 4], d = b - a;
        float length = float(cv::norm(d));
        if (length < 20)
            return false;
        cv::Point2f normal(-d.y / length, d.x / length);
        if (normal.dot(center - (a + b) * .5f) < 0)
            normal = -normal;
        std::vector<cv::Point2f> support;
        int count = std::min(80, std::max(20, int(length * .7f)));
        for (int j = 0; j < count; ++j)
        {
            cv::Point2f p = a + d * (.15f + .7f * (j + .5f) / count);
            float values[21];
            bool inside = true;
            for (int k = 0; k < 21; ++k)
            {
                values[k] = sample(p + normal * (-2.5f + .25f * k));
                inside &= values[k] >= 0;
            }
            if (!inside)
                continue;
            float white = (values[0] + values[1] + values[2]) / 3, black = (values[18] + values[19] + values[20]) / 3;
            if (white - black < .12f)
                continue;
            float threshold = (white + black) * .5f, best = 100, offset = 0;
            for (int k = 1; k < 21; ++k)
                if (values[k - 1] > threshold && values[k] <= threshold)
                {
                    float s = -2.5f + .25f * (k - 1 + (values[k - 1] - threshold) / (values[k - 1] - values[k]));
                    if (std::abs(s) < best)
                    {
                        best = std::abs(s);
                        offset = s;
                    }
                }
            if (best < 2)
                support.push_back(p + normal * offset);
        }
        if (int(support.size()) * 3 < count * 2)
            return false;
        cv::fitLine(support, lines[e], cv::DIST_HUBER, 0, .01, .01);
        float residual = 0;
        for (auto p : support)
        {
            cv::Point2f delta = p - cv::Point2f(lines[e][2], lines[e][3]);
            residual += std::abs(delta.x * lines[e][1] - delta.y * lines[e][0]);
        }
        if (residual / support.size() > .25f)
            return false;
    }
    std::vector<cv::Point2f> refined;
    for (int e = 0; e < 4; ++e)
    {
        const auto previousLine = lines[(e + 3) % 4];
        const auto currentLine = lines[e];
        float determinant = previousLine[0] * currentLine[1] - previousLine[1] * currentLine[0];
        if (std::abs(determinant) < .2f)
            return false;
        cv::Point2f d(currentLine[2] - previousLine[2], currentLine[3] - previousLine[3]);
        float t = (d.x * currentLine[1] - d.y * currentLine[0]) / determinant;
        cv::Point2f p(previousLine[2] + t * previousLine[0], previousLine[3] + t * previousLine[1]);
        if (cv::norm(p - corners[e]) > 2)
            return false;
        refined.push_back(p);
    }
    corners.swap(refined);
    return true;
}
bool FractalDetector::detect(cv::InputArray img, std::vector<std::vector<cv::Point2f>>& marker_points,
                             std::vector<int>& marker_ids, cv::OutputArray p3d, cv::OutputArray p2d)
{
    marker_ids.clear();
    marker_points.clear();
    if (p3d.needed())
        p3d.release();
    if (p2d.needed())
        p2d.release();
    CV_Assert(!img.empty() && (img.type() == CV_8UC1 || img.type() == CV_8UC3));

    cv::Mat grayImage, thresholdImage;

    // Convert to grayscale if needed
    if (img.channels() == 3)
        cv::cvtColor(img, grayImage, cv::COLOR_BGR2GRAY);
    else
        grayImage = img.getMat();

    std::vector<std::pair<int, std::vector<cv::Point2f>>> candidates;
    bool recovered = false;
    double decodedThreshold = 255;
    int largestDecodedPerimeter = 0;

    // Extract marker contours from the adaptive binary threshold.
    int adaptiveWindowSize = std::max(int(3), int(15 * float(grayImage.cols) / 1920.));
    if (adaptiveWindowSize % 2 == 0)
        adaptiveWindowSize++;
    cv::adaptiveThreshold(grayImage, thresholdImage, 255., cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV,
                          adaptiveWindowSize, 7);

    // Find candidate marker contours.
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Point> approxCurve;
    cv::findContours(thresholdImage, contours, cv::noArray(), cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    // Keep convex quadrilateral contours as marker candidates.
    // Preserve existing decoded codes; retry standard bilinear sampling only if no code decodes.
    // Contour extraction is reused and successful images pay no retry cost.
    for (int pass = 0; pass < 3 && candidates.empty(); ++pass)
    {
        for (unsigned int i = 0; i < contours.size(); i++)
        {
            // Use a smaller contour threshold only for the recovery pass.
            if ((pass < 2 ? 120 : 64) > int(contours[i].size()))
                continue;
            cv::approxPolyDP(contours[i], approxCurve, double(contours[i].size()) * 0.05, true);

            if (approxCurve.size() != 4 || !cv::isContourConvex(approxCurve))
                continue;
            std::vector<cv::Point2f> markerCandidate;
            for (int j = 0; j < 4; j++)
                markerCandidate.push_back(
                    cv::Point2f(static_cast<float>(approxCurve[j].x), static_cast<float>(approxCurve[j].y)));

            // Order corners clockwise.
            markerCandidate = impl->sort(markerCandidate);

            // Sample cell intensities through the candidate homography.
            std::vector<cv::Point2f> in = {cv::Point2f(0, 0), cv::Point2f(1, 0), cv::Point2f(1, 1), cv::Point2f(0, 1)};
            cv::Mat H = cv::getPerspectiveTransform(in, markerCandidate);

            for (const auto& b_vm : impl->fractalMarkerDictionary.impl->bits_ids)
            {
                int nbitsWithBorder = static_cast<int>(std::sqrt(b_vm.first)) + 2;
                if (pass == 2)
                {
                    float shortestSide = std::numeric_limits<float>::max();
                    for (int j = 0; j < 4; ++j)
                        shortestSide =
                            std::min(shortestSide, float(cv::norm(markerCandidate[j] - markerCandidate[(j + 1) % 4])));
                    if (shortestSide < 2 * nbitsWithBorder)
                        continue;
                }
                cv::Mat bits(nbitsWithBorder, nbitsWithBorder, CV_8UC1);
                int pixelSum = 0;

                for (int r = 0; r < bits.rows; r++)
                {
                    for (int c = 0; c < bits.cols; c++)
                    {
                        float x = float(c + 0.5f) / float(bits.cols);
                        float y = float(r + 0.5f) / float(bits.rows);
                        double* m = H.ptr<double>(0);
                        double a = m[0] * x + m[1] * y + m[2];
                        double b = m[3] * x + m[4] * y + m[5];
                        double c_ = m[6] * x + m[7] * y + m[8];
                        cv::Point2f mapped(float(a / c_), float(b / c_));
                        if (pass == 0)
                        {
                            float fractionX = mapped.x - std::floor(mapped.x),
                                  fractionY = mapped.y - std::floor(mapped.y);
                            mapped.x = std::max(0.f, std::min(float(grayImage.cols - 2),
                                                              std::floor(mapped.x) - (fractionX <= 0.5f ? 1.f : 0.f))) +
                                       fractionX;
                            mapped.y = std::max(0.f, std::min(float(grayImage.rows - 2),
                                                              std::floor(mapped.y) - (fractionY <= 0.5f ? 1.f : 0.f))) +
                                       fractionY;
                        }
                        auto pixelValue = uchar(0.5 + impl->getSubpixelValue(grayImage, mapped));
                        bits.at<uchar>(r, c) = pixelValue;
                        pixelSum += pixelValue;
                    }
                }

                // Threshold the sampled cells at their mean intensity.
                double mean = double(pixelSum) / double(bits.cols * bits.rows);
                cv::threshold(bits, bits, mean, 255, cv::THRESH_BINARY);

                // Align the candidate corners with the decoded marker orientation.
                int nrotations = 0;
                int id = impl->getMarkerId(bits, nrotations, b_vm.second, impl->fractalMarkerDictionary, pass == 2);

                if (id == -1)
                    continue; // not a marker
                std::rotate(markerCandidate.begin(), markerCandidate.begin() + 4 - nrotations, markerCandidate.end());
                int perimeter = impl->perimeter(markerCandidate);
                if (perimeter > largestDecodedPerimeter)
                {
                    largestDecodedPerimeter = perimeter;
                    decodedThreshold = mean;
                }
                candidates.push_back(std::make_pair(id, markerCandidate));
                recovered = pass == 2;
            }
        }
    }

    // Keep the largest candidate for each decoded marker identifier.
    std::sort(
        candidates.begin(), candidates.end(),
        [this](const std::pair<int, std::vector<cv::Point2f>>& a, const std::pair<int, std::vector<cv::Point2f>>& b)
        {
            if (a.first < b.first)
                return true;
            else if (a.first == b.first)
                return impl->perimeter(a.second) > impl->perimeter(b.second);
            else
                return false;
        });

    auto ip = std::unique(
        candidates.begin(), candidates.end(),
        [](const std::pair<int, std::vector<cv::Point2f>>& a, const std::pair<int, std::vector<cv::Point2f>>& b)
        {
            return a.first == b.first;
        });
    candidates.resize(std::distance(candidates.begin(), ip));

    if (candidates.size() > 0)
    {

        // Refine decoded corners at the scale selected for this pass.
        int halfwsize =
            static_cast<int>(4 * static_cast<float>(grayImage.cols) / static_cast<float>(grayImage.cols) + 0.5f);
        std::vector<cv::Point2f> Corners;
        for (const auto& m : candidates)
            Corners.insert(Corners.end(), m.second.begin(), m.second.end());
        if (recovered)
        {
            for (size_t i = 0; i < candidates.size(); ++i)
            {
                auto points = candidates[i].second;
                float side = std::numeric_limits<float>::max();
                for (int j = 0; j < 4; ++j)
                    side = std::min(side, float(cv::norm(points[j] - points[(j + 1) % 4])));
                int cells = impl->fractalMarkerDictionary.getMarker(candidates[i].first).getBits().cols + 2;
                int window = std::max(1, std::min(4, int(side / cells * .5f)));
                cv::cornerSubPix(grayImage, points, cv::Size(window, window), cv::Size(-1, -1),
                                 cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, .005));
                for (int j = 0; j < 4; ++j)
                    Corners[i * 4 + j] = points[j];
            }
        }
        else
        {
            cv::cornerSubPix(grayImage, Corners, cv::Size(halfwsize, halfwsize), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, 0.005));
        }
        // Return the refined corners in decoded marker order.
        for (unsigned int i = 0; i < candidates.size(); i++)
        {
            marker_ids.push_back(candidates[i].first);
            marker_points.push_back(std::vector<cv::Point2f>(&Corners[i * 4], &Corners[(i + 1) * 4]));
        }
    }

    if (marker_ids.empty())
    {
        return false;
    }

    // Correspondence extraction requires both output arrays.
    if (!p3d.needed() || !p2d.needed())
    {
        return true;
    }

    // Prepare points for homography
    std::vector<cv::Point2f> decodedImagePoints;
    std::vector<cv::Point3f> decodedObjectPoints;

    for (size_t m = 0; m < marker_points.size(); m++)
    {
        for (size_t p = 0; p < marker_points[m].size(); p++)
            decodedImagePoints.push_back(marker_points[m][p]);

        for (int c = 0; c < 4; c++)
        {
            cv::KeyPoint kpt = impl->fractalMarkerDictionary.getMarker(marker_ids[m]).getKeypoints()[c];
            decodedObjectPoints.push_back(cv::Point3f(kpt.pt.x, kpt.pt.y, 0));
        }
    }

    cv::Mat H = cv::findHomography(decodedObjectPoints, decodedImagePoints);
    if (H.empty())
        return true;

    struct TemplatePatch
    {
        cv::Mat bits;
        cv::Point2f topLeft;
        float width, bitSize;
    };
    std::vector<TemplatePatch> patches;
    for (auto& entry : impl->fractalMarkerDictionary.impl->fractalMarkerCollection)
    {
        auto keypoints = entry.second.getKeypoints();
        cv::Mat bits = entry.second.getBits();
        float width = static_cast<float>(cv::norm(keypoints[1].pt - keypoints[0].pt));
        patches.push_back({bits, keypoints[0].pt, width, width / (bits.cols + 2)});
    }
    auto project = [&H](const cv::Point2f& p)
    {
        const double* h = H.ptr<double>();
        double z = h[6] * p.x + h[7] * p.y + h[8];
        return cv::Point2f(float((h[0] * p.x + h[1] * p.y + h[2]) / z), float((h[3] * p.x + h[4] * p.y + h[5]) / z));
    };
    auto templateWhite = [&patches](const cv::Point2f& p)
    {
        const TemplatePatch* selected = nullptr;
        for (const auto& patch : patches)
            if (p.x >= patch.topLeft.x && p.x < patch.topLeft.x + patch.width && p.y <= patch.topLeft.y &&
                p.y > patch.topLeft.y - patch.width && (!selected || patch.width < selected->width))
                selected = &patch;
        if (!selected)
            return true; // White paper outside the outer marker.
        int x = cvFloor((p.x - selected->topLeft.x) / selected->bitSize) - 1;
        int y = cvFloor((selected->topLeft.y - p.y) / selected->bitSize) - 1;
        return x >= 0 && y >= 0 && x < selected->bits.cols && y < selected->bits.rows &&
               selected->bits.at<uchar>(y, x) != 0;
    };
    struct ModelPoint
    {
        cv::Point3f object;
        cv::Point2f predicted, offsets[40], innerOffsets[4];
        bool white[40], innerWhiteMask[4];
        float radiusSq;
        bool outerCorner;
    };
    auto makeModel = [&](const cv::Point2f& p, float bitSize, float radiusSq, bool outerCorner)
    {
        ModelPoint model;
        model.object = cv::Point3f(p.x, p.y, 0);
        model.predicted = project(p);
        model.radiusSq = radiusSq;
        model.outerCorner = outerCorner;
        float r = bitSize * 0.25f;
        const cv::Point2f offsets[] = {{-r, r}, {r, r}, {r, -r}, {-r, -r}};
        for (int i = 0; i < 4; ++i)
        {
            model.offsets[i] = project(p + offsets[i]) - model.predicted;
            model.white[i] = templateWhite(p + offsets[i]);
            cv::Point2f core = p + offsets[i] * .5f;
            model.innerOffsets[i] = project(core) - model.predicted;
            model.innerWhiteMask[i] = templateWhite(core);
        }
        const float grid[] = {-0.4f, -0.3f, -0.2f, 0.2f, 0.3f, 0.4f};
        int sample = 4;
        for (float x : grid)
            for (float y : grid)
            {
                cv::Point2f position = p + cv::Point2f(x * bitSize, y * bitSize);
                model.offsets[sample] = project(position) - model.predicted;
                model.white[sample++] = templateWhite(position);
            }
        return model;
    };
    auto patternMatches = [&](const ModelPoint& model, const cv::Point2f& centre)
    {
        float minWhite = 255, maxBlack = 0, sumWhite = 0, sumBlack = 0;
        int whites = 0, blacks = 0;
        float samples[40];
        auto sample = [&](int i)
        {
            cv::Point2f p = centre + model.offsets[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x >= grayImage.cols - 1 ||
                p.y >= grayImage.rows - 1)
                return -1.f;
            int x = cvFloor(p.x), y = cvFloor(p.y);
            float dx = p.x - x, dy = p.y - y;
            const uchar* a = grayImage.ptr<uchar>(y) + x;
            const uchar* b = grayImage.ptr<uchar>(y + 1) + x;
            return (1 - dy) * ((1 - dx) * a[0] + dx * a[1]) + dy * ((1 - dx) * b[0] + dx * b[1]);
        };
        for (int i = 0; i < 4; ++i)
        {
            float value = sample(i);
            if (value < 0)
                return false;
            if (model.white[i])
            {
                minWhite = std::min(minWhite, value);
                sumWhite += value;
                ++whites;
            }
            else
            {
                maxBlack = std::max(maxBlack, value);
                sumBlack += value;
                ++blacks;
            }
        }
        if (!whites || !blacks || minWhite <= maxBlack || sumWhite / whites - sumBlack / blacks < 25)
            return false;
        // An occluder can reproduce the exact outer vertex against white paper.
        // Require its dark quadrant to reach the level used to decode the marker.
        if (model.outerCorner && maxBlack > decodedThreshold)
        {
            bool hasInk = false;
            for (int i = 0; i < 4; ++i)
                if (!model.innerWhiteMask[i])
                {
                    if (impl->getSubpixelValue(grayImage, centre + model.innerOffsets[i]) <= decodedThreshold)
                        hasInk = true;
                    else
                    {
                        // Motion blur spreads real ink along the black border quadrant.
                        const cv::Point2f middle = centre + 2 * model.offsets[i];
                        const cv::Point2f deep = centre + 3 * model.offsets[i];
                        if (deep.x >= 0 && deep.y >= 0 && deep.x < grayImage.cols - 1 && deep.y < grayImage.rows - 1)
                        {
                            float midValue = impl->getSubpixelValue(grayImage, middle);
                            float deepValue = impl->getSubpixelValue(grayImage, deep);
                            hasInk |= midValue < maxBlack && deepValue <= decodedThreshold;
                        }
                    }
                }
            if (!hasInk)
                return false;
        }
        sumWhite = sumBlack = 0;
        whites = blacks = 0;
        for (int i = 4; i < 40; ++i)
        {
            samples[i] = sample(i);
            if (samples[i] < 0)
                return false;
            if (model.white[i])
            {
                sumWhite += samples[i];
                ++whites;
            }
            else
            {
                sumBlack += samples[i];
                ++blacks;
            }
        }
        if (!whites || !blacks || sumWhite / whites - sumBlack / blacks < 25)
            return false;
        float threshold = (sumWhite / whites + sumBlack / blacks) * 0.5f;
        int matches = 0;
        for (int i = 4; i < 40; ++i)
            matches += (samples[i] > threshold) == model.white[i];
        return matches >= 33;
    };

    auto hasCenterContrast = [&](const ModelPoint& model, const cv::Point2f& q)
    {
        float outerWhite = 0, outerBlack = 255, innerWhite = 0, innerBlack = 255;
        float sampleRadius = std::numeric_limits<float>::max();
        bool inside = true;
        for (int j = 0; j < 4; ++j)
        {
            auto outer = q + model.offsets[j], inner = q + model.innerOffsets[j];
            sampleRadius = std::min(sampleRadius, float(cv::norm(model.offsets[j])));
            inside &= inner.x >= 0 && inner.y >= 0 && inner.x < grayImage.cols - 1 && inner.y < grayImage.rows - 1;
            if (!inside)
                break;
            float v = impl->getSubpixelValue(grayImage, outer), w = impl->getSubpixelValue(grayImage, inner);
            if (model.white[j])
                outerWhite = std::max(outerWhite, v);
            else
                outerBlack = std::min(outerBlack, v);
            if (model.innerWhiteMask[j])
                innerWhite = std::max(innerWhite, w);
            else
                innerBlack = std::min(innerBlack, w);
        }
        return inside && (sampleRadius < 4 || innerWhite - innerBlack + 1 >= .25f * (outerWhite - outerBlack));
    };
    auto hasImageCorner = [&](cv::Point2f p) { return observedImageCorner(grayImage, p); };
    // Search around the outer marker, allowing 18px for matching, 10px for
    // suppression and 4px for FAST and its non-maximum suppression.
    const cv::Rect frame(0, 0, grayImage.cols, grayImage.rows);
    auto markerRegion = [&]() -> cv::Rect
    {
        auto outer = impl->fractalMarkerDictionary.getMarker(impl->fractalMarkerDictionary.impl->idExternal);
        const auto keys = outer.getKeypoints();
        const double* h = H.ptr<double>();
        float left = float(frame.width), top = float(frame.height), right = 0, bottom = 0;
        double firstZ = 0;
        for (int j = 0; j < 4; ++j)
        {
            const auto p = keys[j].pt;
            double z = h[6] * p.x + h[7] * p.y + h[8];
            const auto q = project(p);
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || (j && (firstZ > 0) != (z > 0)))
                return frame; // The marker crosses the homography horizon.
            if (j == 0)
                firstZ = z;
            left = std::min(left, q.x);
            top = std::min(top, q.y);
            right = std::max(right, q.x);
            bottom = std::max(bottom, q.y);
        }
        cv::Point tl(cvFloor(std::max(0.f, left - 32)), cvFloor(std::max(0.f, top - 32)));
        cv::Point br(cvCeil(std::min(float(frame.width), right + 32)),
                     cvCeil(std::min(float(frame.height), bottom + 32)));
        return cv::Rect(tl, br);
    };
    const cv::Rect roi = markerRegion();
    std::vector<cv::KeyPoint> kpoints;
    // Select tiles intersecting projected search windows. Pad FAST tiles for its
    // 3-pixel circle and non-maximum suppression, then keep only their interior.
    const int tile = 64, margin = 32;
    const int nx = (roi.width + tile - 1) / tile, ny = (roi.height + tile - 1) / tile;
    cv::Mat1b activeTiles(ny, nx, uchar(0));
    for (auto& entry : impl->fractalMarkerDictionary.impl->fractalMarkerCollection)
    {
        for (const auto& k : entry.second.getKeypoints())
        {
            const auto p = project(k.pt);
            if (!(p.x >= 0 && p.x < grayImage.cols && p.y >= 0 && p.y < grayImage.rows))
                continue;
            int x = cvFloor(p.x) - roi.x, y = cvFloor(p.y) - roi.y;
            for (int j = std::max(0, y - margin) / tile; j <= std::min(ny - 1, (y + margin) / tile); ++j)
                for (int i = std::max(0, x - margin) / tile; i <= std::min(nx - 1, (x + margin) / tile); ++i)
                    activeTiles(j, i) = 1;
        }
    }
    if (int64(cv::countNonZero(activeTiles)) * 3 > int64(nx) * ny * 2)
    {
        cv::FAST(grayImage(roi), kpoints, 10);
        for (auto& k : kpoints)
            k.pt += cv::Point2f(roi.tl());
    }
    else
    {
        std::vector<cv::KeyPoint> local;
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx;)
            {
                if (!activeTiles(y, x))
                {
                    ++x;
                    continue;
                }
                int start = x++;
                while (x < nx && activeTiles(y, x))
                    ++x;
                cv::Rect interior = roi & cv::Rect(roi.x + start * tile, roi.y + y * tile, (x - start) * tile, tile);
                cv::Rect search = roi & cv::Rect(interior.x - 4, interior.y - 4, interior.width + 8, interior.height + 8);
                cv::FAST(grayImage(search), local, 10);
                for (auto k : local)
                {
                    k.pt += cv::Point2f(search.tl());
                    if (interior.contains(cv::Point(cvRound(k.pt.x), cvRound(k.pt.y))))
                        kpoints.push_back(k);
                }
            }
        }
        std::sort(kpoints.begin(), kpoints.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
            return a.pt.y == b.pt.y ? a.pt.x < b.pt.x : a.pt.y < b.pt.y;
        });
    }
    if (!kpoints.empty())
        impl->kfilter(kpoints);
    std::vector<cv::Point2f> imagePoints;
    std::vector<cv::Point3f> objectPoints;
    std::vector<bool> centerSupported;
    auto appendUnique = [&](const ModelPoint& model, const cv::Point2f& image, bool supported = true)
    {
        const auto& object = model.object;
        const float tolerance = patches[0].width * 1e-5f;
        for (size_t i = 0; i < objectPoints.size(); ++i)
            if (cv::norm(objectPoints[i] - object) < tolerance || cv::norm(imagePoints[i] - image) < 1.0)
                return false;
        objectPoints.push_back(object);
        imagePoints.push_back(image);
        centerSupported.push_back(supported);
        return true;
    };
    if (!kpoints.empty())
    {
        // Index FAST observations by scanline. Each template query spans at most 36 rows.
        std::vector<std::pair<float, int>> rows;
        rows.reserve(kpoints.size());
        for (int i = 0; i < int(kpoints.size()); ++i)
            rows.emplace_back(kpoints[i].pt.y, i);
        std::sort(rows.begin(), rows.end());
        std::vector<std::pair<float, int>> nearest;
        struct Edge
        {
            size_t model;
            int feature;
            float cost;
            bool relocated;
        };
        std::vector<ModelPoint> models;
        std::vector<Edge> edges;
        for (auto& entry : impl->fractalMarkerDictionary.impl->fractalMarkerCollection)
        {
            auto keypoints = entry.second.getKeypoints();
            std::vector<cv::Point2f> projected;
            for (const auto& keypoint : keypoints)
                projected.push_back(project(keypoint.pt));
            std::vector<float> spacing(projected.size(), std::numeric_limits<float>::max());
            for (size_t i = 0; i < projected.size(); ++i)
                for (size_t j = i + 1; j < projected.size(); ++j)
                {
                    cv::Point2f d = projected[i] - projected[j];
                    float distance = d.dot(d);
                    spacing[i] = std::min(spacing[i], distance);
                    spacing[j] = std::min(spacing[j], distance);
                }
            if (*std::min_element(spacing.begin(), spacing.end()) < impl->minInternalDistSq)
                continue;
            float width = static_cast<float>(cv::norm(keypoints[1].pt - keypoints[0].pt));
            float bitSize = width / (entry.second.getBits().cols + 2);
            for (size_t i = 0; i < keypoints.size(); ++i)
            {
                float radiusSq = std::min(320.0f, spacing[i] * 0.25f);
                bool outerCorner = i < 4 && entry.first == impl->fractalMarkerDictionary.impl->idExternal;
                const auto q = projected[i];
                if (!(q.x > 0 && q.y > 0 && q.x < grayImage.cols && q.y < grayImage.rows))
                    continue;
                const float radius = std::sqrt(radiusSq);
                auto first = std::lower_bound(rows.begin(), rows.end(), std::make_pair(q.y - radius, -1));
                nearest.clear();
                for (auto it = first; it != rows.end() && it->first <= q.y + radius; ++it)
                {
                    int k = it->second;
                    cv::Point2f d = q - kpoints[k].pt;
                    float distanceSq = d.dot(d);
                    if (distanceSq <= radiusSq)
                        nearest.emplace_back(distanceSq, k);
                }
                if (nearest.empty())
                    continue;
                size_t count = std::min(size_t(4), nearest.size());
                std::partial_sort(nearest.begin(), nearest.begin() + count, nearest.end());
                for (size_t j = 0; j < count; ++j)
                    edges.push_back({models.size(), nearest[j].second, 0, false});
                models.push_back(makeModel(keypoints[i].pt, bitSize, radiusSq, outerCorner));
            }
        }
        std::vector<cv::Point2f> modelObservations(models.size());
        std::vector<int> supported;
        std::vector<cv::Point2f> seeds;
        std::vector<bool> seen(models.size(), false);
        if (!recovered)
            for (const auto& edge : edges)
                if (!seen[edge.model])
                {
                    seen[edge.model] = true;
                    supported.push_back(int(edge.model));
                    seeds.push_back(models[edge.model].predicted);
                }
        if (!seeds.empty())
            cv::cornerSubPix(grayImage, seeds, cv::Size(4, 4), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, 0.005));
        for (size_t i = 0; i < supported.size(); ++i)
            modelObservations[supported[i]] = seeds[i];
        std::vector<bool> refineFromFeature(models.size(), recovered), hasNearbyFeature(models.size(), false),
            verified(models.size(), false);
        if (!recovered)
        {
            for (const auto& edge : edges)
            {
                auto d = kpoints[edge.feature].pt - modelObservations[edge.model];
                hasNearbyFeature[edge.model] = hasNearbyFeature[edge.model] || d.dot(d) <= 4;
            }
            for (int index : supported)
            {
                size_t i = static_cast<size_t>(index);
                float radius = std::numeric_limits<float>::max();
                for (int j = 0; j < 4; ++j)
                    radius = std::min(radius, float(cv::norm(models[i].offsets[j])));
                auto d = modelObservations[i] - models[i].predicted;
                bool pattern = patternMatches(models[i], modelObservations[i]);
                verified[i] = pattern && hasCenterContrast(models[i], modelObservations[i]);
                refineFromFeature[i] = radius >= 4 && (!verified[i] || (!hasNearbyFeature[i] && d.dot(d) < 1e-6f));
                if (refineFromFeature[i] && pattern && hasImageCorner(modelObservations[i]))
                {
                    verified[i] = true;
                    refineFromFeature[i] = false;
                }
            }
        }
        std::vector<cv::Point2f> recoveryFeatures;
        if (std::count(refineFromFeature.begin(), refineFromFeature.end(), true))
        {
            recoveryFeatures.resize(kpoints.size());
            std::vector<bool> active(kpoints.size(), false);
            for (const auto& edge : edges)
                if (refineFromFeature[edge.model])
                    active[edge.feature] = true;
            std::vector<int> selected;
            std::vector<cv::Point2f> features;
            for (int i = 0; i < int(kpoints.size()); ++i)
                if (active[i])
                {
                    selected.push_back(i);
                    features.push_back(kpoints[i].pt);
                }
            if (!features.empty())
                cv::cornerSubPix(grayImage, features, cv::Size(4, 4), cv::Size(-1, -1),
                                 cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, .005));
            for (size_t i = 0; i < selected.size(); ++i)
                recoveryFeatures[selected[i]] = features[i];
        }
        auto observation = [&](const Edge& edge)
        {
            if (!refineFromFeature[edge.model])
                return modelObservations[edge.model];
            auto q = recoveryFeatures[edge.feature];
            if (!recovered && verified[edge.model] && cv::norm(q - modelObservations[edge.model]) <= 2)
                return modelObservations[edge.model];
            return q;
        };
        if (!edges.empty())
        {
            std::vector<Edge> valid;
            for (auto edge : edges)
            {
                const auto& model = models[edge.model];
                auto q = observation(edge);
                cv::Point2f delta = q - model.predicted;
                edge.cost = delta.dot(delta) / model.radiusSq;
                edge.relocated = !recovered && cv::norm(q - modelObservations[edge.model]) > 1e-5;
                bool matched = !edge.relocated && !recovered ? verified[edge.model]
                                                             : patternMatches(model, q) && hasCenterContrast(model, q);
                // If a seed did not move, prefer an independently observed decoded vertex.
                // A fractional decoded coordinate confirms refinement from its integer contour.
                if (matched && ((edge.relocated && q == kpoints[edge.feature].pt) ||
                                (q == model.predicted && cv::norm(q - kpoints[edge.feature].pt) > 2)))
                {
                    for (size_t j = 0; j < decodedObjectPoints.size(); ++j)
                        if (model.object == decodedObjectPoints[j] && cv::norm(q - decodedImagePoints[j]) > 2 &&
                            (edge.relocated || decodedImagePoints[j] != cv::Point2f(cv::Point(decodedImagePoints[j]))) &&
                            patternMatches(model, decodedImagePoints[j]) &&
                            hasCenterContrast(model, decodedImagePoints[j]) && hasImageCorner(decodedImagePoints[j]))
                        {
                            matched = false;
                            break;
                        }
                }
                if (edge.cost <= 1 && matched)
                    valid.push_back(edge);
            }
            std::stable_sort(valid.begin(), valid.end(),
                             [](const Edge& a, const Edge& b)
                             {
                                 if (a.relocated != b.relocated)
                                     return !a.relocated;
                                 return a.cost < b.cost;
                             });
            std::vector<bool> used(kpoints.size(), false);
            for (const auto& edge : valid)
                if (!used[edge.feature] && appendUnique(models[edge.model], observation(edge)))
                    used[edge.feature] = true;
        }
    }
    // Restore decoded corners independently of the availability/density of FAST features.
    for (size_t i = 0; i < marker_ids.size(); ++i)
    {
        auto marker = impl->fractalMarkerDictionary.getMarker(marker_ids[i]);
        auto keypoints = marker.getKeypoints();
        float width = static_cast<float>(cv::norm(keypoints[1].pt - keypoints[0].pt));
        for (int j = 0; j < 4; ++j)
        {
            auto model = makeModel(keypoints[j].pt, width / (marker.getBits().cols + 2), 320,
                                   marker_ids[i] == impl->fractalMarkerDictionary.impl->idExternal);
            if (patternMatches(model, marker_points[i][j]))
                appendUnique(model, marker_points[i][j], hasCenterContrast(model, marker_points[i][j]));
        }
    }
    if (imagePoints.size() == 4 && marker_ids.size() == 1)
    {
        auto keys = impl->fractalMarkerDictionary.getMarker(marker_ids[0]).getKeypoints();
        bool decodedCornersOnly = true;
        for (int j = 0; j < 4; ++j)
            decodedCornersOnly &= cv::norm(objectPoints[j] - cv::Point3f(keys[j].pt.x, keys[j].pt.y, 0)) < 1e-5;
        float side = std::numeric_limits<float>::max();
        for (int j = 0; j < 4; ++j)
            side = std::min(side, float(cv::norm(imagePoints[j] - imagePoints[(j + 1) % 4])));
        int cells = impl->fractalMarkerDictionary.getMarker(marker_ids[0]).getBits().cols + 2;
        // The full 5px edge profile must fit within one projected code cell.
        if (decodedCornersOnly && side / cells >= 5)
        {
            auto refined = imagePoints;
            if (refineBorder(grayImage, refined))
            {
                imagePoints = refined;
                marker_points[0] = refined;
                float cellWidth = float(cv::norm(keys[1].pt - keys[0].pt)) / cells;
                for (int j = 0; j < 4; ++j)
                {
                    auto model = makeModel(keys[j].pt, cellWidth, 320,
                                           marker_ids[0] == impl->fractalMarkerDictionary.impl->idExternal);
                    centerSupported[j] = hasCenterContrast(model, refined[j]);
                }
            }
        }
    }
    auto consistent = consistentPoints(objectPoints, imagePoints, H, centerSupported, hasImageCorner);
    std::vector<cv::Point3f> retainedObject;
    std::vector<cv::Point2f> retainedImage;
    for (size_t i = 0; i < imagePoints.size(); ++i)
    {
        if (!centerSupported[i])
            continue;
        if (!consistent[i])
        {
            const cv::Point2f predicted = project(cv::Point2f(objectPoints[i].x, objectPoints[i].y));
            const cv::Point2f delta = imagePoints[i] - predicted;
            // Within the subpixel window, a directly observed corner can resolve local distortion.
            if (std::abs(delta.x) > 4 || std::abs(delta.y) > 4 || !hasImageCorner(imagePoints[i]))
                continue;
        }
        retainedObject.push_back(objectPoints[i]);
        retainedImage.push_back(imagePoints[i]);
    }
    cv::Mat(retainedImage).copyTo(p2d);
    cv::Mat(retainedObject).copyTo(p3d);

    return true;
}

std::vector<cv::Point2f> FractalDetector::FractalDetectorImpl::sort(const std::vector<cv::Point2f>& marker)
{
    std::vector<cv::Point2f> res_marker = marker;

    double dx1 = res_marker[1].x - res_marker[0].x;
    double dy1 = res_marker[1].y - res_marker[0].y;
    double dx2 = res_marker[2].x - res_marker[0].x;
    double dy2 = res_marker[2].y - res_marker[0].y;
    double o = (dx1 * dy2) - (dy1 * dx2);

    if (o < 0.0)
    {
        std::swap(res_marker[1], res_marker[3]);
    }
    return res_marker;
}

float FractalDetector::FractalDetectorImpl::getSubpixelValue(const cv::Mat& im_grey, const cv::Point2f& p)
{
    int x = cvFloor(p.x), y = cvFloor(p.y);
    if (x < 0 || y < 0 || x >= im_grey.cols - 1 || y >= im_grey.rows - 1)
        return 0;
    float dx = p.x - x, dy = p.y - y;
    const uchar* a = im_grey.ptr<uchar>(y) + x;
    const uchar* b = im_grey.ptr<uchar>(y + 1) + x;
    return (1 - dy) * ((1 - dx) * a[0] + dx * a[1]) + dy * ((1 - dx) * b[0] + dx * b[1]);
}

int FractalDetector::FractalDetectorImpl::getMarkerId(const cv::Mat& bits, int& nrotations,
                                                      const std::vector<int>& markersId,
                                                      const FractalMarkerDictionary& markerSet, bool recovery)
{
    auto rotate = [](const cv::Mat& in)
    {
        cv::Mat out(in.size(), in.type());
        for (int i = 0; i < in.rows; i++)
        {
            for (int j = 0; j < in.cols; j++)
            {
                out.at<uchar>(i, j) = in.at<uchar>(in.cols - j - 1, i);
            }
        }
        return out;
    };

    int whiteBorder = 0, limit = recovery ? 2 : 0;
    for (int x = 0; x < bits.cols; ++x)
    {
        whiteBorder += (bits.at<uchar>(0, x) != 0) + (bits.at<uchar>(bits.rows - 1, x) != 0);
        if (whiteBorder > limit)
            return -1;
    }
    for (int y = 1; y < bits.rows - 1; ++y)
    {
        whiteBorder += (bits.at<uchar>(y, 0) != 0) + (bits.at<uchar>(y, bits.cols - 1) != 0);
        if (whiteBorder > limit)
            return -1;
    }

    cv::Mat bit_inner(bits.rows - 2, bits.cols - 2, CV_8UC1);
    for (int r = 0; r < bit_inner.rows; r++)
    {
        for (int c = 0; c < bit_inner.cols; c++)
        {
            bit_inner.at<uchar>(r, c) = bits.at<uchar>(r + 1, c + 1);
        }
    }

    nrotations = 0;
    do
    {
        for (auto idx : markersId)
        {
            FractalArucoMarker fm = markerSet.getMarker(idx);

            cv::Mat masked;
            bit_inner.copyTo(masked, fm.getMask());

            if (cv::countNonZero(masked != fm.getBits() * 255) == 0)
            {
                return idx;
            }
        }
        bit_inner = rotate(bit_inner);
        nrotations++;
    } while (nrotations < 4);

    return -1;
}

int FractalDetector::FractalDetectorImpl::perimeter(const std::vector<cv::Point2f>& a)
{
    double sum = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        sum += cv::norm(a[i] - a[(i + 1) % a.size()]);
    }
    return int(sum);
}

void FractalDetector::FractalDetectorImpl::kfilter(std::vector<cv::KeyPoint>& kpoints)
{
    float minResp = kpoints[0].response;
    float maxResp = kpoints[0].response;
    for (auto& p : kpoints)
    {
        p.size = 40;
        if (p.response < minResp)
            minResp = p.response;
        if (p.response > maxResp)
            maxResp = p.response;
    }
    float responseThreshold = (maxResp - minResp) * 0.20f + minResp;

    // Later candidates retain their original coordinates. Once a scanline is outside
    // the moving representative's radius, no subsequent candidate can suppress it.
    const bool scanlines = std::is_sorted(kpoints.begin(), kpoints.end(),
                                          [](const cv::KeyPoint& a, const cv::KeyPoint& b) { return a.pt.y < b.pt.y; });
    for (size_t i = 0; i < kpoints.size(); ++i)
    {
        auto& representative = kpoints[i];
        if (representative.response < responseThreshold)
        {
            representative.size = -1;
            continue;
        }
        for (size_t j = i + 1; j < kpoints.size(); ++j)
        {
            auto& point = kpoints[j];
            const auto d = point.pt - representative.pt;
            if (scanlines && d.y >= 10)
                break;
            if (d.dot(d) < 100)
            {
                if (point.response > representative.response)
                    representative = point;
                point.size = -1;
            }
        }
    }
    kpoints.erase(std::remove_if(kpoints.begin(), kpoints.end(),
                                 [](const cv::KeyPoint& kpt)
                                 {
                                     return kpt.size == -1;
                                 }),
                  kpoints.end());
}

} // namespace aruco
} // namespace cv
