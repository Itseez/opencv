// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#ifndef OPENCV_OBJDETECT_FRACTAL_DETECTOR_HPP
#define OPENCV_OBJDETECT_FRACTAL_DETECTOR_HPP

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <map>
#include <string>

namespace cv {
namespace aruco {

//! @addtogroup objdetect_aruco
//! @{

/** @brief Bit pattern and model geometry of a marker in a fractal dictionary.
 */
class CV_EXPORTS_W_SIMPLE FractalArucoMarker
{
public:
    /** @brief Constructs an empty marker with identifier -1.
     */
    CV_WRAP FractalArucoMarker();

    /** @brief Constructs a marker from its bit pattern and model corners.
     *
     * @param id marker identifier within the fractal dictionary.
     * @param m square CV_8UC1 matrix containing the marker bits, with values 0 and 1,
     * excluding the black border.
     * @param corners four coplanar model corners. Their x and y coordinates define
     * the marker plane.
     * @param id_submarkers identifiers of the markers nested within this marker.
     */
    CV_WRAP FractalArucoMarker(int id, InputArray m, const std::vector<Point3f>& corners,
                              const std::vector<int>& id_submarkers);

    /** @brief Returns the marker identifier within the dictionary.
     */
    CV_WRAP int getId() const;

    /** @brief Excludes a nested marker region from this marker's bit mask.
     *
     * @param submarker nested marker whose geometry defines the excluded region.
     */
    CV_WRAP void addSubFractalMarker(const FractalArucoMarker& submarker);

    /** @brief Returns the marker's model keypoints.
     *
     * The first four keypoints are the model corners supplied to the constructor.
     * The remaining keypoints are extracted from the bit pattern and mask.
     * Returns an empty vector for a default-constructed marker.
     */
    CV_WRAP std::vector<cv::KeyPoint> getKeypoints();

    /** @brief Returns the CV_8UC1 bit matrix, with values 0 and 1 and without the border.
     */
    CV_WRAP cv::Mat getBits() const;

    /** @brief Returns the CV_8UC1 mask used to exclude nested marker regions.
     *
     * A zero value excludes a bit from decoding this marker.
     */
    CV_WRAP cv::Mat getMask() const;

    /** @brief Returns the identifiers of the nested markers.
     */
    CV_WRAP std::vector<int> getSubMarkers() const;

protected:
    struct FractalMarkerImpl;
    Ptr<FractalMarkerImpl> impl;

    friend class FractalMarkerDictionary;
};

/** @brief Predefined fractal dictionaries with different numbers of nested levels.
 */
enum PredefinedFractalDictionaryType {
    FRACTAL_2L_6, ///< Two nested levels.
    FRACTAL_3L_6, ///< Three nested levels.
    FRACTAL_4L_6, ///< Four nested levels.
    FRACTAL_5L_6, ///< Five nested levels.
};

/** @brief Collection of nested markers and their model geometry.
 *
 * @sa getPredefinedFractalArucoDictionary, FractalArucoMarker
 */
class CV_EXPORTS_W_SIMPLE FractalMarkerDictionary
{
public:
    /** @brief Constructs an empty dictionary.
     */
    FractalMarkerDictionary();

    /** @brief Reads a dictionary from its serialized byte representation.
     *
     * @param compressed single-row CV_8UC1 matrix containing dictionary metadata, marker
     * identifiers, model corners, bit matrices and nested-marker identifiers.
     */
    CV_WRAP FractalMarkerDictionary(InputArray compressed);

    /** @brief Returns a marker from the dictionary.
     *
     * @param id identifier of an existing marker in the dictionary.
     */
    CV_WRAP FractalArucoMarker getMarker(int id) const;

protected:
    struct FractalMarkerDictionaryImpl;
    Ptr<FractalMarkerDictionaryImpl> impl;

    friend class FractalDetector;
};

/** @brief Returns a predefined fractal dictionary.
 *
 * @param name predefined dictionary identifier.
 *
 * Model coordinates are normalized so that the outer marker has a side length of 2.
 * @sa PredefinedFractalDictionaryType, FractalDetector
 */
CV_EXPORTS_W FractalMarkerDictionary getPredefinedFractalArucoDictionary(
    PredefinedFractalDictionaryType name);

/** @brief Detector for nested fractal markers and their image-to-model correspondences.
 */
class CV_EXPORTS_W FractalDetector : public Algorithm {
public:
    /** @brief Constructs a fractal marker detector.
     *
     * @param dictionary fractal dictionary used for decoding and correspondence search.
     * @param minInternalDistSq minimum squared separation of projected model keypoints, in
     * pixels squared, for internal correspondence search.
     * @param markerSize physical side length of the outer marker. A value of -1 preserves
     * the dictionary's model coordinates. Use meters to obtain object points in meters.
     *
     * The detector owns an independent copy of the dictionary geometry. Rescaling a detector
     * does not modify the supplied dictionary or other independently constructed detectors.
     */
    CV_WRAP FractalDetector(
        const FractalMarkerDictionary& dictionary =
            getPredefinedFractalArucoDictionary(FRACTAL_4L_6),
        int minInternalDistSq = 150, float markerSize = -1);

    /** @brief Detects fractal markers and optionally returns point correspondences.
     *
     * @param img input 8-bit grayscale or BGR image.
     * @param marker_points output corner vectors, with four Point2f elements per decoded marker.
     * Corners follow the decoded marker's model order.
     * @param marker_ids output marker identifiers, in the same order as marker_points.
     * @param p3d optional output vector of Point3f model points, expressed in the dictionary's
     * coordinates or in the units selected by markerSize.
     * @param p2d optional output vector of Point2f image points, in pixels, corresponding to p3d.
     * @return true if at least one marker is decoded, even if no point correspondences are found.
     *
     * Output arrays are cleared before detection. Both p3d and p2d must be requested
     * to compute point correspondences.
     * @sa drawDetectedFractalMarkers
     */
    CV_WRAP bool detect(InputArray img, CV_OUT std::vector<std::vector<cv::Point2f>>& marker_points,
                        CV_OUT std::vector<int>& marker_ids, OutputArray p3d = noArray(),
                        OutputArray p2d = noArray());

    /** @brief Sets the internal-point separation and model scale.
     *
     * @param minInternalDistSq minimum squared separation of projected model keypoints, in
     * pixels squared, for internal correspondence search.
     * @param markerSize physical side length of the outer marker. A value of -1 preserves
     * the current model scale. A positive value rescales this detector's geometry to the
     * requested side length, including after a previous scale change.
     */
    CV_WRAP void setParams(int minInternalDistSq = 150, float markerSize = -1);

protected:
    struct FractalDetectorImpl;
    Ptr<FractalDetectorImpl> impl;
};

/** @brief Draws the corners and identifiers of detected fractal markers.
 *
 * @param image input/output image with one or three channels.
 * @param corners detected marker corners in the format returned by FractalDetector::detect().
 * @param ids optional marker identifiers corresponding to corners. When omitted, only
 * the marker outlines and highlighted corners are drawn.
 * @param color color used to draw marker outlines and identifiers.
 *
 * The first three corners are highlighted in red, green and blue.
 */
CV_EXPORTS_W void drawDetectedFractalMarkers(InputOutputArray image, InputArrayOfArrays corners,
                                            InputArray ids = noArray(),
                                            Scalar color = Scalar(0, 255, 0));

//! @}

} // namespace aruco
} // namespace cv

#endif // OPENCV_OBJDETECT_FRACTAL_DETECTOR_HPP
