// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#ifndef OPENCV_OBJDETECT_ARUCO2_HPP
#define OPENCV_OBJDETECT_ARUCO2_HPP

#include <opencv2/core.hpp>

namespace cv {
namespace aruco2 {

//! @addtogroup objdetect_aruco2
//! @{

/** @brief Predefined markers dictionaries/sets
 *
 * Each dictionary indicates the number of bits and the number of markers contained
 * - DICT_ARUCO_ORIGINAL: standard ArUco Library Markers. 1024 markers, 5x5 bits, 3 minimum
                          distance
 */
enum DictionaryType {
    DICT_4X4_50 = 0,        ///< 4x4 bits, minimum hamming distance between any two codes = 4, 50 codes
    DICT_4X4_100,           ///< 4x4 bits, minimum hamming distance between any two codes = 3, 100 codes
    DICT_4X4_250,           ///< 4x4 bits, minimum hamming distance between any two codes = 3, 250 codes
    DICT_4X4_1000,          ///< 4x4 bits, minimum hamming distance between any two codes = 2, 1000 codes
    DICT_5X5_50,            ///< 5x5 bits, minimum hamming distance between any two codes = 8, 50 codes
    DICT_5X5_100,           ///< 5x5 bits, minimum hamming distance between any two codes = 7, 100 codes
    DICT_5X5_250,           ///< 5x5 bits, minimum hamming distance between any two codes = 6, 250 codes
    DICT_5X5_1000,          ///< 5x5 bits, minimum hamming distance between any two codes = 5, 1000 codes
    DICT_6X6_50,            ///< 6x6 bits, minimum hamming distance between any two codes = 13, 50 codes
    DICT_6X6_100,           ///< 6x6 bits, minimum hamming distance between any two codes = 12, 100 codes
    DICT_6X6_250,           ///< 6x6 bits, minimum hamming distance between any two codes = 11, 250 codes
    DICT_6X6_1000,          ///< 6x6 bits, minimum hamming distance between any two codes = 9, 1000 codes
    DICT_7X7_50,            ///< 7x7 bits, minimum hamming distance between any two codes = 19, 50 codes
    DICT_7X7_100,           ///< 7x7 bits, minimum hamming distance between any two codes = 18, 100 codes
    DICT_7X7_250,           ///< 7x7 bits, minimum hamming distance between any two codes = 17, 250 codes
    DICT_7X7_1000,          ///< 7x7 bits, minimum hamming distance between any two codes = 14, 1000 codes
    DICT_ARUCO_ORIGINAL,    ///< 5x5 bits, minimum hamming distance between any two codes = 3, 1024 codes
    /** @brief AprilTag dictionaries. See @cite wang2016iros for details.
     *
     * @note aruco2 uses the canonical AprilTag orientation, as defined by the reference
     * AprilTag implementation (https://github.com/AprilRobotics/apriltag-imgs). This differs
     * from the legacy cv::aruco module, whose AprilTag dictionaries are rotated 180 degrees
     * with respect to the canonical tags. As a consequence:
     * - Images produced by getFiducialMarkerImage() are identical to the reference AprilTag
     *   images, whereas cv::aruco::generateImageMarker() produces them rotated 180 degrees.
     * - For a canonical tag, corners[0] is its top-left corner (see FiducialMarker), whereas
     *   cv::aruco reports the opposite corner first. Pose estimates obtained with cv::aruco for
     *   AprilTag markers are therefore rotated 180 degrees about the marker normal.
     *
     * The marker IDs are the same in both modules.
     */
    DICT_APRILTAG_16h5,     ///< 4x4 bits, minimum hamming distance between any two codes = 5, 30 codes
    DICT_APRILTAG_25h9,     ///< 5x5 bits, minimum hamming distance between any two codes = 9, 35 codes
    DICT_APRILTAG_36h10,    ///< 6x6 bits, minimum hamming distance between any two codes = 10, 2320 codes
    DICT_APRILTAG_36h11,     ///< 6x6 bits, minimum hamming distance between any two codes = 11, 587 codes
    /** @brief 6x6 bits, minimum hamming distance between any two codes = 12, 250 codes.
     * See @cite garrido2016generation for details.
     */
    DICT_ARUCO_MIP_36h12
};

/** @brief Detection parameters for detectFiducialMarkers() and detectFiducialGridBoard().
 *
 * All parameters have defaults that work well for standard printed markers under normal lighting.
 * Tune only when detection fails or produces false positives in your specific setup.
 *
 * The implementation is based on the ArUco Library @cite Aruco2014 @cite romero2018speeded @cite GARRIDOJURADO2026102690.
 */
struct CV_EXPORTS_W_SIMPLE DetectionParameters {
    CV_WRAP DetectionParameters() {}

    /** @brief Size of the box filter kernel used for adaptive thresholding (pixels, must be odd).
     *
     * Larger values tolerate more uneven lighting but may merge nearby markers.
     * Default: 15.
     */
    CV_PROP_RW int boxFilterSize = 15;

    /** @brief Threshold offset applied after the box filter subtraction.
     *
     * A pixel is considered foreground if `boxFilter(p) - p > thres`.
     * Increase to suppress noise; decrease to detect faint borders.
     * Default: 3.
     */
    CV_PROP_RW int thres = 3;

    /** @brief Minimum side length (pixels) for a contour to be considered a marker candidate.
     *
     * Contour sides shorter than this are discarded early.
     * Default: 10.
     */
    CV_PROP_RW int minSize = 10;

    /** @brief Number of attempts to identify a candidate by slightly perturbing its corners.
     *
     * On each attempt after the first, Gaussian noise (σ=0.75 px) is added to the corners
     * before re-sampling the bits.  Improves robustness near perspective extremes.
     * Default: 5.
     */
    CV_PROP_RW int maxAttemptsPerCandidate = 5;

    /** @brief Controls how aggressively the contour tracer prunes revisited paths.
     *
     * Expressed as a fraction of the total contour length [0, 1].  A contour is discarded
     * if the number of already-visited pixels exceeds `maxTimesRevisited * contourLength`.
     * - 0.05 (default): filters most noise and thin structures efficiently.
     * - 1.0 : behaves like a standard Moore neighbour tracer (no pruning).
     *
     * Lower values speed up detection and reduce false candidates at the cost of occasionally
     * missing very distorted markers.
     */
    CV_PROP_RW float maxTimesRevisited = 0.05f;

    /** @brief Width of the mandatory black border around each marker, in bits.
     *
     * Almost all standard dictionaries use 1 border bit.  Kept for compatibility with
     * custom dictionaries that deviate from this convention.
     * Default: 1.
     */
    CV_PROP_RW int markerBorderBits = 1;

    /** @brief Fraction of `maxCorrectionBits` to use when matching a candidate against the dictionary.
     *
     * A candidate is accepted if its Hamming distance to the nearest dictionary entry is at most
     * `floor(maxCorrectionBits * errorCorrectionRate)`.
     * - 0 (default): no bit errors tolerated — lowest false-positive rate.
     * - 1.0: use the full error-correction capacity of the dictionary.
     *
     * @warning The legacy OpenCV ArUco default of 0.6 produces many false positives in cluttered
     * scenes.  Raise this only if you need tolerance against printing or lighting artefacts and
     * accept the trade-off.
     */
    CV_PROP_RW double errorCorrectionRate = 0;

    /** @brief Maximum fraction of border bits allowed to be wrong before rejecting a candidate.
     *
     * Set to 0 (default) to require a perfect black border.  Small non-zero values (e.g. 0.05)
     * add tolerance for border damage or ink bleed.
     */
    CV_PROP_RW double maxErroneousBitsInBorderRate = 0;

    /** @brief Set to decide whether to detect black-on-white (0), white-on-black (1) or both (2).
     *
     * Default: 0 (standard black-on-white markers).
     */
    CV_PROP_RW int detectColorMode = 0;

    /** @brief Indicates whether instead of computing the bit value based only on its center,
     *  it must analyze a set of points into the bit. Mainly used for RArUco markers
     */
    CV_PROP_RW bool gridBitSampling = false;

    /** @brief Harris threshold for GPU method
     *
     * Default: 80.
     */
    CV_PROP_RW float harrisThresh = 80.f;
};


/** @brief A single detected ArUco fiducial marker.
 *
 * `corners` holds the four image-plane corner points in clockwise order starting from the
 * top-left corner.  `id` is the marker identifier within its `dictionary` dictionary.
 *
 * Corner order (viewed from front, standard orientation):
 * @code
 *   corners[0] ---- corners[1]
 *       |                |
 *   corners[3] ---- corners[2]
 * @endcode
 *
 * @sa detectFiducialMarkers, drawFiducialMarkers, getSolvePnpPoints
 */
struct CV_EXPORTS_W_SIMPLE FiducialMarker {
    CV_WRAP FiducialMarker() {}
    CV_PROP_RW std::vector<cv::Point2f> corners; ///< four corner points in clockwise order
    CV_PROP_RW int id = -1;                      ///< marker id; -1 if unidentified
    CV_PROP_RW cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_ARUCO_MIP_36h12; ///< dictionary this marker belongs to
    CV_WRAP Point2f getCorner(int i) const { return corners.at(i); }
    cv::Point2f operator[](size_t i) const { return corners.at(i); }
    size_t size() const { return corners.size(); }
};


/** @brief Generate a canonical marker image ready for printing.
 *
 * @param img         output grayscale image (CV_8UC1)
 * @param dictionary  predefined dictionary the marker belongs to
 * @param id          marker identifier; must be a valid index in the chosen dictionary
 * @param bitSize  output size in pixels of each marker bit
 * @param externalBorder indicates whether to add a white border around the marker
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_detection.cpp generate_marker
 */
CV_EXPORTS_W void getFiducialMarkerImage(OutputArray img, cv::aruco2::DictionaryType dictionary, int id, int bitSize=20,bool externalBorder=true);


/** @brief Detect ArUco fiducial markers in an image using a single dictionary.
 *
 * @param image        input image (grayscale or BGR)
 * @param dictionary   dictionary to search; default is DICT_ARUCO_MIP_36h12
 * @param detectorParams  detection tuning parameters
 * @return             vector of detected FiducialMarker objects; empty if none found
 *
 * Performs the full detection pipeline: adaptive thresholding → contour tracing →
 * quadrilateral fitting → bit extraction → dictionary lookup → subpixel corner refinement
 * (lines fitted to the marker edges, with cornerSubPix as fallback).
 *
 * The implementation is based on the ArUco Library @cite Aruco2014 @cite romero2018speeded @cite GARRIDOJURADO2026102690.
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_detection.cpp detect_single
 */
CV_EXPORTS_W std::vector<cv::aruco2::FiducialMarker> detectFiducialMarkers(InputArray image, cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_ARUCO_MIP_36h12,
                                          const cv::aruco2::DetectionParameters &detectorParams = {});

/** @brief Detect ArUco fiducial markers in an image searching across multiple dictionaries in one pass.
 *
 * @param image        input image (grayscale or BGR)
 * @param dictionaries list of dictionaries to search simultaneously
 * @param detectorParams  detection tuning parameters
 * @return             vector of detected FiducialMarker objects; each carries the dictionary it was found in
 *
 * Each marker candidate is tested against all dictionaries in `dictionaries`.  Once identified in one
 * dictionary it is removed from the candidate pool, so the same region is never matched twice.
 *
 * The implementation is based on the ArUco Library @cite Aruco2014 @cite romero2018speeded @cite GARRIDOJURADO2026102690.
 *
 * @sa FiducialMarker::dictionary
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_detection.cpp multi_dict
 */
CV_EXPORTS_W std::vector<cv::aruco2::FiducialMarker> detectFiducialMarkers(InputArray image, const std::vector<cv::aruco2::DictionaryType> &dictionaries,
                                          const cv::aruco2::DetectionParameters &detectorParams = {});


/** @brief Draw detected fiducial markers onto an image.
 *
 * @param image        input/output image (1 or 3 channels); modified in place
 * @param markers      markers returned by detectFiducialMarkers()
 * @param borderColor  color used to draw the marker outline (default: green)
 *
 * For each marker the function draws:
 * - a quadrilateral outline in `borderColor`
 * - a filled circle on corner[0] in a contrasting color to indicate orientation
 * - the marker id as text at the marker centroid
 *
 * Useful for visualisation and debugging.
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_detection.cpp draw_markers
 */
CV_EXPORTS_W void drawFiducialMarkers(InputOutputArray image, const std::vector<cv::aruco2::FiducialMarker> &markers,
                                 Scalar borderColor = Scalar(0, 255, 0));


/** @brief Draw the XYZ coordinate frame of a pose estimate onto an image.
 *
 * Projects four points (origin + axis tips) with cv::projectPoints and draws three coloured
 * segments from the marker origin: X red, Y green, Z blue.
 *
 * @param image         input/output BGR image; modified in place
 * @param cameraMatrix  3×3 camera intrinsic matrix (from calibrateCamera)
 * @param distCoeffs    distortion coefficients (from calibrateCamera)
 * @param rvec          rotation vector (from solvePnP)
 * @param tvec          translation vector (from solvePnP)
 * @param length        axis length in the same unit as @p tvec (e.g. metres)
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_pose.cpp pose_single_marker
 */
CV_EXPORTS_W void drawAxis(InputOutputArray image, InputArray cameraMatrix, InputArray distCoeffs,
                      InputArray rvec, InputArray tvec, float length);


/** @brief Compute object and image points for a single fiducial marker to pass to solvePnP().
 *
 * @param marker     a detected fiducial marker
 * @param objPoints  output 4×1 array of the corresponding 3-D object points in marker
 *                   coordinates (CV_32FC3), with the marker centre at the origin and
 *                   half-unit side length (i.e. corners at ±0.5 in X and Y, Z=0)
 * @param imgPoints  output 4×1 array of the marker's corner pixel coordinates (CV_32FC2)
 *
 * @param markerSize  physical side length of the marker (e.g. metres); objPoints are scaled
 *                    by this value.  Default 1.f returns unit-size points.
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_pose.cpp pose_single_marker
 */
CV_EXPORTS_W void getSolvePnpPoints(const cv::aruco2::FiducialMarker &marker, OutputArray objPoints, OutputArray imgPoints, float markerSize = 1.f);


// Forward declarations so the friend declarations below refer to already exported
// functions (MSVC rejects dllexport on a friend declaration, error C2375).
struct FiducialGridBoard;
CV_EXPORTS FiducialGridBoard detectFiducialGridBoard(InputArray image, cv::Size gridSize, cv::aruco2::DictionaryType dictionary, InputArray ids);
CV_EXPORTS void getSolvePnpPoints(const cv::aruco2::FiducialGridBoard& board, OutputArray objPoints, OutputArray imgPoints, float markerSize);
CV_EXPORTS void drawFiducialGridBoard(InputOutputArray image, const cv::aruco2::FiducialGridBoard &board, Scalar color, bool drawMarkerIds);

/** @brief Result of detecting a grid board.
 *
 * Follows the ChArUco2 design @cite MunozSalinas2026ChArUco2 : every square carries an ArUco marker (standard markers on black
 * squares, inverted markers on white squares), yielding N×M markers on an N×M board and
 * (N+1)×(M+1) observable intersection corners including the board border.
 *
 * `markers` holds the detected ArUco markers (a subset of all board markers when the board is
 * partially occluded).  Use getSolvePnpPoints() to obtain the corresponding object and image
 * point arrays for solvePnP().
 *
 * @sa detectFiducialGridBoard, getSolvePnpPoints(const FiducialGridBoard&, OutputArray, OutputArray, float)
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_boards.cpp detect_board
 */
struct CV_EXPORTS_W_SIMPLE FiducialGridBoard {
    CV_WRAP FiducialGridBoard() {}
    CV_PROP_RW cv::Size gridSize;              ///< board dimensions: width × height in markers
    CV_PROP_RW cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_ARUCO_MIP_36h12; ///< dictionary used for all markers on the board
    CV_PROP_RW std::vector<cv::aruco2::FiducialMarker> markers;    ///< detected markers (subset of the full board)
    /** @brief Returns true if the board was not detected (no board marker found). */
    CV_WRAP bool empty() const { return markers.empty(); }
private:
    std::vector<std::pair<int,cv::Point2f>> detectedBoardCorners;
    friend FiducialGridBoard detectFiducialGridBoard(InputArray image, cv::Size gridSize, cv::aruco2::DictionaryType dictionary, InputArray ids);
    friend void getSolvePnpPoints(const cv::aruco2::FiducialGridBoard& board, OutputArray objPoints, OutputArray imgPoints, float markerSize);
    friend void drawFiducialGridBoard(InputOutputArray image, const cv::aruco2::FiducialGridBoard &board, Scalar color, bool drawMarkerIds);
};


/** @brief Generate a grid board image ready for printing.
 *
 * @param img          output grayscale image (CV_8UC1) containing the full board
 * @param boardSize    board layout as columns × rows (e.g. `cv::Size(4, 3)`)
 * @param dictionary   dictionary used for the markers
 * @param bitSize     size of each marker bit in pixels (default 25)
 * @param ids          optional custom marker id list in row-major order;
 *                     if empty, ids 0…(cols*rows−1) are used
 *
 * Markers are laid out in row-major order with no gap between them.
 * Pass the same `boardSize`, `dictionary`, and `ids` to detectFiducialGridBoard() for detection.
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_boards.cpp create_board
 */
CV_EXPORTS_W void getFiducialGridBoardImage(OutputArray img, Size boardSize, cv::aruco2::DictionaryType dictionary,
                                int bitSize = 25, InputArray ids = noArray());


/** @brief Detect a rectangular grid board of ArUco markers (ChArUco2 design @cite MunozSalinas2026ChArUco2).
 *
 * @param image        input image (grayscale or BGR)
 * @param gridSize     board layout as columns × rows (e.g. `cv::Size(4, 3)` for a 4×3 grid)
 * @param dictionary   dictionary used to print the board
 * @param ids          optional custom marker id list in row-major order;
 *                     if empty, ids 0…(cols*rows−1) are assumed
 * @return             the detected board. FiducialGridBoard::empty() is true when no board marker was found.
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_boards.cpp detect_board
 */
CV_EXPORTS_W cv::aruco2::FiducialGridBoard detectFiducialGridBoard(InputArray image, cv::Size gridSize, cv::aruco2::DictionaryType dictionary,
                                                                   InputArray ids = noArray());

/** @brief Draw detected board corners and optionally marker ids onto an image.
 *
 * @param image          input/output image (1 or 3 channels); modified in place
 * @param board          board returned by detectFiducialGridBoard()
 * @param color          color used to draw corner markers and text (default: green)
 * @param drawMarkerIds  if true, draws the id of each detected marker at its centroid
 *
 * For each detected board corner a filled circle is drawn together with its global corner id.
 * Useful for verifying that the board detection and corner assignment are correct.
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_boards.cpp draw_board
 */
CV_EXPORTS_W void drawFiducialGridBoard(InputOutputArray image, const cv::aruco2::FiducialGridBoard &board,
                               Scalar color = Scalar(0, 255, 0),bool drawMarkerIds=false);


/** @brief Compute object and image points for a detected board to pass to pose estimation.
 *
 * @param board      a detected board returned by detectFiducialGridBoard()
 * @param objPoints  output array of corresponding 3-D object points in board coordinates (CV_32FC3).
 *                   The board origin is at the top-left marker corner; X points right, Y points
 *                   down, Z=0.
 * @param imgPoints  output array of marker corner image coordinates for all detected markers (CV_32FC2)
 * @param markerSize  physical side length of one marker (e.g. metres); objPoints are scaled
 *                    by this value.  Default 1.f returns unit-size points.
 *
 * Only detected markers are included, so `imgPoints` and `objPoints` are always the same length
 * even when the board is partially occluded.
 *
 * @sa getSolvePnpPoints(const FiducialMarker&, OutputArray, OutputArray, float)
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_pose.cpp pose_board
 */
CV_EXPORTS_W void getSolvePnpPoints(const cv::aruco2::FiducialGridBoard &board, OutputArray objPoints, OutputArray imgPoints, float markerSize = 1.f);

// Forward declarations so the friend declarations below refer to already exported
// functions (MSVC rejects dllexport on a friend declaration, error C2375).
struct Diamond;
CV_EXPORTS std::vector<cv::aruco2::Diamond> detectDiamonds(InputArray image, cv::aruco2::DictionaryType dictionary);
CV_EXPORTS void getSolvePnpPoints(const cv::aruco2::Diamond& diamond, OutputArray objPoints, OutputArray imgPoints, float markerSize);
CV_EXPORTS void drawDiamonds(InputOutputArray image, const std::vector<cv::aruco2::Diamond> &diamonds, Scalar color, bool drawMarkerIds);

/** @brief A detected ChArUco2-style diamond marker.
 *
 * A diamond is a 2×2 block of ArUco markers (standard on black squares, inverted on white) following the ChArUco2 design @cite MunozSalinas2026ChArUco2.
 *
 * Its identity is the combination of the four constituent marker ids, accessible via `id`
 * (as a `Vec4i` convenience field) or individually through each `markers[i].id`.
 *
 * @sa detectDiamonds, getSolvePnpPoints(const Diamond&, OutputArray, OutputArray, float)
 */
struct CV_EXPORTS_W_SIMPLE Diamond {
    CV_WRAP Diamond() {}
    CV_PROP_RW cv::Vec4i id;                   ///< ids of the 4 constituent markers, row by row: top-left, top-right, bottom-left, bottom-right
    CV_PROP_RW cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_ARUCO_MIP_36h12; ///< dictionary used for the 4 markers
    CV_PROP_RW std::vector<cv::aruco2::FiducialMarker> markers;    ///< the 4 detected markers forming the diamond, in the same order as `id`
private:
    std::vector<cv::Point2f> corners;
    friend std::vector<cv::aruco2::Diamond> detectDiamonds(InputArray image, cv::aruco2::DictionaryType dictionary);
    friend void getSolvePnpPoints(const cv::aruco2::Diamond& diamond, OutputArray objPoints, OutputArray imgPoints, float markerSize);
    friend void drawDiamonds(InputOutputArray image, const std::vector<cv::aruco2::Diamond> &diamonds, Scalar color, bool drawMarkerIds);
};

/** @brief Generate a ChArUco2-style diamond image ready for printing.
 *
 * A diamond is a 2×2 block of ArUco markers following the ChArUco2 design: standard markers
 * on black squares and inverted markers on white squares @cite MunozSalinas2026ChArUco2.  The four marker ids are arranged
 * row by row (top-left, top-right, bottom-left, bottom-right), matching the `Diamond::id` field returned by
 * detectDiamonds().
 *
 * @param img           output grayscale image (CV_8UC1)
 * @param dictionary    predefined dictionary for all four markers
 * @param ids           ids of the 4 constituent markers, row by row from the top-left
 * @param bitSize      size of each marker bit in pixels (default 20)
 *
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_diamonds.cpp create_diamond
 *
 * Pass the same `dictionary` and `ids` to detectDiamonds() for detection.
 */
CV_EXPORTS_W void getDiamondImage(OutputArray img,const cv::aruco2::DictionaryType &dictionary, const cv::Vec4i &ids,
                                  int bitSize=20);

/** @brief Detect ChArUco2-style diamond markers in an image.
 *
 * A diamond is a 2×2 block of ArUco markers (standard on black squares, inverted on white) @cite MunozSalinas2026ChArUco2.
 * Each detected Diamond carries the 4 constituent FiducialMarker objects and their combined id as a
 * `Vec4i` for convenient access.
 *
 * @param image        input image (grayscale or BGR)
 * @param dictionary   dictionary used to print the diamond markers
 * @return             vector of detected Diamond objects; empty if none found
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_diamonds.cpp detect_diamonds
 */
CV_EXPORTS_W std::vector<cv::aruco2::Diamond> detectDiamonds(InputArray image, cv::aruco2::DictionaryType dictionary);

/** @brief Draw detected diamond outlines and optionally constituent marker ids onto an image.
 *
 * @param image          input/output image (1 or 3 channels); modified in place
 * @param diamonds       diamonds returned by detectDiamonds()
 * @param color          color used to draw the diamond outline and corner squares (default: green)
 * @param drawMarkerIds  if true, draws the id of each constituent marker at its centroid
 *
 * For each diamond the function draws:
 * - a quadrilateral outline connecting the 4 outer corners
 * - a small filled square at each of the 9 grid corners
 * - the Vec4i diamond id as text at the diamond centroid
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_diamonds.cpp draw_diamonds
 */
CV_EXPORTS_W void drawDiamonds(InputOutputArray image, const std::vector<cv::aruco2::Diamond> &diamonds,
                               Scalar color = Scalar(0, 255, 0),bool drawMarkerIds=false);


/** @brief Compute object and image points for a detected diamond to pass to solvePnP().
 *
 * Returns all 9 points of the diamond's 3×3 corner grid: the 4 outer corners, the 4
 * edge mid-corners, and the central intersection point.
 *
 * @param diamond    a detected diamond returned by detectDiamonds()
 * @param objPoints  output 9×1 array of corresponding 3-D object points in diamond coordinates
 *                   (CV_32FC3).  The origin is at the central corner of the diamond; X points
 *                   right, Y points up, Z=0, as for a single marker and as in the cv::aruco diamond
 *                   pose estimation.  Adjacent grid points are spaced markerSize apart.
 * @param imgPoints  output 9×1 array of image coordinates of the diamond's 3×3 corner grid (CV_32FC2)
 * @param markerSize  physical side length of one marker (e.g. metres); objPoints are scaled
 *                    by this value.  Default 1.f returns unit-size points.
 *
 * @sa getSolvePnpPoints(const FiducialMarker&, OutputArray, OutputArray, float),
 *     getSolvePnpPoints(const FiducialGridBoard&, OutputArray, OutputArray, float)
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_diamonds.cpp pose_diamond
 */
CV_EXPORTS_W void getSolvePnpPoints(const cv::aruco2::Diamond &diamond, OutputArray objPoints, OutputArray imgPoints, float markerSize = 1.f);


/** @brief Fractal marker type — selects the nested-marker configuration.
 *
 * Each variant is a 6×6-bit design with a different number of nesting levels:
 * - FRACTAL_2L_6: 2 levels (outer + 1 inner marker)
 * - FRACTAL_3L_6: 3 levels
 * - FRACTAL_4L_6: 4 levels
 * - FRACTAL_5L_6: 5 levels — most corners, most robust pose estimation
 *
 * More levels give more visible corners (and therefore better pose accuracy), but the
 * inner markers become smaller and harder to detect at long range.
 */
enum FractalType {
    FRACTAL_2L_6=0,
    FRACTAL_3L_6,
    FRACTAL_4L_6,
    FRACTAL_5L_6
};

// Forward declarations so the friend declarations below refer to already exported
// functions (MSVC rejects dllexport on a friend declaration, error C2375).
struct FractalMarker;
CV_EXPORTS std::vector<cv::aruco2::FractalMarker> detectFractals(InputArray image, cv::aruco2::FractalType ftype);
CV_EXPORTS void getSolvePnpPoints(const cv::aruco2::FractalMarker &fractal, OutputArray objPoints, OutputArray imgPoints, float markerSize);
CV_EXPORTS void drawFractals(InputOutputArray image, const std::vector<cv::aruco2::FractalMarker> &fractals, Scalar color, bool drawAllImagePoints);

/** @brief A detected fractal marker.
 *
 * Fractal markers @cite romero2019fractal are nested ArUco-like markers: an outer 6×6 marker contains one or more
 * smaller markers at increasing scales.  The nesting provides many more image-to-3D
 * correspondences than a plain marker, improving pose accuracy and partial-occlusion
 * robustness.
 *
 * 3-D coordinates use a normalised frame where the outer marker spans [-1, +1] on both
 * axes (total extent = 2 units).  Pass @p markerSize to getSolvePnpPoints() to scale to
 * physical units.
 */
struct CV_EXPORTS_W_SIMPLE FractalMarker {
    CV_WRAP FractalMarker() {}
    CV_PROP_RW std::vector<cv::Point2f> corners; ///< 4 outer corners, clockwise from top-left
    CV_PROP_RW cv::aruco2::FractalType type = cv::aruco2::FRACTAL_2L_6; ///< fractal configuration used for detection
    CV_PROP_RW int id = -1;                      ///< id of the outer (external) marker
    CV_WRAP Point2f getCorner(int i) const { return corners.at(i); }
private:
    std::vector<cv::Point2f> imgPoints; ///< all 2-D correspondences (set by detectFractals)
    std::vector<cv::Point3f> objPoints; ///< matching 3-D model points in normalised space
    friend std::vector<cv::aruco2::FractalMarker> detectFractals(InputArray image, cv::aruco2::FractalType ftype);
    friend void getSolvePnpPoints(const cv::aruco2::FractalMarker &fractal, OutputArray objPoints, OutputArray imgPoints, float markerSize);
    friend void drawFractals(InputOutputArray image, const std::vector<cv::aruco2::FractalMarker> &fractals, Scalar color, bool drawAllImagePoints);
};

/** @brief Render a fractal marker to a grayscale image.
 *
 * Generates a white-background image containing the full nested marker pattern.
 * @p bitSize sets the pixel size of one bit of the innermost (smallest) marker; the outer
 * markers are scaled up accordingly. The output image is square and includes a white
 * border one outer-marker bit wide around the outermost marker.
 *
 * @param img      output CV_8UC1 image
 * @param ftype    fractal configuration (FRACTAL_2L_6 … FRACTAL_5L_6)
 * @param id       id of the fractal marker (default 0). Reserved for fractal marker dictionaries;
 *                 each current configuration defines a single marker, so the value is not used yet.
 * @param bitSize  side length in pixels of one bit of the innermost marker (default 20); must be > 0
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_fractals.cpp create_fractal
 */
CV_EXPORTS_W void getFractalMarkerImage(OutputArray img, cv::aruco2::FractalType ftype, int id = 0, int bitSize = 20);

/** @brief Detect fractal markers in an image.
 *
 * Returns one FractalMarker per detected instance.  Each result carries the 4 outer
 * corners and, when only one marker is present in the scene, all inner-corner
 * correspondences needed for full pose estimation.
 *
 * @param image  input image (BGR or grayscale)
 * @param ftype  fractal configuration to search for
 * @return vector of detected fractal markers; empty if none found
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_fractals.cpp detect_fractals
 */
CV_EXPORTS_W std::vector<cv::aruco2::FractalMarker> detectFractals(InputArray image, cv::aruco2::FractalType ftype);

/** @brief Draw detected fractal markers on an image @cite romero2019fractal.
 *
 * Draws a coloured quadrilateral around each marker, a red dot on @p corners[0] to
 * indicate orientation, and the marker id at the centroid.
 *
 * @param image            input/output BGR or grayscale image
 * @param fractals         vector returned by detectFractals()
 * @param color            border and label colour (default green)
 * @param drawAllImagePoints  if true, draw a small circle at every matched image point
 *                         stored inside each FractalMarker (default true)
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_fractals.cpp draw_fractals
 */
CV_EXPORTS_W void drawFractals(InputOutputArray image, const std::vector<cv::aruco2::FractalMarker> &fractals,
                                  Scalar color = Scalar(0, 255, 0), bool drawAllImagePoints = true);

/** @brief Extract solvePnP inputs for a detected fractal marker.
 *
 * Copies the image-to-3D correspondences stored inside @p fractal into flat output
 * arrays ready for cv::solvePnP().  When only one marker was present in the scene,
 * @p imgPoints and @p objPoints contain all visible corners (outer and inner); otherwise
 * only the 4 outer corners are returned.
 *
 * 3-D coordinates are in normalised space where the outer marker spans [-1, +1] on both
 * axes.  @p markerSize scales them to physical units (e.g. metres).
 *
 * When the marker is partially occluded or cut by the image border, a few inner
 * correspondences next to the occlusion boundary may be wrong; cv::solvePnPRansac is
 * recommended in that case.
 *
 * @param fractal     a detected fractal marker returned by detectFractals()
 * @param objPoints   output N×1 array of 3-D object points (CV_32FC3)
 * @param imgPoints   output N×1 array of 2-D image points (CV_32FC2)
 * @param markerSize  physical side length of the outer marker; objPoints are scaled by
 *                    @p markerSize / 2.  Default 1.f returns normalised-space points.
 *
 * @sa getSolvePnpPoints(const FiducialMarker&, OutputArray, OutputArray, float),
 *     getSolvePnpPoints(const FiducialGridBoard&, OutputArray, OutputArray, float),
 *     getSolvePnpPoints(const Diamond&, OutputArray, OutputArray, float)
 * @snippet samples/cpp/tutorial_code/objdetect/aruco2/aruco2_pose.cpp pose_fractal
 */
CV_EXPORTS_W void getSolvePnpPoints(const cv::aruco2::FractalMarker &fractal, OutputArray objPoints,
                               OutputArray imgPoints, float markerSize = 1.f);

/** @brief Render a RArUco marker @cite MunozSalinas2026RArUco to a grayscale image.
 *
 * @param img     output CV_8UC1 image
 * @param dictionary dictionary the marker belongs to (default DICT_APRILTAG_16h5)
 * @param id      id of marker
 * @param depth   recursion level
 * @param bitSize side length of one bit cell in pixels
 * @param innerBorders how many bits separates the inner marker from the border
 * @param externalBorder if enabled, draws the white border surrounding the most external marker
 */
CV_EXPORTS_W void getRArucoMarkerImage(OutputArray img, cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_APRILTAG_16h5, int id = 0, int depth = 2, int bitSize = 5, int innerBorders = 2, bool externalBorder = true);

/** @brief Detect RArUco fiducial markers @cite MunozSalinas2026RArUco in an image.
 *
 * @param image        input image (grayscale or BGR)
 * @param dictionary   dictionary to search; default is DICT_APRILTAG_16h5
 * @param detectorParams  detection tuning parameters
 * @return             vector of detected markers; empty if none found
 */
CV_EXPORTS_W std::vector<cv::aruco2::FiducialMarker> detectRArucoMarkers(InputArray image, cv::aruco2::DictionaryType dictionary = cv::aruco2::DICT_APRILTAG_16h5,
                                                                           const cv::aruco2::DetectionParameters &detectorParams = {});

//! @}

} // namespace aruco2
} // namespace cv

#endif // OPENCV_OBJDETECT_ARUCO2_HPP
