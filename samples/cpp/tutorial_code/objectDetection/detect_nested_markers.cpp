#include <opencv2/geometry.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "aruco_samples_utility.hpp"

namespace {
// Nested marker pairs. This is sample code, not library API: pair k is one printed marker that
// shows an outer marker (id 2k) hosting a smaller inner marker (id 2k + 1). The inner marker is
// rotated 45 degrees and centered on the corner shared by the 4 cells of the outer marker's only
// white 2x2 cell block. The Python sample has the same helpers and prints the same markers.

// Separation distance between entry a and the rotations of entry b from firstRotation (1
// compares an entry with itself): the minimum number of cells whose expected ratios differ by
// more than 2 * DEFAULT_VALID_BIT_ID_THRESHOLD, so that no observation can match both entries.
// a and b are dictionary rows from cv::aruco::Dictionary::getRatioListFromCellRatios().
int separationDistance(const cv::Mat& a, const cv::Mat& b, int firstRotation = 0) {
    const int separatingPercent = (int)(200 * cv::aruco::DEFAULT_VALID_BIT_ID_THRESHOLD);
    const int totalCells = a.cols;
    const uchar* cellsA = a.ptr();
    int minDist = totalCells + 1;
    for(int r = firstRotation; r < 4; r++) {
        const uchar* cellsB = b.ptr() + r * totalCells;
        int count = 0;
        for(int i = 0; i < totalCells; i++)
            if(std::abs((int)cellsA[i] - (int)cellsB[i]) > separatingPercent) count++;
        minDist = std::min(minDist, count);
    }
    return minDist;
}

cv::Mat generateRandomMarker(int markerSize, cv::RNG& rng) {
    cv::Mat marker(markerSize, markerSize, CV_8UC1);
    for(int i = 0; i < markerSize; i++)
        for(int j = 0; j < markerSize; j++)
            marker.at<uchar>(i, j) = (uchar)rng.uniform(0, 2);
    return marker;
}

// True when the binary marker has exactly one uniform 2x2 cell block and it is white
bool findSingleWhiteBlock(const cv::Mat& bits, cv::Point& block) {
    int count = 0;
    bool white = false;
    for(int y = 0; y + 1 < bits.rows; y++) {
        for(int x = 0; x + 1 < bits.cols; x++) {
            const uchar v = bits.at<uchar>(y, x);
            if(bits.at<uchar>(y, x + 1) == v && bits.at<uchar>(y + 1, x) == v &&
               bits.at<uchar>(y + 1, x + 1) == v) {
                count++;
                block = cv::Point(x, y);
                white = v != 0;
            }
        }
    }
    return count == 1 && white;
}

// Expected cell ratios in percent of an outer marker hosting its rotated inner marker. The 4 host
// cells are rasterized with integer arithmetic only, so the ratios are the same on every platform.
cv::Mat nestedCellRatios(const cv::Mat& outerBits, const cv::Mat& innerBits, cv::Point block,
                         float innerHalfDiagonal) {
    const int K = 120;                                  // rasterization pixels per cell
    const int R2 = 2 * cvRound(innerHalfDiagonal * K);  // doubled half diagonal in pixels
    const int innerTotal = innerBits.rows + 2;          // inner marker plus its 1 cell border

    cv::Mat ratios;
    outerBits.convertTo(ratios, CV_8U, 100.0);

    int white[2][2] = {{0, 0}, {0, 0}};
    for(int y = 0; y < 2 * K; y++) {
        for(int x = 0; x < 2 * K; x++) {
            // doubled pixel center coordinates relative to the block center
            const int du = 2 * (x - K) + 1;
            const int dv = 2 * (y - K) + 1;
            bool isWhite = true;
            if(std::abs(du) + std::abs(dv) <= R2) {
                // rotate 45 degrees into the inner marker frame; the sqrt(2) factors cancel
                const int col = std::min(innerTotal * (du - dv + R2) / (2 * R2), innerTotal - 1);
                const int row = std::min(innerTotal * (du + dv + R2) / (2 * R2), innerTotal - 1);
                const bool border = row == 0 || col == 0 || row == innerTotal - 1 || col == innerTotal - 1;
                isWhite = !border && innerBits.at<uchar>(row - 1, col - 1) != 0;
            }
            if(isWhite) white[y / K][x / K]++;
        }
    }
    for(int cy = 0; cy < 2; cy++)
        for(int cx = 0; cx < 2; cx++)
            ratios.at<uchar>(block.y + cy, block.x + cx) = (uchar)((200 * white[cy][cx] + K * K) / (2 * K * K));
    return ratios;
}

/** @brief Generate a dictionary of nested marker pairs, ids 2k (outer) and 2k + 1 (inner)
 *
 * @param nPairs number of pairs
 * @param markerSize number of cells per dimension of both markers, at least 3
 * @param minDistance minimum separation distance between any two entries and between an entry
 * and its own rotations
 * @param innerHalfDiagonal half diagonal of the inner marker in outer cell units, in [0.2, sqrt(0.5)]:
 * the inner marker covers a triangle of area innerHalfDiagonal^2 / 2 in each host cell
 * @param randomSeed seed of the random number generator, the result is the same for the same seed
 *
 * Each pattern keeps at least 4 cells of each color, so a uniformly bright or dark square differs
 * from every entry in at least 4 cells.
 */
cv::aruco::Dictionary generateNestedDictionary(int nPairs, int markerSize, int minDistance = 3,
                                               float innerHalfDiagonal = 0.7f, int randomSeed = 0) {
    CV_Assert(nPairs > 0 && markerSize >= 3 && minDistance >= 1);
    CV_Assert(innerHalfDiagonal >= 0.2f && innerHalfDiagonal * innerHalfDiagonal <= 0.5f + FLT_EPSILON);

    cv::RNG rng((uint64_t)randomSeed);
    const int totalCells = markerSize * markerSize;
    const int minColorCells = 4;
    const int maxAttempts = 2000000;

    cv::Mat bytesList(0, totalCells, CV_8UC4);
    std::vector<cv::Mat> accepted;  // ratio list of every accepted entry, host cells as 50 percent
    int attempts = 0;
    while(bytesList.rows < 2 * nPairs) {
        if(++attempts > maxAttempts)
            CV_Error(cv::Error::StsError, "cannot generate the requested number of pairs, "
                                          "reduce nPairs or minDistance");

        cv::Mat outer = generateRandomMarker(markerSize, rng);
        cv::Point block;
        if(!findSingleWhiteBlock(outer, block)) continue;
        int whiteCells = cv::countNonZero(outer);
        if(std::min(whiteCells, totalCells - whiteCells) < minColorCells) continue;

        // search on a proxy where the 4 host cells are 50 percent: any exact host ratio separates
        // at least as well, so the distances on the proxy are a lower bound of the exact ones
        cv::Mat outerProxy;
        outer.convertTo(outerProxy, CV_8U, 100.0);
        outerProxy(cv::Rect(block.x, block.y, 2, 2)).setTo(50);
        cv::Mat outerProxyList = cv::aruco::Dictionary::getRatioListFromCellRatios(outerProxy);
        if(separationDistance(outerProxyList, outerProxyList, 1) < minDistance) continue;

        cv::Mat inner = generateRandomMarker(markerSize, rng);
        whiteCells = cv::countNonZero(inner);
        if(std::min(whiteCells, totalCells - whiteCells) < minColorCells) continue;
        cv::Mat innerRatios;
        inner.convertTo(innerRatios, CV_8U, 100.0);
        cv::Mat innerList = cv::aruco::Dictionary::getRatioListFromCellRatios(innerRatios);
        if(separationDistance(innerList, innerList, 1) < minDistance) continue;
        if(separationDistance(outerProxyList, innerList) < minDistance) continue;

        bool farEnough = true;
        for(size_t i = 0; farEnough && i < accepted.size(); i++)
            farEnough = separationDistance(outerProxyList, accepted[i]) >= minDistance &&
                        separationDistance(innerList, accepted[i]) >= minDistance;
        if(!farEnough) continue;

        bytesList.push_back(cv::aruco::Dictionary::getRatioListFromCellRatios(
            nestedCellRatios(outer, inner, block, innerHalfDiagonal)));
        bytesList.push_back(innerList);
        accepted.push_back(outerProxyList);
        accepted.push_back(innerList);
    }
    return cv::aruco::Dictionary(bytesList, markerSize, (minDistance - 1) / 2,
                                 cv::aruco::DICT_ENCODING_CELL_RATIO);
}

// Expected cell ratios in percent of a dictionary entry
cv::Mat getCellRatios(const cv::aruco::Dictionary& dictionary, int id) {
    cv::Mat ratios;
    dictionary.getMarkerBits(id).convertTo(ratios, CV_8U, 100.0);
    return ratios;
}

// Top left cell of the host block of an outer entry: its only 2x2 group of non binary cells
cv::Point findHostBlock(const cv::Mat& ratios) {
    cv::Point cells[4];
    int count = 0;
    for(int y = 0; y < ratios.rows; y++)
        for(int x = 0; x < ratios.cols; x++) {
            const uchar v = ratios.at<uchar>(y, x);
            if(v != 0 && v != 100) {
                if(count < 4) cells[count] = cv::Point(x, y);
                count++;
            }
        }
    // row major order: the block is (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)
    if(count != 4 || cells[1] != cells[0] + cv::Point(1, 0) ||
       cells[2] != cells[0] + cv::Point(0, 1) || cells[3] != cells[0] + cv::Point(1, 1))
        CV_Error(cv::Error::StsBadArg, "the dictionary entry is not the outer marker of a nested pair");
    return cells[0];
}

// First pixel of a cell: pixel p belongs to cell floor(p * totalCells / sidePixels), the
// mapping of cv::aruco::Dictionary::getCellRatiosFromImage()
int cellPixelBoundary(int cell, int sidePixels, int totalCells) {
    return (int)(((int64_t)cell * sidePixels + totalCells - 1) / totalCells);
}

/** @brief Generate the printable image of a nested marker pair
 *
 * @param dictionary dictionary of nested marker pairs, see generateNestedDictionary()
 * @param outerId even id of the outer marker; the inner marker id is outerId + 1
 * @param sidePixels size of the output image in pixels, e.g. at least 60 pixels per outer cell
 * @param img output image with the outer marker hosting its rotated inner marker
 * @param borderBits width of the outer marker border in cells. The inner marker always has a one
 * cell border, so keep 1 to detect both markers with one detector.
 * @param innerHalfDiagonal the value given to generateNestedDictionary()
 */
void generateImageMarkerNested(const cv::aruco::Dictionary& dictionary, int outerId, int sidePixels,
                               cv::OutputArray img, int borderBits = 1, float innerHalfDiagonal = 0.7f) {
    CV_Assert(dictionary.dictEncoding == cv::aruco::DICT_ENCODING_CELL_RATIO);
    CV_Assert(outerId >= 0 && outerId % 2 == 0 && outerId + 1 < dictionary.bytesList.rows);
    CV_Assert(borderBits > 0);
    CV_Assert(innerHalfDiagonal >= 0.2f && innerHalfDiagonal * innerHalfDiagonal <= 0.5f + FLT_EPSILON);

    const int markerSize = dictionary.markerSize;
    CV_Assert(markerSize > 0 && (int64_t)markerSize + 2 * (int64_t)borderBits <= sidePixels);
    const int totalCells = markerSize + 2 * borderBits;

    const cv::Mat outerRatios = getCellRatios(dictionary, outerId);
    const cv::Mat innerRatios = getCellRatios(dictionary, outerId + 1);
    const cv::Point block = findHostBlock(outerRatios);
    const bool hostWhite = outerRatios.at<uchar>(block.y, block.x) >= 50;

    const double cellPixels = sidePixels / (double)totalCells;
    const double centerX = (borderBits + block.x + 1) * cellPixels;
    const double centerY = (borderBits + block.y + 1) * cellPixels;
    const double halfDiag = innerHalfDiagonal * cellPixels;
    const int innerTotal = markerSize + 2;  // inner marker plus its 1 cell border

    img.create(sidePixels, sidePixels, CV_8UC1);
    cv::Mat image = img.getMat();
    image.setTo(0);
    for(int y = 0; y < markerSize; y++) {
        const int y0 = cellPixelBoundary(borderBits + y, sidePixels, totalCells);
        const int y1 = cellPixelBoundary(borderBits + y + 1, sidePixels, totalCells);
        for(int x = 0; x < markerSize; x++) {
            if(outerRatios.at<uchar>(y, x) < 50) continue;
            const int x0 = cellPixelBoundary(borderBits + x, sidePixels, totalCells);
            const int x1 = cellPixelBoundary(borderBits + x + 1, sidePixels, totalCells);
            image(cv::Rect(x0, y0, x1 - x0, y1 - y0)).setTo(255);
        }
    }

    // only the pixels in the bounding box of the inner marker need the rotated coordinates
    const int startX = std::max(0, (int)(centerX - halfDiag));
    const int endX = std::min(sidePixels, (int)(centerX + halfDiag) + 1);
    const int startY = std::max(0, (int)(centerY - halfDiag));
    const int endY = std::min(sidePixels, (int)(centerY + halfDiag) + 1);
    for(int y = startY; y < endY; y++) {
        uchar* imageRow = image.ptr<uchar>(y);
        for(int x = startX; x < endX; x++) {
            const double u = x + 0.5 - centerX;
            const double v = y + 0.5 - centerY;
            if(std::abs(u) + std::abs(v) <= halfDiag) {
                // rotate 45 degrees into the inner marker frame; the sqrt(2) factors cancel
                const int col = std::min((int)(innerTotal * (u - v + halfDiag) / (2 * halfDiag)), innerTotal - 1);
                const int row = std::min((int)(innerTotal * (u + v + halfDiag) / (2 * halfDiag)), innerTotal - 1);
                const bool border = row == 0 || col == 0 || row == innerTotal - 1 || col == innerTotal - 1;
                bool isWhite = !border && innerRatios.at<uchar>(row - 1, col - 1) >= 50;
                if(!hostWhite) isWhite = !isWhite;
                imageRow[x] = isWhite ? 255 : 0;
            }
        }
    }
}

/** @brief Corners of both markers of a nested pair, for building a cv::aruco::Board
 *
 * @param dictionary dictionary of nested marker pairs, see generateNestedDictionary()
 * @param outerId even id of the outer marker
 * @param outerSideLength printed side length of the outer marker, including its border
 * @param outerCorners 4x3 CV_32F, corners of the outer marker (id outerId)
 * @param innerCorners 4x3 CV_32F, corners of the inner marker (id outerId + 1)
 * @param borderBits width of the outer marker border in cells, as printed
 * @param innerHalfDiagonal the value used to print the pair
 *
 * Both are in one frame: origin at the outer marker top left corner, x right, y down, z = 0, in
 * the corner order of the detector.
 */
void getNestedMarkerObjectPoints(const cv::aruco::Dictionary& dictionary, int outerId,
                                 float outerSideLength, cv::OutputArray outerCorners,
                                 cv::OutputArray innerCorners, int borderBits = 1,
                                 float innerHalfDiagonal = 0.7f) {
    CV_Assert(dictionary.dictEncoding == cv::aruco::DICT_ENCODING_CELL_RATIO);
    CV_Assert(outerId >= 0 && outerId % 2 == 0 && outerId + 1 < dictionary.bytesList.rows);
    CV_Assert(outerSideLength > 0.f && borderBits > 0);
    CV_Assert(innerHalfDiagonal >= 0.2f && innerHalfDiagonal * innerHalfDiagonal <= 0.5f + FLT_EPSILON);

    const cv::Point block = findHostBlock(getCellRatios(dictionary, outerId));

    const float side = outerSideLength;
    cv::Mat(cv::Matx43f(0.f, 0.f, 0.f,
                        side, 0.f, 0.f,
                        side, side, 0.f,
                        0.f, side, 0.f)).copyTo(outerCorners);

    // the inner marker is centered on the corner shared by the 4 host cells; its corners are the
    // left, top, right and bottom vertices of the rotated square
    const float cell = side / (float)(dictionary.markerSize + 2 * borderBits);
    const float cx = (borderBits + block.x + 1) * cell;
    const float cy = (borderBits + block.y + 1) * cell;
    const float r = innerHalfDiagonal * cell;
    cv::Mat(cv::Matx43f(cx - r, cy, 0.f,
                        cx, cy - r, 0.f,
                        cx + r, cy, 0.f,
                        cx, cy + r, 0.f)).copyTo(innerCorners);
}

const char* about = "Nested ArUco marker tutorial";
const char* keys =
        "{help h usage ? |        | print this message }"
        "{mode           | create | mode: create, detect, pose }"
        "{c              |        | camera intrinsic parameters file for pose mode }";

void createNestedMarker() {
    //! [nested_marker_create_cpp]
    cv::aruco::Dictionary dictionary = generateNestedDictionary(10, 4, 3);  // 10 pairs of 4x4 markers
    cv::Mat marker;
    generateImageMarkerNested(dictionary, 0, 1200, marker);  // outer id 0, inner id 1
    cv::imwrite("pair_0.png", marker);
    //! [nested_marker_create_cpp]
}

void detectNestedMarkers(cv::VideoCapture& cap) {
    cv::aruco::Dictionary dictionary = generateNestedDictionary(10, 4, 3);
    //! [nested_marker_detect_cpp]
    cv::aruco::DetectorParameters params;
    params.detectNestedMarkers = true;
    cv::aruco::ArucoDetector detector(dictionary, params);

    cv::Mat frame;
    while(cap.read(frame)) {
        std::vector<std::vector<cv::Point2f>> corners;
        std::vector<int> ids;
        detector.detectMarkers(frame, corners, ids);
        cv::aruco::drawDetectedMarkers(frame, corners, ids);
        cv::imshow("nested markers", frame);
        if(cv::waitKey(1) == 27) break;
    }
    //! [nested_marker_detect_cpp]
}

void estimateNestedMarkerPose(cv::VideoCapture& cap, const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs) {
    cv::aruco::Dictionary dictionary = generateNestedDictionary(10, 4, 3);
    cv::aruco::DetectorParameters params;
    params.detectNestedMarkers = true;
    cv::aruco::ArucoDetector detector(dictionary, params);
    //! [nested_marker_pose_cpp]
    float sideLength = 0.20f;  // printed outer side in meters
    cv::Mat outerPts, innerPts;
    getNestedMarkerObjectPoints(dictionary, 0, sideLength, outerPts, innerPts);
    cv::aruco::Board board(std::vector<cv::Mat>{outerPts, innerPts}, dictionary, std::vector<int>{0, 1});

    cv::Mat frame;
    while(cap.read(frame)) {
        std::vector<std::vector<cv::Point2f>> corners;
        std::vector<int> ids;
        detector.detectMarkers(frame, corners, ids);
        cv::aruco::drawDetectedMarkers(frame, corners, ids);
        if(!ids.empty()) {
            cv::Mat objPoints, imgPoints, rvec, tvec;
            board.matchImagePoints(corners, ids, objPoints, imgPoints);
            if(!objPoints.empty() && cv::solvePnP(objPoints, imgPoints, cameraMatrix, distCoeffs, rvec, tvec))
                cv::drawFrameAxes(frame, cameraMatrix, distCoeffs, rvec, tvec, sideLength * 0.5f);
        }
        cv::imshow("nested marker pose", frame);
        if(cv::waitKey(1) == 27) break;
    }
    //! [nested_marker_pose_cpp]
}
} // namespace

int main(int argc, char* argv[]) {
    cv::CommandLineParser parser(argc, argv, keys);
    parser.about(about);
    if(parser.has("help")) {
        parser.printMessage();
        return 0;
    }
    const std::string mode = parser.get<std::string>("mode");
    if(mode == "create") {
        createNestedMarker();
        return 0;
    }
    if(mode != "detect" && mode != "pose") {
        std::cerr << "unknown mode: " << mode << std::endl;
        return 1;
    }

    cv::Mat cameraMatrix, distCoeffs;
    if(mode == "pose" && (!parser.has("c") ||
                          !readCameraParameters(parser.get<std::string>("c"), cameraMatrix, distCoeffs) ||
                          cameraMatrix.empty())) {
        std::cerr << "pose mode requires -c=<camera parameters file>" << std::endl;
        return 1;
    }
    cv::VideoCapture cap(0);
    if(!cap.isOpened()) {
        std::cerr << "could not open camera 0" << std::endl;
        return 1;
    }
    if(mode == "detect")
        detectNestedMarkers(cap);
    else
        estimateNestedMarkerPose(cap, cameraMatrix, distCoeffs);
    return 0;
}
