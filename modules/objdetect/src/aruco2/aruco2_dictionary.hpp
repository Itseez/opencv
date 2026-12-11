// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#pragma once

// Private header: internal dictionary representation used by the aruco2 implementation.

#include <opencv2/core.hpp>
#include "opencv2/objdetect/aruco2.hpp"
#include <unordered_map>
namespace cv {
namespace aruco2 {

/** @brief Dictionary is a set of unique markers of the same size
  *
  * `bytesList` is a 2-dimensional Mat of type CV_8UC4 that contains the marker codewords, where:
  * - bytesList.rows is the dictionary size
  * - each marker is encoded using `nbytes = ceil(markerSize*markerSize/8.)` bytes
  * - each row contains all 4 rotations of the marker, so its length is `4*nbytes`
  * - the byte order in the bytesList[i] row:
  * `//bytes without rotation/bytes with rotation 1/bytes with rotation 2/bytes with rotation 3//`
  * So `bytesList.ptr(i)[k*nbytes + j]` is the j-th byte of i-th marker, in its k-th rotation.
  */
class Dictionary {
public:
    Mat bytesList;         ///< marker code information. See class description for more details
    int markerSize;        ///< number of bits per dimension
    int maxCorrectionBits; ///< maximum number of bits that can be corrected
    std::unordered_map<uint64_t, std::pair<int, int>> bits_id; ///< all marker codes and their associated (id, rotation)

    Dictionary();

    /** @brief Basic dictionary constructor
     *
     * @param bytesList bits for all markers in the dictionary, see memory layout in the class description
     * @param _markerSize marker size in bits
     * @param maxcorr maximum number of bits that can be corrected
     */
    Dictionary(const Mat &bytesList, int _markerSize, int maxcorr = 0);

    /** @brief Given a matrix of bits, returns whether the marker is identified or not.
     *
     * Returns the marker id in the dictionary (if any) and its rotation.
     */
    bool identify(const Mat &onlyBits, int &idx, int &rotation, double maxCorrectionRate) const;

    /** @brief Generate a canonical marker image
     */
    void generateImageMarker(int id, int sidePixels, OutputArray _img, int borderBits = 1) const;

    /** @brief Transform list of bytes to matrix of bits
     */
    static Mat getBitsFromByteList(const Mat &byteList, int markerSize, int rotationId = 0);

    /** @brief Get the bits of a marker of the dictionary
     */
    Mat getMarkerBits(int markerId, int rotationId = 0) const;
};

/** @brief Returns one of the predefined dictionaries
 */
const Dictionary& getPredefinedDictionary(DictionaryType name);

} // namespace aruco2
} // namespace cv
