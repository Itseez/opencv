// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#include "../precomp.hpp"
#include "opencv2/core/hal/hal.hpp"
#include "opencv2/imgproc.hpp"
#include "aruco2_dictionary.hpp"
#include "opencv2/objdetect/aruco_dictionary.hpp"
namespace cv {
namespace aruco2 {

using namespace std;


Dictionary::Dictionary(): markerSize(0), maxCorrectionBits(0) {}


Dictionary::Dictionary(const Mat &_bytesList, int _markerSize, int _maxcorr) {
    markerSize = _markerSize;
    maxCorrectionBits = _maxcorr;
    bytesList = _bytesList;

    if (bytesList.empty() || markerSize == 0) return;

    // nbytes is the number of bytes for each rotation
    int nbytes = bytesList.cols; // Since bytesList is CV_8UC4, cols == nbytes

    for (int m = 0; m < bytesList.rows; m++) {
        for (int r = 0; r < 4; r++) {
            // skip nbytes for each rotation r
            const uchar* bytesPtr = bytesList.ptr(m) + r * nbytes;
            uint64_t val = 0;

            // we can only pack into uint64_t if nbytes <= 8 (up to 8x8 bits)
            if (nbytes <= 8) {
                for (int j = 0; j < nbytes; j++) {
                    val <<= 8;
                    val |= bytesPtr[j];
                }
                // save the rotation in the map pointing to the marker ID and rotation
                bits_id[val] = std::make_pair(m, r);
            }
        }
    }
}
// Packs the bits of a candidate into bytes, in the same layout as the codes of bytesList
// (rotation 0 only, the dictionary already stores the 4 rotations). Returns the number of bytes.
static inline int packCandidateBits(const Mat &bits, uchar *out) {
    const int nbytes = (bits.cols * bits.rows + 8 - 1) / 8;
    std::memset(out, 0, nbytes);
    int k = 0;
    for (int row = 0; row < bits.rows; row++) {
        const uchar *ptr = bits.ptr<uchar>(row);
        for (int col = 0; col < bits.cols; col++, k++)
            out[k >> 3] = uchar((out[k >> 3] << 1) | ptr[col]);
    }
    return nbytes;
}

bool Dictionary::identify(const Mat &onlyBits, int &idx, int &rotation, double maxCorrectionRate) const {
    CV_Assert(onlyBits.rows == markerSize && onlyBits.cols == markerSize);

    int maxCorrectionRecalculed = int(double(maxCorrectionBits) * maxCorrectionRate);

    // the candidate is packed once, in the layout of bytesList, and used by both paths
    AutoBuffer<uchar, 16> candBuf((onlyBits.cols * onlyBits.rows + 8 - 1) / 8);
    const uchar* candPtr = candBuf.data();
    const int nbytes = packCandidateBits(onlyBits, candBuf.data());

    //slow path, when maxCorrectionRate > 0, we need to compute hamming distance for all markers in the dictionary
    if(maxCorrectionRecalculed>0){
        idx = -1; // by default, not found

        // search closest marker in dict
        for(int m = 0; m < bytesList.rows; m++) {
            int currentMinDistance = markerSize * markerSize + 1;
            int currentRotation = -1;
            const uchar* dictPtr = bytesList.ptr(m);
            for(int r = 0; r < 4; r++) {
                int currentHamming = cv::hal::normHamming(dictPtr + r * nbytes, candPtr, nbytes);

                if(currentHamming < currentMinDistance) {
                    currentMinDistance = currentHamming;
                    currentRotation = r;
                }
            }

            // if maxCorrection is fulfilled, return this one
            if(currentMinDistance <= maxCorrectionRecalculed) {
                idx = m;
                rotation = currentRotation;
                break;
            }
        }

        return idx != -1;
    }
    else{//ultra fast path, only exact matches
        uint64_t val = 0;

        // we can only pack into uint64_t if nbytes <= 8 (up to 8x8 bits)
        if (nbytes <= 8) {
            for (int j = 0; j < nbytes; j++) {
                val <<= 8;
                val |= candPtr[j];
            }
            auto it = bits_id.find(val);//exact search in time O(logn)
            if (it != bits_id.end()) {
                idx = it->second.first;
                rotation = it->second.second;
                return true;
            }
        }
        return false;

    }
}


void Dictionary::generateImageMarker(int id, int sidePixels, OutputArray _img, int borderBits) const {
    CV_Assert(sidePixels >= (markerSize + 2*borderBits));
    CV_Assert(id >= 0 && id < bytesList.rows);
    CV_Assert(borderBits > 0);

    _img.create(sidePixels, sidePixels, CV_8UC1);

    // create small marker with 1 pixel per bin
    Mat tinyMarker(markerSize + 2 * borderBits, markerSize + 2 * borderBits, CV_8UC1,
                   Scalar::all(0));
    Mat innerRegion = tinyMarker.rowRange(borderBits, tinyMarker.rows - borderBits)
                          .colRange(borderBits, tinyMarker.cols - borderBits);
    // put inner bits
    Mat bits = getMarkerBits(id);
    bits.convertTo(bits, CV_8U, 255.0);
    CV_Assert(innerRegion.total() == bits.total());
    bits.copyTo(innerRegion);

    // resize tiny marker to output size
    cv::resize(tinyMarker, _img.getMat(), _img.getMat().size(), 0, 0, INTER_NEAREST);
}


Mat Dictionary::getMarkerBits(int markerId, int rotationId) const {

    const int nbRotations = 4;
    CV_Assert(markerId >= 0 && markerId < bytesList.rows);
    CV_Assert(rotationId >= 0 && rotationId < nbRotations);

    Mat bits(markerSize, markerSize, CV_32F, Scalar::all(0));
    Mat bitsUints = getBitsFromByteList(bytesList.rowRange(markerId, markerId + 1), markerSize, rotationId);
    bitsUints.convertTo(bits, CV_32F);

    CV_Assert(bits.rows == markerSize && bits.cols == markerSize);
    return bits;
}


Mat Dictionary::getBitsFromByteList(const Mat &byteList, int markerSize, int rotationId) {
    CV_Assert(byteList.total() > 0 &&
              byteList.total() >= (unsigned int)markerSize * markerSize / 8 &&
              byteList.total() <= (unsigned int)markerSize * markerSize / 8 + 1);

    CV_Assert(byteList.channels() >= 4);
    CV_Assert(rotationId >= 0 && rotationId < 4);

    Mat bits = Mat::zeros(markerSize, markerSize, CV_8UC1);
    unsigned char *bitsPtr = bits.ptr();

    // Use a base offset for the selected rotation
    int nbytes = (bits.cols * bits.rows + 8 - 1) / 8; // integer ceil
    int base = rotationId * nbytes;
    const unsigned char *currentBytePtr = byteList.ptr() + base;
    const unsigned char *currentBytePtrEnd = currentBytePtr + bits.total() / 8;

    for(;currentBytePtr < currentBytePtrEnd; ++currentBytePtr) {
        unsigned char currentByte = *currentBytePtr;
        for(int mask = 1 << 7; mask != 0; mask >>= 1) {
            if (currentByte & mask) *bitsPtr = 1;
            ++bitsPtr;
        }
    }
    // if not enough bits for one more byte, we are in the end
    // update bit position accordingly
    if (bits.total() % 8 != 0) {
        unsigned char currentByte = *currentBytePtrEnd;
        int mask = 1 << ((bits.total() % 8) - 1);
        for(; mask != 0; mask >>= 1) {
            if (currentByte & mask) *bitsPtr = 1;
            ++bitsPtr;
        }
    }
    return bits;
}


/**
 * @brief Builds an aruco2 dictionary from the bit codes of the legacy cv::aruco module, so that the
 * marker data is stored only once in the library.
 *
 * @param legacyType     equivalent cv::aruco predefined dictionary
 * @param tau            minimum Hamming distance between any two codes of the dictionary
 * @param canonicalApriltag if true, the 4 rotations of each code are cyclically shifted by 2, i.e.,
 *                       rotated 180 degrees. The AprilTag codes of cv::aruco are rotated 180 degrees with
 *                       respect to the canonical AprilTag orientation, which is the one used by aruco2.
 */
static Dictionary fromLegacyDictionary(aruco::PredefinedDictionaryType legacyType, int tau, bool canonicalApriltag = false) {
    const aruco::Dictionary legacy = aruco::getPredefinedDictionary(legacyType);
    Mat bytes = legacy.bytesList;
    if (canonicalApriltag) {
        const int nbytes = bytes.cols; // bytes per rotation (CV_8UC4: one channel per rotation)
        Mat rotated(bytes.size(), bytes.type());
        for (int m = 0; m < bytes.rows; m++) {
            const uchar *src = bytes.ptr(m);
            uchar *dst = rotated.ptr(m);
            for (int r = 0; r < 4; r++)
                std::memcpy(dst + r * nbytes, src + ((r + 2) % 4) * nbytes, nbytes);
        }
        bytes = rotated;
    }
    return Dictionary(bytes, legacy.markerSize, (tau - 1) / 2);
}

const Dictionary& getPredefinedDictionary(DictionaryType name) {
    // Static dictionaries are constructed on first use, which allows lazy-loading of the OpenCV library.
#define ARUCO2_PREDEFINED(NAME, TAU, CANONICAL) \
    case NAME: { \
        static const Dictionary NAME##_DATA = fromLegacyDictionary(aruco::NAME, TAU, CANONICAL); \
        return NAME##_DATA; \
    }
    switch (name) {
    ARUCO2_PREDEFINED(DICT_4X4_50, 4, false)
    ARUCO2_PREDEFINED(DICT_4X4_100, 3, false)
    ARUCO2_PREDEFINED(DICT_4X4_250, 3, false)
    ARUCO2_PREDEFINED(DICT_4X4_1000, 2, false)
    ARUCO2_PREDEFINED(DICT_5X5_50, 8, false)
    ARUCO2_PREDEFINED(DICT_5X5_100, 7, false)
    ARUCO2_PREDEFINED(DICT_5X5_250, 6, false)
    ARUCO2_PREDEFINED(DICT_5X5_1000, 5, false)
    ARUCO2_PREDEFINED(DICT_6X6_50, 13, false)
    ARUCO2_PREDEFINED(DICT_6X6_100, 12, false)
    ARUCO2_PREDEFINED(DICT_6X6_250, 11, false)
    ARUCO2_PREDEFINED(DICT_6X6_1000, 9, false)
    ARUCO2_PREDEFINED(DICT_7X7_50, 19, false)
    ARUCO2_PREDEFINED(DICT_7X7_100, 18, false)
    ARUCO2_PREDEFINED(DICT_7X7_250, 17, false)
    ARUCO2_PREDEFINED(DICT_7X7_1000, 14, false)
    ARUCO2_PREDEFINED(DICT_ARUCO_ORIGINAL, 3, false)
    ARUCO2_PREDEFINED(DICT_APRILTAG_16h5, 5, true)
    ARUCO2_PREDEFINED(DICT_APRILTAG_25h9, 9, true)
    ARUCO2_PREDEFINED(DICT_APRILTAG_36h10, 10, true)
    ARUCO2_PREDEFINED(DICT_APRILTAG_36h11, 11, true)
    ARUCO2_PREDEFINED(DICT_ARUCO_MIP_36h12, 12, false)
    }
#undef ARUCO2_PREDEFINED
    CV_Error(Error::StsBadArg, "Unknown aruco2 dictionary type");
}

} // namespace aruco2
} // namespace cv
