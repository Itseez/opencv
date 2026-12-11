// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include <vector>
#include <queue>
#include <map>

#include "../precomp.hpp"
#include "opencv2/objdetect/aruco2.hpp"
#include "aruco2_dictionary.hpp"
#include "aruco2_utils.hpp"
#include "opencv2/imgproc.hpp"
#include <array>
#include "opencv2/core/hal/intrin.hpp"
#include "opencv2/core/utils/logger.hpp"

#ifdef HAVE_OPENCL
#include "opencl_kernels_objdetect.hpp"
#endif

#include "opencv2/geometry.hpp"

namespace {
using namespace cv;
using namespace cv::aruco2;
using cv::aruco2::detail::getSubpixelValue;

struct GPUDictCache {
    int markerSize;
    int num_markers;
    const uchar *bytes_ptr;
    void *context_ptr;
    cv::UMat u_dict_codes;
};

/** @brief The MarkerDetector class is detecting the markers in the image passed */
class MarkerDetector{
public:
    // The only function you need to call
    static inline std::vector<FiducialMarker> detect(const cv::Mat &img, const std::vector<DictionaryType> dictionaries,  const DetectionParameters &params=DetectionParameters(),std::vector<FiducialMarker> *candidatesOut=nullptr,cv::Mat ThresImageIn={});
    static inline std::vector<FiducialMarker> detect(const cv::UMat &img, const std::vector<DictionaryType> dictionaries,  const DetectionParameters &params=DetectionParameters(),std::vector<FiducialMarker> *candidatesOut=nullptr,cv::UMat ThresImageIn={});
private:
    static inline FiducialMarker sort( const  FiducialMarker &marker);
    static inline int   getMarkerId(  cv::Mat  candidateBits,int &idx, int &nrotations, const DetectionParameters &params,const Dictionary &dictionary);
    static inline int isInto(const std::vector<cv::Point2f> &a, const std::vector<cv::Point2f> &b) ;
    static std::vector<std::vector<cv::Point>> visitedAwareTracingContour(cv::Mat &padded_io, size_t minSize = 1,float maxRevisited=0.1) ;
    static int getBorderErrors(const cv::Mat &bits, int markerSize, int borderSize=1) ;
    static void thres255Adaptive(cv::Mat &in,cv::Mat &out,int off=2,int thres=5);
    static void refineCornersEdges(const cv::Mat &im_grey, std::vector<FiducialMarker> &markers, const DetectionParameters &params, std::vector<uchar> &refined);
};

//Marker intersection. Tells the marker with most corners into another. 0 if no intersection or tie
int MarkerDetector::isInto(const std::vector<cv::Point2f> &a, const std::vector<cv::Point2f> &b) {
    // Lambda for point-in-polygon test (Ray Casting)
    auto countInside = [](const std::vector<cv::Point2f>& source, const std::vector<cv::Point2f>& target) -> int {
        int count = 0;
        for (const auto& pt : source) {
            bool inside = false;
            // Fixed 4-side loop logic
            for (int i = 0, j = 3; i < 4; j = i++) {
                if (((target[i].y > pt.y) != (target[j].y > pt.y)) &&
                    (pt.x < (target[j].x - target[i].x) * (pt.y - target[i].y) / (target[j].y - target[i].y) + target[i].x)) {
                    inside = !inside;
                }
            }
            if (inside) count++;
        }
        return count;
    };
    // Count how many corners of A are in B
    int aInB = countInside(a, b);
    // Count how many corners of B are in A
    int bInA = countInside(b, a);
    // Rule 1: Must contain at least one corner
    if (aInB == 0 && bInA == 0) return 0;
    // Rule 2: Compare counts
    if (aInB > bInA) return 1;
    if (bInA > aInB) return 2;
    // Default: Tie or no relative dominance
    return 0;
}

std::vector<FiducialMarker> MarkerDetector::detect(const cv::UMat &img, const std::vector<DictionaryType> dictionaries,
    const DetectionParameters &params, std::vector<FiducialMarker> *candidatesOut, cv::UMat ThresImIn) {
#ifndef HAVE_OPENCL
    cv::Mat mat = img.getMat(cv::ACCESS_READ);
    cv::Mat thresMat = ThresImIn.empty() ? cv::Mat() : ThresImIn.getMat(cv::ACCESS_READ);
    return detect(mat, dictionaries, params, candidatesOut, thresMat);
#else
    std::vector<FiducialMarker> DetectedMarkers;
    std::vector<uchar> DetectedInverted; // 1 if decoded as white-on-black, aligned with DetectedMarkers

    int width = img.cols;
    int height = img.rows;

    // GPU buffers allocated on stack (efficiently recycled by OpenCV's internal
    // pool)
    cv::UMat u_bwimage, u_mean, u_labels, u_thresh, u_count;
    cv::UMat u_harris, u_harris_norm;
    cv::UMat u_corners_out, u_corner_count, u_hash_keys, u_hash_counts;
    cv::UMat u_valid_corners_out, u_final_polygon_count;

    // Harris parameters
    int h_bsize = 3;  // Harris block size
    float h_k = 0.02f; // Harris aperture Sobel

    // W_0 parameter for GPU scale computation
    float gpuW0 = 1024.f;

    int k = std::max(0, (int)std::floor(std::log2((float)width / gpuW0)));
    int h_ksize = (3 + 2 * k);               // Harris kernel size
    int nms_radius = std::max(1, 2 * k - 1); // NMS radius

    CV_Assert(img.depth() == CV_8U && (img.channels() == 1 || img.channels() == 3));
    if (img.channels() == 3) {
        cv::cvtColor(img, u_bwimage, cv::COLOR_BGR2GRAY);
    } else {
        u_bwimage = img; // Already a 1-channel grayscale image (CV_8UC1)
    }
    // the kernels index the buffers as width x height with no row padding and no offset (ROI)
    if (!u_bwimage.isContinuous() || u_bwimage.offset != 0)
        u_bwimage = u_bwimage.clone();

    // Create the label buffer (32-bit integers, 1 channel)
    u_labels.create(height, width, CV_32SC1);
    if (!u_labels.isContinuous()) {
        u_labels = u_labels.clone();
    }

    u_count.create(1, 1, CV_32SC1);

    // Retrieve the compiled OpenCL program from OpenCV's context-level cache
    cv::String errmsg;
    cv::ocl::Program program = cv::ocl::Context::getDefault().getProg(
        cv::ocl::objdetect::aruco2detect_oclsrc, "", errmsg);
    if (program.empty()) {
        // Fallback to CPU if compilation fails
        cv::Mat mat = img.getMat(cv::ACCESS_READ);
        cv::Mat thresMat = ThresImIn.empty() ? cv::Mat() : ThresImIn.getMat(cv::ACCESS_READ);
        return detect(mat, dictionaries, params, candidatesOut, thresMat);
    }

    size_t globalThreads[2] = {(size_t)width, (size_t)height};
    CV_UNUSED(globalThreads); // Silencing warning until used in GPU kernels

    if (ThresImIn.empty()) {
        int winSize = (int)params.boxFilterSize;
        if (winSize % 2 == 0) {
            winSize++;
        }
        cv::boxFilter(u_bwimage, u_mean, u_bwimage.type(),
                      cv::Size(winSize, winSize));
        if (!u_mean.isContinuous() || u_mean.offset != 0)
            u_mean = u_mean.clone();

        u_thresh.create(height, width, CV_8UC1);
        // Force no memory padding
        if (!u_thresh.isContinuous()) {
            u_thresh = u_thresh.clone();
        }

        // 1. Preprocess and Init (Fused)
        // Concurrently thresholds the image and initializes the label array for
        // Union-Find
        cv::ocl::Kernel k_prep_init("preprocess_and_init", program);
        k_prep_init.args(cv::ocl::KernelArg::PtrReadOnly(u_bwimage),
                         cv::ocl::KernelArg::PtrReadOnly(u_mean),
                         cv::ocl::KernelArg::PtrWriteOnly(u_thresh),
                         cv::ocl::KernelArg::PtrReadWrite(u_labels), width, height,
                         (uchar)params.thres);
        k_prep_init.run(2, globalThreads, NULL, false);
    } else {
        CV_Assert(ThresImIn.size() == cv::Size(width, height) &&
                  ThresImIn.type() == CV_8UC1);
        u_thresh = ThresImIn;
        if (!u_thresh.isContinuous() || u_thresh.offset != 0)
            u_thresh = u_thresh.clone();

        // 1. Init labels
        // Initialize the Union-Find label array when thresholded image is
        // pre-provided
        cv::ocl::Kernel k_init_labels("init_labels", program);
        k_init_labels.args(cv::ocl::KernelArg::PtrReadWrite(u_labels), width,
                           height);
        k_init_labels.run(2, globalThreads, NULL, false);
    }

    // 2. Merge (Union-Find)
    // Merges adjacent pixels with the same binary threshold state in the label
    // array
    cv::ocl::Kernel k_merge("uf_merge", program);
    k_merge.args(cv::ocl::KernelArg::PtrReadOnly(u_thresh),
                 cv::ocl::KernelArg::PtrReadWrite(u_labels), width, height);
    k_merge.run(2, globalThreads, NULL, false);

    // 3. Flatten (Union-Find)
    // Resolves the equivalence trees so that each pixel points directly to its
    // root component ID
    cv::ocl::Kernel k_flatten("uf_flatten", program);

    u_count.setTo(0);
    k_flatten.args(cv::ocl::KernelArg::PtrReadWrite(u_labels),
                   cv::ocl::KernelArg::PtrReadWrite(u_count), width, height);
    k_flatten.run(2, globalThreads, NULL, false);

    const int HASH_SIZE = 131072;
    const int max_points_per_hash = 8;

    u_corners_out.create(1, HASH_SIZE * max_points_per_hash * 2, CV_32SC1);

    u_corner_count.create(1, 1, CV_32SC1);
    u_corner_count.setTo(cv::Scalar(0));

    u_hash_keys.create(1, HASH_SIZE, CV_32SC1);
    u_hash_keys.setTo(cv::Scalar(0));

    u_hash_counts.create(1, HASH_SIZE, CV_32SC1);
    u_hash_counts.setTo(cv::Scalar(0));

    // Compute Harris corner response map on the thresholded image
    cv::cornerHarris(u_thresh, u_harris, h_bsize, h_ksize, h_k);

    cv::pow(u_harris, 0.5, u_harris);
    // Normalize values to the [0, 255] range
    cv::normalize(u_harris, u_harris_norm, 0, 255, cv::NORM_MINMAX, CV_8UC1,
                  cv::noArray());
    if (!u_harris_norm.isContinuous() || u_harris_norm.offset != 0)
        u_harris_norm = u_harris_norm.clone();

    // Step 4: Corner Extraction (NMS)
    // Finds corners within each labeled component and stores them in a spatial
    // hash table
    cv::ocl::Kernel k_nms("find_corners_nms", program);
    k_nms.args(cv::ocl::KernelArg::PtrReadOnly(u_harris_norm),
               cv::ocl::KernelArg::PtrReadOnly(u_labels),
               cv::ocl::KernelArg::PtrWriteOnly(u_corners_out),
               cv::ocl::KernelArg::PtrReadWrite(u_corner_count),
               cv::ocl::KernelArg::PtrReadWrite(u_hash_keys),
               cv::ocl::KernelArg::PtrReadWrite(u_hash_counts), nms_radius,
               HASH_SIZE, width, height, params.harrisThresh,
               max_points_per_hash);
    k_nms.run(2, globalThreads, NULL, true);

    //---------------------------------------------------------
    // COMPACTION AND SORTING (GPU-based)
    //---------------------------------------------------------

    int MAX_EXPECTED_MARKERS = 10000;

    u_valid_corners_out.create(
        1, MAX_EXPECTED_MARKERS * 8,
        CV_32SC1); // 8 integers per marker (4 pts * 2 coords)

    u_final_polygon_count.create(1, 1, CV_32SC1);
    u_final_polygon_count.setTo(cv::Scalar(0));

    cv::ocl::Kernel k_compact("compact_and_sort", program);
    k_compact.args(cv::ocl::KernelArg::PtrReadOnly(u_hash_counts),
                   cv::ocl::KernelArg::PtrReadOnly(u_corners_out),
                   cv::ocl::KernelArg::PtrWriteOnly(u_valid_corners_out),
                   cv::ocl::KernelArg::PtrReadWrite(u_final_polygon_count),
                   max_points_per_hash, MAX_EXPECTED_MARKERS,
                   params.minSize * params.minSize,
                   cv::ocl::KernelArg::PtrReadOnly(u_labels), width, height);

    // Launch one thread per hash table slot
    size_t globalThreadsCompact[1] = {(size_t)HASH_SIZE};
    k_compact.run(1, globalThreadsCompact, NULL, true);

    int num_polygons = 0;
    std::vector<int> cpu_valid_corners;
    cv::Mat mat_final_count = u_final_polygon_count.getMat(cv::ACCESS_READ);
    // The kernel stops writing at MAX_EXPECTED_MARKERS, but the atomic counter keeps growing.
    num_polygons = std::min(mat_final_count.at<int>(0, 0), MAX_EXPECTED_MARKERS);
    if (num_polygons > 0) {
        cv::Mat mat_valid_corners = u_valid_corners_out.getMat(cv::ACCESS_READ);
        cpu_valid_corners.resize(num_polygons * 8);
        std::memcpy(cpu_valid_corners.data(), mat_valid_corners.ptr<int>(),
                    num_polygons * 8 * sizeof(int));
    }

    //---------------------------------------------------------
    // EXPORT CANDIDATES (only if requested by the caller)
    //---------------------------------------------------------
    // Candidates are an optional output only: identification below works directly
    // on the GPU buffer (u_valid_corners_out). The GPU returns them in a
    // non-deterministic order due to atomic operations, so they are sorted to give
    // the caller a reproducible output. Corners are integers, so the comparison is
    // exact and defines a strict weak ordering.
    if (candidatesOut != nullptr) {
        candidatesOut->clear();
        candidatesOut->reserve(num_polygons);
        const int *ptr_valid = cpu_valid_corners.data();
        for (int i = 0; i < num_polygons; i++) {
            FiducialMarker marker;
            marker.corners.reserve(4);
            // Read the points already sorted by the kernel
            for (int j = 0; j < 4; j++) {
                marker.corners.emplace_back(
                    cv::Point2f((float)ptr_valid[i * 8 + j * 2], (float)ptr_valid[i * 8 + j * 2 + 1]));
            }
            marker.id = i; // Store original GPU index
            candidatesOut->push_back(marker);
        }
        std::sort(candidatesOut->begin(), candidatesOut->end(),
                  [](const FiducialMarker &a, const FiducialMarker &b) {
                      for (int j = 0; j < 4; j++) {
                          if (a.corners[j].y != b.corners[j].y) return a.corners[j].y < b.corners[j].y;
                          if (a.corners[j].x != b.corners[j].x) return a.corners[j].x < b.corners[j].x;
                      }
                      return false;
                  });
    }

    //---------------------------------------------------------
    // EXTRACT MARKERS ID (GPU First Pass + CPU Fallback)
    //---------------------------------------------------------
    if (num_polygons > 0) {
        // ---------------------------------------------------------
        // GPU PATH: Entire Pipeline on GPU
        // ---------------------------------------------------------

        // 1. Calculate average edge length of candidates to determine refinement
        // window size
        double avrgLen = 0;
        for (int i = 0; i < num_polygons; i++) {
            for (int j = 0; j < 4; j++) {
                float x1 = (float)cpu_valid_corners[i * 8 + j * 2];
                float y1 = (float)cpu_valid_corners[i * 8 + j * 2 + 1];
                float x2 = (float)cpu_valid_corners[i * 8 + ((j + 1) % 4) * 2];
                float y2 = (float)cpu_valid_corners[i * 8 + ((j + 1) % 4) * 2 + 1];
                avrgLen += std::sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
            }
        }
        avrgLen /= 4 * num_polygons;
        int halfwsize =
            std::min(int(3 * std::max(1.f, float(avrgLen) / float(34))), 9);

        // 2. Allocate tracking buffers on GPU
        cv::UMat u_candidate_matched(1, num_polygons, CV_32SC1);
        u_candidate_matched.setTo(cv::Scalar(0));

        cv::UMat u_detected_count(1, 1, CV_32SC1);
        u_detected_count.setTo(cv::Scalar(0));

        // must match ARUCO2_DETECTED_STRIDE in aruco2detect.cl
        const int detectedStride = 11;
        cv::UMat u_detected_markers(1, num_polygons * detectedStride, CV_32FC1);

        // 3. Loop over dictionaries entirely on GPU
        for (size_t di = 0; di < dictionaries.size(); di++) {
            const Dictionary &dictInstance = getPredefinedDictionary(dictionaries[di]);
            cv::UMat u_dict_codes;

            thread_local static std::vector<GPUDictCache> dict_cache;
            void *current_ctx = cv::ocl::Context::getDefault().ptr();

            // Prune stale cache entries from other contexts to release GPU resources
            dict_cache.erase(std::remove_if(dict_cache.begin(), dict_cache.end(),
                                            [current_ctx](const GPUDictCache &c) {
                                                return c.context_ptr != current_ctx;
                                            }),
                             dict_cache.end());

            const GPUDictCache *cached_found = nullptr;
            for (const auto &cache : dict_cache) {
                if (cache.markerSize == dictInstance.markerSize &&
                    cache.num_markers == dictInstance.bytesList.rows &&
                    cache.bytes_ptr == dictInstance.bytesList.data) {
                    cached_found = &cache;
                    break;
                }
            }

            if (cached_found) {
                u_dict_codes = cached_found->u_dict_codes;
            } else {
                std::vector<uint64_t> gpu_dict_codes;
                gpu_dict_codes.reserve(dictInstance.bytesList.rows);
                for (int i = 0; i < dictInstance.bytesList.rows; i++) {
                    cv::Mat bits_mat = Dictionary::getBitsFromByteList(
                        dictInstance.bytesList.row(i), dictInstance.markerSize);
                    uint64_t code = 0;
                    int bit_idx = 0;
                    for (int r = 0; r < bits_mat.rows; r++) {
                        for (int c = 0; c < bits_mat.cols; c++) {
                            uint64_t bit = bits_mat.at<uchar>(r, c) ? 1 : 0;
                            code |= (bit << bit_idx);
                            bit_idx++;
                        }
                    }
                    gpu_dict_codes.push_back(code);
                }

                if (!gpu_dict_codes.empty()) {
                    cv::Mat mat_dict_codes(1, (int)gpu_dict_codes.size() * 8, CV_8UC1,
                                           (void *)gpu_dict_codes.data());
                    mat_dict_codes.copyTo(u_dict_codes);
                }

                GPUDictCache new_cache;
                new_cache.markerSize = dictInstance.markerSize;
                new_cache.num_markers = dictInstance.bytesList.rows;
                new_cache.bytes_ptr = dictInstance.bytesList.data;
                new_cache.context_ptr = current_ctx;
                new_cache.u_dict_codes = u_dict_codes;
                dict_cache.push_back(new_cache);
            }

            int max_attempts = params.maxAttemptsPerCandidate;
            if (max_attempts < 1)
                max_attempts = 1;

            cv::UMat u_identified_ids;
            cv::UMat u_identified_rotations;
            u_identified_ids.create(1, num_polygons * max_attempts, CV_32SC1);
            u_identified_rotations.create(1, num_polygons * max_attempts, CV_32SC1);
            u_identified_ids.setTo(cv::Scalar(-1));
            u_identified_rotations.setTo(cv::Scalar(-1));

            if (!u_dict_codes.empty()) {
                cv::ocl::Kernel k_identify("identify_candidates", program);
                unsigned int seed = 12345;

                k_identify.args(
                    cv::ocl::KernelArg::PtrReadOnly(u_bwimage), (int)u_bwimage.step,
                    width, height, cv::ocl::KernelArg::PtrReadOnly(u_valid_corners_out),
                    num_polygons, cv::ocl::KernelArg::PtrReadOnly(u_dict_codes),
                    (int)dictInstance.bytesList.rows, dictInstance.markerSize,
                    (int)(dictInstance.maxCorrectionBits * params.errorCorrectionRate),
                    (float)params.maxErroneousBitsInBorderRate,
                    (uchar)params.detectColorMode,
                    (uchar)params.gridBitSampling, max_attempts,
                    (unsigned int)seed,
                    cv::ocl::KernelArg::PtrReadOnly(u_candidate_matched),
                    cv::ocl::KernelArg::PtrWriteOnly(u_identified_ids),
                    cv::ocl::KernelArg::PtrWriteOnly(u_identified_rotations));
                size_t globalThreadsIdentify[1] = {(size_t)num_polygons *
                                                   (size_t)max_attempts};
                k_identify.run(1, globalThreadsIdentify, NULL, true);

                cv::ocl::Kernel k_refine("refine_and_collect_matches", program);
                k_refine.args(
                    cv::ocl::KernelArg::PtrReadOnly(u_bwimage), (int)u_bwimage.step,
                    width, height, cv::ocl::KernelArg::PtrReadOnly(u_valid_corners_out),
                    cv::ocl::KernelArg::PtrReadOnly(u_identified_ids),
                    cv::ocl::KernelArg::PtrReadOnly(u_identified_rotations),
                    cv::ocl::KernelArg::PtrReadWrite(u_candidate_matched), num_polygons,
                    max_attempts, (int)di, dictInstance.markerSize, halfwsize, 12,
                    0.005f, cv::ocl::KernelArg::PtrReadWrite(u_detected_count),
                    cv::ocl::KernelArg::PtrReadWrite(u_detected_markers), num_polygons);
                size_t globalThreadsRefine[1] = {(size_t)num_polygons};
                k_refine.run(1, globalThreadsRefine, NULL, true);
            }
        }

        // 4. Download final detected markers list to host
        cv::Mat mat_count = u_detected_count.getMat(cv::ACCESS_READ);
        int detected_count = std::min(mat_count.at<int>(0, 0), num_polygons);
        if (detected_count > 0) {
            cv::Mat mat_detected = u_detected_markers.getMat(cv::ACCESS_READ);
            const float *ptr_detected = mat_detected.ptr<float>();
            for (int i = 0; i < detected_count; i++) {
                int out_base = i * detectedStride;
                int matched_id = (int)ptr_detected[out_base + 0];
                int dict_idx = (int)ptr_detected[out_base + 1];

                FiducialMarker marker;
                marker.id = matched_id;
                marker.dictionary = dictionaries[dict_idx];
                marker.corners.resize(4);
                marker.corners[0] =
                    cv::Point2f(ptr_detected[out_base + 2], ptr_detected[out_base + 3]);
                marker.corners[1] =
                    cv::Point2f(ptr_detected[out_base + 4], ptr_detected[out_base + 5]);
                marker.corners[2] =
                    cv::Point2f(ptr_detected[out_base + 6], ptr_detected[out_base + 7]);
                marker.corners[3] =
                    cv::Point2f(ptr_detected[out_base + 8], ptr_detected[out_base + 9]);
                DetectedMarkers.push_back(marker);
                DetectedInverted.push_back(ptr_detected[out_base + 10] != 0.f ? 1 : 0);
            }
        }
    }

    //---------------------------------------------------------
    // DELETE DUPLICATES (CPU)
    //---------------------------------------------------------
    {
        // sort by id, keeping the inverted flags aligned with their markers
        std::vector<size_t> order(DetectedMarkers.size());
        for (size_t o = 0; o < order.size(); o++) order[o] = o;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return DetectedMarkers[a].id < DetectedMarkers[b].id; });
        std::vector<FiducialMarker> sortedMarkers; sortedMarkers.reserve(order.size());
        std::vector<uchar> sortedInverted; sortedInverted.reserve(order.size());
        for (size_t o : order) {
            sortedMarkers.push_back(std::move(DetectedMarkers[o]));
            sortedInverted.push_back(DetectedInverted[o]);
        }
        DetectedMarkers.swap(sortedMarkers);
        DetectedInverted.swap(sortedInverted);
    }
    {
        std::vector<bool> toRemove(DetectedMarkers.size(), false);
        for (int i = 0; i < int(DetectedMarkers.size()) - 1; i++) {
            for (int j = i + 1; j < int(DetectedMarkers.size()) && !toRemove[i];
                 j++) {
                // 1. Check if they are nearly identical in position (same or different
                // IDs/dictionaries)
                float dist = 0;
                for (int c = 0; c < 4; c++) {
                    dist += (float)cv::norm(DetectedMarkers[i].corners[c] -
                                            DetectedMarkers[j].corners[c]);
                }
                if (dist < 5.0f) {
                    toRemove[j] = true;
                    continue;
                }

                // 2. Check if one is nested inside the other (only for the same ID)
                if (DetectedMarkers[i].id == DetectedMarkers[j].id) {
                    auto res =
                        isInto(DetectedMarkers[i].corners, DetectedMarkers[j].corners);
                    if (res != 0) {
                        float pixDistAvr = 0;
                        for (int c = 0; c < 4; c++) {
                            pixDistAvr += (float)cv::norm(DetectedMarkers[i].corners[c] -
                                                          DetectedMarkers[j].corners[c]);
                        }
                        pixDistAvr /= 4.0f;

                        const Dictionary &dictInstance = getPredefinedDictionary(DetectedMarkers[i].dictionary);
                        int mSize = dictInstance.markerSize > 0 ? dictInstance.markerSize : 6;

                        double avrgLen = 0;
                        for (int c = 0; c < 4; c++) {
                            avrgLen += cv::norm(DetectedMarkers[i].corners[c] -
                                                DetectedMarkers[i].corners[(c + 1) % 4]);
                        }
                        avrgLen /= 4.0;
                        avrgLen /= mSize;

                        if (pixDistAvr > avrgLen) continue;

                        // as in the CPU path: keep the outer contour for black markers and
                        // the inner one for inverted (white-on-black) markers
                        const bool keepInner = DetectedInverted[i] && DetectedInverted[j];
                        if (res == 1) { if (keepInner) toRemove[j] = true; else toRemove[i] = true; }
                        else if (res == 2) { if (keepInner) toRemove[i] = true; else toRemove[j] = true; }
                    }
                }
            }
        }
        // now remove the marked ones
        std::vector<FiducialMarker> DetectedMarkers2;
        for (unsigned int i = 0; i < DetectedMarkers.size(); i++)
            if (!toRemove[i])
                DetectedMarkers2.push_back(DetectedMarkers[i]);
        DetectedMarkers = DetectedMarkers2;
    }

    return DetectedMarkers;
#endif
}

std::vector<FiducialMarker>  MarkerDetector::detect(const cv::Mat &img,   const std::vector<DictionaryType> dictionaries,const DetectionParameters &params,std::vector<FiducialMarker> *candidatesOut,cv::Mat ThresImIn){

    DetectionParameters paramsCopy = params;

    cv::Mat bwimage,thresImage;
    std::vector<FiducialMarker> DetectedMarkers;
    //first, convert to bw
    CV_Assert(img.depth() == CV_8U && (img.channels() == 1 || img.channels() == 3));
    if(img.channels()==3)
        cv::cvtColor(img,bwimage,cv::COLOR_BGR2GRAY);
    else bwimage=img;
    /////////////////// Adaptive Threshold to detect border

    if(ThresImIn.empty()){
        cv::boxFilter( bwimage, thresImage, bwimage.type(), cv::Size(paramsCopy.boxFilterSize, paramsCopy.boxFilterSize),cv::Point(-1,-1), true, cv::BORDER_REPLICATE|cv::BORDER_ISOLATED );
        thresImage=thresImage-bwimage;
        cv::threshold(thresImage, thresImage, paramsCopy.thres, 255, cv::THRESH_BINARY);
    }
    else{
        thresImage=ThresImIn;
    }

    /////////////////// compute marker candidates by detecting contours
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Point> approxCurve;
    cv::RNG rand;
    //cv::findContours(thresImage, contours, cv::noArray(), cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    int  minSizeSq=paramsCopy.minSize*paramsCopy.minSize,minSize4=4*paramsCopy.minSize;
    contours=visitedAwareTracingContour(thresImage,minSize4,paramsCopy.maxTimesRevisited);

    //decide where to store the candidates. If candidatesOut is not null, store there, otherwise use a local variable
    std::vector<FiducialMarker> candidateslocal;
    if(candidatesOut!=nullptr) {
        candidatesOut->clear();
    }
    else{
        candidatesOut=&candidateslocal;
    }
    ///////////////// for each contour, approx to a rectangle
    for (size_t i = 0; i < contours.size(); i++)
    {
        // can approximate to a convex rect?
        cv::approxPolyDP(contours[i], approxCurve, double(contours[i].size()) * 0.03, true);
        if (approxCurve.size() != 4 || !cv::isContourConvex(approxCurve)) continue;
        //check distance  between corners at least minSize pix
        if(  ((approxCurve[0].x-approxCurve[1].x)*(approxCurve[0].x-approxCurve[1].x) + (approxCurve[0].y-approxCurve[1].y)*(approxCurve[0].y-approxCurve[1].y))<minSizeSq) continue;
        if(  ((approxCurve[1].x-approxCurve[2].x)*(approxCurve[1].x-approxCurve[2].x) + (approxCurve[1].y-approxCurve[2].y)*(approxCurve[1].y-approxCurve[2].y))<minSizeSq) continue;
        if(  ((approxCurve[2].x-approxCurve[3].x)*(approxCurve[2].x-approxCurve[3].x) + (approxCurve[2].y-approxCurve[3].y)*(approxCurve[2].y-approxCurve[3].y))<minSizeSq) continue;
        if(  ((approxCurve[3].x-approxCurve[0].x)*(approxCurve[3].x-approxCurve[0].x) + (approxCurve[3].y-approxCurve[0].y)*(approxCurve[3].y-approxCurve[0].y))<minSizeSq) continue;
        // // add the points
        FiducialMarker marker;marker.corners.reserve(4);
        for (int j = 0; j < 4; j++)
            marker.corners.emplace_back( cv::Point2f( float(approxCurve[j].x),float(approxCurve[j].y)));
        //sort corner in clockwise direction
        marker=sort(marker);
        candidatesOut->push_back(marker);
    }


    //now, for each candidate check bits inside
    for(size_t di=0;di<dictionaries.size();di++){
        const Dictionary &dictInstance = getPredefinedDictionary(dictionaries[di]);
        std::vector<FiducialMarker> currDirMarkerDetected;
        std::vector<uchar> currDirInverted; // 1 if the marker was decoded as white-on-black (inverted)
        cv::Mat bits(dictInstance.markerSize+2,dictInstance.markerSize+2,CV_8UC1),bitadaptive(dictInstance.markerSize+2,dictInstance.markerSize+2,CV_8UC1);

        // candidates identified as markers are removed from the list by compacting the remaining
        // ones in place (O(n) instead of an erase per marker), keeping their order
        size_t nKept=0;
        for(size_t ci=0;ci<candidatesOut->size();ci++){
            // the candidate is copied only if it is identified as a marker
            const FiducialMarker &candidate=(*candidatesOut)[ci];
            CV_DbgAssert(candidate.corners.size()==4);
            int markerId=candidate.id;
            int markerRotations=0;
            bool decodedInverted=false;

            ////// extract the code. Obtain the intensities of the bits using  homography
            for(int i=0;i<int(paramsCopy.maxAttemptsPerCandidate) && markerId==-1;i++){
                //if not first attempt, we may wanna produce small random alteration of the corners
                std::array<cv::Point2f,4> corners2={candidate.corners[0],candidate.corners[1],candidate.corners[2],candidate.corners[3]};
                if( i!=0) for(int c=0;c<4;c++) {corners2[c].x+=(float)rand.gaussian(0.75);corners2[c].y+=(float)rand.gaussian(0.75);}//if not first, alter corner location
                aruco2::detail::Homographer hom(corners2.data());
                for(int r=0;r<bits.rows;r++){
                    for(int c=0;c<bits.cols;c++){
                        if(paramsCopy.gridBitSampling == false  ){//sample only the central bit
                           // std::cout<<cv::Point2f(  float(c+0.5) / float(bits.cols) ,  float(r+0.5) / float(bits.rows)  )<<std::endl;
                            bits.at<uchar>(r,c)=uchar(0.5+getSubpixelValue(bwimage,hom(cv::Point2f(  float(c+0.5) / float(bits.cols) ,  float(r+0.5) / float(bits.rows)  ))));
                        }
                        else{
                            //evaluate a grid of points (rows+cols) into each bit
                            double sum=0;
                            double intrabitIncR=1./double(bits.rows*bits.rows);
                            double intrabitIncC=1./double(bits.cols*bits.cols);

                            for (int sr = 0; sr < bits.rows; sr++) {
                                for (int sc = 0; sc < bits.cols; sc++) {
                                    // Only proceed if it is a border element (first row, last row, first col, or last col)
                                    if (sr == 0 || sr == bits.rows - 1 || sc == 0 || sc == bits.cols - 1) {
                                        auto pix = hom(cv::Point2f( (float)((float(c) / float(bits.cols)) + (0.5 + float(sc)) * intrabitIncR),(float)((float(r) / float(bits.rows)) + (0.5 + float(sr)) * intrabitIncC) ));
                                        sum += getSubpixelValue(bwimage, pix);
                                    }
                                }
                            }
                            bits.at<uchar>(r,c)=uchar( 0.5+  sum/(2*bits.rows+2*bits.cols-4));
                        }
                    }
                }

                // A uniform patch (low contrast between the sampled bits) cannot be a marker:
                // discard the candidate without further attempts
                if(i==0){
                    double minv=255,maxv=0;
                    cv::minMaxLoc(bits,&minv,&maxv);
                    if( maxv-minv < 10) break;
                }

                if(i==2){ // if not working the first time, try this time adaptive threshold into the bits to improve robustness to lighting
                    thres255Adaptive(bits,bitadaptive);
                    bitadaptive.copyTo(bits);
                }
                else{
                    cv::threshold(bits,bits,0,255,cv::THRESH_OTSU);
                }

                //now, analyze the inner code to see it if is a marker. If so, rotate to have the points properly sorted
                int nrotations=0;
                // 1. Invert bits immediately if we are strictly in Mode 1
                if (paramsCopy.detectColorMode == 1) {
                    bits = ~bits;
                }
                // 2. Perform the first check (covers Mode 0, Mode 1, and the first half of Mode 2)
                decodedInverted = paramsCopy.detectColorMode == 1;
                if (getMarkerId(bits, markerId, nrotations, paramsCopy, dictInstance) == 0) {
                    // 3. If the check fails and we aren't in Mode 2, skip to the next iteration
                    if (paramsCopy.detectColorMode != 2) continue;
                    // 4. If we ARE in Mode 2, apply the fallback: invert and check one last time
                    bits = ~bits;
                    if (getMarkerId(bits, markerId, nrotations, paramsCopy, dictInstance) == 0) continue;
                    decodedInverted = true;
                }
                markerRotations=nrotations;
            }
            if(markerId!=-1) {
                FiducialMarker marker=candidate;
                marker.id=markerId;
                std::rotate(marker.corners.begin(),marker.corners.begin() + 4 - markerRotations,marker.corners.end());
                marker.dictionary= dictionaries[di];
                currDirMarkerDetected.push_back(marker);
                currDirInverted.push_back(decodedInverted ? 1 : 0);
            }
            else {//keep it in the candidate list
                if(nKept!=ci) (*candidatesOut)[nKept]=std::move((*candidatesOut)[ci]);
                nKept++;
            }
        }
        candidatesOut->resize(nKept);


        /// REMOVAL OF INNER DUPLICATED DETECTIONS OF THE SAME MARKER(INNER AND OUTER BORDER)
        {
            // sort by id, keeping the inverted flags aligned with their markers
            std::vector<size_t> order(currDirMarkerDetected.size());
            for (size_t k = 0; k < order.size(); k++) order[k] = k;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return currDirMarkerDetected[a].id < currDirMarkerDetected[b].id; });
            std::vector<FiducialMarker> sortedMarkers; sortedMarkers.reserve(order.size());
            std::vector<uchar> sortedInverted; sortedInverted.reserve(order.size());
            for (size_t k : order) {
                sortedMarkers.push_back(std::move(currDirMarkerDetected[k]));
                sortedInverted.push_back(currDirInverted[k]);
            }
            currDirMarkerDetected.swap(sortedMarkers);
            currDirInverted.swap(sortedInverted);
        }
        {
            std::vector<bool> toRemove(currDirMarkerDetected.size(), false);
            for (int i = 0; i < int(currDirMarkerDetected.size()) - 1; i++)
            {
                for (int j = i + 1; j < int(currDirMarkerDetected.size()) && !toRemove[i]; j++)
                {
                    if (currDirMarkerDetected[i].id == currDirMarkerDetected[j].id )
                    {
                        auto res=isInto(currDirMarkerDetected[i].corners,currDirMarkerDetected[j].corners);
                        //lets compute the average pixel distances
                        int pixDistAvr=0;
                        for(int c=0;c<4;c++){
                            pixDistAvr+=(int)cv::norm(currDirMarkerDetected[i].corners[c]-currDirMarkerDetected[j].corners[c]);
                        }
                        pixDistAvr/=4;
                        //calculate the average length of the bits for this marker
                        double avrgLen=0;
                        for(int c=0;c<4;c++){
                            avrgLen+=cv::norm(currDirMarkerDetected[i].corners[c]-currDirMarkerDetected[i].corners[(c+1)%4]);
                        }
                        avrgLen/=4;
                        avrgLen/=dictInstance.markerSize;
                        //if the distance greter than avrgLen, do not remove
                        if(pixDistAvr>avrgLen)continue;

                        // The two contours of the same marker are its true boundary and a parallel one
                        // produced by the adaptive threshold band. For black markers on a light
                        // background the true boundary is the outer contour; for inverted
                        // (white-on-black) markers the band lies outside the marker, so the true
                        // boundary is the inner one.
                        const bool keepInner = currDirInverted[i] && currDirInverted[j];
                        if( res==1) { if (keepInner) toRemove[j]=true; else toRemove[i]=true; }
                        else if( res==2) { if (keepInner) toRemove[i]=true; else toRemove[j]=true; }

                    }
                }
            }
            //now move to DetectedMarkers these not marked for removal
            for (size_t i = 0; i < currDirMarkerDetected.size(); i++)
                if (!toRemove[i]) DetectedMarkers.push_back(currDirMarkerDetected[i]);

        }
    }//for(size_t di=0;di<dictionaries.size();di++){


    ////// finally subpixel corner refinement
    // Edge-based refinement; markers where it fails (e.g., initial corners too far from the edges)
    // fall back to cv::cornerSubPix
    std::vector<uchar> refined;
    refineCornersEdges(bwimage, DetectedMarkers, paramsCopy, refined);
    std::vector<size_t> notRefined;
    for (size_t i = 0; i < DetectedMarkers.size(); i++)
        if (!refined[i]) notRefined.push_back(i);
    if(!notRefined.empty()){
        double avrgLen=0;
        for(size_t i:notRefined)
            for(int c=0;c<4;c++)
                avrgLen+=cv::norm(DetectedMarkers[i].corners[c]-DetectedMarkers[i].corners[(c+1)%4]);
        avrgLen/=4*notRefined.size();
        int halfwsize=std::min(int(3*std::max(1.f,float(avrgLen)/float(34))),9);
        std::vector<cv::Point2f> Corners;
        for (size_t i:notRefined)
            Corners.insert(Corners.end(), DetectedMarkers[i].corners.begin(),DetectedMarkers[i].corners.end());
        cv::cornerSubPix(bwimage, Corners, cv::Size(halfwsize,halfwsize), cv::Size(-1, -1),cv::TermCriteria( cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, 0.005));
        // copy back to the markers
        for (size_t k = 0; k < notRefined.size(); k++)
            for (int c = 0; c < 4; c++) DetectedMarkers[notRefined[k]].corners[c] = Corners[k * 4 + c];
    }
    return DetectedMarkers;//DONE
}
/**
 * @brief Tries to identify one candidate given the dictionary
 * @return candidate typ. zero if the candidate is not valid,
 *                           1 if the candidate is a black candidate (default candidate)
 *                           2 if the candidate is a white candidate
 */
int MarkerDetector:: getMarkerId(cv::Mat candidateBits, int &idx, int &nrotations, const DetectionParameters &params,const Dictionary &dictionary){
    uint8_t typ=1;

    // analyze border bits
    int maximumErrorsInBorder =int(dictionary.markerSize * dictionary.markerSize * params.maxErroneousBitsInBorderRate);
    int borderErrors =getBorderErrors(candidateBits, dictionary.markerSize);

    if(borderErrors > maximumErrorsInBorder) return 0; // border is wrong
    // take only inner bits
    // a new matrix: candidateBits shares its data with the caller's bits, which must stay unchanged
    cv::Mat onlyBits = candidateBits.rowRange(1,candidateBits.rows - 1).colRange(1, candidateBits.cols - 1) / 255;
    // try to indentify the marker
    if(!dictionary.identify(onlyBits, idx, nrotations, params.errorCorrectionRate))
        return 0;
    return typ;



}
/**
  * @brief Return number of erroneous bits in border, i.e. number of white bits in border.
  */
int MarkerDetector::getBorderErrors(const cv::Mat &bits, int markerSize, int borderSize) {
    int sizeWithBorders = markerSize + 2 * borderSize;
    int totalErrors = 0;
    for(int y = 0; y < sizeWithBorders; y++) {
        for(int k = 0; k < borderSize; k++) {
            if(bits.ptr<unsigned char>(y)[k] != 0) totalErrors++;
            if(bits.ptr<unsigned char>(y)[sizeWithBorders - 1 - k] != 0) totalErrors++;
        }
    }
    for(int x = borderSize; x < sizeWithBorders - borderSize; x++) {
        for(int k = 0; k < borderSize; k++) {
            if(bits.ptr<unsigned char>(k)[x] != 0) totalErrors++;
            if(bits.ptr<unsigned char>(sizeWithBorders - 1 - k)[x] != 0) totalErrors++;
        }
    }
    return totalErrors;
}
/**
 * @brief Refines the corners by fitting a line to each marker side and intersecting adjacent lines.
 *
 * Same approach as AprilTag. For each side, points spread along the whole side (avoiding the corners,
 * which are the least reliable region) are moved along the side normal to the gradient-weighted edge
 * position. A line is fitted to them and the corners are recomputed as the intersections of adjacent
 * lines. Two passes are done: a coarse one starting from the polygon corners and a fine one sampling a
 * narrower band around the lines of the first pass. The corners of a marker are left unchanged if the
 * refinement fails or moves them too far; refined[i] tells whether markers[i] was refined.
 */
void MarkerDetector::refineCornersEdges(const cv::Mat &im_grey, std::vector<FiducialMarker> &markers, const DetectionParameters &params, std::vector<uchar> &refined){
    refined.assign(markers.size(), 0);
    if (markers.empty()) return;
    // number of bit cells per side (marker bits + border), per dictionary
    std::map<int, int> nCellsDict;
    for (const auto &m : markers)
        if (!nCellsDict.count(m.dictionary))
            nCellsDict[m.dictionary] = getPredefinedDictionary(m.dictionary).markerSize + 2 * params.markerBorderBits;

    auto refineRange = [&](const cv::Range &r) {
        const int nIterations = 2;
        const float stepLength = 0.5f;                     // sampling step along the normal (pixels)
        const int gradOffset = 4;                          // gradient computed between samples 2 px apart
        const float grange = 0.5f * gradOffset * stepLength;
        const float fineRange = 1.5f;                      // search range of the second pass (lines are already close)
        float profile[32];

        for (int mi = r.start; mi < r.end; mi++) {
            FiducialMarker &m = markers[mi];
            // search range along the normal: limited to half a bit cell so inner bits do not interfere
            const int nCells = nCellsDict.at(m.dictionary);
            double side = 0;
            for (int i = 0; i < 4; i++) side += cv::norm(m.corners[i] - m.corners[(i + 1) % 4]);
            side /= 4;
            const float range = std::max(1.5f, std::min(3.f, float(side / nCells) * 0.5f));

            cv::Point2f corners[4] = {m.corners[0], m.corners[1], m.corners[2], m.corners[3]};
            bool valid = true;
            for (int it = 0; it < nIterations && valid; it++) {
                // first pass: coarse (half the samples) from the polygon corners; second pass: all the
                // samples in a narrower band around the lines found in the first pass
                const bool coarse = it == 0;
                const float itRange = coarse ? range : std::min(range, fineRange);
                const int nSteps = int(2 * itRange / stepLength); // edge positions -itRange .. itRange
                const int nProfile = nSteps + gradOffset + 1;     // <= 17 samples
                cv::Vec4d lines[4]; // point (x,y) and unit normal (nx,ny) of the line of side i -> i+1
                for (int edge = 0; edge < 4 && valid; edge++) {
                    const cv::Point2f a = corners[edge], b = corners[(edge + 1) % 4];
                    const cv::Point2f d = b - a;
                    const float len = float(cv::norm(d));
                    if (len < 1) { valid = false; break; }
                    const cv::Point2f n(d.y / len, -d.x / len);

                    // gradient-weighted edge positions; dark->bright and bright->dark transitions are
                    // accumulated separately and the dominant one is used (supports both marker colors).
                    // Weighted line fit statistics relative to 'a' to keep the numbers small.
                    double W[2] = {0, 0}, Sx[2] = {0, 0}, Sy[2] = {0, 0}, Sxx[2] = {0, 0}, Sxy[2] = {0, 0}, Syy[2] = {0, 0};
                    int N[2] = {0, 0};
                    const int nsamples = coarse ? std::max(8, int(len / 16)) : std::max(16, int(len / 8));
                    for (int s = 0; s < nsamples; s++) {
                        const float alpha = float(1 + s) / float(nsamples + 1);
                        const cv::Point2f p0 = d * alpha;  // relative to a
                        const cv::Point2f start = a + p0 + n * (-itRange - grange);
                        const cv::Point2f step = n * stepLength;
                        for (int j = 0; j < nProfile; j++) profile[j] = getSubpixelValue(im_grey, start + step * float(j));
                        float Mn[2] = {0, 0}, Mw[2] = {0, 0};
                        for (int k = 0; k <= nSteps; k++) {
                            const float g = profile[k + gradOffset] - profile[k];
                            const int pol = g > 0 ? 0 : 1;
                            const float w = g * g;
                            Mn[pol] += w * (-itRange + k * stepLength);
                            Mw[pol] += w;
                        }
                        for (int pol = 0; pol < 2; pol++) {
                            if (Mw[pol] <= 0) continue;
                            const double x = p0.x + n.x * Mn[pol] / Mw[pol], y = p0.y + n.y * Mn[pol] / Mw[pol], w = Mw[pol];
                            W[pol] += w; Sx[pol] += w * x; Sy[pol] += w * y;
                            Sxx[pol] += w * x * x; Sxy[pol] += w * x * y; Syy[pol] += w * y * y;
                            N[pol]++;
                        }
                    }
                    const int pol = W[0] >= W[1] ? 0 : 1;
                    if (N[pol] < 3) { valid = false; break; }

                    // weighted total least squares line fit
                    const double Ex = Sx[pol] / W[pol], Ey = Sy[pol] / W[pol];
                    const double Cxx = Sxx[pol] / W[pol] - Ex * Ex, Cxy = Sxy[pol] / W[pol] - Ex * Ey, Cyy = Syy[pol] / W[pol] - Ey * Ey;
                    const double normalTheta = 0.5 * std::atan2(-2 * Cxy, Cyy - Cxx);
                    lines[edge] = cv::Vec4d(a.x + Ex, a.y + Ey, std::cos(normalTheta), std::sin(normalTheta));
                }
                if (!valid) break;

                // corner i+1 is the intersection of line i and line i+1
                cv::Point2f newCorners[4];
                for (int i = 0; i < 4 && valid; i++) {
                    const cv::Vec4d &l1 = lines[i], &l2 = lines[(i + 1) % 4];
                    // n1 . x = n1 . p1  ;  n2 . x = n2 . p2
                    const double c1 = l1[2] * l1[0] + l1[3] * l1[1];
                    const double c2 = l2[2] * l2[0] + l2[3] * l2[1];
                    const double det = l1[2] * l2[3] - l1[3] * l2[2];
                    if (std::fabs(det) < 1e-3) { valid = false; break; }
                    newCorners[(i + 1) % 4] = cv::Point2f(float((c1 * l2[3] - c2 * l1[3]) / det),
                                                          float((l1[2] * c2 - l2[2] * c1) / det));
                }
                // reject the refinement if any corner moves too far from its initial estimate or leaves
                // the image (possible for markers touching the border; later cornerSubPix calls require
                // the corners inside the image)
                for (int i = 0; i < 4 && valid; i++)
                    if (cv::norm(newCorners[i] - m.corners[i]) > 2 * range ||
                        !(newCorners[i].x >= 0 && newCorners[i].y >= 0 &&
                          newCorners[i].x <= float(im_grey.cols - 1) && newCorners[i].y <= float(im_grey.rows - 1)))
                        valid = false;
                if (valid) std::copy(newCorners, newCorners + 4, corners);
            }
            if (valid) {
                std::copy(corners, corners + 4, m.corners.begin());
                refined[mi] = 1;
            }
        }
    };
    // markers are independent; only parallelize when there are enough to pay the overhead
    if (markers.size() >= 16)
        cv::parallel_for_(cv::Range(0, int(markers.size())), refineRange, double(markers.size()) / 8);
    else
        refineRange(cv::Range(0, int(markers.size())));
}

FiducialMarker  MarkerDetector::sort( const  FiducialMarker &marker){
    FiducialMarker res_marker=marker;
    aruco2::detail::sortCornersClockwise(res_marker.corners);
    return res_marker;
}

/**
 * @brief Traces the contours of a binary image using our visited aware Tracing algorithm.
 *
 * @param padded_io input binary image. It will be modified!
 *
 * This function scans a binary image (foreground as 255, background as 0) and
 * finds the external boundaries of all distinct objects.
 */
std::vector<std::vector<cv::Point>> MarkerDetector::visitedAwareTracingContour(cv::Mat &padded_io, size_t minSize, float maxRevisited ) {
    if (padded_io.empty() || padded_io.type() != CV_8UC1) return {};
    // 1. Fast Initialization and Padding
    int rows = padded_io.rows;
    int cols = padded_io.cols;
    int32_t step = (int32_t)padded_io.step;
    uchar* data = padded_io.data;
    // Fast clear of top and bottom rows
    memset(data, 0, cols);
    memset(data + (rows - 1) * step, 0, cols);
    // Fast clear of left and right columns
    for (int r = 1; r < rows - 1; ++r) {
        uchar* row_ptr = data + r * step;
        row_ptr[0] = 0;
        row_ptr[cols - 1] = 0;
    }
    // 2. Precompute Neighbor Offsets based on image stride This removes the need for Point arithmetic in the loop
    const int offsets[16]={-1,-step-1,-step,-step+1,1,step+1,step,step-1, -1,-step-1,-step,-step+1,1,step+1,step,step-1, };
    // Use static tables to avoid initialization overhead on every call // 8-connectivity offsets relative to center (0,0) // Order: W, NW, N, NE, E, SE, S, SW
    const int dx[8] = { -1, -1,  0,  1, 1, 1, 0, -1 }, dy[8] = {  0, -1, -1, -1, 0, 1, 1,  1 };
    // Pre-allocate results
    std::vector<std::vector<cv::Point>> contours;contours.reserve(2048);
    std::vector<cv::Point> buffer;buffer.reserve(2048);
    const uchar FOREGROUND = 255, BACKGROUND = 0,VISITED = 100;
    // 3. Scanning Loop
    // We iterate using raw pointers for maximum speed
    int rowStep=1;//std::max(1,int(minSize/6));
    for (int r = 1; r < rows - 1; r+=rowStep) {
        uchar* row_ptr = data + r * step;
        for (int c = 1; c < cols - 1;  ) {
            ////findStartContourPoint
            {
#if (CV_SIMD || CV_SIMD_SCALABLE)
                cv::v_uint8 v_zero = cv::vx_setzero_u8();
                for (; c <= cols - cv::VTraits<cv::v_uint8>::vlanes(); c+= cv::VTraits<cv::v_uint8>::vlanes())
                {
                    cv::v_uint8 vmask = (cv::v_ne(cv::vx_load((uchar*)(row_ptr + c)), v_zero));
                    if (v_check_any(vmask))
                    {
                        c += v_scan_forward(vmask);
                        break;
                    }
                }
#endif
                //process last tail
                for (; c < cols && !row_ptr[c]; ++c) ;//last tail
            }
            if( c==cols) break;//reached end of row
            if (row_ptr[c] == FOREGROUND ) {// --- 4. Tracing Loop  if is foreground
                buffer.clear();
                int curr_x = c, curr_y = r,search_idx = 1 ;
                uchar* curr_ptr = row_ptr + c,*start_ptr=curr_ptr;
                size_t ntimesRevisited=0;
                do {
                    buffer.emplace_back(curr_x, curr_y);// Add point
                    *curr_ptr = VISITED;// Mark as visited
                    //showImage(padded);
                    // Search for next foreground pixel. We search 8 neighbors starting from search_idx
                    for (int i = 0; i < 8; ++i) {
                        int idx = search_idx + i; // index into offsets (0..15)
                        uchar* neighbor = curr_ptr + offsets[idx]; // Fast pointer arithmetic
                        if (*neighbor != BACKGROUND) {
                            // Found next boundary pixel
                            curr_ptr = neighbor;
                            int dir = (idx & 7);                             // Update Integer Coordinates using the small static tables(Use modulo 8 to get the distinct direction 0-7)
                            int next_x=curr_x+dx[dir], next_y=curr_y+dy[dir];
                            ntimesRevisited+= int(*neighbor == VISITED);
                            curr_x = next_x;curr_y = next_y;
                            search_idx = (dir + 5) & 7;
                            break;
                        }
                    }
                } while (curr_ptr != start_ptr );
                size_t bufsize=buffer.size();
                if (ntimesRevisited<= float(bufsize)*maxRevisited && bufsize >= minSize) {
                    contours.push_back(buffer);
                }
            }
            c++;//move to next pixel
            ////findEndContourPoint
            if ( row_ptr[c]){
                {
#if (CV_SIMD || CV_SIMD_SCALABLE)

                    cv::v_uint8 v_zero = cv::vx_setzero_u8();
                    for (; c <=  cols - cv::VTraits<cv::v_uint8>::vlanes(); c += cv::VTraits<cv::v_uint8>::vlanes())
                    {
                        cv::v_uint8 vmask = (cv::v_eq(cv::vx_load((uchar*)(row_ptr + c)), v_zero));
                        if (cv::v_check_any(vmask))
                        {
                            c += cv::v_scan_forward(vmask);
                            break;
                        }
                    }
#endif
                }
                for (; c < cols && row_ptr[c]; ++c) ;//last tail
            }
        }
    }
    return contours;
}

void MarkerDetector::thres255Adaptive(cv::Mat &in,cv::Mat &out,int off,int thres){
    cv::boxFilter( in, out, in.type(), cv::Size(off*2+1, off*2+1),
                  cv::Point(-1,-1), true, 4 );

    for(int i = 0; i < in.rows; i++ )
    {
        const uchar* sdata = in.ptr(i);
        uchar* ddata = out.ptr(i);
        for(int j = 0; j < in.cols; j++ )
            ddata[j] = ((ddata[j]-thres  )< sdata[j]) *255;
    }

}


//////////////////////////////////// BOARD

std::vector<FiducialMarker> detect(DictionaryType dictionary, cv::Mat & src_gray,cv::Mat & thresImage,   int erosionIt,    const DetectionParameters &params){

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, cv::Size(3, 3));
    cv::erode(thresImage, thresImage, kernel,{-1,-1},erosionIt);
    return MarkerDetector::detect(src_gray,{dictionary},params,nullptr,thresImage);
}

int cornerMaxDistance(const FiducialMarker &m1,const FiducialMarker &m2)
{
    int md=0;
    for(int i=0;i<4;i++){
        int d=int((m1.corners[i].x-m2.corners[i].x)*(m1.corners[i].x-m2.corners[i].x)+(m1.corners[i].y-m2.corners[i].y)*(m1.corners[i].y-m2.corners[i].y));
        if(d>md) md=d;
    }
    return md;
}
std::vector<FiducialMarker> detectBWMarkers(cv::Mat &src_gray,DictionaryType dictionary,const DetectionParameters &params={}){


    std::vector<FiducialMarker>  markers_black,markers_white;
    cv::Mat thresImage;

    //BLACK MARKERS
    cv::boxFilter( src_gray, thresImage, src_gray.type(), cv::Size(25,25),cv::Point(-1,-1), true, cv::BORDER_REPLICATE|cv::BORDER_ISOLATED );
    thresImage=thresImage-src_gray;
    cv::threshold(thresImage, thresImage, 3, 255, cv::THRESH_BINARY);
    //determine how many erosion iterations we will do, depending on the size of the image
    int maxErodeIterations= std::max(2, int( (2.*src_gray.cols/2000.)+0.5));
     std::vector<std::vector<FiducialMarker>  > markers_blackv(maxErodeIterations);
    cv::Range range(1, maxErodeIterations);
    cv::parallel_for_(range, [&](const cv::Range& r) {
        for(int i=r.start;i<r.end;i++){
            cv::Mat thres=thresImage.clone();
            // black markers. The erosion shrinks them in the thresholded image, but detect() refines
            // the corners on the grey image (edge fitting / cornerSubPix), so they already lie on the
            // true marker edges and must not be expanded again.
            markers_blackv[i]=detect(dictionary,src_gray,thres,i,params);
        }
    });

    //merge them all into markers_black
    for(const auto &v:markers_blackv){
        for(const auto &m:v){
            markers_black.push_back(m);
        }
    }
    //now, we need to merge the different markers
    if(markers_blackv.size()>1){

        std::vector<FiducialMarker> unduplicated;
        /// REMOVAL OF INNER DUPLICATED DETECTIONS OF THE SAME MARKER(INNER AND OUTER BORDER)
        std::sort(markers_black.begin(), markers_black.end(),[](const FiducialMarker &a,const FiducialMarker &b){return a.id<b.id;});
        std::vector<bool> toRemove(markers_black.size(), false);
        for (int i = 0; i < int(markers_black.size()) - 1; i++)
        {
            for (int j = i + 1; j < int(markers_black.size()) && !toRemove[i]; j++)
            {
                if (markers_black[i].id == markers_black[j].id )
                {
                    if( cornerMaxDistance(markers_black[i],markers_black[j])<100)
                        toRemove[i]=true;
                }
            }
        }
        //now move to DetectedMarkers these not marked for removal
        for (unsigned int i = 0; i < markers_black.size(); i++)
            if (!toRemove[i]) unduplicated.push_back(markers_black[i]);
        markers_black=unduplicated;
    }


    //    markers_black=detect(board.dictionary,src_gray,thresImage,erodeIterations);//black markers





    ///WHITE MARKERS
    cv::boxFilter( src_gray, thresImage, src_gray.type(), cv::Size(15,15),cv::Point(-1,-1), true, cv::BORDER_REPLICATE|cv::BORDER_ISOLATED );
    thresImage=thresImage-src_gray;
    cv::threshold(thresImage, thresImage, 3, 255, cv::THRESH_BINARY);


    //draw a line between opposite corners to break the continous contour of the white markers, which will help to detect them.
    for(auto m:markers_black){
        auto n02=m[2]-m[0];
        auto n02norm=cv::norm(n02);
        auto p0=m[0]-(n02/n02norm)* (n02norm/8);
        auto p1=m[0]+(n02/n02norm)* (n02norm/8);
        cv::line(thresImage,p0,p1,cv::Scalar::all(255),2);
        p0=m[2]-(n02/n02norm)* (n02norm/8);
        p1=m[2]+(n02/n02norm)* (n02norm/8);
        cv::line(thresImage,p0,p1,cv::Scalar::all(255),2);

        //same for the other diagonal
        auto n13=m[3]-m[1];
        auto n13norm=cv::norm(n13);
        p0=m[1]-(n13/n13norm)* (n13norm/8);
        p1=m[1]+(n13/n13norm)* (n13norm/8);
        cv::line(thresImage,p0,p1,cv::Scalar::all(255),2);
        p0=m[3]-(n13/n13norm)* (n13norm/8);
        p1=m[3]+(n13/n13norm)* (n13norm/8);
        cv::line(thresImage,p0,p1,cv::Scalar::all(255),2);
    }
    thresImage=255-thresImage;
    cv::Mat src_gray_inv = 255 - src_gray;
    markers_white = detect(dictionary, src_gray_inv, thresImage, 1,params); // white markers


    // Combine results from both
    std::vector<FiducialMarker> allMarkers;
    allMarkers.reserve(markers_black.size() + markers_white.size());
    allMarkers.insert(allMarkers.end(), markers_black.begin(), markers_black.end());
    allMarkers.insert(allMarkers.end(), markers_white.begin(), markers_white.end());

    return allMarkers;
}
std::vector<std::vector<int>> getConnectedComponents(cv::Mat graph_8uc1) {
    int n = graph_8uc1.rows;
    std::vector<bool> visited(n, false);
    std::vector<std::vector<int>> components;

    // Ensure the matrix is square
    if (n != graph_8uc1.cols) {
        return components;
    }

    for (int i = 0; i < n; ++i) {
        if (!visited[i]) {
            // Start of a new connected component
            std::vector<int> currentComponent;
            std::queue<int> q;

            q.push(i);
            visited[i] = true;

            while (!q.empty()) {
                int u = q.front();
                q.pop();
                currentComponent.push_back(u);

                // Check the row in the adjacency matrix for neighbors
                // Using ptr<uchar> for faster row access than .at<uchar>
                const uchar* rowPtr = graph_8uc1.ptr<uchar>(u);
                for (int v = 0; v < n; ++v) {
                    if (rowPtr[v] != 0 && !visited[v]) {
                        visited[v] = true;
                        q.push(v);
                    }
                }
            }
            components.push_back(currentComponent);
        }
    }

    return components;
}

// radius-search structure over the corners of the markers: point m*4+c is corner c of marker m
static aruco2::detail::PointGrid buildCornerGrid(const std::vector<FiducialMarker> &markers, float radius) {
    std::vector<cv::Point2f> corners;
    corners.reserve(markers.size()*4);
    for(const auto &m:markers){
        CV_Assert(m.corners.size()==4);
        for(const auto &c:m.corners){
            corners.push_back(c);
        }
    }
    return aruco2::detail::PointGrid(corners, radius);
}
//returns a set of markers that are connected, i.e. that have at least one corner closer than a threshold.
std::vector<std::vector<FiducialMarker>> connectedMarkerComponents(const std::vector<FiducialMarker> &markers){
    const float threshold=10.0f;
    auto cornerGrid=buildCornerGrid(markers, threshold);

    cv::Mat  graph((int)markers.size(), (int)markers.size(), CV_8UC1, cv::Scalar(0));

    //now, for each corner, find the neighbors closer than a threshold
    for(size_t m=0;m<markers.size();m++){
        for(int i=0;i<4;i++){
            std::vector<int> indices;
            int n=cornerGrid.radiusSearch(markers[m][i], threshold*threshold, 4*(int)markers.size(), indices);
            for(int x=0;x<n;x++){
                int idx=indices[x];
                graph.at<uchar>((int)m,idx/4)=1;
                graph.at<uchar>(idx/4,(int)m)=1;
            }
        }
    }

    //std::cout<<"Graph:\n"<<graph<<std::endl;
    //obtain the different connected components available
    auto ccomps=getConnectedComponents(graph);


    //now, for each component, obtain the corresponding markers
    std::vector<std::vector<FiducialMarker>> res;
    for(const auto &comp:ccomps){
        res.push_back({});
        for(auto idx:comp){
            res.back().push_back(markers[idx]);
        }
    }
    return res;
}


//given a marker id and one of its corners, return the global corner id of that corner, which is a unique id for that corner in the whole board,

int getGlobalCornerID(int marker_id, int corner_id,const  cv::Size &bSize,const std::vector<int> &ids)
{


    auto getIdPos=[&](int id) -> std::pair<int, int>
    {
        auto it=std::find(ids.begin(),ids.end(),id);
        if(it==ids.end()) return {-1,-1};
        int idx=(int)std::distance(ids.begin(),it);
        int row = idx / bSize.width;
        int col = idx % bSize.width;
        return {row, col};
    };

    //obtain the row, col of the marker_id
    auto row_col=getIdPos(marker_id);
    if(corner_id<=1){
        return (bSize.width+1) *row_col.first +  row_col.second+  corner_id;
    }
    else if(corner_id==2){
        return (bSize.width+1) *(row_col.first+1) +  row_col.second+ 1;
    }
    else  {
        return (bSize.width+1) *(row_col.first+1) +  row_col.second;

    }
}

//opposite of getGlobalCornerID, given a global corner id, return the marker ids and corner ids of that corner

std::vector<std::pair<int,int>> getMarkerCornersFromGlobalCornerID( int gid,cv::Size bSize,const std::vector<int> &ids)
{
    auto getId=[&](int row, int col)->int
    {
        if(row<0 || row>=bSize.height || col<0 || col>=bSize.width) return -1;
        int idx=row*bSize.width+col;
        return ids[idx];
    };
    std::vector<std::pair<int,int>> result;
    const int W = bSize.width;

    // Decompose gid into (cr, cc) in the (H+1) x (W+1) corner grid.
    // Inverse of  gid = (W+1) * cr + cc  used in getGlobalCornerID.
    const int cr = gid / (W + 1);
    const int cc = gid % (W + 1);

    // Up to 4 markers share a global corner. Sort order: 0=TL, 1=TR, 2=BR, 3=BL.
    // Board.getId() returns -1 for out-of-range (row,col), so it doubles as a bounds check.
    int id;

    // Marker at (cr, cc) sees this point as its top-left (0)
    id = getId(cr,     cc);
    if (id != -1) result.emplace_back(id, 0);

    // Marker at (cr, cc-1) sees this point as its top-right (1)
    id = getId(cr,     cc - 1);
    if (id != -1) result.emplace_back(id, 1);

    // Marker at (cr-1, cc-1) sees this point as its bottom-right (2)
    id = getId(cr - 1, cc - 1);
    if (id != -1) result.emplace_back(id, 2);

    // Marker at (cr-1, cc) sees this point as its bottom-left (3)
    id = getId(cr - 1, cc);
    if (id != -1) result.emplace_back(id, 3);

    return result;
}

}

namespace cv {
namespace aruco2 {

std::vector<FiducialMarker> detectFiducialMarkers(InputArray image,const std::vector<DictionaryType> &dictionaries,const DetectionParameters &detectorParams){
    CV_Assert(!image.empty());
    CV_Assert(detectorParams.detectColorMode >= 0 && detectorParams.detectColorMode <= 2);
    if (image.isUMat() && cv::ocl::useOpenCL()) {
        return MarkerDetector::detect(image.getUMat(), dictionaries, detectorParams);
    }
    return MarkerDetector::detect(image.getMat(), dictionaries, detectorParams);
}
std::vector<FiducialMarker> detectFiducialMarkers(InputArray image,DictionaryType dictionary,const DetectionParameters &detectorParams){
    return detectFiducialMarkers(image,std::vector<DictionaryType>{dictionary},detectorParams);
}



void getFiducialMarkerImage(OutputArray _img, DictionaryType dictionary, int id, int bitSize, bool externalBorder){

    //assert marker size >sidePixels
    const Dictionary &dict=getPredefinedDictionary(dictionary);
    CV_Assert(bitSize > 0);

    cv::Mat marker;
    dict.getMarkerBits(id).convertTo(marker, CV_8UC1, 255.0);
    cv::Mat markerWithBorders;
    if(externalBorder){
        markerWithBorders.create(marker.rows+4,marker.cols+4,CV_8UC1);
        markerWithBorders=255;
        markerWithBorders(cv::Rect(1,1,marker.cols+2,marker.rows+2))=0;
        cv::Rect roi(2,2,marker.cols,marker.rows);
        marker.copyTo(markerWithBorders(roi));
    }
    else{
        markerWithBorders.create(marker.rows+2,marker.cols+2,CV_8UC1);
        markerWithBorders=0;
        cv::Rect roi(1,1,marker.cols,marker.rows);
        marker.copyTo(markerWithBorders(roi));
    }
    int sidePixels=markerWithBorders.cols*bitSize;
    _img.create(sidePixels, sidePixels, CV_8UC1);
     cv::resize(markerWithBorders, _img, cv::Size(sidePixels, sidePixels), 0, 0, cv::INTER_NEAREST);
 }

void drawFiducialMarkers(InputOutputArray _image, const std::vector<FiducialMarker> &markers, Scalar borderColor) {
    cv::Mat image = _image.getMat();
    Scalar cornerColor(255 - borderColor[0], borderColor[1], borderColor[2]);
    Scalar textColor  (255 - borderColor[0], 255 - borderColor[1], 255 - borderColor[2]);

    int thickness= (int)(0.5+ std::max(float(3),3 * float(image.cols)/float(1920.)));//adjust thickness to image dimensions
    for (const auto &marker : markers) {
        if (marker.corners.size() != 4) continue;
        // draw 4 sides
        for (int j = 0; j < 4; j++)
            cv::line(image, cv::Point(marker.corners[j]), cv::Point(marker.corners[(j+1)%4]), borderColor, thickness);
        // highlight first corner to show orientation
        cv::circle(image, cv::Point(marker.corners[0]), 3, cornerColor, -1);
        // draw id at the marker center
        cv::Point2f center(0, 0);
        for (const auto &c : marker.corners) center += c;
        center *= 0.25f;
        cv::putText(image, std::to_string(marker.id), cv::Point(center),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, thickness);
    }
}


void drawAxis(InputOutputArray image, InputArray cameraMatrix, InputArray distCoeffs,
              InputArray rvec, InputArray tvec, float length) {
    std::vector<cv::Point3f> axisPoints = {
        {0.f, 0.f, 0.f}, {length, 0.f, 0.f}, {0.f, length, 0.f}, {0.f, 0.f, length}
    };
    std::vector<cv::Point2f> projected;
    cv::projectPoints(axisPoints, rvec, tvec, cameraMatrix, distCoeffs, projected);
    cv::Mat img = image.getMat();
    cv::line(img, projected[0], projected[1], Scalar(0,   0, 255), 2); // X red
    cv::line(img, projected[0], projected[2], Scalar(0, 255,   0), 2); // Y green
    cv::line(img, projected[0], projected[3], Scalar(255, 0,   0), 2); // Z blue
}

void getSolvePnpPoints(const FiducialMarker &marker, OutputArray objPoints, OutputArray imgPoints, float markerSize  ){
    CV_Assert(marker.corners.size() == 4);
    std::vector<cv::Point3f> markerCorners={ {-markerSize/2.f,markerSize/2.f,0.f},{markerSize/2.f,markerSize/2.f,0.f},{markerSize/2.f,-markerSize/2.f,0.f},{-markerSize/2.f,-markerSize/2.f,0.f}};

    cv::Mat(markerCorners).copyTo(objPoints);
    cv::Mat(marker.corners).copyTo(imgPoints);
}



FiducialGridBoard detectFiducialGridBoard(InputArray image, cv::Size gridSize, DictionaryType dictionary,
            InputArray _ids){

    FiducialGridBoard board_;
    board_.gridSize=gridSize;
    board_.dictionary=dictionary;

    std::vector<int> ids;
    _ids.copyTo(ids);

    CV_Assert(gridSize.width > 0 && gridSize.height > 0  );
    CV_Assert(ids.empty() || (int)ids.size() == gridSize.area());
    CV_Assert(!image.empty());
    CV_Assert(image.depth() == CV_8U && (image.channels() == 1 || image.channels() == 3));
    //if ids is empty, we will consider all the ids in the dictionary up to gridSize.width*gridSize.height
    if(ids.empty()){
        int nMarkers=gridSize.width*gridSize.height;
        for(int i=0;i<nMarkers;i++){
            ids.push_back(i);
        }
    }

    //obtain the gray image
    cv::Mat src_gray;
    if(image.channels()==3)
        cvtColor(image, src_gray, cv::COLOR_BGR2GRAY);
    else src_gray=image.getMat();

    //detect all markers
    auto allMarkers=detectBWMarkers( src_gray,dictionary);
    //remove markers not belonging to the list of ids of the board
    allMarkers.erase(std::remove_if(allMarkers.begin(), allMarkers.end(),
                                    [ids](const FiducialMarker &m) {
                                        return std::find(ids.begin(), ids.end(), m.id) == ids.end();
                                    }), allMarkers.end());


    if(allMarkers.empty())return board_;



    //obtain the connected components
    std::vector<std::vector<FiducialMarker> > connected_markers=connectedMarkerComponents(allMarkers);

    //lets detect possible inconsistencies, i.e., markers in the wrong order, possibly belonging to another board configuration
    std::vector<std::vector<FiducialMarker> > consistent_connected_markers;
    for(auto &comp:connected_markers){
        int threshold=10;
        auto cornerGrid=buildCornerGrid(comp, (float)threshold);
        bool is_consistent=true;
        //for each corner, of each marker we will analyze its nearst neighbor. If is really connected, we will check if
        //the connection is consistent
        for(const auto &marker:comp){
            for(int c=0;c<4;c++){
                std::vector<int> indices;
                int nn=cornerGrid.radiusSearch(marker[c], (float)(threshold*threshold), (int)marker.size(), indices);
                for(int ix=0;ix<nn;ix++){
                    int idx=indices[ix];
                    if(comp[idx/4].id==marker.id) continue;//same marker
                    //check if the connection is consistent, i.e., if the global corner ids are the same
                    int gid1=getGlobalCornerID(marker.id,c,gridSize,ids);
                    int gid2=getGlobalCornerID(comp[idx/4].id,idx%4,gridSize,ids);
                    if(gid1!=gid2){
                        CV_LOG_WARNING(nullptr, "Marker " << marker.id << " corner " << c << " connected to marker " << comp[idx/4].id << " corner " << (idx%4) << " but global corner ids differ: " << gid1 << " vs " << gid2);
                        is_consistent=false;
                    }
                }
            }
            if(!is_consistent) break;
        }
        if(is_consistent)
            consistent_connected_markers.push_back(comp);
    }

    if(consistent_connected_markers.empty())return board_;

    //select the one with more markers belonging to the board (at least 2)
    std::vector<FiducialMarker> connected_markers_filtered;
    for(const auto &comp:consistent_connected_markers){
        size_t validMarkers=0;
        for(const auto &m:comp){
            if(std::find(ids.begin(),ids.end(),m.id)!=ids.end()){
                validMarkers++;
            }
        }
        if(validMarkers>connected_markers_filtered.size() && validMarkers>=2){
            connected_markers_filtered=comp;
        }
    }


    if(connected_markers_filtered.empty()) return board_;
    allMarkers=connected_markers_filtered;

    //now, lets focus on the global corners. Unify the corners for subpixel analysis
    //first, obtain the average position for each global corner id found
    std::map<int,std::pair<cv::Point2f,int> > global_corners;
    for(const auto &m:allMarkers){
        for(int c=0;c<4;c++){
            int gid=getGlobalCornerID(m.id,c,gridSize,ids);
            if (global_corners.find(gid)==global_corners.end())
                global_corners[gid]={m[c],1};
            else{
                auto &p=global_corners[gid];
                p.first+=m[c];
                p.second++;
            }
        }
    }
    //now, average
    for(auto &gc:global_corners)
        gc.second.first=gc.second.first / float(gc.second.second);

    //////  subpixel corner refinement
    // compute the window size for the subpixel refinement based on the size of the markers. Bigger makers, bigger search zone
    double avrgLen=0;
    for(const auto &m:allMarkers){
        for(int i=0;i<4;i++){
            avrgLen+=cv::norm(m[i]-m[(i+1)%4]);
        }
    }
    avrgLen/=4*allMarkers.size();
    //here is the formula to compute the half window size
    int halfwsize= std::min(int(3* std::max(1.f,float(avrgLen)/float(34) )),9);

    //add the global corners to a single vector
    std::vector<cv::Point2f> Corners;
    for (const auto &m:global_corners)
        Corners.push_back(m.second.first);
    //refine the corners
    cv::cornerSubPix(src_gray, Corners, cv::Size(halfwsize,halfwsize), cv::Size(-1, -1),cv::TermCriteria( cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, 0.005));
    // copy back to the global corners
    int idex=0;
    for(auto &gc:global_corners){
        gc.second.first=Corners[idex++];
    }

    //now, assign the refined global corner positions back to the markers
    for(auto it_gc = global_corners.begin(); it_gc != global_corners.end(); ++it_gc){
        int gid = it_gc->first;
        cv::Point2f corner_c = it_gc->second.first;
        //find in how many markers it is involved
        auto marker_corners = getMarkerCornersFromGlobalCornerID(gid,gridSize,ids);
        for(auto it_mc = marker_corners.begin(); it_mc != marker_corners.end(); ++it_mc){
            int markerid = it_mc->first;
            int cornerid = it_mc->second;
            //see if the makrer id is detected
            auto markerid_copy=markerid;//capturing markerid only in C++20, lets use a copy for prev compilers
            auto it=std::find_if(allMarkers.begin(),allMarkers.end(),[markerid_copy](const FiducialMarker &m){return m.id==markerid_copy;});
            if(it!=allMarkers.end()){
                (*it).corners[cornerid]=corner_c;
            }
        }
    }


    //FINALLY. Populate board with the results

    board_.markers=allMarkers;

    //copy results to output arrays
    std::vector<int> gidv;
    std::vector<cv::Point2f> gcorners;
    for(auto it_gc = global_corners.begin(); it_gc != global_corners.end(); ++it_gc){
        board_.detectedBoardCorners.push_back({it_gc->first,it_gc->second.first});
        // gidv.push_back(it_gc->first);
        // gcorners.push_back(it_gc->second.first);
    }

     return board_;
}


void getFiducialGridBoardImage(OutputArray img, Size bSize, DictionaryType dictionary,
                        int bitSize , InputArray _ids  ){
    CV_Assert(bSize.width > 0 && bSize.height > 0 && bitSize > 0);
    std::vector<int> ids;
    _ids.copyTo(ids);
    const Dictionary &dictInstance=getPredefinedDictionary(dictionary);
    int nmarkers=bSize.area();
    if(nmarkers > dictInstance.bytesList.rows)
        CV_Error(cv::Error::StsBadArg, "Number of markers exceeds the number of markers in the dictionary");
    CV_Assert(ids.empty() || (int)ids.size() == nmarkers);
    //if ids is empty, lets populate it
    if(ids.empty()){
        for(int i=0;i<nmarkers;i++){
            ids.push_back(i);
        }
    }

    int markerSizePix=dictInstance.markerSize *bitSize;
    int border=markerSizePix/4;
    cv::Size imgSize(markerSizePix*bSize.width + 2*border , markerSizePix*bSize.height+2*border);



    int markerIdx=0;
    cv::Mat outImage(imgSize, CV_8UC1,cv::Scalar(255));
    int startLineColor = 0;
    for(int y=0; y<bSize.height; y++){
        int curMarkerColor=startLineColor;
        for(int x= 0; x<bSize.width; x++,markerIdx++){
            cv::Mat markerImg;
            dictInstance.generateImageMarker(ids[markerIdx], markerSizePix, markerImg);
            int posX = x * markerSizePix + border;
            int posY = y * markerSizePix + border;
            if(curMarkerColor)
                markerImg=255-markerImg;
            markerImg.copyTo(outImage(cv::Rect(posX, posY, markerSizePix, markerSizePix)));
            curMarkerColor= curMarkerColor==1?0:1;
        }
        startLineColor=startLineColor==1?0:1;
    }

    for(int x=1;x<bSize.width;x+=2)
        cv::rectangle(outImage,cv::Rect(border+x*markerSizePix,0,markerSizePix,border),cv::Scalar::all(0),cv::FILLED);
    for(int x=bSize.height%2;x<bSize.width;x+=2)
        cv::rectangle(outImage,cv::Rect(border+x*markerSizePix,border+markerSizePix*bSize.height,markerSizePix,border),cv::Scalar::all(0),cv::FILLED);
    for(int y=1;y<bSize.height;y+=2)
        cv::rectangle(outImage,cv::Rect(0,border+y*markerSizePix,border,markerSizePix),cv::Scalar::all(0),cv::FILLED);
    for(int y=bSize.width%2;y<bSize.height;y+=2)
        cv::rectangle(outImage,cv::Rect(border+markerSizePix*bSize.width,border+y*markerSizePix,border,markerSizePix),cv::Scalar::all(0),cv::FILLED);

    cv::rectangle(outImage,cv::Rect(0,0,border,border),cv::Scalar::all(0),cv::FILLED);
    cv::rectangle(outImage,cv::Rect(outImage.cols-border,0,border,border),cv::Scalar::all(0),cv::FILLED);
    cv::rectangle(outImage,cv::Rect(0,outImage.rows-border,border,border),cv::Scalar::all(0),cv::FILLED);
    cv::rectangle(outImage,cv::Rect(outImage.cols-border,outImage.rows-border,border,border),cv::Scalar::all(0),cv::FILLED);
    //copy result to img
    outImage.copyTo(img);

}
  void drawFiducialGridBoard(InputOutputArray image, const FiducialGridBoard &board,
                       Scalar color,bool drawMarkerIds ){
      for(size_t i=0;i<board.detectedBoardCorners.size();i++){
          //draw a circle for each detected corner
          cv::circle(image,board.detectedBoardCorners[i].second,3,color,-1);
          //draw id

          std::stringstream s;
          s << "id=" << board.detectedBoardCorners[i].first;
          putText(image, s.str(), board.detectedBoardCorners[i].second-cv::Point2f(15,10) , FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
      }

      if(drawMarkerIds){
          for(auto m:board.markers){
              cv::Point2f center(0,0);
              for(const auto &c:m.corners) center+=c;
              center*=0.25f;
              std::stringstream s;
              s << m.id;
              putText(image, s.str(), center , FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,255)-color, 2);

          }

      }

  }

  void getSolvePnpPoints(const FiducialGridBoard &board, OutputArray objPoints, OutputArray imgPoints, float markerSize  ){

    std::vector<cv::Point3f> objectPoints;
    std::vector<cv::Point2f> imagePoints;
    for(const auto &gc:board.detectedBoardCorners){
        int gid=gc.first;
        int row = gid / (board.gridSize.width+1);
        int col = gid % (board.gridSize.width+1);
        cv::Point3f p3d;
        p3d.x = col * markerSize;
        p3d.y = row * markerSize;
        p3d.z = 0;
        objectPoints.push_back(p3d);
        imagePoints.push_back(gc.second);
    }
    cv::Mat(objectPoints).copyTo(objPoints);
    cv::Mat(imagePoints).copyTo(imgPoints);
  }

  void getDiamondImage(OutputArray img,const DictionaryType &dictionary, const cv::Vec4i &ids,int bitSize){
        getFiducialGridBoardImage(img,cv::Size(2,2),dictionary,bitSize,ids);
  }

   std::vector<Diamond> detectDiamonds(InputArray image, DictionaryType dictionary  ){
       CV_Assert(!image.empty());
       CV_Assert(image.depth() == CV_8U && (image.channels() == 1 || image.channels() == 3));
       cv::Mat src_gray;
       //obtain the gray image
       if(image.channels()==3)
           cvtColor(image, src_gray, cv::COLOR_BGR2GRAY);
       else src_gray=image.getMat();

       //detect all markers
       auto allMarkers=detectBWMarkers( src_gray,dictionary);

       if(allMarkers.empty())return {};
       //obtain the connected components
       std::vector<std::vector<FiducialMarker> > connected_markers=connectedMarkerComponents(allMarkers);

       //discard these that have more or less than 4 elements

       std::vector<Diamond> diamonds_detected;
       const float threshold=10*10; // squared distance
       std::vector<int> indices;


       for(const auto &comp:connected_markers){
           if(comp.size()!=4) continue;
           //make sure they   share 3 corners
           auto cornerGrid=buildCornerGrid(comp, 10.f);
           int totalSharedCorners=0,cornerWithMostSharedCorners=-1;
           std::pair<int,int> centralCorner;//this is the central poisition, that let us know the order of the markers in the diamond
           for(size_t m=0;m<comp.size();m++){
               auto &marker=comp[m];
               for(int c=0;c<4;c++){
                   int nn=cornerGrid.radiusSearch(marker[c], threshold, 4, indices);
                   //  std::cout<<"nn="<<nn<<" for marker "<<marker.id<<" corner "<<c<<std::endl;
                   totalSharedCorners+=nn-1;
                   if( nn>cornerWithMostSharedCorners)
                   {
                       cornerWithMostSharedCorners=nn;
                       centralCorner={(int)m,c};
                   }
               }
           }
           // std::cout<<"Component with markers "<<comp[0].id<<","<<comp[1].id<<","<<comp[2].id<<","<<comp[3].id<<" has "<<totalSharedCorners<<" shared corners"<<std::endl;
           // std::cout<<"Central corner is marker "<<centralCorner.first<<" corner "<<centralCorner.second<<" with "<<cornerWithMostSharedCorners<<" shared corners"<<std::endl;
           if(totalSharedCorners!=20) continue;

           //find the diamon id eximiing the poition of the central corner, which is the one with more shared corners.
           cv::Vec4i diamondIds;
           int nn=cornerGrid.radiusSearch(comp[centralCorner.first][centralCorner.second], threshold, 4, indices);
           // the 4 markers must meet at the central corner, each with a different corner
           if(nn!=4) continue;
           bool idAssigned[4]={false,false,false,false};
           int markerAtPosition[4]={-1,-1,-1,-1}; // index in comp of the marker at each id position
           bool validCentre=true;
           for(int i=0;i<nn;i++){

               int markerIdx=indices[i]/4;
               int cornerIdx=indices[i]%4;

               int idIndex;
               if( cornerIdx==2) idIndex=0;
               else if(cornerIdx==3) idIndex=1;
               else if(cornerIdx==1) idIndex=2;
               else idIndex=3;
               if(idAssigned[idIndex]) { validCentre=false; break; }
               idAssigned[idIndex]=true;
               diamondIds[idIndex]=comp[markerIdx].id;
               markerAtPosition[idIndex]=markerIdx;

           }
           if(!validCentre) continue;

           // corners shared by several markers (edge and central corners) are averaged, as in
           // detectFiducialGridBoard, to give cornerSubPix a good starting point
           std::vector<cv::Point2f> board_corners(9, cv::Point2f(0.f, 0.f));
           std::vector<int> cornerCount(9, 0);
           const std::vector<int> diamondIdsVec{diamondIds[0],diamondIds[1],diamondIds[2],diamondIds[3]};
           bool validCorners=true;
           for(size_t m=0;m<comp.size() && validCorners;m++){
               for(int c=0;c<4;c++){
                   auto gid=getGlobalCornerID(comp[m].id,c, cv::Size(2,2),diamondIdsVec);
                   if(gid<0 || gid>=int(board_corners.size())) { validCorners=false; break; }
                   board_corners[gid]+=comp[m][c];
                   cornerCount[gid]++;
               }
           }
           for(size_t g=0;g<board_corners.size() && validCorners;g++){
               if(cornerCount[g]==0) validCorners=false;
               else board_corners[g]*=1.f/float(cornerCount[g]);
           }
           if(!validCorners) continue;

           //lets apply a corner refinement to the corners. first, estimate average lenght

           // compute the window size for the subpixel refinement based on the size of the markers. Bigger makers, bigger search zone
           double avrgLen=0;
           for(auto m:comp){
               for(int i=0;i<4;i++){
                   avrgLen+=cv::norm(m[i]-m[(i+1)%4]);
               }
           }
           avrgLen/=4*comp.size();
           //here is the formula to compute the half window size
           int halfwsize= std::min(int(3* std::max(1.f,float(avrgLen)/float(34) )),9);
           //now, subpix
           cv::cornerSubPix(src_gray, board_corners, cv::Size(halfwsize,halfwsize), cv::Size(-1, -1),cv::TermCriteria( cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 12, 0.005));



           Diamond _tdiamond;
           _tdiamond.id=diamondIds;
           _tdiamond.dictionary=dictionary;
           // markers in the same order as Diamond::id (row by row from the top-left)
           _tdiamond.markers.clear();
           for(int q=0;q<4;q++) _tdiamond.markers.push_back(comp[markerAtPosition[q]]);
           _tdiamond.corners=board_corners;
           diamonds_detected.push_back(_tdiamond);
       }
       return diamonds_detected;
   }


   void drawDiamonds(InputOutputArray image, const std::vector<Diamond> &diamonds, Scalar color ,bool drawMarkerIds){
       for(const auto &d:diamonds){
           CV_Assert(d.corners.size() == 9);

           //draw lines between corners
           cv::line(image,cv::Point(d.corners[0]),cv::Point(d.corners[2]),color,2);
           cv::line(image,cv::Point(d.corners[2]),cv::Point(d.corners[8]),color,2);
           cv::line(image,cv::Point(d.corners[8]),cv::Point(d.corners[6]),color,2);
           cv::line(image,cv::Point(d.corners[6]),cv::Point(d.corners[0]),color,2);
           cv::Point2f center(0,0);
           for(size_t i=0;i<d.corners.size();i++){
               //draw a rect
               cv::rectangle(image,cv::Rect(d.corners[i]-cv::Point2f(3,3),cv::Size(6,6)),color,-1);
               center+=d.corners[i];
           }
           center/=float(d.corners.size());
           //draw its id (i)
           std::stringstream s;
           s << "id=" << d.id;
           putText(image, s.str(),center -cv::Point2f(50,10), FONT_HERSHEY_SIMPLEX, 0.5, color, 2);



           if(drawMarkerIds){
               for(auto m:d.markers){
                   std::stringstream ss;
                   ss <<   m.id;
                   cv::Point2f m_center(0,0);
                   for(const auto &c:m.corners) m_center+=c;
                   m_center*=0.25f;
                   putText(image, ss.str(), m_center , FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,255)-color, 2);
               }
           }
       }
   }
   void getSolvePnpPoints(const Diamond &diamond, OutputArray objPoints, OutputArray imgPoints, float markerSize  ){
       CV_Assert(diamond.corners.size() == 9);

       std::vector<cv::Point3f> objectPoints;
       std::vector<cv::Point2f> imagePoints;

       int idx=0;
       for(int row=0;row<3;row++){
           for(int col=0;col<3;col++,idx++){
               cv::Point3f p3d;
               p3d.x = (col - 1) * markerSize;
               p3d.y = (1 - row) * markerSize;
               p3d.z = 0;
               objectPoints.push_back(p3d);
               imagePoints.push_back(diamond.corners[idx]);
           }
       }

       cv::Mat(objectPoints).copyTo(objPoints);
       cv::Mat(imagePoints).copyTo(imgPoints);
   }
   std::vector<cv::aruco2::FiducialMarker> detectRArucoMarkers(InputArray image, cv::aruco2::DictionaryType dictionary ,
                                                               const cv::aruco2::DetectionParameters &detectorParams ){

       DetectionParameters params(detectorParams);
       params.gridBitSampling=true;//read the borders of the bit instead of the center
       params.detectColorMode=2;//detects both bw and wb markers
       return  detectFiducialMarkers(  image,dictionary,params);

   }
   void getRArucoMarkerImage(OutputArray img, cv::aruco2::DictionaryType dictionary , int id,int depth, int bitSize ,int innerBorders, bool externalBorder){
       CV_Assert(depth>=1);
       CV_Assert(innerBorders>=1);
       CV_Assert(bitSize>0);


       //first, create the canonical image
       std::vector<cv::Mat> canonicalImage(depth);
       getFiducialMarkerImage(canonicalImage[0],dictionary,id,1,true);

       int ntr=canonicalImage[0].rows+2*(innerBorders-1);
       int ntc=canonicalImage[0].cols+2*(innerBorders-1);
       cv::Mat bordered (ntr,ntc,canonicalImage[0].type(),cv::Scalar(255));
       cv::Mat roi=bordered(cv::Rect(innerBorders-1,innerBorders-1,canonicalImage[0].cols,canonicalImage[0].rows));
       canonicalImage[0].copyTo(roi);
       canonicalImage[0]=bordered;

       for(int d=1;d<depth;d++){
           cv::resize(canonicalImage[0],canonicalImage[d], {canonicalImage[d-1].cols*canonicalImage[0].cols,canonicalImage[d-1].rows*canonicalImage[0].rows},0,0,cv::INTER_NEAREST);
           //lets insert the markers in the islands
           for(int r=1+innerBorders;r<canonicalImage[0].rows-1-innerBorders;r++)
               for(int c=1+innerBorders;c<canonicalImage[0].cols-1-innerBorders;c++){
                   int x=c*canonicalImage[d-1].cols;
                   int y=r*canonicalImage[d-1].rows;
                   //copy the previous image into the island
                   cv::Mat subRoi=canonicalImage[d](cv::Rect(x,y,canonicalImage[d-1].cols,canonicalImage[d-1].rows));
                   cv::Mat imToCopy;
                   canonicalImage[d-1].copyTo(imToCopy);
                   if( canonicalImage[0].at<uchar>( {c,r})==0)
                       imToCopy=255-imToCopy;
                   imToCopy.copyTo(subRoi);

               }
       }

       cv::Mat finalCanonical;
       //lets remove the extra external borders of the final canonical image
       int bRowSize=canonicalImage.back().rows/canonicalImage[0].rows;
       int bColSize=canonicalImage.back().cols/canonicalImage[0].cols;
       int nRemoveBorder=innerBorders-int(externalBorder);
       canonicalImage.back().rowRange(nRemoveBorder*bRowSize,canonicalImage.back().rows-nRemoveBorder*bRowSize).colRange(nRemoveBorder*bColSize,canonicalImage.back().cols-nRemoveBorder*bColSize).copyTo(finalCanonical);
       //save
       cv::resize(finalCanonical,img, {finalCanonical.cols*bitSize,finalCanonical.rows*bitSize},0,0,cv::INTER_NEAREST);


   }

   } // namespace aruco2
   } // namespace cv
