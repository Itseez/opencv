// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <opencv2/imgproc.hpp>
#include <iostream>

int main()
{
    const int shape[] = {2, 3, 5};
    const cv::Mat topography(3, shape, CV_32F, cv::Scalar::all(0));
    cv::Mat markers(3, shape, CV_32S, cv::Scalar::all(0));
    cv::Mat mask(3, shape, CV_8U, cv::Scalar::all(255));

    // Separate the two seeds with a plane outside the mask.
    const cv::Range barrier[] = {cv::Range::all(), cv::Range::all(), cv::Range(2, 3)};
    mask(barrier).setTo(0);
    markers.at<int>(0, 1, 0) = 1;
    markers.at<int>(0, 1, 4) = 2;

    // Six face neighbors in (z, y, x) order.
    const cv::Mat connectivity = cv::Mat_<int>({6, 3}, {-1, 0, 0, 0, -1, 0, 0, 0, -1,
                                            0, 0, 1, 0, 1, 0, 1, 0, 0});
    cv::Mat labels;
    cv::watershedND(topography, markers, mask, connectivity, labels);

    for (int x : {0, 2, 4})
        std::cout << labels.at<int>(1, 1, x) << ' ';
    std::cout << std::endl;
}
