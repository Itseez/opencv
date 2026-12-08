#!/usr/bin/env python

'''
Watershed segmentation test
'''

# Python 2/3 compatibility
from __future__ import print_function

import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests

class watershed_test(NewOpenCVTests):
    def test_watershed(self):

        img = self.get_sample('cv/inpaint/orig.png')
        markers = self.get_sample('cv/watershed/wshed_exp.png', 0)
        refSegments = self.get_sample('cv/watershed/wshed_segments.png')

        if img is None or markers is None:
            self.assertEqual(0, 1, 'Missing test data')

        # cv.watershed() writes into markers in place, so the CV_32S array must be bound
        # to a name: np.int32(markers) inline would hand over a temporary.
        markers = np.int32(markers)
        before = markers.copy()

        colors = np.int32( list(np.ndindex(3, 3, 3)) ) * 122
        cv.watershed(img, markers)

        self.assertFalse(np.array_equal(before, markers),
                         'cv.watershed() did not modify the markers in place')

        segments = colors[np.maximum(markers, 0)]

        if refSegments is None:
            refSegments = segments.copy()
            cv.imwrite(self.extraTestDataPath + '/cv/watershed/wshed_segments.png', refSegments)

        self.assertLess(cv.norm(segments - refSegments, cv.NORM_L1) / 255.0, 50)

    def test_watershed_nd(self):
        image = np.zeros((2, 2, 3), dtype=np.float32)
        markers = np.zeros_like(image, dtype=np.int32)
        mask = np.zeros_like(image, dtype=bool)
        markers[0, 0, 0] = 7
        mask[0, 0, 0] = True
        mask[1, 1, 1] = True
        offsets = np.array([[-1, -1, -1], [1, 1, 1]], dtype=np.int32)

        result = cv.watershedND(image, markers, mask, offsets)

        expected = np.zeros_like(markers)
        expected[0, 0, 0] = expected[1, 1, 1] = 7
        np.testing.assert_array_equal(result, expected)

if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
