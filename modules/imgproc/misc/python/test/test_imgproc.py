#!/usr/bin/env python

from __future__ import print_function

import numpy as np
import cv2 as cv
try:
    from PIL import Image
except ImportError:
    Image = None

from tests_common import NewOpenCVTests

class Imgproc_Tests(NewOpenCVTests):

    def test_python_986(self):
        cntls = []
        img = np.zeros((100,100,3), dtype=np.uint8)
        color = (0,0,0)
        cnts = np.array(cntls, dtype=np.int32).reshape((1, -1, 2))
        try:
            cv.fillPoly(img, cnts, color)
            assert False
        except:
            assert True

    def test_filter2d(self):
        img = self.get_sample('samples/data/lena.jpg', 1)
        eps = 0.001
        # compare 2 ways of computing 3x3 blur using the same function
        kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype='float32')
        img_blur0 = cv.filter2D(img, cv.CV_32F, kernel*(1./9))
        img_blur1 = cv.filter2Dp(img, kernel, ddepth=cv.CV_32F, scale=1./9)
        self.assertLess(cv.norm(img_blur0 - img_blur1, cv.NORM_INF), eps)

    def test_resize_pillow(self):
        if Image is None:
            self.skipTest("Pillow is not available")

        r = np.random.randint(0, 255, size=(128, 147, 3), dtype="uint8")
        target_size=[(128,128), (129,129), (160,160)]
        for ts in target_size:

            pil_result = np.array(Image.fromarray(r).resize(ts, Image.NEAREST))
            ocv_result = cv.resize(r, dsize=ts, interpolation=cv.INTER_NEAREST_EXACT)
            status = np.all(pil_result == ocv_result)
            print(ts, status)
            self.assertTrue(status, "resize result differs from Pillow for target size %s" % (ts,))

    def test_warp_reject_nd_input(self):
        # https://github.com/opencv/opencv/issues/29589
        batch = np.zeros((4, 3, 5, 3), dtype=np.uint8)
        map_x, map_y = np.meshgrid(np.arange(5, dtype=np.float32), np.arange(3, dtype=np.float32))
        affine = np.eye(2, 3, dtype=np.float32)
        perspective = np.eye(3, dtype=np.float32)

        with self.assertRaises(cv.error):
            cv.remap(batch, map_x, map_y, cv.INTER_NEAREST)
        with self.assertRaises(cv.error):
            cv.warpAffine(batch, affine, (5, 3), flags=cv.INTER_NEAREST)
        with self.assertRaises(cv.error):
            cv.warpPerspective(batch, perspective, (5, 3), flags=cv.INTER_NEAREST)

        # a single HWC image is still accepted
        res = cv.remap(batch[0], map_x, map_y, cv.INTER_NEAREST)
        self.assertEqual(res.shape, (3, 5, 3))

    def test_resize_params(self):
        img = np.random.randint(0, 256, size=(37, 51, 3), dtype=np.uint8)

        # The default parameters are classic resize, given a size or a scale.
        params = cv.ResizeParams((24, 17))
        self.assertEqual(params.coordMode, cv.ResizeCoord_PIXEL_CENTER)
        np.testing.assert_array_equal(cv.resize(img, params), cv.resize(img, (24, 17)))
        np.testing.assert_array_equal(cv.resize(img, cv.ResizeParams((0, 0), 0.5, 0.5)),
                                      cv.resize(img, None, fx=0.5, fy=0.5))

        # A 4-D array is a batch: every (n, c) plane is resized to dsize.
        batch = np.random.rand(2, 3, 16, 16).astype(np.float32)
        params = cv.ResizeParams((32, 8), interpolation=cv.INTER_NEAREST)
        params.coordMode = cv.ResizeCoord_ASYMMETRIC
        params.nearestMode = cv.ResizeNearest_FLOOR
        out = cv.resize(batch, params)
        self.assertEqual(out.shape, (2, 3, 8, 32))
        # asymmetric + floor takes src[floor(dst * in / out)] on each axis
        rows = np.arange(8) * 2
        cols = np.arange(32) // 2
        np.testing.assert_array_equal(out, batch[:, :, rows][:, :, :, cols])

        # Each plane of a batch comes out exactly as it does on its own.
        params = cv.ResizeParams((12, 9), interpolation=cv.INTER_CUBIC)
        params.coordMode = cv.ResizeCoord_HALF_PIXEL
        params.cubicCoeffA = -0.5
        params.excludeOutside = True
        out = cv.resize(batch, params)
        self.assertEqual(out.shape, (2, 3, 9, 12))
        for n in range(2):
            for c in range(3):
                np.testing.assert_array_equal(out[n, c], cv.resize(batch[n, c], params))

    def test_resize_volume(self):
        # A 3-tuple (width, height, depth) resizes a (D, H, W[, C]) volume.
        for shape in ((4, 6, 8), (4, 6, 8, 1), (4, 6, 8, 3), (4, 6, 8, 200)):
            volume = np.random.randint(0, 256, size=shape, dtype=np.uint8)
            self.assertEqual(cv.resize(volume, (12, 9, 5)).shape, (5, 9, 12) + shape[3:])

        volume = np.random.rand(4, 6, 8, 3).astype(np.float32)
        params = cv.ResizeParams((12, 9))
        params.dsizeZ = 5
        params.channelsLast = True
        np.testing.assert_array_equal(cv.resize(volume, (12, 9, 5)), cv.resize(volume, params))
        np.testing.assert_array_equal(cv.resize(volume, dsize=(12, 9, 5), interpolation=cv.INTER_NEAREST),
                                      cv.resize(volume, (12, 9, 5), interpolation=cv.INTER_NEAREST))

        # An unchanged depth is the 2D resize of every slice.
        out = cv.resize(volume, (12, 9, 4))
        for z in range(4):
            np.testing.assert_array_equal(out[z], cv.resize(volume[z], (12, 9)))

        # A 2-tuple is still the 2D resize.
        self.assertEqual(cv.resize(volume[0], (12, 9)).shape, (9, 12, 3))

    def test_initWideAngleProjMap(self):
        camera_matrix = np.array([[400.0, 0.0, 320.0],
                                  [0.0, 400.0, 240.0],
                                  [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_coeffs = np.zeros(4, dtype=np.float64)
        image_size = (640, 480)
        dest_width = 320

        scale_default, map1_default, map2_default = cv.initWideAngleProjMap(
            camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_32FC1)
        self.assertIsInstance(scale_default, float)
        self.assertGreater(scale_default, 0.0)
        self.assertEqual(map1_default.dtype, np.float32)
        self.assertEqual(map2_default.dtype, np.float32)
        self.assertEqual(map1_default.shape, map2_default.shape)
        self.assertEqual(map1_default.shape[1], dest_width)
        self.assertGreater(map1_default.shape[0], 0)

        scale_eqrect, map1_eqrect, map2_eqrect = cv.initWideAngleProjMap(
            camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_32FC1,
            projType=cv.PROJ_SPHERICAL_EQRECT, alpha=0.0)
        self.assertAlmostEqual(scale_default, scale_eqrect)
        np.testing.assert_array_equal(map1_default, map1_eqrect)
        np.testing.assert_array_equal(map2_default, map2_eqrect)

        scale_ortho, map1_ortho, map2_ortho = cv.initWideAngleProjMap(
            camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_32FC1,
            projType=cv.PROJ_SPHERICAL_ORTHO, alpha=0.5)
        self.assertGreater(scale_ortho, 0.0)
        self.assertNotAlmostEqual(scale_ortho, scale_eqrect)
        self.assertEqual(map1_ortho.shape[1], dest_width)
        self.assertEqual(map1_ortho.shape, map2_ortho.shape)

        scale_fc2, map1_fc2, map2_fc2 = cv.initWideAngleProjMap(
            camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_32FC2)
        self.assertAlmostEqual(scale_fc2, scale_default)
        self.assertEqual(map1_fc2.dtype, np.float32)
        self.assertEqual(map1_fc2.shape, (map1_default.shape[0], dest_width, 2))
        self.assertIsNone(map2_fc2)

        scale_sc2, map1_sc2, map2_sc2 = cv.initWideAngleProjMap(
            camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_16SC2)
        self.assertAlmostEqual(scale_sc2, scale_default)
        self.assertEqual(map1_sc2.dtype, np.int16)
        self.assertEqual(map1_sc2.shape, (map1_default.shape[0], dest_width, 2))
        self.assertEqual(map2_sc2.dtype, np.uint16)
        self.assertEqual(map2_sc2.shape, (map1_default.shape[0], dest_width))

        src = np.zeros((image_size[1], image_size[0], 3), dtype=np.uint8)
        remapped = cv.remap(src, map1_default, map2_default, cv.INTER_LINEAR)
        self.assertEqual(remapped.shape, (map1_default.shape[0], dest_width, 3))

        with self.assertRaises(cv.error):
            cv.initWideAngleProjMap(np.eye(2), dist_coeffs, image_size, dest_width, cv.CV_32FC1)
        with self.assertRaises(cv.error):
            cv.initWideAngleProjMap(camera_matrix, np.zeros(3), image_size, dest_width, cv.CV_32FC1)
        with self.assertRaises(cv.error):
            cv.initWideAngleProjMap(camera_matrix, dist_coeffs, image_size, dest_width, cv.CV_32FC1,
                                    projType=99)
