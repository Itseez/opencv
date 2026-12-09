import unittest

import cv2 as cv

from tests_common import NewOpenCVTests

try:
    import multiview_calibration as calibration
except ModuleNotFoundError as exc:
    if exc.name not in {"joblib", "yaml", "matplotlib"}:
        raise
    raise unittest.SkipTest("Optional dependency not available: " + exc.name) from exc


class MultiviewCalibrationPreconditionsTest(NewOpenCVTests):

    def test_calibration_rejects_invalid_input_shape(self):
        cases = (
            ((3, 3), [cv.CALIB_MODEL_PINHOLE], "one camera model"),
            ((3,), [], "width and height"),
        )
        for grid_size, models, message in cases:
            with self.subTest(grid_size=grid_size, models=models):
                with self.assertRaisesRegex(ValueError, message):
                    calibration.calibrateFromImages(
                        files_with_images=[],
                        grid_size=grid_size,
                        pattern_type="checkerboard",
                        models=models,
                        dist_m=1.0,
                        winsize=5,
                        points_json_file=None,
                        debug_corners=False,
                        RESIZE_IMAGE=1.0,
                        find_intrinsics_in_python=False,
                        use_stereo_init=False,
                        is_parallel_detection=False,
                    )
