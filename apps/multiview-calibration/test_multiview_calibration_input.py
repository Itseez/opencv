import tempfile
import unittest
from pathlib import Path

import cv2 as cv

from tests_common import NewOpenCVTests


try:
    import multiview_calibration as calibration
except ModuleNotFoundError as exc:
    if exc.name not in {"joblib", "yaml", "matplotlib"}:
        raise
    raise unittest.SkipTest("Optional dependency not available: " + exc.name) from exc


class MultiviewCalibrationInputTest(NewOpenCVTests):

    def test_visualize_reports_missing_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing-results.yml"
            with self.assertRaises(OSError) as error:
                calibration.visualizeFromFile(str(missing))

            self.assertEqual(str(error.exception), "Cannot open calibration results file: " + str(missing))

    @unittest.skipUnless(hasattr(cv, "CALIB_MODEL_PINHOLE"), "OpenCV calib module unavailable")
    def test_calibrate_reports_missing_intrinsics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing-intrinsics.yml"
            image_list = Path(temp_dir) / "images.txt"
            image_list.write_text("", encoding="utf-8")

            with self.assertRaises(OSError) as error:
                calibration.calibrateFromImages(
                    files_with_images=[image_list.as_posix()],
                    grid_size=(2, 2),
                    pattern_type="checkerboard",
                    models=[cv.CALIB_MODEL_PINHOLE],
                    dist_m=1.0,
                    winsize=5,
                    points_json_file=None,
                    debug_corners=False,
                    RESIZE_IMAGE=1.0,
                    find_intrinsics_in_python=False,
                    use_stereo_init=False,
                    is_parallel_detection=False,
                    files_with_intrinsics=[str(missing)],
                )

            self.assertEqual(str(error.exception), "Cannot open camera intrinsics file: " + str(missing))
