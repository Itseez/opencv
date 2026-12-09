import pytest

from multiview_calibration import calibrateFromImages


@pytest.mark.parametrize(
    "image_lists, grid, models, message",
    [([], [3, 3], [0], "one camera model"), ([], [3], [], "width and height")],
)
def test_calibration_rejects_invalid_input_shape(image_lists, grid, models, message):
    with pytest.raises(ValueError, match=message):
        calibrateFromImages(
            image_lists, grid, "checkerboard", models, 1.0, 5, None,
            False, False, False, False,
        )
