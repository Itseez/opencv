import pytest

from multiview_calibration import visualizeFromFile


def test_visualize_reports_unopenable_results(tmp_path):
    missing = tmp_path / "missing-results.yml"

    with pytest.raises(OSError, match="Cannot open calibration results file: .*missing-results.yml"):
        visualizeFromFile(str(missing))
