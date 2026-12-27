import copy
import sys
from pathlib import Path

import matplotlib
import pytest
import yaml

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # test this checkout, installed or not

CAMERA = {
    "name": "front", "fx": 1027.0, "fy": 1019.6, "cx": 647.3, "cy": 314.9,
    "image_width": 1280, "image_height": 720, "max_range": 7.0,
    "mount": {"x": 0.25, "y": 0.0, "z": 0.3, "yaw": 0.0, "pitch": -26.8, "roll": 0.0},
}


@pytest.fixture
def settings():
    """A valid config with a coarse grid, as a plain dict to modify."""
    return copy.deepcopy({
        "field": "2026-rebuilt-welded", "tag_size": 0.1651, "output_dir": "tables",
        "grid": {"xy_resolution": 0.5, "theta_resolution_deg": 10.0}, "cameras": [CAMERA],
    })


@pytest.fixture
def write_config(tmp_path):
    def write(settings):
        path = tmp_path / "robot.yaml"
        path.write_text(yaml.safe_dump(settings))
        return path
    return write
