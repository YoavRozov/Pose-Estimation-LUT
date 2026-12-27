import copy
import math

import numpy as np
import pytest
import yaml

from lut_gui.explorer import Explorer
from lut_gui.settings import describe_mount, move_settings, new_settings, parse_value, table_status, to_yaml
from vector_vision import generate_lut
from vector_vision.compare import CameraModel
from vector_vision.extra_logic.config_loader import load_config, parse_config


def test_new_settings_are_valid(tmp_path):
    parse_config(new_settings(), tmp_path)


def test_saved_yaml_has_the_same_values(settings):
    settings["field"] = "maps/my field: 2027.json"  # needs quoting
    settings["cameras"].append(copy.deepcopy(settings["cameras"][0]) | {"name": "back"})
    text = to_yaml(settings)
    assert yaml.safe_load(text) == settings
    assert "# " in text  # keeps the explanations


def test_unfinished_settings_can_be_saved_and_reopened(settings):
    settings["cameras"][0]["fx"] = None
    settings["tag_size"] = "abc"
    assert yaml.safe_load(to_yaml(settings)) == settings


@pytest.mark.parametrize("text, value", [("5", 5), (" 0.05 ", 0.05), ("-1e-3", -0.001), ("", None), ("abc", "abc"),
                                         ("nan", "nan")])
def test_parse_value(text, value):
    assert parse_value(text) == value


def test_moving_the_config_keeps_pointing_at_the_same_files(settings, tmp_path):
    old, new = tmp_path / "a", tmp_path / "b" / "c"
    settings["field"] = "maps/mine.json"
    moved = move_settings(settings, old, new)
    assert (new / moved["output_dir"]).resolve() == (old / "tables").resolve()
    assert (new / moved["field"]).resolve() == (old / "maps" / "mine.json").resolve()
    settings["field"] = "2026-rebuilt-welded"
    assert move_settings(settings, old, new)["field"] == "2026-rebuilt-welded"  # built-in names stay


def test_mount_description():
    assert describe_mount(0, -26.8, 0) == "Looks forward, tilted 26.8° up"
    assert describe_mount(180, 10, 0) == "Looks backward, tilted 10° down"
    assert describe_mount(90, 0, 0) == "Looks left, level"
    assert describe_mount(-30, 0, 5) == "Looks 30° right of forward, level, rolled 5° right"


@pytest.fixture
def generated(settings, tmp_path):
    path = tmp_path / "robot.yaml"
    path.write_text(to_yaml(settings), encoding="utf-8")
    generate_lut(path, assume_yes=True)
    return load_config(path)


def test_table_status(generated, settings, tmp_path):
    def status(**changes):
        changed = copy.deepcopy(settings)
        for key, value in changes.items():
            (changed if key in changed else changed["cameras"][0])[key] = value
        config = parse_config(changed, tmp_path)
        return table_status(config, config.cameras[0])
    assert status().state == "ready"
    assert status(output_dir="elsewhere").state == "missing"
    assert status(fx=900.0).state == "outdated" and "fx" in status(fx=900.0).text
    assert status(tag_size=0.2).state == "outdated"  # not in the file header, so found from the corners
    assert status(use_symmetry=False).state == "outdated"
    file = tmp_path / "tables" / "front" / "tag_3.lut"
    file.write_bytes(file.read_bytes()[:-5])
    assert status().state == "outdated" and "damaged" in status().text


def test_coverage_counts_headings(generated):
    explorer = Explorer(generated, generated.cameras[0])
    poses = explorer.tables[4].poses()
    x, y, _ = poses[len(poses) // 2]
    expected = np.isclose(poses[:, 0], x) & np.isclose(poses[:, 1], y)
    counts = explorer.coverage(4)
    assert counts[round(x / 0.5), round(y / 0.5)] == expected.sum()
    assert counts.sum() == len(poses)
    # tag 20 is stored as tag 4 seen from the other side of the field
    partner = explorer.coverage(20)
    assert partner[round((16.541 - x) / 0.5), round((8.069 - y) / 0.5)] == expected.sum()
    assert explorer.coverage(None).sum() > counts.sum()


def test_visible_tags_match_the_real_projection(generated):
    camera = generated.cameras[0]
    explorer, model = Explorer(generated, camera), CameraModel(generated, camera)
    seen = set()
    for x, y, heading in [(8.0, 4.0, 0.0), (8.5, 4.0, math.pi), (14.0, 3.5, math.pi), (3.0, 4.0, 0.0)]:
        pose, tags = explorer.visible_tags(x, y, heading)
        for tag_id, corners in tags.items():
            seen.add(tag_id)
            # partner tags are looked up on the turned grid, so they belong to a slightly different pose
            np.testing.assert_allclose(corners, model.project(tag_id, explorer.stored_pose(tag_id, *pose)), atol=0.6)
    assert min(seen) <= 16 < max(seen)
