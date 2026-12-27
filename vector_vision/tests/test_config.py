import copy
import json

import numpy as np
import pytest

from vector_vision.extra_logic.config_loader import ConfigError, load_config, parse_config
from vector_vision.extra_logic.math_helper import quat_to_rotmat


def error_for(write_config, settings):
    with pytest.raises(ConfigError) as e:
        load_config(write_config(settings))
    return str(e.value)


def test_paths_are_relative_to_the_config_file(settings, write_config, tmp_path):
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "mine.json").write_text(json.dumps({"tags": [], "field": {"length": 10.0, "width": 5.0}}))
    settings["field"] = "maps/mine.json"
    config = load_config(write_config(settings))
    assert config.output_dir == tmp_path / "tables"
    assert (config.field_length, config.field_width) == (10.0, 5.0)


def test_builtin_field_is_found_by_name(settings, write_config):
    config = load_config(write_config(settings))
    assert (config.field_length, config.field_width) == (16.541, 8.069)
    assert config.use_symmetry


def test_all_problems_are_reported_together(settings, write_config):
    del settings["cameras"][0]["fx"], settings["cameras"][0]["mount"]["pitch"]
    settings["grid"]["xy_resolution"] = -1
    settings["tag_size"] = "big"
    message = error_for(write_config, settings)
    for name in ("cameras[0].fx", "cameras[0].mount.pitch", "grid.xy_resolution", "tag_size"):
        assert name in message


def test_misspelled_key_is_reported(settings, write_config):
    settings["cameras"][0]["max_rnage"] = 5
    assert "cameras[0].max_rnage" in error_for(write_config, settings)


def test_missing_section_is_reported_once(settings, write_config):
    del settings["cameras"][0]["mount"]
    assert error_for(write_config, settings).count("mount") == 1


def test_duplicate_camera_names_are_rejected(settings, write_config):
    settings["cameras"].append(copy.deepcopy(settings["cameras"][0]) | {"name": "Front"})  # same folder on Windows
    assert "Front" in error_for(write_config, settings)


def test_unknown_field_lists_the_builtin_ones(settings, write_config):
    settings["field"] = "2031-unknown"
    assert "2026-rebuilt-andymark" in error_for(write_config, settings)


def test_heading_step_must_divide_a_full_turn(settings, write_config):
    settings["grid"]["theta_resolution_deg"] = 7.0
    assert "grid.theta_resolution_deg" in error_for(write_config, settings)


def test_map_without_field_size_is_rejected(settings, write_config, tmp_path):
    (tmp_path / "old.json").write_text('{"tags": []}')
    settings["field"] = "old.json"
    assert "field" in error_for(write_config, settings) and "length" in error_for(write_config, settings)


def test_empty_file_is_rejected(tmp_path):
    (tmp_path / "e.yaml").write_text("")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "e.yaml")


@pytest.mark.parametrize("angles, forward", [
    ({"yaw": 0, "pitch": 0, "roll": 0}, [1, 0, 0]),
    ({"yaw": 90, "pitch": 0, "roll": 0}, [0, 1, 0]),  # +yaw turns left
    ({"yaw": 0, "pitch": -30, "roll": 0}, [np.sqrt(3) / 2, 0, 0.5]),  # negative pitch looks up
    ({"yaw": 90, "pitch": -30, "roll": 40}, [0, np.sqrt(3) / 2, 0.5]),  # roll keeps the direction
])
def test_mount_angles(settings, write_config, angles, forward):
    settings["cameras"][0]["mount"].update(angles)
    camera = load_config(write_config(settings)).cameras[0]
    np.testing.assert_allclose(quat_to_rotmat(camera.quaternion) @ [1, 0, 0], forward, atol=1e-9)


def test_positive_roll_leans_right(settings, write_config):
    settings["cameras"][0]["mount"].update({"yaw": 0, "pitch": 0, "roll": 90})
    camera = load_config(write_config(settings)).cameras[0]
    np.testing.assert_allclose(quat_to_rotmat(camera.quaternion) @ [0, 0, 1], [0, -1, 0], atol=1e-9)


def test_settings_can_be_checked_without_a_file(settings, tmp_path):
    config = parse_config(settings, tmp_path)
    assert config.output_dir == tmp_path / "tables"
    del settings["tag_size"]
    with pytest.raises(ConfigError) as e:
        parse_config(settings, tmp_path)
    assert e.value.problems == ["tag_size: missing"]
