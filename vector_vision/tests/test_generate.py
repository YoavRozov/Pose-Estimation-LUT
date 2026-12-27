"""The whole pipeline on a coarse grid: symmetry, several cameras, and the command line."""
import builtins
import copy
import math

import pytest
import warp as wp

from vector_vision import LookupTable, generate_lut
from vector_vision.cli import main
from vector_vision.data_objects.apriltag import make_apriltag
from vector_vision.extra_logic.config_loader import load_config
from vector_vision.extra_logic.field_layout import builtin_field_path, find_partner_tags, load_field_layout, load_field_size
from vector_vision.extra_logic.math_helper import run_single_pose_check, build_cam_to_robot


@pytest.fixture(autouse=True)
def no_prompt(monkeypatch):
    def fail(*_):
        raise AssertionError("must not ask for input")
    monkeypatch.setattr(builtins, "input", fail)


@pytest.mark.parametrize("name", ["2026-rebuilt-welded", "2026-rebuilt-andymark"])
def test_partner_tags_are_found_in_the_map(name):
    path = builtin_field_path(name)
    partners = find_partner_tags(load_field_layout(path, 0.1651), *load_field_size(path))
    assert partners == {i: i + 16 for i in range(1, 17)}


def test_tag_without_a_partner_is_not_paired():
    path = builtin_field_path("2026-rebuilt-welded")
    tags = load_field_layout(path, 0.1651)
    del tags[20]
    assert 4 not in find_partner_tags(tags, *load_field_size(path))


def test_mirror_image_field_has_no_partners():
    facing_plus_x, facing_minus_x = wp.quat(0.0, 0.0, 0.0, 1.0), wp.quat(0.0, 0.0, 1.0, 0.0)
    tags = {1: make_apriltag(1, wp.vec3(1.0, 1.0, 1.0), facing_plus_x, 0.1651),
            2: make_apriltag(2, wp.vec3(9.0, 1.0, 1.0), facing_minus_x, 0.1651)}
    assert find_partner_tags(tags, 10.0, 5.0) == {}


def test_partner_must_face_the_rotated_direction():
    same = wp.quat(0.0, 0.0, 0.0, 1.0)
    tags = {1: make_apriltag(1, wp.vec3(1.0, 1.0, 1.0), same, 0.1651),
            2: make_apriltag(2, wp.vec3(9.0, 4.0, 1.0), same, 0.1651)}
    assert find_partner_tags(tags, 10.0, 5.0) == {}


def files(folder):
    return sorted(int(p.stem[4:]) for p in folder.glob("tag_*.lut"))


def test_each_camera_gets_its_own_tables(settings, write_config, tmp_path):
    back = copy.deepcopy(settings["cameras"][0]) | {"name": "back"}
    back["mount"].update({"x": -0.25, "yaw": 180.0})
    settings["cameras"].append(back)
    path = write_config(settings)
    assert generate_lut(path, assume_yes=True)
    full_map = load_field_layout(builtin_field_path("2026-rebuilt-welded"), 0.1651)
    for camera in load_config(path).cameras:
        folder = tmp_path / "tables" / camera.name
        assert files(folder) == list(range(1, 17))
        table = LookupTable.load(folder)
        x, y, theta = table.tables[4].poses()[5]
        x, y, theta = 16.541 - x, 8.069 - y, theta + math.pi
        mount = build_cam_to_robot(camera.position, camera.quaternion)
        result = table.lookup(20, run_single_pose_check(full_map[20], mount, camera, (x, y, theta)), refine=False)
        assert (result.x, result.y) == pytest.approx((x, y), abs=1e-3)


def test_without_symmetry_all_tags_are_stored(settings, write_config, tmp_path):
    settings["use_symmetry"] = False
    generate_lut(write_config(settings), assume_yes=True)
    assert files(tmp_path / "tables" / "front") == list(range(1, 33))
    settings["use_symmetry"] = True  # leftovers of the previous run must not mix with the new tables
    generate_lut(write_config(settings), assume_yes=True)
    assert files(tmp_path / "tables" / "front") == list(range(1, 17))


def test_size_estimate_is_close(settings, write_config, tmp_path, capsys):
    settings["grid"] = {"xy_resolution": 0.1, "theta_resolution_deg": 5.0}
    generate_lut(write_config(settings), assume_yes=True)
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("Estimated size"))
    actual = sum(p.stat().st_size for p in (tmp_path / "tables").rglob("*.lut")) / 1e6
    assert float(line.split()[2]) == pytest.approx(actual, rel=0.15)


def test_declining_writes_nothing(settings, write_config, tmp_path, monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda *_: "no")
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *_: None)
    assert not generate_lut(write_config(settings))
    assert not (tmp_path / "tables").exists()


def test_cli_generate(settings, write_config, tmp_path):
    assert main(["generate", str(write_config(settings)), "--yes"]) == 0
    assert files(tmp_path / "tables" / "front") == list(range(1, 17))


def test_cli_reports_config_errors_without_a_traceback(settings, write_config, capsys):
    del settings["tag_size"]
    assert main(["generate", str(write_config(settings)), "--yes"]) == 2
    assert "tag_size" in capsys.readouterr().err


def test_cli_view(settings, write_config, monkeypatch, capsys):
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *_: None)
    path = str(write_config(settings))
    assert main(["view", path, "--tag", "5"]) == 2
    assert "generate" in capsys.readouterr().err  # no tables yet
    main(["generate", path, "--yes"])
    assert main(["view", path, "--tag", "5"]) == 0
    assert main(["view", path, "--tag", "5", "--coverage"]) == 0
    capsys.readouterr()
    assert main(["view", path, "--tag", "21"]) == 2
    assert "tag 5" in capsys.readouterr().err  # 21 is stored as its partner


def test_dry_run_prints_the_size_and_writes_nothing(settings, write_config, tmp_path, capsys):
    assert main(["generate", str(write_config(settings)), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Estimated size" in out and "16 tags" in out
    assert not (tmp_path / "tables").exists()
