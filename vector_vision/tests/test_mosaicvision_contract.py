"""Checks what MosaicVision relies on: corner order, field map, and tags 17-32 by symmetry."""
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytest
import warp as wp
import yaml

from data_objects.apriltag import make_apriltag
from extra_logic.field_layout import load_field_layout, load_field_size
from extra_logic.math_helper import build_cam_to_robot, compute_extrinsics_cv2, host_mirror, run_single_pose_check
from generator_kernel import sweep_tag_corners
from lookup import LookupTable
from lut_format import build_table
from lut_generator import build_pose_grid, table_info
from visualize.visualize import plot_projection_crosscheck

CONFIG_DIR = Path(__file__).resolve().parents[2] / "table_generator" / "config"
WELDED = CONFIG_DIR / "field_layouts" / "2026-rebuilt-welded.json"
CFG = yaml.safe_load((CONFIG_DIR / "configuration.yaml").read_text())
CAM = CFG["camera"]
SIZE = CAM["tag_size"]
CAM_TO_ROBOT = build_cam_to_robot(CFG["cam_to_robot"])
LENGTH, WIDTH = 16.541, 8.069


def project(tag, poses):
    poses = np.asarray(poses, dtype=np.float32).reshape(-1, 3)
    n = len(poses)
    corners = wp.zeros((n, 8), dtype=wp.float32)
    valid = wp.zeros(n, dtype=wp.int32)
    wp.launch(sweep_tag_corners, dim=n, inputs=[
        *(wp.array(poses[:, i].copy(), dtype=wp.float32) for i in range(3)), tag, CAM_TO_ROBOT,
        CAM["fx"], CAM["fy"], CAM["cx"], CAM["cy"],
        float(CAM["image_width"]), float(CAM["image_height"]), CAM["max_range"],
    ], outputs=[corners, valid])
    return corners.numpy(), valid.numpy().astype(bool)


def angle_error(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


# A tag 1.5 m up at x=5, y=4 facing -X, seen by a robot in front of it at x=2.5
TAG_CENTER = np.array([5.0, 4.0, 1.5])
FRONT_POSE = (2.5, 4.1, 0.0)


def facing_tag():
    return make_apriltag(1, wp.vec3(*TAG_CENTER), wp.quat(0.0, 0.0, 1.0, 0.0), SIZE)


def test_corners_are_br_bl_tl_tr_in_the_image():
    corners, valid = project(facing_tag(), FRONT_POSE)
    assert valid[0]
    br, bl, tl, tr = corners[0].reshape(4, 2)
    assert br[0] > bl[0] and tr[0] > tl[0]  # right of left
    assert br[1] > tr[1] and bl[1] > tl[1]  # image y grows downward


def test_corners_match_opencv_from_the_required_local_order():
    h = SIZE / 2
    local = np.array([(h, -h), (-h, -h), (-h, h), (h, h)])  # (y, z), from the MosaicVision spec
    # yaw of 180 degrees: local +Y becomes world -Y
    world = np.column_stack([np.full(4, 5.0), 4.0 - local[:, 0], 1.5 + local[:, 1]])
    rvec, tvec = compute_extrinsics_cv2(*FRONT_POSE, CAM_TO_ROBOT)
    k = np.array([[CAM["fx"], 0, CAM["cx"]], [0, CAM["fy"], CAM["cy"]], [0, 0, 1]])
    expected = cv2.projectPoints(world, rvec, tvec, k, None)[0].reshape(8)
    np.testing.assert_allclose(project(facing_tag(), FRONT_POSE)[0][0], expected, atol=0.05)


def test_back_of_tag_is_rejected():
    behind = (7.5, 4.0, math.pi)  # looking straight at the back of the tag
    corners, valid = project(facing_tag(), behind)
    assert (corners[0] >= 0).all() and (corners[0].reshape(4, 2) < [1280, 720]).all()  # only the back-face check can fail
    assert not valid[0]


def test_crosscheck_plot_compares_the_same_corner_order(monkeypatch):
    tag = facing_tag()
    warp_corners = run_single_pose_check(tag, CAM_TO_ROBOT, CAM, FRONT_POSE)
    plt.close("all")
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_projection_crosscheck(host_mirror({1: tag})[1], CAM_TO_ROBOT, CAM, FRONT_POSE, warp_corners)
    warp_line, cv2_line = plt.gcf().axes[0].lines
    np.testing.assert_allclose(warp_line.get_xydata(), cv2_line.get_xydata(), atol=0.05)
    plt.close("all")


def test_frame_edges_use_pixel_centres():
    """(0, 0) is the centre of the top-left pixel, so the image spans -0.5 .. size - 0.5."""
    from data_objects.camera import corner_in_frame

    def inside(x, y):
        return corner_in_frame(wp.vec2(x, y), 1280.0, 720.0) == 1

    assert inside(-0.4, -0.4) and inside(1279.4, 719.4)
    assert not inside(-0.6, 10.0) and not inside(1279.6, 10.0) and not inside(10.0, 719.6)


def test_config_uses_welded_tags_1_to_16():
    assert Path(CFG["field_layout_json"]).name == WELDED.name
    assert CFG["tag_ids"] == list(range(1, 17))
    tags = load_field_layout(str(WELDED), SIZE, CFG["tag_ids"])
    assert sorted(tags) == list(range(1, 17))
    assert load_field_size(str(WELDED)) == (LENGTH, WIDTH)


@pytest.fixture(scope="module")
def table():
    tags = load_field_layout(str(WELDED), SIZE, list(range(1, 17)))
    cfg = CFG | {"field_layout_json": str(WELDED), "grid": {"xy_resolution": 0.25, "theta_resolution_deg": 5.0}}
    xs, ys, thetas, shape = build_pose_grid(cfg["field_bounds"], cfg["grid"])
    tables = {}
    for tag_id, tag in tags.items():
        corners, valid = project(tag, np.column_stack([xs, ys, thetas]))
        indices = np.unravel_index(np.flatnonzero(valid), shape)
        tables[tag_id] = build_table(*indices, corners[valid], table_info(cfg, tag_id, shape[0]))
    return LookupTable(tables)


@pytest.mark.parametrize("use_gyro", [False, True])
@pytest.mark.parametrize("tag_id", range(1, 33))
def test_lookup_returns_the_real_field_pose(table, tag_id, use_gyro):
    """Tags 17-32 are projected from the FULL welded map, so this fails if the symmetry is wrong."""
    full_map = load_field_layout(str(WELDED), SIZE)
    source = table.tables[tag_id if tag_id <= 16 else tag_id - 16].poses()
    rng = np.random.default_rng(tag_id)
    for x, y, theta in source[rng.choice(len(source), 10, replace=False)].astype(float):
        if tag_id > 16:  # the robot really stands on the other half of the field
            x, y, theta = 16.541 - x, 8.069 - y, theta + math.pi
        corners, valid = project(full_map[tag_id], (x, y, theta))
        result = table.lookup(tag_id, corners[0], heading=theta if use_gyro else None)
        assert (result.x, result.y) == pytest.approx((x, y), abs=1e-3)
        assert angle_error(result.heading, theta) < 1e-3
        assert -math.pi <= result.heading <= math.pi
        assert result.error_px < 1.0  # partner tags are off by up to 0.28 mm in the map: ~0.6 px at 0.5 m


def test_lookup_without_a_match_near_the_gyro_heading_returns_none(table):
    poses, corners = table.tables[1].poses(), table.tables[1].corners_px()
    present = np.unique(np.round(np.degrees(poses[:, 2])))
    missing = next(d for d in range(0, 360, 5) if min(abs((present - d + 180) % 360 - 180)) >= 10)
    assert table.lookup(1, corners[0], heading=math.radians(missing)) is None
