"""The local fit between grid points, and the standard deviations it reports."""
import dataclasses
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import warp as wp

from vector_vision.extra_logic.config_loader import load_config
from vector_vision.extra_logic.field_layout import find_partner_tags, load_field_layout
from vector_vision.extra_logic.math_helper import build_cam_to_robot, compute_extrinsics_cv2, host_mirror
from vector_vision.generator_kernel import project_poses
from vector_vision.lookup import LookupTable
from vector_vision.lut_format import build_table
from vector_vision.lut_generator import build_pose_grid, table_info

CONFIG = dataclasses.replace(
    load_config(Path(__file__).resolve().parents[2] / "table_generator" / "config" / "configuration.yaml"),
    xy_resolution=0.1, theta_resolution_deg=2.0)
CAM = CONFIG.cameras[0]
MOUNT = build_cam_to_robot(CAM.position, CAM.quaternion)
TAGS = load_field_layout(CONFIG.field_path, CONFIG.tag_size)
CORNERS = {i: t["corners"][::-1] for i, t in host_mirror(TAGS).items()}
STORED = (4, 13)


@pytest.fixture(scope="module")
def table():
    partners = find_partner_tags(TAGS, CONFIG.field_length, CONFIG.field_width)
    *poses, shape = build_pose_grid(CONFIG)
    arrays = [wp.array(p, dtype=wp.float32) for p in poses]
    tables = {}
    for i in STORED:
        corners, valid = project_poses(TAGS[i], MOUNT, CAM, *arrays)
        valid = valid.numpy().astype(bool)
        tables[i] = build_table(*np.unravel_index(np.flatnonzero(valid), shape), corners.numpy()[valid],
                                table_info(CONFIG, CAM, i, partners[i], shape[0]))
    return LookupTable(tables)


def project(tag_id, pose):
    """Exact projection with OpenCV, independent of the Warp kernel."""
    rvec, tvec = compute_extrinsics_cv2(*pose, MOUNT)
    k = np.array([[CAM.fx, 0, CAM.cx], [0, CAM.fy, CAM.cy], [0, 0, 1]])
    return cv2.projectPoints(CORNERS[tag_id], rvec, tvec, k, None)[0].reshape(8)


def off_grid_poses(table, tag_id, n, max_distance=5.0):
    """Random poses between grid points; `tag_id` may be a partner tag."""
    stored = tag_id if tag_id in STORED else tag_id - 16
    rng = np.random.default_rng(tag_id)
    poses = table.tables[stored].poses()
    center = CORNERS[stored].mean(axis=0)
    poses = poses[np.hypot(*(poses[:, :2] - center[:2]).T) < max_distance]
    poses = poses[rng.choice(len(poses), n, replace=False)]
    poses = poses + rng.uniform(-0.5, 0.5, (n, 3)) * [0.1, 0.1, math.radians(2.0)]
    if tag_id != stored:
        poses = [CONFIG.field_length, CONFIG.field_width, math.pi] + poses * [-1, -1, 1]
    return poses


def angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def test_find_entry(table):
    t = table.tables[4]
    for entry in (0, 1, 777, int(t.header["n_entries"]) - 1):
        assert t.find(*t.indices(entry)) == entry
    theta, x, y = t.indices(0)
    assert t.find(theta, 60000, y) is None
    assert t.find(theta, x, 60000) is None
    assert t.find(theta + int(t.header["n_theta"]), x, y) == 0  # headings wrap around


@pytest.mark.parametrize("tag_id", [4, 13, 20, 29])
def test_fit_finds_poses_between_grid_points(table, tag_id):
    fitted, nearest = [], []
    for pose in off_grid_poses(table, tag_id, 100):
        corners = project(tag_id, pose)
        for errors, refine in ((fitted, True), (nearest, False)):
            r = table.lookup(tag_id, corners, heading=pose[2], heading_window=math.radians(3), refine=refine)
            errors.append(math.hypot(r.x - pose[0], r.y - pose[1]))
    assert np.median(nearest) > 0.03
    assert np.median(fitted) < 0.003
    assert np.percentile(fitted, 95) < 0.02


def test_fit_works_without_a_gyro(table):
    errors = []
    for pose in off_grid_poses(table, 4, 100, max_distance=3.0):
        r = table.lookup(4, project(4, pose))
        errors.append(math.hypot(r.x - pose[0], r.y - pose[1]))
    assert np.median(errors) < 0.01


@pytest.mark.parametrize("use_gyro", [True, False])
def test_reported_std_devs_match_the_real_errors(table, use_gyro):
    """Errors divided by their reported std dev must have a spread of about 1."""
    rng = np.random.default_rng(5)
    corner_std, heading_std = 0.3, math.radians(0.5)
    scaled = []
    for pose in off_grid_poses(table, 4, 400, max_distance=4.0):
        corners = project(4, pose) + rng.normal(0, corner_std, 8)
        gyro = pose[2] + rng.normal(0, heading_std) if use_gyro else None
        r = table.lookup(4, corners, heading=gyro, heading_std=heading_std, corner_std=corner_std,
                         tilt_std=0.0)
        scaled.append([(r.x - pose[0]) / r.x_std, (r.y - pose[1]) / r.y_std,
                       angle_diff(r.heading, pose[2]) / r.heading_std])
    # 68% of a normal distribution is within 1 std dev; robust against the few ambiguous views
    spread = np.percentile(np.abs(scaled), 68.3, axis=0)
    assert (spread > 0.75).all() and (spread < 1.25).all(), spread


def test_std_devs_grow_with_distance_and_bad_matches(table):
    def lookup(pose, noise=0.0):
        corners = project(4, pose) + noise * np.array([1, -1, -1, 1, 1, 1, -1, -1])
        return table.lookup(4, corners, heading=pose[2])
    x, y = CORNERS[4].mean(axis=0)[:2]
    near, far = lookup((x - 2.03, y + 0.04, 0.0)), lookup((x - 5.03, y + 0.04, 0.0))
    assert far.x_std > 2 * near.x_std
    assert lookup((x - 5.03, y + 0.04, 0.0), noise=5.0).x_std > 2 * far.x_std


def test_without_a_fit_the_std_devs_are_infinite(table):
    r = table.lookup(4, table.tables[4].corners_px()[0], refine=False)
    assert math.isinf(r.x_std) and math.isinf(r.y_std) and math.isinf(r.heading_std)


def test_entry_without_neighbours_is_returned_unfitted(table):
    t = table.tables[4]
    alone = build_table([3], [40], [50], t.corners_px()[:1], table_info(CONFIG, CAM, 4, 20, 180))
    r = LookupTable({4: alone}).lookup(4, t.corners_px()[0])
    assert (r.x, r.y) == pytest.approx((4.0, 5.0))
    assert math.isinf(r.x_std)


def test_tilt_jacobian_matches_a_tilted_robot():
    from vector_vision.compare import CameraModel
    from vector_vision.extra_logic.math_helper import tilt_jacobian
    # camera at the robot's origin: the jacobian leaves out that a higher camera also moves when tilting
    model = CameraModel(CONFIG, dataclasses.replace(CAM, position=(0.0, 0.0, 0.0)))
    pose, angle = (9.0, 4.3, 0.1), math.radians(0.1)
    level = model.project(4, pose).reshape(8)
    jacobian = tilt_jacobian(level, CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.quaternion)
    for axis in (0, 1):  # roll, pitch
        tilt = cv2.Rodrigues(np.eye(3)[axis] * angle)[0]
        moved = model.project(4, pose, tilt).reshape(8) - level
        np.testing.assert_allclose(jacobian[:, axis] * angle, moved, atol=0.01 * np.abs(moved).max())


@pytest.mark.parametrize("tag_id", [4, 20])
def test_tilt_allowance_keeps_errors_small_and_std_devs_honest(table, tag_id):
    from vector_vision.compare import CameraModel
    model, rng = CameraModel(CONFIG, CAM), np.random.default_rng(8)
    tilt_std, heading_std = math.radians(1.0), math.radians(0.5)
    ignored, allowed, scaled = [], [], []
    for pose in off_grid_poses(table, tag_id, 400, max_distance=4.0):
        tilt = cv2.Rodrigues(np.append(rng.normal(0, tilt_std, 2), 0.0))[0]
        corners = model.project(tag_id, pose, tilt).reshape(8) + rng.normal(0, 0.3, 8)
        gyro = pose[2] + rng.normal(0, heading_std)
        for errors, std in ((ignored, 0.0), (allowed, tilt_std)):
            r = table.lookup(tag_id, corners, heading=gyro, heading_std=heading_std, tilt_std=std)
            errors.append(math.hypot(r.x - pose[0], r.y - pose[1]))
        scaled.append([(r.x - pose[0]) / r.x_std, (r.y - pose[1]) / r.y_std])
    assert np.median(allowed) < np.median(ignored) / 2
    spread = np.percentile(np.abs(scaled), 68.3, axis=0)
    assert (spread > 0.7).all() and (spread < 1.3).all(), spread


def test_pixel_error_ignores_tilt_but_not_a_wrong_shape(table):
    from vector_vision.compare import CameraModel
    model, pose = CameraModel(CONFIG, CAM), (8.53, 4.21, 0.03)
    tilt = cv2.Rodrigues(np.radians([0.5, 0.5, 0.0]))[0]
    tilted = model.project(4, pose, tilt).reshape(8)
    wrong_shape = model.project(4, pose).reshape(8) + 5 * np.array([1, -1, -1, 1, 1, 1, -1, -1])
    assert np.abs(tilted - model.project(4, pose).reshape(8)).max() > 5
    assert table.lookup(4, tilted, heading=pose[2]).error_px < 0.5
    assert table.lookup(4, wrong_shape, heading=pose[2]).error_px > 3
