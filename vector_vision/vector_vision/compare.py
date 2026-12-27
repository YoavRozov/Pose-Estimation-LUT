"""Simulated accuracy and speed of the lookup table against PnP: `vector-vision compare robot.yaml`."""
import math
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np

from .extra_logic.config_loader import CameraConfig, Config
from .extra_logic.field_layout import load_field_layout
from .extra_logic.math_helper import _BODY_TO_OPTICAL_MATRIX, corner_precision, host_mirror, quat_to_rotmat, wrap_angle
from .lookup import LookupTable

WALL_MARGIN = 0.4  # the robot's centre can't get closer to the wall than this


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class CameraModel:
    """The camera, its mount and the map in plain numpy, independent of the code that makes the tables."""

    def __init__(self, config: Config, camera: CameraConfig):
        self.config, self.camera = config, camera
        self.matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.0]])
        self.rotation = quat_to_rotmat(np.array(camera.quaternion)) @ _BODY_TO_OPTICAL_MATRIX.T  # camera -> robot
        self.position = np.array(camera.position)
        tags = host_mirror(load_field_layout(config.field_path, config.tag_size))
        self.corners = {i: tag["corners"][::-1] for i, tag in tags.items()}  # BR, BL, TL, TR

    def to_camera(self, points, pose, tilt=np.eye(3)):
        in_robot = (points - [pose[0], pose[1], 0.0]) @ (rot_z(pose[2]) @ tilt)
        return (in_robot - self.position) @ self.rotation

    def project(self, tag_id, pose, tilt=np.eye(3)):
        """(4, 2) pixels, or None if a corner is behind the camera."""
        p = self.to_camera(self.corners[tag_id], pose, tilt)
        if (p[:, 2] <= 0).any():
            return None
        return p[:, :2] / p[:, 2:] * [self.camera.fx, self.camera.fy] + [self.camera.cx, self.camera.cy]


class View(NamedTuple):
    tag_id: int
    pose: np.ndarray  # the true x, y, heading
    corners: np.ndarray  # (8,) measured pixels
    gyro: float


def simulate_views(model: CameraModel, count: int, corner_std: float, heading_std: float, tilt_std: float,
                   seed: int = 0) -> list[View]:
    """Random views of all tags on the field. tilt_std: robot roll and pitch in radians."""
    rng = np.random.default_rng(seed)
    config, camera = model.config, model.camera
    tag_ids = sorted(model.corners)
    limit = np.array([camera.image_width, camera.image_height]) - 0.5
    views = []
    while len(views) < count:
        tag_id = tag_ids[rng.integers(len(tag_ids))]
        pose = np.array([rng.uniform(WALL_MARGIN, config.field_length - WALL_MARGIN),
                         rng.uniform(WALL_MARGIN, config.field_width - WALL_MARGIN), rng.uniform(-math.pi, math.pi)])
        roll, pitch = rng.normal(0, 1, 2) * tilt_std
        noise, gyro_noise = rng.normal(0, 1, (4, 2)) * corner_std, rng.normal() * heading_std

        corners = model.corners[tag_id]
        camera_position = np.array([pose[0], pose[1], 0.0]) + rot_z(pose[2]) @ model.position
        normal = np.cross(corners[2] - corners[3], corners[0] - corners[3])
        if normal @ (camera_position - corners.mean(axis=0)) <= 0:
            continue
        if model.to_camera(corners, pose)[:, 2].max() > camera.max_range:
            continue
        tilt = cv2.Rodrigues(np.array([roll, pitch, 0.0]))[0]
        pixels = model.project(tag_id, pose, tilt)
        if pixels is None:
            continue
        pixels = pixels + noise
        if (pixels < -0.5).any() or (pixels > limit).any():
            continue
        views.append(View(tag_id, pose, pixels.reshape(8), pose[2] + gyro_noise))
    return views


def _pnp_candidates(model: CameraModel, tag_id: int, corners):
    """Both (x, y, heading, camera-to-tag translation) solutions of OpenCV's square-tag PnP, best first."""
    br, bl, tl, tr = model.corners[tag_id]
    half = model.config.tag_size / 2
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])  # TL, TR, BR, BL
    pixels = np.asarray(corners, dtype=np.float64).reshape(4, 2)[[2, 3, 0, 1]]
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(square, pixels, model.matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)

    right, up = (tr - tl) / (2 * half), (tl - bl) / (2 * half)
    tag_rotation = np.column_stack([right, up, np.cross(right, up)])  # tag -> field
    center = (br + bl + tl + tr) / 4
    solutions = []
    for rvec, tvec in zip(rvecs, tvecs):
        camera_rotation = tag_rotation @ cv2.Rodrigues(rvec)[0].T  # camera -> field
        robot_rotation = camera_rotation @ model.rotation.T
        position = center - camera_rotation @ tvec[:, 0] - robot_rotation @ model.position
        heading = math.atan2(robot_rotation[1, 0], robot_rotation[0, 0])
        solutions.append((position[0], position[1], heading, tvec[:, 0]))
    return solutions


def solve_pnp(model: CameraModel, tag_id: int, corners, gyro: Optional[float] = None):
    """Plain PnP. The gyro only picks between the two solutions."""
    solutions = _pnp_candidates(model, tag_id, corners)
    if gyro is not None:
        solutions.sort(key=lambda s: abs(wrap_angle(s[2] - gyro)))
    return solutions[0][:3]


def solve_pnp_gyro_heading(model: CameraModel, tag_id: int, corners, gyro: float):
    """Uses PnP only for where the tag is relative to the camera, and the gyro for the heading."""
    in_camera = _pnp_candidates(model, tag_id, corners)[0][3]
    x, y, _ = model.corners[tag_id].mean(axis=0) - rot_z(gyro) @ (model.rotation @ in_camera + model.position)
    return x, y, gyro


def solve_constrained(model: CameraModel, tag_id: int, corners, gyro: Optional[float] = None,
                      heading_std: float = math.radians(0.5), corner_std: float = 0.3,
                      tilt_std: float = math.radians(0.5)):
    """
    PnP refined with what the lookup table also knows: the robot is on the floor, the camera's mount
    and the gyro. Finds x, y and heading directly by least squares.
    """
    if gyro is not None:
        starts = [solve_pnp_gyro_heading(model, tag_id, corners, gyro)]
    else:
        starts = [solution[:3] for solution in _pnp_candidates(model, tag_id, corners)]
    camera = model.camera
    whiten = np.linalg.cholesky(corner_precision(corner_std, tilt_std, corners, camera.fx, camera.fy, camera.cx,
                                                 camera.cy, camera.quaternion)).T
    fits = [_fit_on_floor(model, tag_id, corners, start, gyro, heading_std, whiten) for start in starts]
    pose, cost = min(fits, key=lambda fit: fit[1])
    return pose if math.isfinite(cost) else starts[0]


def _fit_on_floor(model, tag_id, corners, start, gyro, heading_std, whiten):
    """Gauss-Newton from `start`. Returns (pose, cost); the cost is infinite if it diverged."""
    pixels = np.asarray(corners).reshape(4, 2)
    focal, center = np.array([model.camera.fx, model.camera.fy]), np.array([model.camera.cx, model.camera.cy])
    pose, cost = np.array(start, dtype=float), math.inf
    for _ in range(20):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        offset = model.corners[tag_id] - [pose[0], pose[1], 0.0]
        p = model.to_camera(model.corners[tag_id], pose)
        if (p[:, 2] <= 0).any():
            return tuple(pose), math.inf
        # derivatives of the corners by x, y and heading: in the robot frame, then in the camera frame
        d_robot = np.stack([np.tile([-c, s, 0.0], (4, 1)), np.tile([-s, -c, 0.0], (4, 1)),
                            np.column_stack([-s * offset[:, 0] + c * offset[:, 1],
                                             -c * offset[:, 0] - s * offset[:, 1], np.zeros(4)])])
        d = d_robot @ model.rotation
        z = p[:, 2:]
        jacobian = whiten @ (focal * (d[:, :, :2] * z - p[:, :2] * d[:, :, 2:]) / z ** 2).reshape(3, 8).T
        residual = whiten @ (pixels - (p[:, :2] / z * focal + center)).reshape(8)
        if gyro is not None:
            jacobian = np.vstack([jacobian, [0, 0, 1 / heading_std]])
            residual = np.append(residual, wrap_angle(gyro - pose[2]) / heading_std)
        cost = float(residual @ residual)
        try:
            step = np.linalg.solve(jacobian.T @ jacobian, jacobian.T @ residual)
        except np.linalg.LinAlgError:  # ran off to infinity
            return tuple(pose), math.inf
        pose = pose + step
        if np.abs(step).max() < 1e-6:
            break
    return tuple(pose), cost


class Score(NamedTuple):
    method: str
    median_cm: float
    p95_cm: float
    heading_p95_deg: float
    median_ms: float
    failed: int


def score(name: str, solver, views: list[View]) -> Score:
    position, heading, times, failed = [], [], [], 0
    for view in views:
        start = time.perf_counter()
        result = solver(view)
        times.append(time.perf_counter() - start)
        if result is None:
            failed += 1
            continue
        position.append(math.hypot(result[0] - view.pose[0], result[1] - view.pose[1]) * 100)
        heading.append(abs(math.degrees(wrap_angle(result[2] - view.pose[2]))))
    if not position:
        return Score(name, math.nan, math.nan, math.nan, math.nan, failed)
    return Score(name, float(np.median(position)), float(np.percentile(position, 95)),
                 float(np.percentile(heading, 95)), float(np.median(times)) * 1e3, failed)


def compare(config: Config, camera: CameraConfig, samples: int = 1000, corner_std: float = 0.3,
            heading_std_deg: float = 0.5) -> dict[str, list[Score]]:
    folder = config.camera_dir(camera)
    if not any(folder.glob("tag_*.lut")):
        raise LookupError(f"No tables in {folder}. Run `vector-vision generate` first")
    table, model = LookupTable.load(folder), CameraModel(config, camera)
    heading_std = math.radians(heading_std_deg)
    noise = dict(heading_std=heading_std, corner_std=corner_std)

    def methods(gyro):
        def heading(view):
            return view.gyro if gyro else None
        result = [
            ("Lookup, nearest", lambda v: table.lookup(v.tag_id, v.corners, heading(v), refine=False)),
            ("Lookup, fitted", lambda v: table.lookup(v.tag_id, v.corners, heading(v), **noise)),
            ("PnP", lambda v: solve_pnp(model, v.tag_id, v.corners, heading(v))),
            ("PnP, flat floor", lambda v: solve_constrained(model, v.tag_id, v.corners, heading(v), **noise)),
        ]
        if gyro:
            result.insert(3, ("PnP, gyro heading", lambda v: solve_pnp_gyro_heading(model, v.tag_id, v.corners, v.gyro)))
        return result

    flat = simulate_views(model, samples, corner_std, heading_std, 0.0)
    slight, strong = (simulate_views(model, samples, corner_std, heading_std, math.radians(t)) for t in (0.5, 1.0))
    return {title: [score(name, solver, views) for name, solver in methods(gyro)] for title, views, gyro in (
        ("With gyro, level robot", flat, True),
        ("With gyro, 0.5 deg robot tilt", slight, True),
        ("With gyro, 1 deg robot tilt", strong, True),
        ("Without gyro, 0.5 deg robot tilt", slight, False),
    )}


def print_comparison(config: Config, camera: CameraConfig, samples: int):
    results = compare(config, camera, samples)
    print(f"Camera '{camera.name}': {samples} simulated views, 0.3 px corner noise, 0.5 deg gyro noise.\n"
          "The fits allow for 0.5 deg of robot tilt. Noise and tilt are standard deviations.")
    for title, scores in results.items():
        print(f"\n{title}\n  {'method':<20}{'median':>10}{'95% under':>12}{'heading 95%':>14}{'time':>10}{'failed':>8}")
        for s in scores:
            print(f"  {s.method:<20}{s.median_cm:>7.1f} cm{s.p95_cm:>9.1f} cm{s.heading_p95_deg:>10.2f} deg"
                  f"{s.median_ms:>7.2f} ms{s.failed:>8}")
