"""How much of the field a camera mount covers, without generating its tables. No windows here."""
from typing import NamedTuple

import numpy as np
import warp as wp

from vector_vision.extra_logic.config_loader import CameraConfig, Config
from vector_vision.extra_logic.field_layout import load_field_layout
from vector_vision.extra_logic.math_helper import build_cam_to_robot
from vector_vision.generator_kernel import project_poses


class MountCoverage(NamedTuple):
    one_tag: np.ndarray  # (x, y) grid: share of robot headings with at least one tag in view
    two_tags: np.ndarray
    step: float


def mount_coverage(config: Config, camera: CameraConfig, step: float = 0.2, heading_step: float = 5.0) -> MountCoverage:
    xs, ys = np.arange(0, config.field_length, step), np.arange(0, config.field_width, step)
    headings = np.radians(np.arange(0, 360, heading_step))
    grid = np.meshgrid(xs, ys, headings, indexing="ij")
    poses = [wp.array(axis.ravel().astype(np.float32), dtype=wp.float32) for axis in grid]
    mount = build_cam_to_robot(camera.position, camera.quaternion)
    in_view = np.zeros(grid[0].size, dtype=int)
    for tag in load_field_layout(config.field_path, config.tag_size).values():
        in_view += project_poses(tag, mount, camera, *poses)[1].numpy()
    in_view = in_view.reshape(grid[0].shape)
    return MountCoverage((in_view >= 1).mean(axis=2), (in_view >= 2).mean(axis=2), step)
