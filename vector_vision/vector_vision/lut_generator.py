import re

import numpy as np
import warp as wp

from .extra_logic.config_loader import CameraConfig, Config, load_config
from .extra_logic.field_layout import find_partner_tags, load_field_layout
from .extra_logic.math_helper import build_cam_to_robot, compute_sweep_box, host_mirror, pick_sample_pose_near_tag, \
    run_single_pose_check
from .generator_kernel import project_poses
from .lut_format import BYTES_PER_ENTRY, build_table, write_table
from .visualize.visualize import plot_field_layout, plot_sweep_regions, plot_projection_crosscheck

ESTIMATE_SAMPLES = 200_000


def build_pose_grid(config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """
    Full rectangular grid as flat xs, ys, thetas, plus its (theta, x, y) shape.
    Ordered by theta, x, y, which is the order the table format needs.
    """
    xs_1d = np.arange(0.0, config.field_length, config.xy_resolution)
    ys_1d = np.arange(0.0, config.field_width, config.xy_resolution)
    thetas_1d = np.radians(np.arange(round(360.0 / config.theta_resolution_deg)) * config.theta_resolution_deg)

    tt, xx, yy = np.meshgrid(thetas_1d, xs_1d, ys_1d, indexing="ij")
    return xx.ravel().astype(np.float32), yy.ravel().astype(np.float32), tt.ravel().astype(np.float32), tt.shape


def table_info(config: Config, camera: CameraConfig, tag_id: int, partner_id: int, n_theta: int) -> dict:
    """The table header fields that come from the config and the field map."""
    return {
        "tag_id": tag_id, "partner_id": partner_id, "n_theta": n_theta,
        "x_min": 0.0, "y_min": 0.0,
        "xy_resolution": config.xy_resolution, "theta_resolution_deg": config.theta_resolution_deg,
        "field_length": config.field_length, "field_width": config.field_width,
        "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
        "image_width": camera.image_width, "image_height": camera.image_height,
        "cam_to_robot": [*camera.position, *camera.quaternion],
        "field_layout": config.field_path.name,
    }


def estimate_size_mb(tags: dict, config: Config, grid: tuple) -> float:
    """Total table size, from the share of valid poses in a random sample of the grid."""
    xs, ys, thetas, _ = grid
    sample = np.random.default_rng(0).integers(0, len(xs), ESTIMATE_SAMPLES)
    poses = [wp.array(a[sample], dtype=wp.float32) for a in (xs, ys, thetas)]
    valid = 0
    for camera in config.cameras:
        mount = build_cam_to_robot(camera.position, camera.quaternion)
        for tag in tags.values():
            valid += int(project_poses(tag, mount, camera, *poses)[1].numpy().sum())
    return valid / ESTIMATE_SAMPLES * len(xs) * BYTES_PER_ENTRY / 1e6


def show_check_plots(tags: dict, config: Config):
    mirrored = host_mirror(tags)
    plot_field_layout(mirrored, config.field_bounds)
    for camera in config.cameras:
        print(f"Showing check plots for camera '{camera.name}'")
        plot_sweep_regions(mirrored, config.field_bounds, {
            tag_id: compute_sweep_box(tag, camera.max_range, config.field_bounds) for tag_id, tag in tags.items()})

        # projection cross-check against OpenCV on one sample tag/pose
        mount = build_cam_to_robot(camera.position, camera.quaternion)
        tag_id = next(iter(tags))
        x, y, theta = pick_sample_pose_near_tag(tags[tag_id], config.field_bounds)
        theta -= camera.yaw  # turn the robot so that this camera, not the robot's front, points at the tag
        corners = run_single_pose_check(tags[tag_id], mount, camera, (x, y, theta))
        plot_projection_crosscheck(mirrored[tag_id], mount, camera, (x, y, theta), corners)


def generate_lut(config_path, assume_yes: bool = False, dry_run: bool = False) -> bool:
    """
    Generates `<output_dir>/<camera name>/tag_<id>.lut` for every camera in the config.
    assume_yes: skip the check plots and the confirmation.
    dry_run: only print what would be generated and the estimated size.
    Returns False if the user declined.
    """
    config = load_config(config_path)
    wp.init()
    tags = load_field_layout(config.field_path, config.tag_size)

    partners = {}
    if config.use_symmetry:
        partners = find_partner_tags(tags, config.field_length, config.field_width)
        if partners:
            print("Field symmetry: stored tag -> also used for: "
                  + ", ".join(f"{a}->{b}" for a, b in partners.items()))
        else:
            print("The field has no 180-degree symmetry: storing every tag")
    tags = {tag_id: tag for tag_id, tag in tags.items() if tag_id not in partners.values()}

    grid = build_pose_grid(config)
    xs_np, ys_np, thetas_np, grid_shape = grid
    n = len(xs_np)
    print(f"Grid size: {n:,} poses per tag, {len(tags)} tags, {len(config.cameras)} camera(s)")
    print(f"Estimated size: {estimate_size_mb(tags, config, grid):.1f} MB in {config.output_dir}")

    if dry_run:
        return True
    if not assume_yes:
        show_check_plots(tags, config)
        confirm = input("\nDo all the plots look correct? Type 'yes' to generate the tables: ").strip().lower()
        if confirm != "yes":
            print("Aborted. Fix the flagged issue and re-run.")
            return False

    xs, ys, thetas = (wp.array(a, dtype=wp.float32) for a in (xs_np, ys_np, thetas_np))
    for camera in config.cameras:
        folder = config.camera_dir(camera)
        folder.mkdir(parents=True, exist_ok=True)
        mount = build_cam_to_robot(camera.position, camera.quaternion)

        for tag_id, tag in tags.items():
            corners, valid = project_poses(tag, mount, camera, xs, ys, thetas)
            valid_mask = valid.numpy().astype(bool)
            indices = np.unravel_index(np.flatnonzero(valid_mask), grid_shape)
            info = table_info(config, camera, tag_id, partners.get(tag_id, 0), grid_shape[0])
            write_table(folder / f"tag_{tag_id}.lut", build_table(*indices, corners.numpy()[valid_mask], info))
            print(f"{camera.name}: tag {tag_id}: {valid_mask.sum():,} poses")

        # tables of an earlier run with other tags would be loaded together with the new ones
        for path in folder.glob("tag_*.lut"):
            match = re.fullmatch(r"tag_(\d+)", path.stem)
            if match and int(match[1]) not in tags:
                print(f"{camera.name}: removing outdated {path.name}")
                path.unlink()
    return True
