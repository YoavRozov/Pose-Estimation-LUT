import os

import numpy as np
import warp as wp

from extra_logic.config_loader import load_config
from extra_logic.field_layout import load_field_layout, load_field_size
from extra_logic.math_helper import build_cam_to_robot, compute_sweep_box, host_mirror, pick_sample_pose_near_tag, \
    run_single_pose_check
from generator_kernel import sweep_tag_corners
from lut_format import build_table, write_table
from visualize.visualize import plot_field_layout, plot_sweep_regions, plot_projection_crosscheck


def build_pose_grid(bounds: dict, grid: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """
    Full rectangular grid as flat xs, ys, thetas, plus its (theta, x, y) shape.
    Ordered by theta, x, y, which is the order the table format needs.
    """
    xs_1d = np.arange(bounds["x_min"], bounds["x_max"], grid["xy_resolution"])
    ys_1d = np.arange(bounds["y_min"], bounds["y_max"], grid["xy_resolution"])
    thetas_1d = np.radians(np.arange(0.0, 360.0, grid["theta_resolution_deg"]))

    tt, xx, yy = np.meshgrid(thetas_1d, xs_1d, ys_1d, indexing="ij")
    return xx.ravel().astype(np.float32), yy.ravel().astype(np.float32), tt.ravel().astype(np.float32), tt.shape


def table_info(cfg: dict, tag_id: int, n_theta: int) -> dict:
    """The table header fields that come from the config and the field map."""
    field_length, field_width = load_field_size(cfg["field_layout_json"])
    camera = {k: cfg["camera"][k] for k in ("fx", "fy", "cx", "cy", "image_width", "image_height")}
    mount = cfg["cam_to_robot"]
    return camera | {
        "tag_id": tag_id, "n_theta": n_theta,
        "x_min": cfg["field_bounds"]["x_min"], "y_min": cfg["field_bounds"]["y_min"],
        "xy_resolution": cfg["grid"]["xy_resolution"],
        "theta_resolution_deg": cfg["grid"]["theta_resolution_deg"],
        "field_length": field_length, "field_width": field_width,
        "cam_to_robot": mount["translation"] + mount["rotation_quaternion"],
        "field_layout": os.path.basename(cfg["field_layout_json"]),
    }


def generate_lut(config_path: str):
    wp.init()
    cfg = load_config(config_path)
    cam_cfg = cfg["camera"]
    tags = load_field_layout(cfg["field_layout_json"], cam_cfg["tag_size"], cfg["tag_ids"])
    cam_to_robot = build_cam_to_robot(cfg["cam_to_robot"])

    # --- VISUAL CHECKPOINT 1: field layout ---
    plot_field_layout(host_mirror(tags), cfg["field_bounds"])

    # --- VISUAL CHECKPOINT 2: sweep regions ---
    sweep_boxes = {tid: compute_sweep_box(t, cfg["camera"]["max_range"], cfg["field_bounds"])
                   for tid, t in tags.items()}
    plot_sweep_regions(host_mirror(tags), cfg["field_bounds"], sweep_boxes)

    # --- VISUAL CHECKPOINT 3: projection cross-check on one sample tag/pose ---
    sample_tag_id = next(iter(tags))
    sample_pose = pick_sample_pose_near_tag(tags[sample_tag_id], cfg["field_bounds"])
    sample_corners = run_single_pose_check(tags[sample_tag_id], cam_to_robot, cam_cfg, sample_pose)
    plot_projection_crosscheck(host_mirror(tags)[sample_tag_id], cam_to_robot, cam_cfg,
                               sample_pose, sample_corners)

    confirm = input("\nDo all 3 visualizations look correct? Type 'yes' to proceed "
                    "with full dataset generation: ").strip().lower()
    if confirm != "yes":
        print("Aborted. Fix the flagged issue and re-run.")
        return

    xs_np, ys_np, thetas_np, grid_shape = build_pose_grid(cfg["field_bounds"], cfg["grid"])
    n = len(xs_np)
    print(f"Grid size: {n:,} poses per tag")

    xs = wp.array(xs_np, dtype=wp.float32)
    ys = wp.array(ys_np, dtype=wp.float32)
    thetas = wp.array(thetas_np, dtype=wp.float32)

    for tag_id, tag in tags.items():
        out_corners = wp.zeros((n, 8), dtype=wp.float32)
        out_valid = wp.zeros(n, dtype=wp.int32)

        wp.launch(
            kernel=sweep_tag_corners,
            dim=n,
            inputs=[
                xs, ys, thetas, tag, cam_to_robot,
                cam_cfg["fx"], cam_cfg["fy"], cam_cfg["cx"], cam_cfg["cy"],
                float(cam_cfg["image_width"]), float(cam_cfg["image_height"]),
                cam_cfg["max_range"],
            ],
            outputs=[out_corners, out_valid],
        )

        valid_mask = out_valid.numpy().astype(bool)
        n_valid = valid_mask.sum()
        print(f"Tag {tag_id}: {n_valid:,} / {n:,} valid poses")

        indices = np.unravel_index(np.flatnonzero(valid_mask), grid_shape)
        table = build_table(*indices, out_corners.numpy()[valid_mask], table_info(cfg, tag_id, grid_shape[0]))

        out_path = f"{cfg['output_dir']}/tag_{tag_id}.lut"
        write_table(out_path, table)
        print(f"  -> wrote {out_path}")
