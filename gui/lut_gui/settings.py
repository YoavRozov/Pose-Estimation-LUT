"""The settings as plain dicts, the way they are in the YAML file, and whether tables match them. No windows here."""
import copy
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from vector_vision.compare import CameraModel
from vector_vision.extra_logic.config_loader import CameraConfig, Config
from vector_vision.extra_logic.field_layout import builtin_field_path, find_partner_tags, load_field_layout
from vector_vision.lut_format import read_table
from vector_vision.lut_generator import table_info

CAMERA_KEYS = ("fx", "fy", "cx", "cy", "image_width", "image_height", "max_range")
MOUNT_KEYS = ("x", "y", "z", "yaw", "pitch", "roll")


def new_camera(name: str = "front") -> dict:
    return {"name": name, "fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0, "image_width": 1280,
            "image_height": 720, "max_range": 7.0,
            "mount": {"x": 0.0, "y": 0.0, "z": 0.3, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}}


def new_settings() -> dict:
    return {"field": "2026-rebuilt-welded", "tag_size": 0.1651, "output_dir": "output", "use_symmetry": True,
            "grid": {"xy_resolution": 0.05, "theta_resolution_deg": 1.0}, "cameras": [new_camera()]}


def read_settings(path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} has no settings in it")
    return {"use_symmetry": True} | data


def parse_value(text: str):
    """What was typed into a number field. Anything else stays text, so the config check can complain about it."""
    text = text.strip()
    if not text:
        return None
    for kind in (int, float):
        try:
            value = kind(text)
            return value if math.isfinite(value) else text
        except ValueError:
            pass
    return text


def _scalar(value) -> str:
    return yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=float("inf")).split("\n")[0]


def to_yaml(settings: dict) -> str:
    """The settings as YAML with explanations."""
    grid = settings.get("grid") or {}
    text = f"""\
# One robot: the field, the grid and all its cameras. Paths are relative to this file.
# Generate the tables with:  vector-vision generate <this file>

field: {_scalar(settings.get("field"))}    # built-in map name, or a path to a WPILib field JSON
tag_size: {_scalar(settings.get("tag_size"))}    # meters, full edge length
output_dir: {_scalar(settings.get("output_dir"))}    # each camera gets its own folder in here

# Store one tag of each pair that matches when the field is rotated by 180 degrees.
# The pairs are found from the map. Set to false to store every tag.
use_symmetry: {_scalar(settings.get("use_symmetry"))}

grid:
  xy_resolution: {_scalar(grid.get("xy_resolution"))}    # meters
  theta_resolution_deg: {_scalar(grid.get("theta_resolution_deg"))}    # must divide 360

# max_range and the mount position are in meters, angles in degrees. The mount is measured from the
# robot's centre on the floor: +x forward, +y left, +z up; +yaw turns left, +pitch tilts DOWN, +roll leans right.
cameras:
"""
    for camera in settings.get("cameras") or []:
        text += f"  - name: {_scalar(camera.get('name'))}\n"
        text += "".join(f"    {key}: {_scalar(camera.get(key))}\n" for key in CAMERA_KEYS)
        mount = camera.get("mount") or {}
        text += "    mount: {" + ", ".join(f"{key}: {_scalar(mount.get(key))}" for key in MOUNT_KEYS) + "}\n"
    return text


def move_settings(settings: dict, old_dir, new_dir) -> dict:
    """The settings for a config file in `new_dir`, with relative paths still pointing at the same places."""
    def move(path):
        target = os.path.normpath(os.path.join(os.path.abspath(old_dir), path))
        try:
            return Path(os.path.relpath(target, new_dir)).as_posix()
        except ValueError:  # another drive on Windows
            return Path(target).as_posix()

    moved = copy.deepcopy(settings)
    if isinstance(moved.get("output_dir"), str) and not os.path.isabs(moved["output_dir"]):
        moved["output_dir"] = move(moved["output_dir"])
    field = moved.get("field")
    if isinstance(field, str) and field and not os.path.isabs(field) and not builtin_field_path(field).is_file():
        moved["field"] = move(field)
    return moved


def describe_mount(yaw: float, pitch: float, roll: float) -> str:
    """The camera's direction in words, to catch sign mistakes."""
    yaw = (yaw + 180) % 360 - 180
    named = {0: "forward", 90: "left", -90: "right", -180: "backward"}
    side = "left" if yaw > 0 else "right"
    look = next((name for angle, name in named.items() if abs(yaw - angle) < 1), None)
    if look is None:
        look = "backward" if abs(yaw) > 179 else f"{abs(yaw):g}° {side} of forward"
    text = f"Looks {look}, " + ("level" if abs(pitch) < 0.05 else
                                f"tilted {abs(pitch):g}° {'down' if pitch > 0 else 'up'}")
    if abs(roll) >= 0.05:
        text += f", rolled {abs(roll):g}° {'right' if roll > 0 else 'left'}"
    return text


class TableStatus(NamedTuple):
    state: str  # ready, outdated or missing
    text: str


def table_status(config: Config, camera: CameraConfig) -> TableStatus:
    """Whether this camera's tables exist and were made with these settings. Can't tell if max_range changed."""
    folder = config.camera_dir(camera)
    files = {path.name for path in folder.glob("tag_*.lut")}
    if not files:
        return TableStatus("missing", "No tables yet")

    tags = load_field_layout(config.field_path, config.tag_size)
    partners = find_partner_tags(tags, config.field_length, config.field_width) if config.use_symmetry else {}
    stored = [tag_id for tag_id in tags if tag_id not in partners.values()]
    if files != {f"tag_{tag_id}.lut" for tag_id in stored}:
        return TableStatus("outdated", "Made for other tags, or not finished")

    model = CameraModel(config, camera)
    for tag_id in stored:
        try:
            table = read_table(folder / f"tag_{tag_id}.lut")
        except ValueError:
            return TableStatus("outdated", f"The table of tag {tag_id} is damaged")
        header = table.header
        expected = table_info(config, camera, tag_id, partners.get(tag_id, 0), int(header["n_theta"]))
        for key, value in expected.items():
            same = header[key] == value.encode() if isinstance(value, str) else np.allclose(header[key], value)
            if not same:
                return TableStatus("outdated", f"Made with another {key}")
        if header["n_entries"]:
            entry = int(header["n_entries"]) // 2
            pixels = model.project(tag_id, table.poses(entry)[0])
            stored_pixels = table.corners[entry] / header["corner_scale"] - header["corner_offset"]
            if pixels is None or np.abs(pixels.reshape(8) - stored_pixels).max() > 0.1:
                return TableStatus("outdated", "Made with another tag size or field map")
    return TableStatus("ready", f"{len(files)} tables, up to date")
