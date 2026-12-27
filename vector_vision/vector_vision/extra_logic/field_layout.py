import json
from pathlib import Path

import numpy as np
import warp as wp

from ..data_objects.apriltag import AprilTag, make_apriltag

BUILTIN_FIELDS = Path(__file__).resolve().parents[1] / "field_layouts"

# How far a tag may be from the exact 180-degree rotation of its partner. The 2026 AndyMark map is off by 5 mm.
PARTNER_POSITION_TOLERANCE = 0.01
PARTNER_SHAPE_TOLERANCE = 0.001  # corners relative to the tag's centre, i.e. the orientation


def builtin_field_path(name: str) -> Path:
    return BUILTIN_FIELDS / f"{name}.json"


def find_field_path(field: str, base_dir: Path) -> Path:
    """`field` is a built-in map's name, or a path to a WPILib map relative to `base_dir`."""
    for path in (builtin_field_path(field), base_dir / field):
        if path.is_file():
            return path
    builtin = ", ".join(sorted(p.stem for p in BUILTIN_FIELDS.glob("*.json")))
    raise FileNotFoundError(f"no map file or built-in map named {field!r}. Built-in maps: {builtin}")


def load_field_size(json_path) -> tuple[float, float]:
    """(length, width) of the field in meters, from the map's `field` section."""
    with open(json_path, "r") as f:
        field = json.load(f)["field"]
    return float(field["length"]), float(field["width"])


def load_field_layout(json_path, tag_size: float) -> dict[int, AprilTag]:
    with open(json_path, "r") as f:
        data = json.load(f)

    tags = {}
    for entry in data["tags"]:
        tag_id = entry["ID"]
        t = entry["pose"]["translation"]
        q = entry["pose"]["rotation"]["quaternion"]

        center = wp.vec3(t["x"], t["y"], t["z"])
        # WPILib JSON is scalar-first (W,X,Y,Z) -> Warp quat is (x,y,z,w)
        rotation = wp.quat(q["X"], q["Y"], q["Z"], q["W"])

        tags[tag_id] = make_apriltag(tag_id, center, rotation, tag_size)

    return tags


def find_partner_tags(tags: dict[int, AprilTag], field_length: float, field_width: float) -> dict[int, int]:
    """
    {tag_id: partner_id} for tags that map onto each other when the field is rotated by 180 degrees.
    Only the lower ID of a pair is a key: its table also serves the partner. Mirror-image fields have
    no such pairs, so all their tags need their own table.
    """
    corners = {i: np.array([list(getattr(tag, f"corner{k}")) for k in range(4)]) for i, tag in tags.items()}
    partners, taken = {}, set()
    for tag_id in sorted(corners):
        if tag_id in taken:
            continue
        rotated = corners[tag_id] * [-1, -1, 1] + [field_length, field_width, 0]
        best, best_distance = None, PARTNER_POSITION_TOLERANCE
        for other in sorted(corners):
            if other <= tag_id or other in taken:
                continue
            offset = corners[other] - rotated
            distance = np.linalg.norm(offset.mean(axis=0))
            shape_error = np.abs(offset - offset.mean(axis=0)).max()
            if distance <= best_distance and shape_error <= PARTNER_SHAPE_TOLERANCE:
                best, best_distance = other, distance
        if best is not None:
            partners[tag_id] = best
            taken.add(best)
    return partners
