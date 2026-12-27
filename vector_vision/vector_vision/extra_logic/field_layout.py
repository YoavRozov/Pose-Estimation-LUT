import json

import warp as wp

from data_objects.apriltag import AprilTag, make_apriltag


def load_field_size(json_path: str) -> tuple[float, float]:
    """(length, width) of the field in meters, from the map's `field` section."""
    with open(json_path, "r") as f:
        field = json.load(f)["field"]
    return field["length"], field["width"]


def load_field_layout(json_path: str, tag_size: float, tag_ids: list[int] | None = None) -> dict[int, AprilTag]:
    """Loads the map's tags, or only those in `tag_ids` if given."""
    with open(json_path, "r") as f:
        data = json.load(f)

    tags = {}
    for entry in data["tags"]:
        tag_id = entry["ID"]
        if tag_ids is not None and tag_id not in tag_ids:
            continue
        t = entry["pose"]["translation"]
        q = entry["pose"]["rotation"]["quaternion"]

        center = wp.vec3(t["x"], t["y"], t["z"])
        # WPILib JSON is scalar-first (W,X,Y,Z) -> Warp quat is (x,y,z,w)
        rotation = wp.quat(q["X"], q["Y"], q["Z"], q["W"])

        tags[tag_id] = make_apriltag(tag_id, center, rotation, tag_size)

    return tags
