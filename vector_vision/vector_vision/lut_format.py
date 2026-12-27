"""
Compact lookup table file: one `tag_<id>.lut` per tag, flat and little-endian so it can be memory-mapped.

    offset  type                    content
    0       HEADER (256 bytes)      see below
    256     uint32[n_theta + 1]     theta_start: first run of each heading index
    ...     uint32[n_runs + 1]      run_start: first entry of each run
    ...     uint16[n_runs]          run_x: x index of the run
    ...     uint16[n_runs]          run_y: y index of the run's first entry
    ...     uint16[n_entries][8]    corners: x0,y0..x3,y3 in BR, BL, TL, TR order

Entries are sorted by heading, x, y. A run is a stretch of entries with the same heading and x and
consecutive y, so entry e of run r has y index run_y[r] + (e - run_start[r]). To decode:

    x = x_min + x_index * xy_resolution             heading = radians(theta_index * theta_resolution_deg)
    y = y_min + y_index * xy_resolution             pixel = corner / corner_scale - corner_offset

If partner_id is not 0, the table also serves that tag. Look it up with unchanged corners (and the gyro
heading turned by 180 degrees), then return field_length - x, field_width - y and heading + 180 degrees.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"VVLUT"
VERSION = 1

HEADER = np.dtype([
    ("magic", "S8"),
    ("version", "<u4"), ("tag_id", "<u4"), ("n_entries", "<u4"), ("n_runs", "<u4"), ("n_theta", "<u4"),
    ("partner_id", "<u4"),  # tag that uses this table rotated by 180 degrees, 0 if none
    ("x_min", "<f8"), ("y_min", "<f8"), ("xy_resolution", "<f8"), ("theta_resolution_deg", "<f8"),
    ("field_length", "<f8"), ("field_width", "<f8"),
    ("corner_scale", "<f8"), ("corner_offset", "<f8"),
    # what the table was generated with, so a reader can refuse a table made for another camera or map
    ("fx", "<f8"), ("fy", "<f8"), ("cx", "<f8"), ("cy", "<f8"), ("image_width", "<u4"), ("image_height", "<u4"),
    ("cam_to_robot", "<f8", (7,)),  # x, y, z, qx, qy, qz, qw of the camera body (X forward, Z up)
    ("field_layout", "S64"),
])
assert HEADER.itemsize == 256

UINT16_MAX = 65535
BYTES_PER_ENTRY = 16


@dataclass
class TagTable:
    header: np.void
    theta_start: np.ndarray
    run_start: np.ndarray
    run_x: np.ndarray
    run_y: np.ndarray
    corners: np.ndarray

    def poses(self, entries=None) -> np.ndarray:
        """(N, 3) x, y, heading of the given entries, or of all of them."""
        h = self.header
        entries = np.arange(h["n_entries"]) if entries is None else np.atleast_1d(entries)
        run = np.searchsorted(self.run_start, entries, side="right") - 1
        theta = np.searchsorted(self.theta_start, run, side="right") - 1
        y = self.run_y[run] + (entries - self.run_start[run].astype(np.int64))
        return np.column_stack([
            h["x_min"] + self.run_x[run] * h["xy_resolution"],
            h["y_min"] + y * h["xy_resolution"],
            np.radians(theta * h["theta_resolution_deg"]),
        ])

    def indices(self, entry: int) -> tuple[int, int, int]:
        """(theta, x, y) grid indices of an entry."""
        run = int(np.searchsorted(self.run_start, np.uint32(entry), side="right")) - 1
        theta = int(np.searchsorted(self.theta_start, np.uint32(run), side="right")) - 1
        return theta, int(self.run_x[run]), int(self.run_y[run]) + entry - int(self.run_start[run])

    def find(self, theta: int, x: int, y: int):
        """The entry at the given grid indices, or None if the table has none there."""
        if not (0 <= x <= UINT16_MAX and 0 <= y <= UINT16_MAX):
            return None
        theta %= int(self.header["n_theta"])  # headings wrap around
        first, last = int(self.theta_start[theta]), int(self.theta_start[theta + 1])
        # typed scalars keep numpy from converting the whole array
        low, high = (first + int(np.searchsorted(self.run_x[first:last], np.uint16(x), side=s)) for s in ("left", "right"))
        run = low + int(np.searchsorted(self.run_y[low:high], np.uint16(y), side="right")) - 1
        if run < low:
            return None
        entry = int(self.run_start[run]) + y - int(self.run_y[run])
        return entry if entry < self.run_start[run + 1] else None

    def corners_px(self) -> np.ndarray:
        """(N, 8) corner pixels of all entries."""
        return (self.corners / self.header["corner_scale"] - self.header["corner_offset"]).astype(np.float32)


def build_table(theta_index, x_index, y_index, corners_px, info: dict) -> TagTable:
    """Packs entries sorted by (theta, x, y) grid index. `info` holds the remaining header fields."""
    it, ix, iy = (np.asarray(a, dtype=np.int64) for a in (theta_index, x_index, y_index))
    n = len(it)
    if n and max(ix.max(), iy.max()) > UINT16_MAX:
        raise ValueError("Grid is too fine: x and y indices must fit in 16 bits")
    key = (it << 32) | (ix << 16) | iy
    if (np.diff(key) <= 0).any():
        raise ValueError("Entries must be unique and sorted by theta, x, y")

    continues_run = (np.diff(key) == 1) & (np.diff(key >> 16) == 0)
    first = np.flatnonzero(np.concatenate([[True], ~continues_run])) if n else np.array([], dtype=np.int64)

    header = np.zeros((), dtype=HEADER)
    for name, value in info.items():
        header[name] = value
    header["magic"], header["version"] = MAGIC, VERSION
    header["n_entries"], header["n_runs"] = n, len(first)
    header["corner_offset"] = 0.5  # the image spans -0.5 .. size - 0.5
    header["corner_scale"] = UINT16_MAX / max(info["image_width"], info["image_height"])

    packed = np.rint((np.asarray(corners_px, dtype=np.float64) + 0.5) * header["corner_scale"])
    if n and (packed.min() < 0 or packed.max() > UINT16_MAX):
        raise ValueError("Corners must lie inside the image")
    return TagTable(
        header=header[()],
        theta_start=np.searchsorted(it[first], np.arange(info["n_theta"] + 1)).astype("<u4"),
        run_start=np.append(first, n).astype("<u4"),
        run_x=ix[first].astype("<u2"),
        run_y=iy[first].astype("<u2"),
        corners=packed.astype("<u2"),
    )


def write_table(path, table: TagTable):
    """Writes to a temporary file first, so an interrupted run never leaves a damaged table."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as f:
            for part in (table.header, table.theta_start, table.run_start, table.run_x, table.run_y, table.corners):
                f.write(part.tobytes())
        try:
            os.replace(temporary, path)
        except PermissionError:  # Windows doesn't allow replacing a file that is memory-mapped
            raise OSError(f"Can't replace {path}: it's in use. Close the programs that have the tables open") from None
    finally:
        temporary.unlink(missing_ok=True)


def read_table(path) -> TagTable:
    """Memory-maps a table file."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if len(raw) < HEADER.itemsize or bytes(raw[:8]) != MAGIC.ljust(8, b"\0"):
        raise ValueError(f"{path} is not a lookup table file")
    header = raw[:HEADER.itemsize].view(HEADER)[0]
    if header["version"] != VERSION:
        raise ValueError(f"{path} has format version {header['version']}, expected {VERSION}")

    n_entries, n_runs, n_theta = (int(header[k]) for k in ("n_entries", "n_runs", "n_theta"))
    parts, position = [], HEADER.itemsize
    for dtype, count in (("<u4", n_theta + 1), ("<u4", n_runs + 1), ("<u2", n_runs), ("<u2", n_runs),
                         ("<u2", n_entries * 8)):
        end = position + count * np.dtype(dtype).itemsize
        parts.append((position, end, dtype))
        position = end
    if position != len(raw):
        raise ValueError(f"{path} has the wrong size: {len(raw)} bytes, expected {position}")
    theta_start, run_start, run_x, run_y, corners = (raw[a:b].view(dtype) for a, b, dtype in parts)
    return TagTable(header, theta_start, run_start, run_x, run_y, corners.reshape(-1, 8))
