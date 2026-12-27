"""Reference corner -> robot pose lookup. MosaicVision's C++ lookup should give the same results."""
import math
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from scipy.spatial import cKDTree

from .lut_format import TagTable, read_table


class LookupResult(NamedTuple):
    x: float  # meters, WPILib field frame
    y: float
    heading: float  # radians, in [-pi, pi)
    error_px: float  # RMS pixel distance per corner between the query and the matched entry


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class LookupTable:
    def __init__(self, tables: dict[int, TagTable]):
        """tables: {tag_id: table}. Partner tags are found from the table headers."""
        self.tables = tables
        self._stored_for_partner = {int(t.header["partner_id"]): tag_id for tag_id, t in tables.items()
                                    if t.header["partner_id"]}
        self._trees = {}

    @classmethod
    def load(cls, folder) -> "LookupTable":
        """Loads all tables of one camera, i.e. `<output_dir>/<camera name>`."""
        tables = [read_table(path) for path in sorted(Path(folder).glob("tag_*.lut"))]
        if not tables:
            raise FileNotFoundError(f"No lookup tables in {folder}")
        return cls({int(table.header["tag_id"]): table for table in tables})

    def lookup(self, tag_id: int, corners, heading: Optional[float] = None,
               heading_window: float = math.radians(2.0)) -> Optional[LookupResult]:
        """
        Returns the stored pose whose corners are nearest to `corners` (undistorted pixels, in
        BR, BL, TL, TR order), or None if the table has no entry within the heading window.

        heading: robot gyro heading in the real field frame. If given, only entries within
                 `heading_window` of it are searched.
        """
        mirrored = tag_id in self._stored_for_partner
        stored_id = self._stored_for_partner.get(tag_id, tag_id)
        table = self.tables[stored_id]
        header = table.header
        # compare in the table's own integer pixel units
        query = (np.asarray(corners, dtype=np.float32).reshape(8) + header["corner_offset"]) * header["corner_scale"]

        if heading is None:
            if stored_id not in self._trees:
                self._trees[stored_id] = cKDTree(table.corners)
            distance, best = self._trees[stored_id].query(query)
        else:
            if mirrored:
                heading += math.pi
            best, squared = None, math.inf
            for start, end in self._entry_ranges(table, heading, heading_window):
                distances = ((table.corners[start:end] - query.astype(np.float32)) ** 2).sum(axis=1)
                nearest = int(distances.argmin())
                if distances[nearest] < squared:
                    best, squared = start + nearest, float(distances[nearest])
            if best is None:
                return None
            distance = math.sqrt(squared)

        x, y, theta = (float(v) for v in table.poses(best)[0])
        if mirrored:
            x, y, theta = header["field_length"] - x, header["field_width"] - y, theta + math.pi
        error_px = float(distance / header["corner_scale"]) / 2.0  # /2 = /sqrt(4 corners)
        return LookupResult(float(x), float(y), wrap_angle(theta), error_px)

    @staticmethod
    def _entry_ranges(table: TagTable, heading: float, window: float):
        """Yields the non-empty (start, end) entry range of each stored heading within `window`."""
        stored = np.radians(np.arange(table.header["n_theta"]) * table.header["theta_resolution_deg"])
        for theta in np.flatnonzero(np.abs(wrap_angle(stored - heading)) <= window + 1e-6):
            start, end = (int(table.run_start[table.theta_start[i]]) for i in (theta, theta + 1))
            if end > start:
                yield start, end
