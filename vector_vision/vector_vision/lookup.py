"""Reference corner -> robot pose lookup. MosaicVision's C++ lookup should give the same results."""
import math
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from scipy.spatial import cKDTree

from .extra_logic.math_helper import corner_precision, wrap_angle
from .lut_format import TagTable, read_table


class LookupResult(NamedTuple):
    x: float  # meters, WPILib field frame
    y: float
    heading: float  # radians, in [-pi, pi)
    error_px: float  # RMS pixel distance per corner between the query and the result, without what robot tilt explains
    x_std: float = math.inf  # standard deviations; infinite if no fit was possible
    y_std: float = math.inf
    heading_std: float = math.inf


MAX_STEP = 3.0  # grid cells the fit may move at once
MAX_FIT_ROUNDS = 40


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
               heading_window: float = math.radians(2.0), heading_std: float = math.radians(0.5),
               corner_std: float = 0.3, tilt_std: float = math.radians(0.5),
               refine: bool = True) -> Optional[LookupResult]:
        """
        Finds the stored pose whose corners are nearest to `corners` (undistorted pixels, in
        BR, BL, TL, TR order), then fits the pose between the grid points around it.
        Returns None if the table has no entry within the heading window.

        heading: robot gyro heading in the real field frame. If given, only entries within
                 `heading_window` of it are searched, and the fit uses it as a measurement.
        heading_std, corner_std: how noisy the gyro (radians) and the detected corners (pixels) are.
        tilt_std: how far the robot may lean (radians, roll and pitch), including errors of the camera's
                  mount angles. The tags are not much higher than the camera, so even 1 degree looks like a
                  large change in distance. With 0 the fit trusts the flat floor completely.
        refine: set to False to return the nearest stored pose as it is.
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
        error_px = float(distance / header["corner_scale"]) / 2.0  # /2 = /sqrt(4 corners)
        stds = ()
        if refine:
            fit = self._fit(table, int(best), query / header["corner_scale"] - header["corner_offset"],
                            heading, heading_std, corner_std, tilt_std)
            if fit is not None:
                (theta, x, y), error_px, (theta_std, x_std, y_std) = fit
                stds = (x_std, y_std, theta_std)
        if mirrored:
            x, y, theta = header["field_length"] - x, header["field_width"] - y, theta + math.pi
        return LookupResult(float(x), float(y), wrap_angle(float(theta)), error_px, *stds)

    @staticmethod
    def _fit(table: TagTable, entry: int, query_px, heading, heading_std, corner_std, tilt_std):
        """
        Weighted least squares for (theta, x, y) between the grid points, starting at `entry`.

        Around a grid point the corners are modelled as c + J*d + d*H*d/2, with J and H taken from the
        differences to the neighbouring entries and d in grid cells. If the solution is nearer to another
        grid point, the fit is repeated there. Returns ((theta, x, y), error_px, std devs), or None if
        the entry lacks neighbours.
        """
        header = table.header
        cell = np.array([math.radians(header["theta_resolution_deg"]), header["xy_resolution"], header["xy_resolution"]])
        origin = np.array([0.0, header["x_min"], header["y_min"]])
        index = np.array(table.indices(entry))

        def stored(offset):
            found = table.find(*(int(i) for i in index + offset))
            return None if found is None else table.corners[found] / header["corner_scale"] - header["corner_offset"]

        precision = corner_precision(corner_std, tilt_std, query_px, header["fx"], header["fy"], header["cx"],
                                     header["cy"], header["cam_to_robot"][3:])
        unit = np.eye(3, dtype=int)
        visited = set()
        for _ in range(MAX_FIT_ROUNDS):
            visited.add(tuple(index))
            center = stored(0 * unit[0])
            jacobian, hessian = np.zeros((8, 3)), np.zeros((3, 3, 8))
            for a in range(3):
                plus, minus = stored(unit[a]), stored(-unit[a])
                if plus is not None and minus is not None:
                    jacobian[:, a] = (plus - minus) / 2
                    hessian[a, a] = plus - 2 * center + minus
                elif plus is not None:
                    jacobian[:, a] = plus - center
                elif minus is not None:
                    jacobian[:, a] = center - minus
                else:
                    return None
            for a, b in ((0, 1), (0, 2), (1, 2)):
                diagonal = [stored(s * unit[a] + t * unit[b]) for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                if all(d is not None for d in diagonal):
                    hessian[a, b] = hessian[b, a] = (diagonal[0] - diagonal[1] - diagonal[2] + diagonal[3]) / 4

            step = np.zeros(3)
            gyro_offset = None if heading is None else wrap_angle(heading - index[0] * cell[0]) / cell[0]
            for _ in range(10):
                slope = jacobian + (hessian * step[None, :, None]).sum(axis=1).T
                residual = query_px - center - (jacobian + slope) @ step / 2
                information = slope.T @ precision @ slope
                gradient = slope.T @ precision @ residual
                if gyro_offset is not None:
                    weight = (cell[0] / heading_std) ** 2
                    information[0, 0] += weight
                    gradient[0] += weight * (gyro_offset - step[0])
                change = np.linalg.solve(information, gradient)
                step = step + change
                largest = np.abs(step).max()
                if largest > MAX_STEP:  # outside the model's reach: go there and fit again
                    step *= MAX_STEP / largest
                    break
                if np.abs(change).max() < 1e-4:
                    break

            move = np.rint(step).astype(int)
            target = index + move
            target[0] %= int(header["n_theta"])
            while move.any() and (stored(move) is None or tuple(target) in visited):
                move = (move / 2).astype(int)  # at the edge of the table, or going in circles: move less
                target = index + move
                target[0] %= int(header["n_theta"])
            if not move.any():
                break
            index = target

        slope = jacobian + (hessian * step[None, :, None]).sum(axis=1).T
        residual = query_px - center - (jacobian + slope) @ step / 2
        # corners that fit worse than noise and tilt explain make the result less certain (8 values, 3 unknowns)
        misfit = float(residual @ precision @ residual)
        excess = max(1.0, misfit / 5)
        stds = np.sqrt(np.diag(np.linalg.inv(information)) * excess) * cell
        error_px = math.sqrt(misfit) * corner_std / 2.0  # the plain pixel distance if tilt_std is 0
        return origin + (index + step) * cell, error_px, tuple(float(s) for s in stds)

    @staticmethod
    def _entry_ranges(table: TagTable, heading: float, window: float):
        """Yields the non-empty (start, end) entry range of each stored heading within `window`."""
        stored = np.radians(np.arange(table.header["n_theta"]) * table.header["theta_resolution_deg"])
        for theta in np.flatnonzero(np.abs(wrap_angle(stored - heading)) <= window + 1e-6):
            start, end = (int(table.run_start[table.theta_start[i]]) for i in (theta, theta + 1))
            if end > start:
                yield start, end
