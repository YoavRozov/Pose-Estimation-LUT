"""Reads what the Explore tab shows from the generated tables. No windows here."""
import math
from typing import NamedTuple

import cv2
import numpy as np

from vector_vision import LookupTable
from vector_vision.compare import CameraModel
from vector_vision.extra_logic.config_loader import CameraConfig, Config


class Trials(NamedTuple):
    errors: np.ndarray  # (n, 3) estimated minus true x, y, heading
    stds: np.ndarray  # (n, 3) reported standard deviations
    failed: int  # lookups without a result


class Explorer:
    def __init__(self, config: Config, camera: CameraConfig):
        self.camera = camera
        self.model = CameraModel(config, camera)
        self.table = LookupTable.load(config.camera_dir(camera))
        self.tables = self.table.tables
        header = next(iter(self.tables.values())).header
        self.length, self.width = float(header["field_length"]), float(header["field_width"])
        self.step, self.n_theta = float(header["xy_resolution"]), int(header["n_theta"])
        self.heading_window = max(math.radians(2), 2 * math.pi / self.n_theta)  # also finds entries on coarse grids
        self.shape = (math.ceil(self.length / self.step - 1e-9), math.ceil(self.width / self.step - 1e-9))
        # tag -> (stored tag, whether it's the partner on the other half of the field)
        self.source = {tag_id: (tag_id, False) for tag_id in self.tables}
        self.source |= {int(t.header["partner_id"]): (tag_id, True) for tag_id, t in self.tables.items()
                        if t.header["partner_id"]}
        self.tag_ids = sorted(self.source)

    def coverage(self, tag_id=None) -> np.ndarray:
        """(x, y) grid with the number of headings from which the tag is seen, or the sum over all tags."""
        if tag_id is None:
            return sum(self.coverage(i) for i in self.tag_ids)
        stored_id, turned = self.source[tag_id]
        table = self.tables[stored_id]
        nx, ny = self.shape
        # every run adds 1 to a stretch of cells: mark its start and end, then sum up along y
        x, y = table.run_x.astype(int), table.run_y.astype(int)
        marks = np.zeros((nx, ny + 1), dtype=np.int64)
        np.add.at(marks, (x, y), 1)
        np.add.at(marks, (x, y + np.diff(table.run_start.astype(np.int64))), -1)
        counts = marks.cumsum(axis=1)[:, :ny]
        if not turned:
            return counts
        # the turned grid doesn't line up exactly: move each cell to the nearest one
        cells = []
        for size, n in ((self.length, nx), (self.width, ny)):
            cells.append(np.clip(np.rint(size / self.step - np.arange(n)).astype(int), 0, n - 1))
        result = np.zeros_like(counts)
        np.add.at(result, (cells[0][:, None], cells[1][None, :]), counts)
        return result

    def _index(self, tag_id: int, x: float, y: float, heading: float):
        if self.source[tag_id][1]:
            x, y, heading = self.length - x, self.width - y, heading + math.pi
        return round(heading / (2 * math.pi) * self.n_theta) % self.n_theta, round(x / self.step), round(y / self.step)

    def stored_pose(self, tag_id: int, x: float, y: float, heading: float) -> tuple:
        """The grid pose, on the real field, that the table uses for this tag."""
        theta, ix, iy = self._index(tag_id, x, y, heading)
        x, y, heading = ix * self.step, iy * self.step, theta * 2 * math.pi / self.n_theta
        return (self.length - x, self.width - y, heading + math.pi) if self.source[tag_id][1] else (x, y, heading)

    def visible_tags(self, x: float, y: float, heading: float) -> tuple[tuple, dict]:
        """The nearest grid pose, and {tag: (4, 2) corner pixels} of the tags the camera sees from there."""
        pose = (round(x / self.step) * self.step, round(y / self.step) * self.step,
                round(heading / (2 * math.pi) * self.n_theta) * 2 * math.pi / self.n_theta)
        seen = {}
        for tag_id in self.tag_ids:
            table = self.tables[self.source[tag_id][0]]
            entry = table.find(*self._index(tag_id, *pose))
            if entry is not None:
                pixels = table.corners[entry] / table.header["corner_scale"] - table.header["corner_offset"]
                seen[tag_id] = pixels.reshape(4, 2)
        return pose, seen

    def simulate_lookups(self, tag_id: int, pose: tuple, count: int, corner_std: float, heading_std: float,
                         tilt_std: float, use_gyro: bool = True, seed: int = 0) -> Trials:
        """Looks up noisy views of a tag from the same pose. corner_std in pixels, the others in radians."""
        rng = np.random.default_rng(seed)
        errors, stds, failed = [], [], 0
        for _ in range(count):
            tilt = cv2.Rodrigues(np.append(rng.normal(0, 1, 2) * tilt_std, 0.0))[0]
            noise, gyro = rng.normal(0, 1, (4, 2)) * corner_std, pose[2] + rng.normal() * heading_std
            pixels = self.model.project(tag_id, pose, tilt)
            result = None if pixels is None else self.table.lookup(
                tag_id, pixels + noise, gyro if use_gyro else None, heading_window=self.heading_window,
                # the fit needs some noise: at least the rounding of the stored corners
                heading_std=max(heading_std, 1e-4), corner_std=max(corner_std, 0.01), tilt_std=tilt_std)
            if result is None:
                failed += 1
                continue
            errors.append([result.x - pose[0], result.y - pose[1], math.remainder(result.heading - pose[2], 2 * math.pi)])
            stds.append([result.x_std, result.y_std, result.heading_std])
        return Trials(np.array(errors).reshape(-1, 3), np.array(stds).reshape(-1, 3), failed)
