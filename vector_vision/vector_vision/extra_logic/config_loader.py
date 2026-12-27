"""Reads and checks a robot config. See table_generator/config/configuration.yaml for a commented example."""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .field_layout import find_field_path, load_field_size
from .math_helper import euler_to_quat


class ConfigError(ValueError):
    def __init__(self, message: str, problems: list = None):
        super().__init__(message)
        self.problems = problems or [message]


@dataclass(frozen=True)
class CameraConfig:
    name: str
    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int
    image_height: int
    max_range: float
    position: tuple  # x, y, z in meters from the robot's centre on the floor
    yaw: float  # radians
    quaternion: tuple  # x, y, z, w


@dataclass(frozen=True)
class Config:
    field_path: Path
    field_length: float
    field_width: float
    tag_size: float
    output_dir: Path
    use_symmetry: bool
    xy_resolution: float
    theta_resolution_deg: float
    cameras: list

    @property
    def field_bounds(self) -> dict:
        return {"x_min": 0.0, "x_max": self.field_length, "y_min": 0.0, "y_max": self.field_width}

    def find_camera(self, name: str = None) -> CameraConfig:
        """`name` is only needed if the config has several cameras."""
        names = ", ".join(camera.name for camera in self.cameras)
        if name is None:
            if len(self.cameras) > 1:
                raise LookupError(f"The config has several cameras, choose one: {names}")
            return self.cameras[0]
        for camera in self.cameras:
            if camera.name == name:
                return camera
        raise LookupError(f"No camera named {name!r}. Cameras: {names}")

    def camera_dir(self, camera: CameraConfig) -> Path:
        return self.output_dir / camera.name


class _Section:
    """Reads typed values from a mapping and collects problems instead of stopping at the first."""

    def __init__(self, data, name: str, errors: list, silent: bool = False):
        self.name, self.errors, self.silent = name, errors, silent
        if not isinstance(data, dict):
            if not silent:
                self.errors.append(f"{name or 'config'}: expected a section with settings")
            data, self.silent = {}, True
        self.data, self.used = data, set()

    def problem(self, key, text):
        if not self.silent:
            self.errors.append(f"{self.name + '.' if self.name else ''}{key}: {text}")

    def get(self, key):
        self.used.add(key)
        if self.data.get(key) is None:
            self.problem(key, "missing")
            return None
        return self.data[key]

    def number(self, key, positive=False, whole=False):
        value = self.get(key)
        if value is None:
            return 1
        ok = isinstance(value, int if whole else (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not ok or (positive and value <= 0):
            self.problem(key, f"expected a {'positive ' if positive else ''}{'whole ' if whole else ''}number, got {value!r}")
            return 1
        return value if whole else float(value)

    def text(self, key):
        value = self.get(key)
        if value is not None and not isinstance(value, str):
            self.problem(key, f"expected text, got {value!r}")
        return value if isinstance(value, str) else ""

    def section(self, key):
        value = self.get(key)
        return _Section(value, f"{self.name + '.' if self.name else ''}{key}", self.errors, silent=value is None)

    def finish(self):
        for key in self.data:
            if key not in self.used:
                self.problem(key, "unknown setting")


def _read_camera(section: _Section) -> CameraConfig:
    name = section.text("name")
    if name and not re.fullmatch(r"[\w-]+", name):
        section.problem("name", f"use only letters, digits, - and _, got {name!r}")
    values = {key: section.number(key, positive=True) for key in ("fx", "fy", "cx", "cy", "max_range")}
    size = {key: section.number(key, positive=True, whole=True) for key in ("image_width", "image_height")}
    mount = section.section("mount")
    position = tuple(mount.number(key) for key in ("x", "y", "z"))
    yaw, pitch, roll = (mount.number(key) for key in ("yaw", "pitch", "roll"))
    mount.finish()
    section.finish()
    return CameraConfig(name=name, **values, **size, position=position,
                        yaw=math.radians(yaw), quaternion=euler_to_quat(yaw, pitch, roll))


def load_config(path) -> Config:
    """Paths inside the config are relative to the config file. Raises ConfigError listing every problem."""
    path = Path(path).resolve()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Config file not found: {path}") from None
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from None
    return parse_config(data, path.parent, str(path))


def parse_config(data, base_dir, source: str = "the config") -> Config:
    """Checks settings that are already loaded. Relative paths in them start at `base_dir`."""
    base_dir = Path(base_dir).resolve()
    errors = []
    root = _Section(data, "", errors)

    field_path, length, width = None, 1.0, 1.0
    field = root.text("field")
    if field:
        try:
            field_path = find_field_path(field, base_dir)
            length, width = load_field_size(field_path)
        except FileNotFoundError as error:
            root.problem("field", str(error))
        except (KeyError, TypeError):
            root.problem("field", f"{field_path} has no field length and width")
        except json.JSONDecodeError as error:
            root.problem("field", f"{field_path} is not valid JSON: {error}")

    tag_size = root.number("tag_size", positive=True)
    output_dir = base_dir / root.text("output_dir")

    use_symmetry = True
    if "use_symmetry" in root.data:
        use_symmetry = root.get("use_symmetry")
        if not isinstance(use_symmetry, bool):
            root.problem("use_symmetry", f"expected true or false, got {use_symmetry!r}")

    grid = root.section("grid")
    xy_resolution = grid.number("xy_resolution", positive=True)
    theta_resolution = grid.number("theta_resolution_deg", positive=True)
    steps = 360.0 / theta_resolution
    if round(steps) < 1 or abs(steps - round(steps)) > 1e-6:
        grid.problem("theta_resolution_deg", f"must divide 360 evenly, got {theta_resolution}")
    grid.finish()

    cameras, entries = [], root.get("cameras")
    if entries is not None and (not isinstance(entries, list) or not entries):
        root.problem("cameras", "expected a list with at least one camera")
    elif entries is not None:
        cameras = [_read_camera(_Section(entry, f"cameras[{i}]", errors)) for i, entry in enumerate(entries)]
    seen = set()
    for camera in cameras:
        if camera.name and camera.name.lower() in seen:
            root.problem("cameras", f"the name {camera.name!r} is used twice")
        seen.add(camera.name.lower())
    root.finish()

    if errors:
        raise ConfigError(f"Problems in {source}:\n" + "\n".join(f"  - {e}" for e in errors), errors)
    return Config(field_path, length, width, tag_size, output_dir.resolve(), use_symmetry,
                  xy_resolution, theta_resolution, cameras)
