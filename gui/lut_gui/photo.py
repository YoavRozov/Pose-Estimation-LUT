"""Finds tags in a photo and gets the robot's pose from each. No windows here."""
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
import numpy as np

from vector_vision.compare import CameraModel, solve_constrained
from vector_vision.lookup import LookupResult

from .explorer import Explorer

TAG_FAMILY = cv2.aruco.DICT_APRILTAG_36h11


class PhotoResult(NamedTuple):
    tag_id: int
    corners: np.ndarray  # (4, 2) as detected, before undistorting
    lookup: Optional[LookupResult]
    pnp: Optional[tuple]  # x, y, heading of flat-floor PnP
    note: str


class Calibration(NamedTuple):
    matrix: np.ndarray
    distortion: np.ndarray


def load_image(path) -> np.ndarray:
    # cv2.imread can't open paths with non-English letters on Windows
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
    if image is None:
        raise ValueError(f"{Path(path).name} is not an image that can be opened")
    return image


def load_calibration(path) -> Calibration:
    """The file that table_generator/config/camera_calibration.py writes."""
    try:
        with np.load(path) as data:
            return Calibration(data["mtx"].astype(float), data["dist"].astype(float))
    except (KeyError, ValueError, OSError, AttributeError):
        raise ValueError(f"{Path(path).name} is not a calibration file: it needs 'mtx' and 'dist'") from None


def detect_tags(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(tag ID, (4, 2) corners) of all tags. For an upright FRC tag the order is BR, BL, TL, TR, like in the tables."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TAG_FAMILY), parameters)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return []
    return sorted(((int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)), key=lambda found: found[0])


def analyse(image: np.ndarray, explorer: Explorer, calibration: Calibration = None,
            heading: float = None) -> list[PhotoResult]:
    """heading: the robot's gyro heading in radians, if known."""
    camera, model = explorer.camera, explorer.model
    height, width = image.shape[:2]
    if (width, height) != (camera.image_width, camera.image_height):
        raise ValueError(f"The image is {width} × {height} pixels, but camera '{camera.name}' takes "
                         f"{camera.image_width} × {camera.image_height}. Use an image straight from that camera.")
    results = []
    for tag_id, corners in detect_tags(image):
        if tag_id not in explorer.source:
            results.append(PhotoResult(tag_id, corners, None, None, "not on this field"))
            continue
        ideal = corners.astype(np.float64)
        if calibration:
            ideal = cv2.undistortPoints(ideal.reshape(-1, 1, 2), calibration.matrix, calibration.distortion,
                                        P=model.matrix).reshape(4, 2)
        lookup = explorer.table.lookup(tag_id, ideal, heading, heading_window=explorer.heading_window)
        pnp = tuple(float(v) for v in solve_constrained(model, tag_id, ideal, heading))
        note = ""
        if lookup is None:
            note = "never visible at this heading"
        elif not np.isfinite(lookup.x_std) or lookup.error_px > 5:
            note = "poor match"
        results.append(PhotoResult(tag_id, corners, lookup, pnp, note))
    return results


def render_photo(model: CameraModel, pose: tuple, tag_ids) -> np.ndarray:
    """A simulated photo of the given tags on an empty background, without lens distortion."""
    scale = 4  # draw larger and shrink, for smooth edges
    camera = model.camera
    size = (camera.image_width * scale, camera.image_height * scale)
    photo = np.full((size[1], size[0]), 200, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(TAG_FAMILY)

    def distance(tag_id):
        return -np.linalg.norm(model.corners[tag_id].mean(axis=0)[:2] - np.array(pose[:2]))

    for tag_id in sorted(tag_ids, key=distance):  # far to near
        pixels = model.project(tag_id, pose)
        if pixels is None:
            continue
        tag = np.full((500, 500), 255, dtype=np.uint8)  # with the white edge around the black square
        # OpenCV's version of these tags is upside down compared to the printed FRC ones
        tag[50:450, 50:450] = np.rot90(cv2.aruco.generateImageMarker(dictionary, tag_id, 400), 2)
        low, high = 49.5, 449.5
        source = np.float32([[high, high], [low, high], [low, low], [high, low]])  # BR, BL, TL, TR
        target = ((pixels + 0.5) * scale - 0.5).astype(np.float32)
        warp = cv2.getPerspectiveTransform(source, target)
        cv2.warpPerspective(tag, warp, size, dst=photo, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT)
    small = cv2.resize(photo, (camera.image_width, camera.image_height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
