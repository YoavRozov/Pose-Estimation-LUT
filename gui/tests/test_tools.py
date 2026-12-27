"""The logic behind simulated lookups, photos and camera placement."""
import dataclasses
import math

import cv2
import numpy as np
import pytest

from lut_gui.explorer import Explorer
from lut_gui.photo import analyse, detect_tags, load_calibration, load_image, render_photo
from lut_gui.placement import mount_coverage
from lut_gui.settings import to_yaml
from vector_vision import generate_lut
from vector_vision.extra_logic.config_loader import load_config
from vector_vision.extra_logic.math_helper import euler_to_quat

POSE = (8.63, 4.21, 0.07)  # between grid points, with tags 3 and 4 in view


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    from lut_gui.settings import new_settings
    settings = new_settings()
    settings["output_dir"] = "tables"
    settings["grid"] = {"xy_resolution": 0.1, "theta_resolution_deg": 3.0}
    settings["cameras"][0].update(fx=1027.0, fy=1019.6, cx=647.3, cy=314.9)
    settings["cameras"][0]["mount"].update(x=0.25, z=0.3, pitch=-26.8)
    path = tmp_path_factory.mktemp("robot") / "robot.yaml"
    path.write_text(to_yaml(settings), encoding="utf-8")
    generate_lut(path, assume_yes=True)
    return load_config(path)


@pytest.fixture(scope="module")
def explorer(generated):
    return Explorer(generated, generated.cameras[0])


@pytest.fixture(scope="module")
def photo(explorer):
    return render_photo(explorer.model, POSE, explorer.visible_tags(*POSE)[1])


def test_simulated_lookups_without_noise_find_the_pose(explorer):
    trials = explorer.simulate_lookups(4, POSE, 5, corner_std=0.0, heading_std=0.0, tilt_std=0.0)
    assert len(trials.errors) == 5 and trials.failed == 0
    assert np.abs(trials.errors[:, :2]).max() < 0.01


def test_simulated_lookups_spread_like_their_std_devs(explorer):
    trials = explorer.simulate_lookups(4, POSE, 200, corner_std=0.3, heading_std=math.radians(0.5),
                                       tilt_std=math.radians(0.5))
    ratio = np.percentile(np.abs(trials.errors[:, :2] / trials.stds[:, :2]), 68.3, axis=0)
    assert (ratio > 0.7).all() and (ratio < 1.3).all()


def test_simulated_lookups_for_partner_tags_and_without_gyro(explorer):
    pose = (16.541 - POSE[0], 8.069 - POSE[1], POSE[2] + math.pi)
    trials = explorer.simulate_lookups(20, pose, 5, corner_std=0.0, heading_std=0.0, tilt_std=0.0, use_gyro=False)
    assert np.abs(trials.errors[:, :2]).max() < 0.05


def test_detected_corners_have_the_order_the_tables_use(explorer, photo):
    """OpenCV starts at the bottom right corner of an upright FRC tag."""
    found = dict(detect_tags(photo))
    assert {3, 4} <= set(found)
    for tag_id in (3, 4):
        np.testing.assert_allclose(found[tag_id], explorer.model.project(tag_id, POSE), atol=0.5)


@pytest.mark.parametrize("heading", [None, POSE[2]])
def test_photo_gives_the_robot_pose(explorer, photo, heading):
    results = {r.tag_id: r for r in analyse(photo, explorer, heading=heading)}
    for result in (results[3], results[4]):
        for x, y, *_ in (result.lookup, result.pnp):
            assert math.hypot(x - POSE[0], y - POSE[1]) < (0.15 if heading is None else 0.06)


def test_distorted_photo_needs_the_calibration(explorer, tmp_path):
    pose = (8.63, 4.21, -0.33)  # tag 4 far from the image centre, where the lens bends most
    photo = render_photo(explorer.model, pose, [4])
    camera = explorer.camera
    matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    distortion = np.array([[0.12, -0.2, 0, 0, 0]])
    np.savez(tmp_path / "camera_calibration.npz", mtx=matrix, dist=distortion)
    # for every pixel of the distorted photo, where it comes from in the ideal one
    pixels = np.stack(np.meshgrid(np.arange(1280.0), np.arange(720.0)), -1).reshape(-1, 1, 2)
    source = cv2.undistortPoints(pixels, matrix, distortion, P=matrix).reshape(720, 1280, 2).astype(np.float32)
    distorted = cv2.remap(photo, source, None, cv2.INTER_CUBIC, borderValue=(200, 200, 200))

    calibration = load_calibration(tmp_path / "camera_calibration.npz")
    fixed = {r.tag_id: r for r in analyse(distorted, explorer, calibration, pose[2])}[4].lookup
    raw = {r.tag_id: r for r in analyse(distorted, explorer, None, pose[2])}[4].lookup
    error, raw_error = (math.hypot(r.x - pose[0], r.y - pose[1]) for r in (fixed, raw))
    assert error < 0.06 and raw_error > 2 * error


def test_photo_of_another_size_is_refused(explorer, photo):
    with pytest.raises(ValueError, match="640 × 360"):
        analyse(cv2.resize(photo, (640, 360)), explorer)


def test_image_and_calibration_files(photo, tmp_path):
    path = tmp_path / "תמונה.png"  # OpenCV's own reader fails on names like this on Windows
    path.write_bytes(cv2.imencode(".png", photo)[1].tobytes())
    assert (load_image(path) == photo).all()
    (tmp_path / "x.png").write_text("not an image")
    with pytest.raises(ValueError, match="x.png"):
        load_image(tmp_path / "x.png")
    np.savez(tmp_path / "other.npz", a=1)
    with pytest.raises(ValueError, match="mtx"):
        load_calibration(tmp_path / "other.npz")


def test_mount_coverage_matches_the_exact_projection(generated, explorer):
    model, camera = explorer.model, generated.cameras[0]

    def tags_in_view(pose):
        count = 0
        for tag_id, corners in model.corners.items():
            pixels = model.project(tag_id, pose)
            if pixels is None or model.to_camera(corners, pose)[:, 2].max() > camera.max_range:
                continue
            inside = (pixels >= -0.5).all() and (pixels <= [1279.5, 719.5]).all()
            (x0, y0), (x1, y1), (x2, y2) = pixels[:3]  # BR, BL, TL turn clockwise in the image when seen from the front
            count += inside and (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1) > 0
        return count

    result = mount_coverage(generated, camera, step=0.5, heading_step=15.0)
    for x, y in ((8.5, 4.0), (3.0, 6.5), (14.0, 1.0)):
        seen = np.array([tags_in_view((x, y, math.radians(a))) for a in range(0, 360, 15)])
        cell = round(x / 0.5), round(y / 0.5)
        assert result.one_tag[cell] == pytest.approx((seen >= 1).mean())
        assert result.two_tags[cell] == pytest.approx((seen >= 2).mean())


def test_a_camera_looking_at_the_floor_sees_nothing(generated):
    camera = dataclasses.replace(generated.cameras[0], quaternion=euler_to_quat(0, 90, 0))
    assert mount_coverage(generated, camera, step=1.0, heading_step=30.0).one_tag.max() == 0
