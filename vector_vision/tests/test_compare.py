import json
import math
from pathlib import Path

import numpy as np
import pytest

from vector_vision.cli import main
from vector_vision.compare import CameraModel, simulate_views, solve_constrained, solve_pnp
from vector_vision.extra_logic.config_loader import load_config


@pytest.fixture
def views(settings, write_config):
    config = load_config(write_config(settings))
    camera = CameraModel(config, config.cameras[0])
    return camera, simulate_views(camera, 60, corner_std=0.0, heading_std=0.0, tilt_std=0.0, seed=1)


def test_simulated_views_are_inside_the_image(views):
    camera, simulated = views
    assert len(simulated) == 60
    for view in simulated:
        x, y = view.corners.reshape(4, 2).T
        assert (x >= -0.5).all() and (x <= 1279.5).all() and (y >= -0.5).all() and (y <= 719.5).all()


@pytest.mark.parametrize("solver", [solve_pnp, solve_constrained])
def test_solvers_are_exact_without_noise(views, solver):
    camera, simulated = views
    for view in simulated:
        x, y, heading = solver(camera, view.tag_id, view.corners, view.gyro)
        assert math.hypot(x - view.pose[0], y - view.pose[1]) < 0.005
        assert abs(math.remainder(heading - view.pose[2], 2 * math.pi)) < 0.005


def test_tilt_moves_the_corners(views):
    camera, flat = views
    tilted = simulate_views(camera, 60, corner_std=0.0, heading_std=0.0, tilt_std=math.radians(1), seed=1)
    assert np.abs(flat[0].corners - tilted[0].corners).max() > 1.0


def test_compare_command(settings, write_config, capsys):
    path = str(write_config(settings))
    assert main(["compare", path]) == 2  # no tables yet
    main(["generate", path, "--yes"])
    capsys.readouterr()
    assert main(["compare", path, "--samples", "20"]) == 0
    out = capsys.readouterr().out
    for name in ("Lookup, nearest", "Lookup, fitted", "PnP", "PnP, flat floor"):
        assert name in out


@pytest.mark.parametrize("use_gyro", [True, False])
def test_flat_floor_solver_copes_with_bad_starting_guesses(views, use_gyro):
    """With this much noise, plain PnP sometimes puts the tag behind the camera of a robot on the floor."""
    camera, _ = views
    for view in simulate_views(camera, 400, corner_std=2.0, heading_std=0.01, tilt_std=0.02, seed=3):
        pose = solve_constrained(camera, view.tag_id, view.corners, view.gyro if use_gyro else None)
        assert np.isfinite(pose).all()


def test_flat_floor_solver_survives_a_diverging_solution():
    """In view 240, the wrong one of PnP's two solutions runs off to infinity."""
    path = Path(__file__).resolve().parents[2] / "table_generator" / "config" / "configuration.yaml"
    config = load_config(path)
    camera = CameraModel(config, config.cameras[0])
    view = simulate_views(camera, 241, corner_std=0.3, heading_std=math.radians(0.5), tilt_std=math.radians(0.5))[240]
    x, y, _ = solve_constrained(camera, view.tag_id, view.corners)
    assert math.hypot(x - view.pose[0], y - view.pose[1]) < 0.3


def test_compare_command_as_json(settings, write_config, capsys):
    path = str(write_config(settings))
    main(["generate", path, "--yes"])
    capsys.readouterr()
    assert main(["compare", path, "--samples", "20", "--json"]) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert len(result) == 4
    for scores in result.values():
        assert {"method", "median_cm", "p95_cm", "heading_p95_deg", "median_ms", "failed"} == set(scores[0])
