"""Drives the real window. Skipped where there is no display."""
import os
import sys
import time

import pytest
import yaml

from lut_gui.app import App
from lut_gui.settings import to_yaml


@pytest.fixture(scope="session")
def window():
    """One window for all tests: opening many in one process sometimes fails on Windows."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("no display")
    app = App()
    yield app
    app.destroy()


@pytest.fixture
def app(window, settings, tmp_path, monkeypatch):
    errors = []
    for name in ("askyesno", "askokcancel"):
        monkeypatch.setattr(f"tkinter.messagebox.{name}", lambda *a, **k: True)
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda title, text, **k: errors.append(text))
    window.report_callback_exception = lambda kind, error, trace: errors.append(error)
    path = tmp_path / "robot.yaml"
    path.write_text(to_yaml(settings), encoding="utf-8")
    window.tabs.select(window.setup)
    assert window.load(path)
    window.update()
    yield window
    window.update()
    assert not errors


def wait_for(app, condition, timeout=90):
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out"
        app.update()
        time.sleep(0.01)


def test_mistakes_are_shown_and_block_generating(app):
    assert app.config_ok is not None
    app.setup.camera_vars["fx"].set("abc")
    wait_for(app, lambda: app.config_ok is None)
    assert "cameras[0].fx" in app.setup.problem_text()
    assert str(app.generate.start_button["state"]) == "disabled"
    app.setup.camera_vars["fx"].set("1000")
    wait_for(app, lambda: app.config_ok is not None)
    assert app.config_ok.cameras[0].fx == 1000


def test_adding_and_removing_cameras(app):
    app.setup.add_camera()
    wait_for(app, lambda: app.config_ok and len(app.config_ok.cameras) == 2)
    names = [c.name for c in app.config_ok.cameras]
    assert len(set(names)) == 2
    app.setup.camera_vars["name"].set("rear")
    wait_for(app, lambda: app.config_ok and app.config_ok.cameras[1].name == "rear")
    app.setup.remove_camera()
    wait_for(app, lambda: app.config_ok and len(app.config_ok.cameras) == 1)
    assert app.config_ok.cameras[0].name == names[0]


def test_opening_and_saving_without_changes_keeps_the_values(app, settings):
    assert not app.changed
    app.save()
    assert yaml.safe_load(app.path.read_text(encoding="utf-8")) == settings


def test_generate_then_explore(app, tmp_path):
    app.tabs.select(app.explore)
    app.update()
    assert app.explore.explorer is None and "no tables yet" in app.explore.info["text"]
    app.setup.tag_size.set("0.17")
    wait_for(app, lambda: app.changed and app.config_ok)
    app.generate.start()
    wait_for(app, lambda: app.generate.finished)
    assert app.generate.succeeded, app.generate.log_text()
    assert app.generate.progress["value"] == app.generate.progress["maximum"] == 16
    assert yaml.safe_load(app.path.read_text(encoding="utf-8"))["tag_size"] == 0.17  # saved first
    assert len(list((tmp_path / "tables" / "front").glob("*.lut"))) == 16
    app.explore.refresh()
    app.explore.set_pose(8.0, 4.0)
    app.explore.heading.set(0)
    app.update()
    assert "Tags in view" in app.explore.info["text"]
    app.explore.tag_choice.set("20")
    app.explore.show_tag()
    app.update()


def test_cancel_stops_the_process(app):
    app.setup.grid_vars["xy_resolution"].set("0.05")
    app.setup.grid_vars["theta_resolution_deg"].set("1")
    wait_for(app, lambda: app.config_ok and app.config_ok.xy_resolution == 0.05)
    app.generate.start()
    wait_for(app, lambda: app.generate.runner is not None)
    app.generate.cancel()
    wait_for(app, lambda: app.generate.finished)
    assert not app.generate.succeeded
    assert app.generate.runner is None
