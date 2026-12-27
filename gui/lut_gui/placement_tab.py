import dataclasses
import math
import tkinter as tk
from tkinter import ttk

from vector_vision.extra_logic.field_layout import load_field_layout
from vector_vision.extra_logic.math_helper import euler_to_quat, host_mirror

from .placement import mount_coverage
from .settings import MOUNT_KEYS, describe_mount, parse_value
from .style import BLUE, COVERAGE, MUTED, draw_field, make_canvas

UNITS = {"x": "m", "y": "m", "z": "m", "yaw": "°", "pitch": "°", "roll": "°"}
VIEWS = {"at least 1 tag": "one_tag", "at least 2 tags": "two_tags"}


class Side(ttk.LabelFrame):
    """One of the two mounts."""

    def __init__(self, parent, tab, title: str):
        super().__init__(parent, text=title, padding=8)
        self.tab, self.coverage = tab, None
        self.variables = {key: tk.StringVar(self) for key in MOUNT_KEYS}
        for column, key in enumerate(MOUNT_KEYS):
            ttk.Label(self, text=f"{key} ({UNITS[key]})").grid(row=0, column=column, sticky="w", padx=(0, 6))
            entry = ttk.Entry(self, textvariable=self.variables[key], width=8)
            entry.grid(row=1, column=column, padx=(0, 6))
            entry.bind("<Return>", lambda _: tab.show())
        ttk.Button(self, text="Use for this camera", command=self.use).grid(row=1, column=6, padx=(6, 0))
        self.summary = ttk.Label(self)
        self.summary.grid(row=2, column=0, columnspan=7, sticky="w", pady=(6, 0))

    def load(self, mount: dict):
        for key, variable in self.variables.items():
            variable.set("" if mount.get(key) is None else str(mount[key]))

    def values(self):
        """The mount as numbers, or None if something isn't a number."""
        values = {key: parse_value(variable.get()) for key, variable in self.variables.items()}
        return values if all(isinstance(value, (int, float)) for value in values.values()) else None

    def use(self):
        if self.values():
            self.tab.app.setup.set_mount(self.tab.camera_choice.get(), self.values())
            self.summary["text"] = "Copied to the Setup tab. Save and generate to use it."


class PlacementTab(ttk.Frame):
    """Compares how much of the field two mounts of the same camera cover."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app, self.loaded = app, None

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera_choice = ttk.Combobox(bar, state="readonly", width=14)
        self.camera_choice.pack(side="left", padx=(4, 14))
        self.camera_choice.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(bar, text="Show where it sees").pack(side="left")
        self.view_choice = ttk.Combobox(bar, state="readonly", width=16, values=list(VIEWS))
        self.view_choice.current(0)
        self.view_choice.pack(side="left", padx=(4, 14))
        self.view_choice.bind("<<ComboboxSelected>>", lambda _: self._draw())
        ttk.Button(bar, text="Update", command=self.show).pack(side="left")
        self.message = ttk.Label(bar, foreground=MUTED)
        self.message.pack(side="left", padx=10)

        forms = ttk.Frame(self)
        forms.pack(fill="x", pady=(8, 0))
        self.sides = [Side(forms, self, "Mount A (current)"), Side(forms, self, "Mount B")]
        for side in self.sides:
            side.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.canvas, self.maps = make_canvas(self, (1, 1))
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))
        self._clear()

    def _clear(self):
        for ax in self.maps:
            ax.clear()
            ax.set_axis_off()
        self.canvas.draw_idle()

    def refresh(self):
        config = self.app.fill_cameras(self.camera_choice)
        if not config:
            self.message["text"] = "Fix the problems in the Setup tab first."
            self.loaded = None
            return self._clear()
        name = self.camera_choice.get()
        mount = next(c["mount"] for c in self.app.setup.settings["cameras"] if c["name"] == name)
        if self.loaded == (config, name):
            return
        if self.loaded is None or self.loaded[1] != name:
            self.sides[1].load(mount)  # keep what was typed for B while it's still about the same camera
        self.sides[0].load(mount)
        self.loaded = (config, name)
        self.show()

    def show(self):
        """Calculates both coverages."""
        config = self.app.config_ok
        if not config:
            return
        self.message["text"] = "Field structures and the robot itself are not taken into account."
        camera = config.find_camera(self.camera_choice.get())
        for side in self.sides:
            mount, side.coverage = side.values(), None
            if mount is None:
                side.summary["text"] = "Every value must be a number."
                continue
            angles = [mount[key] for key in ("yaw", "pitch", "roll")]
            side.coverage = mount_coverage(config, dataclasses.replace(
                camera, position=(mount["x"], mount["y"], mount["z"]), yaw=math.radians(mount["yaw"]),
                quaternion=euler_to_quat(*angles)))
            side.summary["text"] = (f"{describe_mount(*angles)}.  Over the whole field and all headings: at least 1 tag "
                                    f"{side.coverage.one_tag.mean():.0%}, at least 2 tags {side.coverage.two_tags.mean():.0%}")
        self._draw()

    def _draw(self):
        config = self.app.config_ok
        self._clear()
        if not config:
            return
        tags = host_mirror(load_field_layout(config.field_path, config.tag_size))
        for name, ax, side in zip("AB", self.maps, self.sides):
            if side.coverage is None:
                continue
            ax.set_axis_on()
            draw_field(ax, tags, config.field_length, config.field_width, f"Mount {name}")
            shown, step = getattr(side.coverage, VIEWS[self.view_choice.get()]) * 100, side.coverage.step
            # both maps share the scale, so the same colour means the same coverage
            picture = ax.imshow(shown.T, origin="lower", cmap=COVERAGE, vmin=1e-9, vmax=100, zorder=1,
                                extent=(-step / 2, (shown.shape[0] - 0.5) * step, -step / 2, (shown.shape[1] - 0.5) * step))
            ax.set_xlim(-0.6, config.field_length + 0.6)
            ax.set_ylim(-0.6, config.field_width + 0.6)
            bar = self.canvas.figure.colorbar(picture, cax=ax.inset_axes([0.2, -0.22, 0.6, 0.035]), orientation="horizontal")
            bar.set_label(f"% of robot headings with {self.view_choice.get()} in view", color=MUTED, fontsize=9)
            bar.ax.tick_params(colors=MUTED, labelsize=8)
            bar.outline.set_visible(False)
        self.canvas.draw_idle()
