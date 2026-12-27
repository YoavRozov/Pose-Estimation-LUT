import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.patches import Rectangle

from vector_vision.extra_logic.field_layout import load_field_layout
from vector_vision.extra_logic.math_helper import host_mirror

from .explorer import Explorer
from .settings import table_status
from .style import BLUE, COVERAGE, INK, MUTED, ORANGE, draw_field, make_canvas, style_axes

ALL_TAGS = "All tags"


class ExploreTab(ttk.Frame):
    """Click on the field to place the robot, and see what the tables say its camera sees from there."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.explorer, self.position = None, None
        self.robot, self.counts = [], None

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera_choice = ttk.Combobox(bar, state="readonly", width=14)
        self.camera_choice.pack(side="left", padx=(4, 14))
        self.camera_choice.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(bar, text="Coverage of").pack(side="left")
        self.tag_choice = ttk.Combobox(bar, state="readonly", width=10)
        self.tag_choice.pack(side="left", padx=(4, 14))
        self.tag_choice.bind("<<ComboboxSelected>>", lambda _: self.show_tag())
        ttk.Label(bar, text="Robot heading").pack(side="left")
        self.heading = tk.Scale(bar, from_=-180, to=180, orient="horizontal", length=320, showvalue=True,
                                command=lambda _: self.show_robot())
        self.heading.pack(side="left", padx=4)
        self.warning = ttk.Label(bar, foreground="#b3261e")
        self.warning.pack(side="left", padx=10)

        self.info = ttk.Label(self)
        self.info.pack(side="bottom", fill="x", pady=(6, 0))
        self.canvas, (self.map, self.image) = make_canvas(self, (1.5, 1))
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))
        self.canvas.mpl_connect("button_press_event", self._mouse)
        self.canvas.mpl_connect("motion_notify_event", self._mouse)

    def refresh(self):
        """Loads the chosen camera's tables again."""
        config, self.explorer = self.app.config_ok, None
        self.warning["text"] = ""
        names = [camera.name for camera in config.cameras] if config else []
        self.camera_choice["values"] = names
        if self.camera_choice.get() not in names:
            self.camera_choice.set(names[0] if names else "")
        if not config:
            return self._empty("Fix the problems in the Setup tab first.")
        camera = config.find_camera(self.camera_choice.get())
        status = table_status(config, camera)
        if status.state == "missing":
            return self._empty("This camera has no tables yet. Create them in the Generate tab.")
        try:
            self.explorer = Explorer(config, camera)
        except (ValueError, LookupError, FileNotFoundError) as error:
            return self._empty(f"The tables can't be read: {error}")
        if status.state == "outdated":
            self.warning["text"] = f"⚠ Not made with the current settings: {status.text}"
        self.tags = host_mirror(load_field_layout(config.field_path, config.tag_size))
        choices = [ALL_TAGS] + [str(tag_id) for tag_id in self.explorer.tag_ids]
        self.tag_choice["values"] = choices
        if self.tag_choice.get() not in choices:
            self.tag_choice.set(ALL_TAGS)
        if self.position is None:
            self.position = (self.explorer.length / 2, self.explorer.width / 2)
        self.show_tag()

    def _empty(self, text: str):
        self._remove_robot()
        for ax in (self.map, self.image):
            ax.clear()
            ax.set_axis_off()
        self.info["text"] = text
        self.canvas.draw_idle()

    def show_tag(self):
        """Draws the coverage of the chosen tag."""
        if not self.explorer:
            return
        e, choice = self.explorer, self.tag_choice.get()
        self._remove_robot()
        self.map.set_axis_on()
        what = "all tags" if choice == ALL_TAGS else f"tag {choice}"
        draw_field(self.map, self.tags, e.length, e.width, f"Where {what} can be seen from: click to place the robot")
        self.counts = e.coverage(None if choice == ALL_TAGS else int(choice))
        # a share of all headings for one tag; how many tags are in view on average for all of them
        shown = self.counts / e.n_theta * (1 if choice == ALL_TAGS else 100)
        half = e.step / 2
        picture = self.map.imshow(shown.T, origin="lower", cmap=COVERAGE, vmin=1e-9, vmax=max(shown.max(), 1e-6),
                                  extent=(-half, e.shape[0] * e.step - half, -half, e.shape[1] * e.step - half), zorder=1)
        self.map.set_xlim(-0.6, e.length + 0.6)
        self.map.set_ylim(-0.6, e.width + 0.6)
        colorbar = self.canvas.figure.colorbar(picture, cax=self.map.inset_axes([0.2, -0.2, 0.6, 0.035]),
                                                    orientation="horizontal")
        colorbar.set_label("average number of tags in view" if choice == ALL_TAGS else "% of robot headings",
                                color=MUTED, fontsize=9)
        colorbar.ax.tick_params(colors=MUTED, labelsize=8)
        colorbar.outline.set_visible(False)
        self.show_robot()

    def _mouse(self, event):
        if self.explorer and event.button == 1 and event.inaxes is self.map:
            self.set_pose(event.xdata, event.ydata)

    def set_pose(self, x: float, y: float):
        e = self.explorer
        self.position = (float(np.clip(x, 0, e.length)), float(np.clip(y, 0, e.width)))
        self.show_robot()

    def _remove_robot(self):
        for artist in self.robot:
            artist.remove()
        self.robot = []

    def show_robot(self):
        """Draws the robot and the camera image from the stored corners."""
        if not self.explorer:
            return
        e = self.explorer
        (x, y, heading), seen = e.visible_tags(*self.position, math.radians(self.heading.get()))
        self._remove_robot()
        for tag_id in seen:
            tag_x, tag_y = self.tags[tag_id]["center"][:2] if tag_id in self.tags else (x, y)
            self.robot += self.map.plot([x, tag_x], [y, tag_y], color=ORANGE, linewidth=1.2, zorder=6)
        self.robot.append(self.map.annotate(
            "", (x + 1.4 * math.cos(heading), y + 1.4 * math.sin(heading)), (x, y), zorder=8,
            arrowprops=dict(arrowstyle="simple,head_width=0.9,head_length=0.8,tail_width=0.3", facecolor=ORANGE,
                            edgecolor="white", linewidth=1, shrinkA=0, shrinkB=0)))
        self.robot += self.map.plot(x, y, "o", color=ORANGE, markeredgecolor="white", markeredgewidth=1.5, markersize=11,
                                    zorder=9)

        camera, ax = e.camera, self.image
        ax.clear()
        ax.set_axis_on()
        style_axes(ax, f"What camera '{camera.name}' sees", "x (pixels)", "y (pixels)")
        ax.set_xlim(-40, camera.image_width + 40)
        ax.set_ylim(camera.image_height + 40, -40)
        ax.add_patch(Rectangle((-0.5, -0.5), camera.image_width, camera.image_height, facecolor="#f6f6f6",
                               edgecolor=MUTED, linewidth=1))
        for tag_id, corners in seen.items():
            ax.fill(*corners.T, facecolor=BLUE, alpha=0.25)
            ax.plot(*np.vstack([corners, corners[:1]]).T, color=BLUE, linewidth=1.5)
            ax.annotate(str(tag_id), (corners[:, 0].mean(), corners[:, 1].min()), (0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        if not seen:
            ax.text(camera.image_width / 2, camera.image_height / 2, "No tags in view", ha="center", va="center",
                    color=MUTED)

        cell = self.counts[min(round(x / e.step), e.shape[0] - 1), min(round(y / e.step), e.shape[1] - 1)]
        choice = self.tag_choice.get()
        here = (f"{cell / e.n_theta:.1f} tags in view on average from here" if choice == ALL_TAGS else
                f"Tag {choice} is visible from here at {100 * cell / e.n_theta:.0f}% of headings")
        self.info["text"] = (f"Robot at x = {x:.2f} m, y = {y:.2f} m, heading {math.degrees(heading):.0f}°.   "
                             f"Tags in view: {', '.join(map(str, seen)) or 'none'}.   {here}.")
        self.canvas.draw_idle()
