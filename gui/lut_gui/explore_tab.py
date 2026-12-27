import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle

from vector_vision.extra_logic.field_layout import load_field_layout
from vector_vision.extra_logic.math_helper import host_mirror

from .settings import parse_value
from .style import BLUE, COVERAGE, FAINT, INK, MUTED, ORANGE, draw_field, style_axes

ALL_TAGS = "All tags"
TRIALS = 30


class ExploreTab(ttk.Frame):
    """Click on the field to place the robot, and see what the tables say its camera sees from there."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.explorer, self.position = None, None
        self.robot, self.counts, self.trial_job = [], None, None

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
        noise = ttk.Frame(self)
        noise.pack(fill="x", pady=(6, 0))
        ttk.Label(noise, text="Simulated lookups with").pack(side="left")
        self.noise = {}
        for key, value, text in (("corner", "0.3", "px corner noise,"), ("gyro", "0.5", "° gyro noise,"),
                                 ("tilt", "0.5", "° robot tilt")):
            self.noise[key] = tk.StringVar(self, value)
            self.noise[key].trace_add("write", lambda *_: self._schedule_trials())
            ttk.Entry(noise, textvariable=self.noise[key], width=6).pack(side="left", padx=(8, 3))
            ttk.Label(noise, text=text).pack(side="left")
        self.use_gyro = tk.BooleanVar(self, True)
        ttk.Checkbutton(noise, text="Use the gyro", variable=self.use_gyro, command=self._schedule_trials).pack(
            side="left", padx=14)

        figure = Figure(facecolor="white")
        layout = figure.add_gridspec(2, 2, width_ratios=(1.5, 1), height_ratios=(1, 1.05), left=0.05, right=0.985,
                                     top=0.95, bottom=0.09, wspace=0.13, hspace=0.3)
        self.map, self.image, self.trials = (figure.add_subplot(cell) for cell in (layout[:, 0], layout[0, 1], layout[1, 1]))
        for ax in (self.map, self.image, self.trials):
            ax.set_anchor("N")
        self.canvas = FigureCanvasTkAgg(figure, self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))
        self.canvas.mpl_connect("button_press_event", self._mouse)
        self.canvas.mpl_connect("motion_notify_event", self._mouse)

    def refresh(self):
        """Loads the chosen camera's tables again."""
        self.explorer, problem, self.warning["text"] = self.app.load_tables(self.camera_choice)
        if not self.explorer:
            return self._empty(problem)
        config = self.app.config_ok
        self.tags = host_mirror(load_field_layout(config.field_path, config.tag_size))
        choices = [ALL_TAGS] + [str(tag_id) for tag_id in self.explorer.tag_ids]
        self.tag_choice["values"] = choices
        if self.tag_choice.get() not in choices:
            self.tag_choice.set(ALL_TAGS)
        if self.position is None:
            self.position = (self.explorer.length / 2, self.explorer.width / 2)
        self.show_tag()

    def release(self):
        """Lets go of the table files."""
        self.close()
        self.explorer = None

    def _empty(self, text: str):
        self._remove_robot()
        for ax in (self.map, self.image, self.trials):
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
        self._schedule_trials()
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

    # ---- simulated lookups

    def _schedule_trials(self):
        """Runs them once the robot stops moving, because they take a moment."""
        self.close()
        self.trial_job = self.after(200, self._show_trials)

    def close(self):
        if self.trial_job:
            self.after_cancel(self.trial_job)
            self.trial_job = None

    def _show_trials(self):
        self.trial_job = None
        if not self.explorer:
            return
        ax, e = self.trials, self.explorer
        ax.clear()
        ax.set_axis_off()
        title = self._draw_trials(ax, e)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        self.canvas.draw_idle()

    def _draw_trials(self, ax, e) -> str:
        """Returns the title: the result, or why there is none."""
        noise = [parse_value(variable.get()) for variable in self.noise.values()]
        if not all(isinstance(value, (int, float)) and value >= 0 for value in noise):
            return "The noise values must be a number, 0 or more"
        if self.warning["text"]:
            return "No simulated lookups: the tables are outdated"
        pose = (*self.position, math.radians(self.heading.get()))
        seen = e.visible_tags(*pose)[1]
        chosen = self.tag_choice.get()
        if chosen != ALL_TAGS and int(chosen) not in seen:
            return f"Tag {chosen} is not in view: nothing to look up"
        if not seen:
            return "No tags in view: nothing to look up"
        tag_id = int(chosen) if chosen != ALL_TAGS else min(
            seen, key=lambda i: math.dist(e.model.corners[i].mean(axis=0)[:2], pose[:2]))
        result = e.simulate_lookups(tag_id, pose, TRIALS, noise[0], math.radians(noise[1]), math.radians(noise[2]),
                                    self.use_gyro.get())
        if not len(result.errors):
            return f"Tag {tag_id}: no lookup gave a result"

        ax.set_axis_on()
        errors = result.errors[:, :2] * 100
        style_axes(ax, "", "error in x (cm)", "error in y (cm)")
        std = np.median(result.stds[:, :2], axis=0) * 100
        reach = max(float(np.abs(errors).max()), 0.5)
        if np.isfinite(std).all():
            reach = max(reach, 2 * float(std.max()))
            for size, label in ((1, "reported std dev, ×1 and ×2"), (2, None)):
                ax.add_patch(Ellipse((0, 0), 2 * size * std[0], 2 * size * std[1], fill=False, edgecolor=INK, linewidth=1,
                                     linestyle="-" if size == 1 else "--", label=label))
        ax.axhline(0, color=FAINT, linewidth=1, zorder=0)
        ax.axvline(0, color=FAINT, linewidth=1, zorder=0)
        ax.plot(*errors.T, "o", color=BLUE, alpha=0.6, markeredgecolor="white", markeredgewidth=0.5, markersize=7,
                label="one lookup")
        ax.set_xlim(-2.4 * reach, 2.4 * reach)  # as wide as the camera image above it
        ax.set_ylim(-1.15 * reach, 1.15 * reach)
        ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=MUTED)
        missing = f", {result.failed} without a result" if result.failed else ""
        median = float(np.median(np.hypot(*errors.T)))
        return f"Tag {tag_id}: {TRIALS} simulated lookups, median error {median:.1f} cm{missing}"
