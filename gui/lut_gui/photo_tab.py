import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from vector_vision.extra_logic.field_layout import load_field_layout
from vector_vision.extra_logic.math_helper import host_mirror

from .photo import analyse, load_calibration, load_image, render_photo
from .settings import parse_value
from .style import BLUE, INK, MUTED, ORANGE, draw_field, make_canvas, style_axes

IMAGES = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")]


class PhotoTab(ttk.Frame):
    """Opens a photo from the robot's camera and shows the pose from every tag in it."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.explorer, self.image, self.source, self.calibration = None, None, "", None

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera_choice = ttk.Combobox(bar, state="readonly", width=14)
        self.camera_choice.pack(side="left", padx=(4, 14))
        self.camera_choice.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Button(bar, text="Open photo…", command=self._browse_image).pack(side="left")
        ttk.Button(bar, text="Simulated photo", command=self.simulate).pack(side="left", padx=(6, 14))
        ttk.Label(bar, text="Robot heading (°), if known").pack(side="left")
        self.gyro = tk.StringVar(self)
        entry = ttk.Entry(bar, textvariable=self.gyro, width=8)
        entry.pack(side="left", padx=(4, 14))
        entry.bind("<Return>", lambda _: self.analyse())
        ttk.Button(bar, text="Lens calibration…", command=self._browse_calibration).pack(side="left")
        self.calibration_label = ttk.Label(bar, foreground=MUTED, text="none: no lens distortion")
        self.calibration_label.pack(side="left", padx=6)

        self.message = ttk.Label(self)
        self.message.pack(fill="x", pady=(8, 0))
        self.results = ttk.Treeview(self, columns=("tag", "lookup", "std", "error", "pnp", "note"), show="headings",
                                    height=6, selectmode="none")
        for key, title, width in (("tag", "Tag", 50), ("lookup", "Lookup: x, y, heading", 230),
                                  ("std", "± std dev", 190), ("error", "Pixel error", 90),
                                  ("pnp", "Flat-floor PnP: x, y, heading", 230), ("note", "Note", 180)):
            self.results.heading(key, text=title, anchor="w")
            self.results.column(key, width=width, stretch=key == "note")
        self.results.pack(side="bottom", fill="x", pady=(8, 0))
        self.canvas, (self.picture, self.map) = make_canvas(self, (1.2, 1))
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))
        self._clear("")

    def refresh(self):
        self.explorer, problem, warning = self.app.load_tables(self.camera_choice)
        if self.explorer:
            self.tags = host_mirror(load_field_layout(self.app.config_ok.field_path, self.app.config_ok.tag_size))
            if self.image is not None:
                self.analyse()
            else:
                self._clear(warning or "Open a photo taken by this camera on the robot, or try a simulated one.")
        else:
            self._clear(problem)

    def release(self):
        """Lets go of the table files."""
        self.explorer = None

    def _clear(self, text: str):
        self.message["text"] = text
        self.results.delete(*self.results.get_children())
        for ax in (self.picture, self.map):
            ax.clear()
            ax.set_axis_off()
        self.canvas.draw_idle()

    def _browse_image(self):
        path = filedialog.askopenfilename(parent=self, title="Photo from the robot's camera", filetypes=IMAGES)
        if path:
            self.open_image(path)

    def open_image(self, path):
        try:
            self.image = load_image(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Can't open the photo", str(error), parent=self)
            return
        self.source = Path(path).name
        self.analyse()

    def simulate(self):
        """A photo from where the robot stands in the Explore tab, moved off the grid points."""
        if not self.explorer:
            return
        x, y = self.app.explore.position or (self.explorer.length / 2, self.explorer.width / 2)
        pose = (x + 0.013, y + 0.021, math.radians(self.app.explore.heading.get() + 0.3))
        tags = self.explorer.visible_tags(*pose)[1]
        self.image = render_photo(self.explorer.model, pose, tags)
        self.source = (f"Simulated photo from the robot's place in the Explore tab. "
                       f"True pose: {pose[0]:.3f} m, {pose[1]:.3f} m, {math.degrees(pose[2]):.1f}°")
        self.analyse()

    def _browse_calibration(self):
        path = filedialog.askopenfilename(parent=self, title="camera_calibration.npz (Cancel for none)",
                                          filetypes=[("Calibration", "*.npz")])
        self.calibration = None
        self.calibration_label["text"] = "none: no lens distortion"
        if path:
            try:
                self.calibration = load_calibration(path)
                self.calibration_label["text"] = Path(path).name
            except ValueError as error:
                messagebox.showerror("Can't open the calibration", str(error), parent=self)
        if self.image is not None:
            self.analyse()

    def analyse(self):
        """Finds the tags in the current photo and shows their poses."""
        if not self.explorer or self.image is None:
            return
        heading = parse_value(self.gyro.get())
        if isinstance(heading, str):
            return self._clear("The robot heading must be a number, or empty.")
        try:
            found = analyse(self.image, self.explorer, self.calibration, None if heading is None else math.radians(heading))
        except ValueError as error:
            return self._clear(str(error))

        self._clear(f"{self.source}.   " + (f"{len(found)} tag(s) found." if found else "No tags found."))
        height, width = self.image.shape[:2]
        self.picture.set_axis_on()
        style_axes(self.picture, "Tags found in the photo", "x (pixels)", "y (pixels)")
        self.picture.imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB), extent=(-0.5, width - 0.5, height - 0.5, -0.5))
        config = self.app.config_ok
        self.map.set_axis_on()
        draw_field(self.map, self.tags, config.field_length, config.field_width, "Robot pose from each tag")
        for r in found:
            self.picture.plot(*np.vstack([r.corners, r.corners[:1]]).T, color=ORANGE, linewidth=2)
            self.picture.annotate(str(r.tag_id), (r.corners[:, 0].mean(), r.corners[:, 1].min()), (0, 5), ha="center",
                                  textcoords="offset points", fontsize=10, color=INK,
                                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
            row = [r.tag_id, "–", "–", "–", "–", r.note]
            if r.lookup:
                x, y, angle = r.lookup[:3]
                row[1] = f"{x:.3f} m, {y:.3f} m, {math.degrees(angle):.1f}°"
                if math.isfinite(r.lookup.x_std):
                    row[2] = f"{r.lookup.x_std:.3f}, {r.lookup.y_std:.3f}, {math.degrees(r.lookup.heading_std):.2f}°"
                row[3] = f"{r.lookup.error_px:.2f} px"
                self.map.annotate("", (x + 1.4 * math.cos(angle), y + 1.4 * math.sin(angle)), (x, y), zorder=6,
                                  arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.5, shrinkA=0, shrinkB=0))
                self.map.plot(x, y, "o", color=BLUE, markeredgecolor="white", markersize=9, zorder=7)
            if r.pnp:
                row[4] = f"{r.pnp[0]:.3f} m, {r.pnp[1]:.3f} m, {math.degrees(r.pnp[2]):.1f}°"
            self.results.insert("", "end", values=row)
        self.canvas.draw_idle()
