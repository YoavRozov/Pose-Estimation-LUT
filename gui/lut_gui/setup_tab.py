import copy
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from vector_vision.extra_logic.field_layout import BUILTIN_FIELDS, load_field_layout
from vector_vision.extra_logic.math_helper import host_mirror

from .settings import CAMERA_KEYS, MOUNT_KEYS, describe_mount, new_camera, parse_value
from .style import draw_field, make_canvas

LABELS = {
    "name": ("Name", "also the folder name"),
    "fx": ("Focal length fx", "pixels"), "fy": ("Focal length fy", "pixels"),
    "cx": ("Image centre cx", "pixels"), "cy": ("Image centre cy", "pixels"),
    "image_width": ("Image width", "pixels"), "image_height": ("Image height", "pixels"),
    "max_range": ("Maximum range", "m"),
    "x": ("Forward (x)", "m"), "y": ("Left (y)", "m"), "z": ("Up from floor (z)", "m"),
    "yaw": ("Yaw", "° (+ turns left)"), "pitch": ("Pitch", "° (+ tilts down)"), "roll": ("Roll", "° (+ leans right)"),
}


class SetupTab(ttk.Frame):
    """The settings as a form. Calls on_change after every edit."""

    def __init__(self, parent, on_change, get_folder):
        super().__init__(parent, padding=10)
        self.on_change, self.get_folder = on_change, get_folder
        self.loading = False
        self.settings, self.selected = {}, 0
        self.shown_field = None

        form = ttk.Frame(self)
        form.pack(side="left", fill="y", padx=(0, 12))
        preview = ttk.Frame(self)
        preview.pack(side="left", fill="both", expand=True)

        general = ttk.LabelFrame(form, text="Field and grid", padding=8)
        general.pack(fill="x")
        self.field, self.tag_size, self.output_dir = (self._variable() for _ in range(3))
        self.grid_vars = {key: self._variable() for key in ("xy_resolution", "theta_resolution_deg")}
        self.use_symmetry = tk.BooleanVar(self)
        self.use_symmetry.trace_add("write", self._edited)
        maps = sorted(path.stem for path in BUILTIN_FIELDS.glob("*.json"))
        self._row(general, 0, "Field map", ttk.Combobox(general, textvariable=self.field, values=maps, width=24),
                  ttk.Button(general, text="Browse…", command=self._browse_field))
        self._row(general, 1, "Tag size", ttk.Entry(general, textvariable=self.tag_size, width=12), "m, edge length")
        self._row(general, 2, "Position step", ttk.Entry(general, textvariable=self.grid_vars["xy_resolution"], width=12), "m")
        self._row(general, 3, "Heading step",
                  ttk.Entry(general, textvariable=self.grid_vars["theta_resolution_deg"], width=12), "°, must divide 360")
        self._row(general, 4, "Output folder", ttk.Entry(general, textvariable=self.output_dir, width=26),
                  ttk.Button(general, text="Browse…", command=self._browse_output))
        ttk.Checkbutton(general, text="Use field symmetry (half the size)", variable=self.use_symmetry).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(4, 0))

        cameras = ttk.LabelFrame(form, text="Cameras", padding=8)
        cameras.pack(fill="x", pady=(10, 0))
        bar = ttk.Frame(cameras)
        bar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        self.camera_list = ttk.Combobox(bar, state="readonly", width=20)
        self.camera_list.pack(side="left")
        self.camera_list.bind("<<ComboboxSelected>>", lambda _: self._select(self.camera_list.current()))
        ttk.Button(bar, text="Add", width=7, command=self.add_camera).pack(side="left", padx=(6, 0))
        self.remove_button = ttk.Button(bar, text="Remove", width=8, command=self.remove_camera)
        self.remove_button.pack(side="left", padx=(4, 0))
        self.camera_vars = {key: self._variable() for key in ("name", *CAMERA_KEYS, *MOUNT_KEYS)}
        row = 1
        for key in self.camera_vars:
            if key == "x":
                ttk.Label(cameras, text="Mount, from the robot's centre on the floor").grid(
                    row=row, column=0, columnspan=3, sticky="w", pady=(8, 2))
                row += 1
            label, hint = LABELS[key]
            self._row(cameras, row, label, ttk.Entry(cameras, textvariable=self.camera_vars[key], width=16), hint)
            row += 1
        self.mount_text = ttk.Label(cameras, foreground="#257de0")
        self.mount_text.grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self.problems = tk.Text(preview, height=4, wrap="word", font="TkDefaultFont", relief="flat", padx=8, pady=6, state="disabled")
        self.problems.pack(side="bottom", fill="x", pady=(8, 0))
        self.canvas, (self.axes,) = make_canvas(preview)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---- building the form

    def _variable(self):
        variable = tk.StringVar(self)
        variable.trace_add("write", self._edited)
        return variable

    @staticmethod
    def _row(parent, row, label, widget, extra):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=1)
        widget.grid(row=row, column=1, sticky="w", pady=1)
        extra = ttk.Label(parent, text=extra, foreground="#666666") if isinstance(extra, str) else extra
        extra.grid(row=row, column=2, sticky="w", padx=(6, 0))

    # ---- settings in and out

    def load(self, settings: dict):
        self.settings = copy.deepcopy(settings)
        if not isinstance(self.settings.get("cameras"), list) or not self.settings["cameras"]:
            self.settings["cameras"] = [new_camera()]
        self.loading = True
        self.field.set(self._text(settings.get("field")))
        self.tag_size.set(self._text(settings.get("tag_size")))
        self.output_dir.set(self._text(settings.get("output_dir")))
        self.use_symmetry.set(settings.get("use_symmetry") is not False)
        for key, variable in self.grid_vars.items():
            variable.set(self._text((settings.get("grid") or {}).get(key)))
        self.loading = False
        self._select(0)

    @staticmethod
    def _text(value):
        return "" if value is None else str(value)

    def _select(self, index: int):
        """Shows another camera in the form."""
        self.selected = index
        camera = self.settings["cameras"][index]
        self.loading = True
        for key, variable in self.camera_vars.items():
            source = (camera.get("mount") or {}) if key in MOUNT_KEYS else camera
            variable.set(self._text(source.get(key)))
        self.loading = False
        self._show_cameras()

    def _show_cameras(self):
        cameras = self.settings["cameras"]
        self.camera_list["values"] = [c.get("name") or "(no name)" for c in cameras]
        self.camera_list.current(self.selected)
        self.remove_button["state"] = "normal" if len(cameras) > 1 else "disabled"
        mount = [cameras[self.selected]["mount"].get(key) if cameras[self.selected].get("mount") else None
                 for key in ("yaw", "pitch", "roll")]
        numbers = all(isinstance(value, (int, float)) for value in mount)
        self.mount_text["text"] = describe_mount(*mount) if numbers else ""

    def _edited(self, *_):
        if self.loading:
            return
        self.settings.update(field=self.field.get().strip() or None, tag_size=parse_value(self.tag_size.get()),
                             output_dir=self.output_dir.get().strip() or None, use_symmetry=self.use_symmetry.get(),
                             grid={key: parse_value(v.get()) for key, v in self.grid_vars.items()})
        values = {key: parse_value(v.get()) for key, v in self.camera_vars.items()}
        self.settings["cameras"][self.selected] = {
            "name": self.camera_vars["name"].get().strip() or None,
            **{key: values[key] for key in CAMERA_KEYS}, "mount": {key: values[key] for key in MOUNT_KEYS}}
        self._show_cameras()
        self.on_change()

    def add_camera(self):
        """Adds a copy of the shown camera, since robots often use several of the same model."""
        cameras = self.settings["cameras"]
        names = {str(c.get("name")).lower() for c in cameras}
        number = next(n for n in range(2, len(cameras) + 3) if f"camera{n}" not in names)
        cameras.append(new_camera() | copy.deepcopy(cameras[self.selected]) | {"name": f"camera{number}"})
        self._select(len(cameras) - 1)
        self.on_change()

    def remove_camera(self):
        if len(self.settings["cameras"]) > 1:
            del self.settings["cameras"][self.selected]
            self._select(max(0, self.selected - 1))
            self.on_change()

    def set_mount(self, camera_name: str, mount: dict):
        """Changes a camera's mount from outside this tab."""
        for index, camera in enumerate(self.settings["cameras"]):
            if camera.get("name") == camera_name:
                camera["mount"] = dict(mount)
                self._select(index)
                self.on_change()

    def _browse_field(self):
        path = filedialog.askopenfilename(parent=self, title="Field map", initialdir=self.get_folder(),
                                          filetypes=[("WPILib field map", "*.json")])
        if path:
            self.field.set(path)

    def _browse_output(self):
        path = filedialog.askdirectory(parent=self, title="Output folder", initialdir=self.get_folder())
        if path:
            self.output_dir.set(path)

    # ---- feedback

    def show_result(self, config, problems: list):
        lines = ["✔ The settings are valid"] if config else ["Please fix:"] + [f"  • {p}" for p in problems]
        self.problems["state"] = "normal"
        self.problems.delete("1.0", "end")
        self.problems.insert("1.0", "\n".join(lines))
        self.problems.configure(state="disabled", background="#eaf6ec" if config else "#fdecea")
        if config and (config.field_path, config.tag_size) != self.shown_field:
            self.shown_field = (config.field_path, config.tag_size)
            tags = host_mirror(load_field_layout(config.field_path, config.tag_size))
            draw_field(self.axes, tags, config.field_length, config.field_width,
                       f"{Path(config.field_path).stem}: {len(tags)} tags, "
                       f"{config.field_length:g} × {config.field_width:g} m")
            self.canvas.draw_idle()

    def problem_text(self) -> str:
        return self.problems.get("1.0", "end")
