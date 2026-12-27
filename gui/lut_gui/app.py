import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import yaml

from vector_vision.extra_logic.config_loader import ConfigError, parse_config

from .compare_tab import CompareTab
from .explore_tab import ExploreTab
from .explorer import Explorer
from .generate_tab import GenerateTab
from .photo_tab import PhotoTab
from .placement_tab import PlacementTab
from .settings import move_settings, new_settings, read_settings, table_status, to_yaml
from .setup_tab import SetupTab

FILE_TYPES = [("Robot config", "*.yaml *.yml")]


class App(tk.Tk):
    def __init__(self, path=None):
        super().__init__()
        self.title("Vector Vision")
        scale = self.winfo_fpixels("1i") / 96
        self.geometry(f"{min(int(1240 * scale), self.winfo_screenwidth() - 40)}x"
                      f"{min(int(800 * scale), self.winfo_screenheight() - 100)}")
        self.path, self.changed, self.config_ok, self.check_job = None, False, None, None

        bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        bar.pack(fill="x")
        for text, command in (("New", self.new), ("Open…", self.open), ("Save", self.save), ("Save as…", self.save_as)):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=(0, 4))
        self.file_label = ttk.Label(bar, foreground="#666666")
        self.file_label.pack(side="left", padx=8)

        ttk.Style(self).configure("TNotebook.Tab", padding=(14, 4))
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.setup = SetupTab(self.tabs, self._edited, self.folder)
        self.generate = GenerateTab(self.tabs, self)
        self.explore = ExploreTab(self.tabs, self)
        self.photo = PhotoTab(self.tabs, self)
        self.compare = CompareTab(self.tabs, self)
        self.placement = PlacementTab(self.tabs, self)
        for tab, name in ((self.setup, "1. Setup"), (self.generate, "2. Generate"), (self.explore, "3. Explore"),
                          (self.photo, "Photo"), (self.compare, "Compare with PnP"), (self.placement, "Camera placement")):
            self.tabs.add(tab, text=name)
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Control-s>", lambda _: self.save())

        if path is None or not self.load(path):
            self._show(new_settings(), None)

    def folder(self) -> Path:
        """Where relative paths in the settings start."""
        return self.path.parent if self.path else Path.cwd()

    # ---- files

    def _show(self, settings: dict, path):
        self.path = path
        self.setup.load(settings)
        self._set_changed(False)
        self._check()

    def _set_changed(self, changed: bool):
        self.changed = changed
        self.file_label["text"] = f"{self.path or 'New config, not saved yet'}{'  (changed)' if changed else ''}"

    def _may_discard(self) -> bool:
        return not self.changed or messagebox.askyesno("Unsaved changes", "Discard the unsaved changes?", parent=self)

    def new(self):
        if self._may_discard():
            self._show(new_settings(), None)

    def open(self):
        if self._may_discard():
            path = filedialog.askopenfilename(parent=self, filetypes=FILE_TYPES, initialdir=self.folder())
            if path:
                self.load(path)

    def load(self, path) -> bool:
        path = Path(path).resolve()
        try:
            settings = read_settings(path)
        except (OSError, ValueError, yaml.YAMLError) as error:
            messagebox.showerror("Can't open the config", str(error), parent=self)
            return False
        self._show(settings, path)
        return True

    def save(self) -> bool:
        if self.path is None:
            return self.save_as()
        if self.changed or not self.path.exists():
            try:
                self.path.write_text(to_yaml(self.setup.settings), encoding="utf-8")
            except OSError as error:
                messagebox.showerror("Can't save the config", str(error), parent=self)
                return False
            self._set_changed(False)
        return True

    def save_as(self) -> bool:
        chosen = filedialog.asksaveasfilename(parent=self, filetypes=FILE_TYPES, defaultextension=".yaml",
                                              initialdir=self.folder(), initialfile="robot.yaml")
        if not chosen:
            return False
        new_path = Path(chosen).resolve()
        if self.path and new_path.parent != self.path.parent:
            self.setup.load(move_settings(self.setup.settings, self.path.parent, new_path.parent))
        self.path = new_path
        self._set_changed(True)
        saved = self.save()
        self._check()
        return saved

    # ---- keeping everything up to date

    def _edited(self):
        self._set_changed(True)
        if self.check_job:
            self.after_cancel(self.check_job)
        self.check_job = self.after(300, self._check)  # wait for a pause in typing

    def _check(self):
        if self.check_job:
            self.after_cancel(self.check_job)
            self.check_job = None
        problems = []
        try:
            self.config_ok = parse_config(self.setup.settings, self.folder())
        except ConfigError as error:
            self.config_ok, problems = None, error.problems
        self.setup.show_result(self.config_ok, problems)
        self.generate.update_buttons()
        self._tab_changed()

    def _tab_changed(self, _=None):
        current = self.tabs.nametowidget(self.tabs.select()) if self.tabs.select() else None
        if current not in (None, self.setup):
            if self.check_job:
                return self._check()  # apply an edit made just before switching
            current.refresh()

    def fill_cameras(self, choice: ttk.Combobox):
        """Offers the current cameras in a tab's camera list. Returns the config, or None if it has problems."""
        names = [camera.name for camera in self.config_ok.cameras] if self.config_ok else []
        choice["values"] = names
        if choice.get() not in names:
            choice.set(names[0] if names else "")
        return self.config_ok

    def load_tables(self, choice: ttk.Combobox) -> tuple:
        """(Explorer or None, why there is none, warning) for the camera chosen in a tab."""
        config = self.fill_cameras(choice)
        if self.generate.runner:
            return None, "The tables are being generated. They will show up here when that's done.", ""
        if not config:
            return None, "Fix the problems in the Setup tab first.", ""
        camera = config.find_camera(choice.get())
        status = table_status(config, camera)
        if status.state == "missing":
            return None, "This camera has no tables yet. Create them in the Generate tab.", ""
        try:
            explorer = Explorer(config, camera)
        except (ValueError, LookupError, FileNotFoundError) as error:
            return None, f"The tables can't be read: {error}", ""
        warning = f"⚠ Not made with the current settings: {status.text}" if status.state == "outdated" else ""
        return explorer, "", warning

    def release_tables(self):
        """Closes all table files: Windows can't replace them while they are open."""
        self.explore.release()
        self.photo.release()

    def tables_changed(self):
        self._tab_changed()  # the shown tab may be waiting for the new tables

    def _close(self):
        if self.generate.runner and not messagebox.askyesno(
                "Still generating", "Stop generating and close? The tables will be incomplete.", parent=self):
            return
        if self._may_discard():
            self.destroy()

    def destroy(self):
        self.generate.close()
        self.compare.close()
        self.explore.close()
        if self.check_job:
            self.after_cancel(self.check_job)
        super().destroy()
