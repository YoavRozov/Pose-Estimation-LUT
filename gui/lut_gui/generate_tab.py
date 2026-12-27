import re
import tkinter as tk
from tkinter import messagebox, ttk

from .process import PackageProcess
from .settings import table_status
from .style import STATUS


class GenerateTab(ttk.Frame):
    """Shows which tables exist, and generates them in a separate process."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.runner, self.finished, self.succeeded, self.cancelled = None, False, False, False
        self.summary = {}

        self.list = ttk.Treeview(self, columns=("state", "details", "folder"), height=5, selectmode="none")
        for column, title, width in (("#0", "Camera", 130), ("state", "Tables", 110), ("details", "Details", 270),
                                     ("folder", "Folder", 480)):
            self.list.heading(column, text=title, anchor="w")
            self.list.column(column, width=width, stretch=column == "folder")
        self.list.pack(fill="x")

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=10)
        self.start_button = ttk.Button(bar, text="Save and generate", width=20, command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(bar, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(bar, length=260)
        self.progress.pack(side="left", padx=6)
        self.message = ttk.Label(bar)
        self.message.pack(side="left", padx=6)

        self.log = tk.Text(self, state="disabled", wrap="none", relief="flat", padx=8, pady=6, background="#f6f6f6")
        self.log.pack(fill="both", expand=True)

    def refresh(self):
        self.list.delete(*self.list.get_children())
        config = self.app.config_ok
        if config and not self.runner:
            for camera in config.cameras:
                status = table_status(config, camera)
                self.list.insert("", "end", text=camera.name,
                                 values=(STATUS[status.state], status.text, config.camera_dir(camera)))
        self.update_buttons()

    def update_buttons(self):
        self.start_button["state"] = "normal" if self.app.config_ok and not self.runner else "disabled"
        self.cancel_button["state"] = "normal" if self.runner else "disabled"

    # ---- generating: first a dry run for the size, then the real thing

    def start(self):
        self.finished = self.succeeded = self.cancelled = False
        if self.app.compare.runner:
            self.message["text"] = "Wait for the comparison with PnP to finish, or cancel it."
            self.finished = True
            return
        if self.runner or not self.app.config_ok or not self.app.save():
            self.finished = True
            return
        self.log["state"] = "normal"
        self.log.delete("1.0", "end")
        self.log["state"] = "disabled"
        self.summary = {}
        self.progress["value"] = 0
        self.config_path = str(self.app.path)
        self._run(["generate", self.config_path, "--dry-run"], "Estimating the size…", self._estimated)

    def _run(self, arguments, message, on_done):
        self.message["text"] = message
        self.runner = PackageProcess(self, arguments, self._line, on_done)
        self.app.release_tables()  # no tab opens them again while there is a runner
        self.update_buttons()

    def _line(self, line: str):
        self.log["state"] = "normal"
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log["state"] = "disabled"
        if match := re.match(r"Grid size: .* (\d+) tags, (\d+) camera", line):
            self.progress["maximum"] = int(match[1]) * int(match[2])
        elif match := re.match(r"Estimated size: ([\d.]+) MB", line):
            self.summary["size"] = match[1]
        elif match := re.match(r"(.+): tag \d+: [\d,]+ poses", line):
            self.progress["value"] += 1
            self.message["text"] = f"Generating {match[1]}…"

    def _estimated(self, code: int):
        self.runner = None
        if code != 0 or self.cancelled:
            return self._end(False)
        config = self.app.config_ok
        existing = [c.name for c in config.cameras if any(config.camera_dir(c).glob("tag_*.lut"))] if config else []
        text = f"This will write about {self.summary.get('size', '?')} MB."
        if existing:
            text += f"\n\nThe existing tables of these cameras will be replaced: {', '.join(existing)}."
        if not messagebox.askokcancel("Generate tables", text, parent=self):
            self.cancelled = True
            return self._end(False)
        self._run(["generate", self.config_path, "--yes"], "Generating…", lambda c: self._end(c == 0))

    def _end(self, succeeded: bool):
        self.runner = None
        self.succeeded, self.finished = succeeded and not self.cancelled, True
        if self.succeeded:
            self.message["text"] = "Done. See the result in the Explore tab."
        elif self.cancelled:
            self.message["text"] = "Cancelled."
        else:
            self.message["text"] = "Failed, see the messages below."
        self.app.tables_changed()

    def cancel(self):
        if self.runner:
            self.cancelled = True
            self.runner.stop()

    def close(self):
        if self.runner:
            self.runner.abandon()
            self.runner = None

    def log_text(self) -> str:
        return self.log.get("1.0", "end")
