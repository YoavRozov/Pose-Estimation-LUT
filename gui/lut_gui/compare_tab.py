import json
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from .process import PackageProcess
from .settings import move_settings, table_status, to_yaml
from .style import BLUE, FAINT, INK, MUTED

COLUMNS = {"scenario": ("Scenario", 230), "method": ("Method", 150), "median_cm": ("Median error", 100),
           "p95_cm": ("95% under", 90), "heading_p95_deg": ("Heading, 95% under", 130), "median_ms": ("Time", 80),
           "failed": ("No result", 80)}
UNITS = {"median_cm": "{:.1f} cm", "p95_cm": "{:.1f} cm", "heading_p95_deg": "{:.2f}°", "median_ms": "{:.2f} ms"}


class CompareTab(ttk.Frame):
    """Runs `vector-vision compare` and charts the position errors."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app, self.runner, self.result, self.folder = app, None, None, None

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera_choice = ttk.Combobox(bar, state="readonly", width=14)
        self.camera_choice.pack(side="left", padx=(4, 14))
        self.camera_choice.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(bar, text="Simulated views").pack(side="left")
        self.samples = tk.StringVar(self, "500")
        ttk.Entry(bar, textvariable=self.samples, width=8).pack(side="left", padx=(4, 14))
        self.start_button = ttk.Button(bar, text="Compare", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(bar, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        self.busy = ttk.Progressbar(bar, mode="indeterminate", length=120)
        self.message = ttk.Label(bar)
        self.message.pack(side="left", padx=6)

        self.table = ttk.Treeview(self, columns=list(COLUMNS), show="headings", height=7, selectmode="none")
        for key, (title, width) in COLUMNS.items():
            side = "w" if key in ("scenario", "method") else "e"
            self.table.heading(key, text=title, anchor=side)
            self.table.column(key, width=width, anchor=side)
        self.table.pack(side="bottom", fill="x", pady=(8, 0))
        self.figure = Figure(facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))

    def refresh(self):
        config = self.app.fill_cameras(self.camera_choice)
        if self.runner:
            return
        ready = False
        if self.app.generate.runner:
            self.message["text"] = "The tables are being generated."
        elif not config:
            self.message["text"] = "Fix the problems in the Setup tab first."
        else:
            status = table_status(config, config.find_camera(self.camera_choice.get()))
            ready = status.state == "ready"
            self.message["text"] = "" if ready else f"Generate this camera's tables first: {status.text.lower()}."
        self.start_button["state"] = "normal" if ready else "disabled"

    def start(self):
        if self.runner or not self.app.config_ok:
            return
        if self.app.generate.runner:
            return self.refresh()
        if not self.samples.get().strip().isdigit() or not 1 <= int(self.samples.get()) <= 100_000:
            self.message["text"] = "The number of views must be a whole number from 1 to 100000."
            return
        # a copy of the settings, so that nothing has to be saved for this
        self.folder = tempfile.TemporaryDirectory()
        path = Path(self.folder.name).resolve() / "robot.yaml"
        path.write_text(to_yaml(move_settings(self.app.setup.settings, self.app.folder(), path.parent)), encoding="utf-8")
        self.output = []
        self.shown_camera = self.camera_choice.get()
        self.start_button["state"], self.cancel_button["state"] = "disabled", "normal"
        self.message["text"] = "Simulating…"
        self.busy.pack(side="left", padx=6, before=self.message)
        self.busy.start()
        self.runner = PackageProcess(self, ["compare", str(path), "--camera", self.shown_camera, "--samples",
                                            self.samples.get().strip(), "--json"], self.output.append, self._done)

    def cancel(self):
        if self.runner:
            self.runner.stop()

    def _done(self, code: int):
        self.close(stop=False)
        self.busy.stop()
        self.busy.pack_forget()
        self.cancel_button["state"] = "disabled"
        self.refresh()
        if code == 0:
            self.result = json.loads(self.output[-1])
            self.message["text"] = f"Camera '{self.shown_camera}', 0.3 px corner noise, 0.5° gyro noise."
            self._show()
        else:
            errors = [line for line in self.output if "Error" in line]
            self.message["text"] = errors[-1] if errors else "Stopped."

    def close(self, stop: bool = True):
        if self.runner and stop:
            self.runner.abandon()
        self.runner = None
        if self.folder:
            self.folder.cleanup()
            self.folder = None

    def _show(self):
        self.table.delete(*self.table.get_children())
        for scenario, scores in self.result.items():
            for s in scores:
                self.table.insert("", "end", values=[scenario, s["method"]] + [
                    UNITS[key].format(s[key]) if key in UNITS else s[key] for key in list(COLUMNS)[2:]])

        self.figure.clear()
        axes = self.figure.subplots(2, 2, sharex=True)
        self.figure.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.1, wspace=0.28, hspace=0.38)
        for ax, (scenario, scores) in zip(axes.flat, self.result.items()):
            for row, s in enumerate(scores):
                ax.plot([s["median_cm"], s["p95_cm"]], [row, row], color=BLUE, linewidth=2, alpha=0.35, zorder=2)
                ax.plot(s["median_cm"], row, "o", color=BLUE, markersize=8, zorder=3)
                ax.plot(s["p95_cm"], row, "o", color="white", markeredgecolor=BLUE, markeredgewidth=1.8, markersize=7, zorder=3)
                for value, side, shift in ((s["median_cm"], "right", -7), (s["p95_cm"], "left", 7)):
                    ax.annotate(f"{value:.1f}" if value < 10 else f"{value:.0f}", (value, row), (shift, 0),
                                textcoords="offset points", ha=side, va="center", fontsize=8, color=INK)
            ax.set_yticks(range(len(scores)), [s["method"] for s in scores])
            ax.set_ylim(len(scores) - 0.4, -0.6)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_title(scenario, loc="left", fontsize=10, color=INK)
            ax.tick_params(colors=MUTED, labelsize=8, length=0)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="x", color=FAINT, linewidth=0.8)
            for side in ax.spines.values():
                side.set_visible(False)
        low, high = axes[0, 0].get_xlim()
        axes[0, 0].set_xlim(low / 1.6, high * 1.6)  # room for the numbers
        for ax in axes[1]:
            ax.set_xlabel("position error (cm, logarithmic)", fontsize=9, color=MUTED)
        handles = [ax.plot([], [], "o", color=BLUE, markersize=8)[0],
                   ax.plot([], [], "o", color="white", markeredgecolor=BLUE, markeredgewidth=1.8, markersize=7)[0]]
        self.figure.legend(handles, ["median", "95% of views are under this"], loc="upper left", ncols=2, frameon=False,
                           fontsize=9, labelcolor=INK)
        self.canvas.draw_idle()
