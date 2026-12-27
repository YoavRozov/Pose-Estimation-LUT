import os
import queue
import subprocess
import sys
import threading


class PackageProcess:
    """
    Runs `python -m vector_vision ...` in the background and reports back in the window's thread:
    on_line(text) for every line it prints, then on_done(exit_code).
    """

    def __init__(self, widget, arguments: list, on_line, on_done):
        self.widget, self.on_line, self.on_done = widget, on_line, on_done
        self.lines = queue.Queue()
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "vector_vision", *arguments],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", env=os.environ | {"PYTHONUTF8": "1"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()
        self._poll()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)

    def _poll(self):
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                self.job = self.widget.after(50, self._poll)
                return
            if line is None:
                self.on_done(self.process.wait())
                return
            self.on_line(line)

    def stop(self):
        self.process.terminate()

    def abandon(self):
        """Stops without reporting back, for when the window closes."""
        self.widget.after_cancel(self.job)
        self.process.terminate()
        self.process.wait()
