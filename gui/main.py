"""Starts the GUI: `python gui/main.py [robot.yaml]`."""
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "table_generator" / "config" / "configuration.yaml"


def main():
    try:
        import vector_vision  # noqa: F401
    except ImportError as error:
        sys.exit(f"The vector_vision package can't be loaded ({error}).\n"
                 f"Install it with:  pip install -e vector_vision")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
    from lut_gui.app import App
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else EXAMPLE
    App(path if path.is_file() or len(sys.argv) > 1 else None).mainloop()


if __name__ == "__main__":
    main()
