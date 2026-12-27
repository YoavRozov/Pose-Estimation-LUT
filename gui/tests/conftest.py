import copy
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT / "vector_vision", ROOT / "gui"):
    sys.path.insert(0, str(folder))
# the GUI starts the package as a separate process
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "vector_vision"), os.environ.get("PYTHONPATH", "")])

from lut_gui.settings import new_settings  # noqa: E402


@pytest.fixture
def settings():
    s = copy.deepcopy(new_settings())
    s["output_dir"] = "tables"
    s["grid"] = {"xy_resolution": 0.5, "theta_resolution_deg": 10.0}
    s["cameras"][0].update(fx=1027.0, fy=1019.6, cx=647.3, cy=314.9)
    s["cameras"][0]["mount"].update(x=0.25, z=0.3, pitch=-26.8)
    return s
