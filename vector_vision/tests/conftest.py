import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# The package's modules import each other as top-level modules (e.g. `from lut_generator import ...`)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vector_vision"))
