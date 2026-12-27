# Pose-Estimation-LUT
[![Tests](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml/badge.svg)](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml)

This repository explores the idea of getting a pose estimation from an apriltag using a look up table that includes all possible positions of an FRC robot, instead of using the standard PnP solver. I want to prove the general idea is possible then compare it's accuracy and speed to the PnP solver.

## Generating tables for your robot
1. Install the package (needs Python 3.10+; an NVIDIA GPU makes generation much faster):
   ```
   pip install -e vector_vision
   ```
2. Copy `table_generator/config/configuration.yaml` and fill in your field, grid and cameras.
   `table_generator/camera_setup.py` shows the camera mount in 3D and prints the `mount:` line for the config.
3. Generate the tables, then inspect one:
   ```
   vector-vision generate configuration.yaml
   vector-vision view configuration.yaml --tag 5
   ```
   `generate` shows check plots and asks before writing anything; `--yes` skips both.

Each camera gets a folder with one `tag_<id>.lut` file per tag. The files can be memory-mapped; the layout is described in `vector_vision/vector_vision/lut_format.py`, and `lookup.py` is a reference lookup.

**A new season's field:** set `field:` to the path of its WPILib JSON map. If the field looks the same after a 180 degree turn, only half of the tags are stored, and the rest are looked up through their partner.

## Tests
```
pip install -e "vector_vision[test]"
pytest vector_vision/tests
```
