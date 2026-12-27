# Pose-Estimation-LUT
[![Tests](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml/badge.svg)](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml)

This repository explores the idea of getting a pose estimation from an AprilTag using a lookup table that includes all possible positions of an FRC robot, instead of using the standard PnP solver. I want to prove the general idea is possible, then compare its accuracy and speed to the PnP solver.

## How it works
A robot on a flat field has only three unknowns: x, y and heading. So instead of solving for the pose while the robot is running, everything is calculated ahead of time:

1. Go over a grid of robot poses covering the whole field (5 cm and 1° by default).
2. For each pose and tag, calculate where the tag's four corners appear in the camera image. This runs on the GPU with [NVIDIA Warp](https://github.com/NVIDIA/warp).
3. Keep the poses from which the camera can see the tag, and store them with their corners.
4. On the robot, find the stored corners closest to the detected ones and read off the pose.

## Status
- [x] Table generation for any robot, camera and field
- [x] Reference lookup in Python, with optional gyro heading
- [ ] Interpolation between grid points
- [ ] Standard deviations for each pose
- [ ] Comparison with PnP

For the example config, the tables take 175 MB. In simulation, with 0.3 px of corner noise and 0.5° of gyro noise, the lookup's median position error is about 4 cm when searching within ±0.5° of the gyro heading, and 5 cm within ±2° (the default). The grid spacing is the main limit.

## Generating tables for your robot
1. Install the package. It needs Python 3.10 or newer. It works without a GPU, but an NVIDIA one makes generation much faster.
   ```
   pip install -e vector_vision
   ```
2. Copy [`configuration.yaml`](table_generator/config/configuration.yaml) and fill in your values:

   | Setting | What it is |
   |---|---|
   | `field` | A built-in map (`2026-rebuilt-welded` or `2026-rebuilt-andymark`), or the path to a WPILib field JSON |
   | `tag_size` | Edge length of the tags in meters |
   | `output_dir` | Where the tables go, relative to the config file |
   | `use_symmetry` | Store only one tag of each symmetric pair (optional, on by default) |
   | `grid` | Spacing of the poses. A finer grid is more accurate, but the tables grow quickly |
   | `cameras` | One entry per camera: name, calibration, resolution, range and mount |

   To get the camera's values:
   - `table_generator/config/camera_calibration.py` measures `fx`, `fy`, `cx` and `cy` with a chessboard.
   - `table_generator/camera_setup.py` shows the mount in 3D and prints the `mount:` line.
3. Generate the tables, then inspect one:
   ```
   vector-vision generate configuration.yaml
   vector-vision view configuration.yaml --tag 5
   ```
   `generate` shows check plots and asks before writing anything; `--yes` skips both. `view --coverage` shows a heatmap of where the tag can be seen from.

## Using the tables
Each camera gets a folder with one `tag_<id>.lut` file per tag.

```python
from vector_vision import LookupTable

table = LookupTable.load("table_generator/output/front")
result = table.lookup(tag_id, corners, heading=gyro_heading)
if result is not None:
    print(result.x, result.y, result.heading, result.error_px)
```

- **Corners** are eight pixel values, `x0, y0, ..., x3, y3`, in the order bottom-right, bottom-left, top-left, top-right as seen in the image. (0, 0) is the center of the top-left pixel.
- **Undistort the corners first**, for example with `cv2.undistortPoints(..., P=K)`. The tables assume a lens without distortion.
- **Poses** are in meters and radians in WPILib's field frame, for the center of the robot.
- **`heading`** is optional, but makes the result much more reliable.
- **`error_px`** is how far the match is from the detected corners. Reject high values, especially near the edges of the image.

For other languages, the files are flat and can be memory-mapped. Their layout is described in [`lut_format.py`](vector_vision/vector_vision/lut_format.py), and [`lookup.py`](vector_vision/vector_vision/lookup.py) shows how to search them.

**Field symmetry:** if the field looks the same after a 180° turn, only half of the tags are stored. The lookup handles the other half by itself, using the partner tag in each file's header.

## Tests
```
pip install -e "vector_vision[test]"
pytest vector_vision/tests
```
They also run on GitHub for every pull request and every push to `main`.
