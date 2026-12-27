# Pose-Estimation-LUT
[![Tests](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml/badge.svg)](https://github.com/YoavRozov/Pose-Estimation-LUT/actions/workflows/tests.yml)

This repository explores the idea of getting a pose estimation from an AprilTag using a lookup table that includes all possible positions of an FRC robot, instead of using the standard PnP solver. I want to prove the general idea is possible, then compare its accuracy and speed to the PnP solver.

## How it works
A robot on a flat field has only three unknowns: x, y and heading. So instead of solving for the pose while the robot is running, everything is calculated ahead of time:

1. Go over a grid of robot poses covering the whole field (5 cm and 1° by default).
2. For each pose and tag, calculate where the tag's four corners appear in the camera image. This runs on the GPU with [NVIDIA Warp](https://github.com/NVIDIA/warp).
3. Keep the poses from which the camera can see the tag, and store them with their corners.
4. On the robot, find the stored corners closest to the detected ones, then fit the pose between the grid points around them.

## Status
- [x] Table generation for any robot, camera and field
- [x] Reference lookup in Python, with optional gyro heading
- [x] Interpolation between grid points
- [x] Standard deviations for each pose
- [x] Comparison with PnP in simulation
- [ ] Comparison with PnP on a real robot

## Lookup table or PnP?
Position errors on 1000 simulated views of the example config (175 MB of tables), with 0.3 px of corner noise, 0.5° of gyro noise and a robot that tilts by 0.5° (standard deviations):

| Method | With gyro: median | 95% under | Without gyro: median | 95% under |
|---|---|---|---|---|
| Lookup, nearest entry | 13.2 cm | 61 cm | 22.6 cm | 128 cm |
| **Lookup, fitted** | **2.3 cm** | **10 cm** | **3.2 cm** | **31 cm** |
| PnP | 3.4 cm | 30 cm | 3.5 cm | 256 cm |
| PnP with the gyro's heading | 3.1 cm | 11 cm | – | – |
| PnP on a flat floor | 2.3 cm | 10 cm | 3.1 cm | 28 cm |

- **The idea works:** the fitted lookup is more accurate than plain PnP, above all in the worst cases.
- **The table isn't what makes it better.** The gain comes from knowing that the robot is on the floor and how the camera is mounted. PnP refined with the same knowledge ("on a flat floor") is just as accurate, and needs no tables.
- **Tilt matters.** The tags are only a little higher than the camera, so trusting the flat floor completely gives errors of about 20 cm when the robot leans by 1°. The fits therefore allow for some tilt.
- **Speed is still open.** In Python the fitted lookup takes about 3 ms and flat-floor PnP about 1 ms, but plain PnP runs in OpenCV's C++, so these times don't show how C++ versions would compare.

Run it for your own robot with `vector-vision compare configuration.yaml`.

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

### With a window instead
`gui/` has a graphical version of the steps above. It uses the installed package and isn't part of it.
```
python gui/main.py
```
1. **Setup:** fill in the field, grid and cameras. Mistakes are shown while you type.
2. **Generate:** shows which tables are missing or outdated, and generates them.
3. **Explore:** shows where on the field each tag can be seen from. Click to place the robot, and see the camera's view and how accurate simulated lookups are from there.

Three more tabs are for trying things out:
- **Photo:** finds the tags in a photo from the robot's camera and shows the pose from each. For a real photo, also choose the `camera_calibration.npz` file that `camera_calibration.py` writes, so that the lens distortion is removed. Without a photo, try a simulated one.
- **Compare with PnP:** runs `vector-vision compare` and charts the results.
- **Camera placement:** shows how much of the field two mounts cover, side by side, without generating tables.

It needs tkinter, which comes with Python on Windows and macOS (on Ubuntu: `sudo apt install python3-tk`). Saving from the window rewrites the YAML file, so comments you added yourself are lost.

## Using the tables
Each camera gets a folder with one `tag_<id>.lut` file per tag.

```python
from vector_vision import LookupTable

table = LookupTable.load("table_generator/output/front")
result = table.lookup(tag_id, corners, heading=gyro_heading)
if result is not None:
    print(result.x, result.y, result.heading)
    print(result.x_std, result.y_std, result.heading_std, result.error_px)
```

- **Corners** are eight pixel values, `x0, y0, ..., x3, y3`, in the order bottom-right, bottom-left, top-left, top-right as seen in the image. (0, 0) is the center of the top-left pixel.
- **Undistort the corners first**, for example with `cv2.undistortPoints(..., P=K)`. The tables assume a lens without distortion.
- **Poses** are in meters and radians in WPILib's field frame, for the center of the robot.
- **`heading`** is optional, but makes the result much more reliable.
- **Standard deviations** come from the fit. They depend on how noisy you say the inputs are: `corner_std`, `heading_std` and `tilt_std`. They are infinite in the rare case that no fit is possible.
- **`tilt_std`** covers the robot leaning and errors in the camera's mount angles. If you're not sure how exact your mount is, set it higher.
- **`error_px`** is how far the match is from the detected corners, leaving out what robot tilt explains. Reject high values, especially near the edges of the image.

For other languages, the files are flat and can be memory-mapped. Their layout is described in [`lut_format.py`](vector_vision/vector_vision/lut_format.py), and [`lookup.py`](vector_vision/vector_vision/lookup.py) shows how to search them.

**Field symmetry:** if the field looks the same after a 180° turn, only half of the tags are stored. The lookup handles the other half by itself, using the partner tag in each file's header.

## Tests
```
pip install -e "vector_vision[test]"
pytest vector_vision/tests
pytest gui/tests
```
They also run on GitHub for every pull request and every push to `main`.
