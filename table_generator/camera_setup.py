#!/usr/bin/env python3
"""
FRC Camera Mount Visualizer
============================
Place a camera on your robot chassis in 3D and read off its mounting
offset + orientation as a quaternion, ready to feed into your pose
estimation pipeline (e.g. as the camera-to-robot transform).

COORDINATE / QUATERNION CONVENTION (matches WPILib's robot frame)
-------------------------------------------------------------------
    +X = forward (front bumper direction)
    +Y = left
    +Z = up
    Right-handed system. Origin = robot center (e.g. center of drivebase,
    projected onto the floor).

    Identity quaternion (x=0, y=0, z=0, w=1) -> camera's optical forward
    axis is aligned with robot +X (camera looks straight forward, level,
    no tilt). This matches what you asked for.

Sliders use yaw / pitch / roll in degrees because that's how you'll
actually think about mounting a camera. Verified rotation directions
(right-hand rule about the camera's own forward axis after each
preceding rotation, applied yaw -> pitch -> roll):
    +yaw   : turns the camera's forward direction to the LEFT
    +pitch : tilts the camera DOWN (toward the floor)
    +roll  : rolls the camera to the RIGHT (clockwise, looking forward)
Negative values do the opposite. If a sign feels backwards once you're
holding the real camera, just flip that slider's sign - the math is
self-consistent either way.

USAGE
-----
Interactive (opens a window with sliders):
    python camera_mount_visualizer.py

Headless / scriptable (prints quaternion, saves a PNG, no GUI needed):
    python camera_mount_visualizer.py --no-gui \
        --x 0.30 --y -0.10 --z 0.25 --yaw 0 --pitch -15 --roll 0 \
        --save mount.png

Dependencies: numpy, matplotlib  (pip install numpy matplotlib)
"""

import argparse
import sys

import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D projection)


# ---------------------------------------------------------------------------
# Quaternion / rotation math
# ---------------------------------------------------------------------------

def euler_to_quat(yaw_deg, pitch_deg, roll_deg):
    """
    Intrinsic yaw(Z) -> pitch(Y) -> roll(X) Euler angles, in degrees,
    to a quaternion (x, y, z, w).

    yaw=pitch=roll=0 -> (0, 0, 0, 1), camera forward == robot +X.
    """
    yaw = np.radians(yaw_deg) / 2.0
    pitch = np.radians(pitch_deg) / 2.0
    roll = np.radians(roll_deg) / 2.0

    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return np.array([qx, qy, qz, qw])


def quat_to_rotmat(q):
    """Quaternion (x, y, z, w) -> 3x3 rotation matrix. Normalizes first."""
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------------------
# Robot / camera geometry
# ---------------------------------------------------------------------------

def robot_box_edges(length, width, height):
    """
    12 edges of the robot chassis box, centered at the origin in X/Y,
    sitting on the floor (z in [0, height]). +X forward, +Y left.
    """
    hl, hw = length / 2.0, width / 2.0
    xs = [hl, -hl]
    ys = [hw, -hw]
    zs = [0.0, height]
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    # corners index: x{0,1} y{0,1} z{0,1} -> idx = 4*xi + 2*yi + zi
    def c(xi, yi, zi):
        return corners[4 * xi + 2 * yi + zi]

    edges = []
    for xi in range(2):
        for yi in range(2):
            edges.append((c(xi, yi, 0), c(xi, yi, 1)))   # vertical edges
    for xi in range(2):
        for zi in range(2):
            edges.append((c(xi, 0, zi), c(xi, 1, zi)))   # y-direction edges
    for yi in range(2):
        for zi in range(2):
            edges.append((c(0, yi, zi), c(1, yi, zi)))   # x-direction edges
    return edges


def camera_frustum_points(rotmat, fov_deg=60.0, depth=0.15):
    """
    Small pyramid (apex at origin, opening along local +X) representing
    the camera frustum, already rotated into robot-frame directions.
    Returns apex + 4 base corners (all relative to the camera position).
    """
    half = np.radians(fov_deg / 2.0)
    h = depth * np.tan(half)
    local_apex = np.array([0.0, 0.0, 0.0])
    local_base = np.array([
        [depth,  h,  h],
        [depth, -h,  h],
        [depth, -h, -h],
        [depth,  h, -h],
    ])
    apex = rotmat @ local_apex
    base = (rotmat @ local_base.T).T
    return apex, base


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def draw_scene(ax, cam_pos, quat, robot_dims, fov_deg=60.0):
    ax.cla()
    length, width, height = robot_dims

    # Robot chassis box
    for p1, p2 in robot_box_edges(length, width, height):
        ax.plot(*zip(p1, p2), color="0.4", linewidth=1.2)

    # Robot frame axes (at robot origin), for reference
    axis_len = max(length, width) * 0.4
    ax.quiver(0, 0, 0, axis_len, 0, 0, color="red", linewidth=2, arrow_length_ratio=0.15)
    ax.quiver(0, 0, 0, 0, axis_len, 0, color="green", linewidth=2, arrow_length_ratio=0.15)
    ax.quiver(0, 0, 0, 0, 0, axis_len, color="blue", linewidth=2, arrow_length_ratio=0.15)
    ax.text(axis_len * 1.1, 0, 0, "+X fwd", color="red")
    ax.text(0, axis_len * 1.1, 0, "+Y left", color="green")
    ax.text(0, 0, axis_len * 1.1, "+Z up", color="blue")

    # Camera position + orientation
    rotmat = quat_to_rotmat(quat)
    cam_fwd = rotmat @ np.array([1.0, 0.0, 0.0])
    cam_up = rotmat @ np.array([0.0, 0.0, 1.0])

    cx, cy, cz = cam_pos
    cam_axis_len = axis_len * 0.7
    ax.quiver(cx, cy, cz, *(cam_fwd * cam_axis_len), color="magenta", linewidth=2.5, arrow_length_ratio=0.25)
    ax.quiver(cx, cy, cz, *(cam_up * cam_axis_len * 0.6), color="cyan", linewidth=1.5, arrow_length_ratio=0.3)

    # Frustum wireframe
    apex, base = camera_frustum_points(rotmat, fov_deg=fov_deg, depth=axis_len * 0.5)
    apex_world = apex + cam_pos
    base_world = base + cam_pos
    for i in range(4):
        ax.plot(*zip(apex_world, base_world[i]), color="magenta", linewidth=1)
    for i in range(4):
        ax.plot(*zip(base_world[i], base_world[(i + 1) % 4]), color="magenta", linewidth=1)

    ax.scatter(*cam_pos, color="black", s=30)

    span = max(length, width) * 0.9
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_zlim(0, max(height * 2, span))
    ax.set_xlabel("X (forward) [m]")
    ax.set_ylabel("Y (left) [m]")
    ax.set_zlabel("Z (up) [m]")
    ax.set_box_aspect((1, 1, 0.6))


def format_quat_text(quat, cam_pos, angles):
    x, y, z, w = quat
    yaw, pitch, roll = angles
    return (
        f"mount: {{x: {cam_pos[0]:.3f}, y: {cam_pos[1]:.3f}, z: {cam_pos[2]:.3f}, "
        f"yaw: {yaw:.2f}, pitch: {pitch:.2f}, roll: {roll:.2f}}}\n"
        f"Quaternion (x,y,z,w): x={x:+.4f}  y={y:+.4f}  z={z:+.4f}  w={w:+.4f}\n"
        # f"WPILib Quaternion(w, x, y, z) ctor order:\n"
        # f"    new Quaternion({w:+.4f}, {x:+.4f}, {y:+.4f}, {z:+.4f})"
    )


# ---------------------------------------------------------------------------
# Interactive (slider) mode
# ---------------------------------------------------------------------------

def run_interactive(robot_dims, fov_deg):
    from matplotlib.widgets import Slider, Button

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(left=0.08, right=0.95, bottom=0.40, top=0.95)

    length, width, height = robot_dims
    half_span = max(length, width) / 2.0

    slider_axes = {}
    labels_ranges = [
        ("x",     -half_span, half_span, 0.0),
        ("y",     -half_span, half_span, 0.0),
        ("z",     0.0,        height * 1.5 if height > 0 else 0.6, height / 2.0),
        ("yaw",   -180.0, 180.0, 0.0),
        ("pitch", -180.0, 180.0, 0.0),
        ("roll",  -180.0, 180.0, 0.0),
    ]
    sliders = {}
    base_y = 0.30
    step_y = 0.04
    for i, (name, lo, hi, init) in enumerate(labels_ranges):
        ax_s = plt.axes([0.15, base_y - i * step_y, 0.65, 0.02])
        sliders[name] = Slider(ax_s, name, lo, hi, valinit=init)

    text_ax = fig.add_axes([0.15, 0.02, 0.7, 0.05])
    text_ax.axis("off")
    readout = text_ax.text(0, 0.5, "", fontsize=10, family="monospace", va="center")

    print_button_ax = plt.axes([0.85, 0.02, 0.10, 0.05])
    print_button = Button(print_button_ax, "Print")

    state = {}

    def update(_event=None):
        cam_pos = np.array([sliders["x"].val, sliders["y"].val, sliders["z"].val])
        quat = euler_to_quat(sliders["yaw"].val, sliders["pitch"].val, sliders["roll"].val)
        state["cam_pos"] = cam_pos
        state["quat"] = quat
        state["angles"] = [sliders[k].val for k in ("yaw", "pitch", "roll")]
        draw_scene(ax, cam_pos, quat, robot_dims, fov_deg=fov_deg)
        readout.set_text(format_quat_text(quat, cam_pos, state["angles"]))
        fig.canvas.draw_idle()

    def on_print(_event):
        print("\n--- Camera mount (printed) ---")
        print(format_quat_text(state["quat"], state["cam_pos"], state["angles"]))
        print("-------------------------------\n")

    for s in sliders.values():
        s.on_changed(update)
    print_button.on_clicked(on_print)

    update()
    plt.show()


# ---------------------------------------------------------------------------
# Headless / CLI mode
# ---------------------------------------------------------------------------

def run_headless(args, robot_dims):
    matplotlib.use("Agg")
    cam_pos = np.array([args.x, args.y, args.z])
    quat = euler_to_quat(args.yaw, args.pitch, args.roll)

    print(format_quat_text(quat, cam_pos, (args.yaw, args.pitch, args.roll)))

    if args.save:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        draw_scene(ax, cam_pos, quat, robot_dims, fov_deg=args.fov)
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {args.save}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-gui", action="store_true", help="Run headless: print quaternion (and optionally save a PNG) instead of opening sliders.")
    p.add_argument("--x", type=float, default=0.0, help="Camera offset along robot +X (forward), meters.")
    p.add_argument("--y", type=float, default=0.0, help="Camera offset along robot +Y (left), meters.")
    p.add_argument("--z", type=float, default=0.3, help="Camera offset along robot +Z (up), meters.")
    p.add_argument("--yaw", type=float, default=0.0, help="Yaw in degrees (+ = turn left).")
    p.add_argument("--pitch", type=float, default=0.0, help="Pitch in degrees (+ = tilt down).")
    p.add_argument("--roll", type=float, default=0.0, help="Roll in degrees (+ = roll right).")
    p.add_argument("--save", type=str, default=None, help="Path to save a static PNG (headless mode).")
    p.add_argument("--fov", type=float, default=60.0, help="Frustum FOV (degrees) for the drawn cone, cosmetic only.")
    p.add_argument("--length", type=float, default=0.85, help="Robot chassis length (X), meters.")
    p.add_argument("--width", type=float, default=0.85, help="Robot chassis width (Y), meters.")
    p.add_argument("--height", type=float, default=0.25, help="Robot chassis height (Z), meters, for the drawn box only.")
    return p.parse_args()


def main():
    args = parse_args()
    robot_dims = (args.length, args.width, args.height)

    if args.no_gui:
        run_headless(args, robot_dims)
    else:
        try:
            run_interactive(robot_dims, args.fov)
        except Exception as exc:
            print(f"Could not open interactive window ({exc}).", file=sys.stderr)
            print("Falling back to headless mode with default/CLI values:\n", file=sys.stderr)
            run_headless(args, robot_dims)


if __name__ == "__main__":
    main()