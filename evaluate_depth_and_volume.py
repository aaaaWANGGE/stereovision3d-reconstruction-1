"""Evaluate SGBM depth, generate a colored point cloud, and estimate box volume."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"


def read_image_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def camera_points_to_world(points_camera, position, pitch):
    """Convert OpenCV camera coordinates (right, down, forward) to Webots world."""
    x_right = points_camera[:, 0]
    y_down = points_camera[:, 1]
    z_forward = points_camera[:, 2]
    c = math.cos(pitch)
    s = math.sin(pitch)

    # Webots camera looks along local +X. Image-right is local -Y and
    # image-down is local -Z. The sensor is pitched down around +Y.
    world = np.empty_like(points_camera)
    world[:, 0] = c * z_forward - s * y_down + position[0]
    world[:, 1] = -x_right + position[1]
    world[:, 2] = -s * z_forward - c * y_down + position[2]
    return world


def write_ascii_ply(path, points, colors):
    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        file.write("end_header\n")
        for point, color in zip(points, colors):
            file.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def main():
    with (OUTPUT / "scene_parameters.json").open(encoding="utf-8") as file:
        parameters = json.load(file)

    width = int(parameters["image_width_px"])
    height = int(parameters["image_height_px"])
    fx = float(parameters["focal_length_px"])
    fy = fx
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    estimated = np.load(OUTPUT / "depth_sgbm_m.npy").astype(np.float32)
    truth_path = OUTPUT / "ground_truth_depth_m.bin"
    truth_flat = np.fromfile(truth_path, dtype=np.float32)
    expected_values = height * width
    if truth_flat.size != expected_values:
        raise ValueError(
            "Invalid metric depth file: "
            f"found {truth_flat.size} float32 values, expected {expected_values}. "
            "Reopen the latest Webots world, run it, and confirm the console "
            "prints 'Metric depth values: 307200 file bytes: 1228800'."
        )
    truth = truth_flat.reshape(height, width)
    left_bgr = read_image_unicode(OUTPUT / "left.png")

    # Evaluate only finite, physically valid pixels. Depth discontinuities are
    # reported separately because stereo occlusion makes boundaries ambiguous.
    overlap = (
        np.isfinite(estimated)
        & np.isfinite(truth)
        & (estimated > 0.05)
        & (truth > 0.05)
        & (truth < 10.0)
    )
    error = estimated[overlap] - truth[overlap]
    absolute_error = np.abs(error)
    mae = float(np.mean(absolute_error))
    rmse = float(np.sqrt(np.mean(error**2)))
    median_ae = float(np.median(absolute_error))
    relative_error = float(np.mean(absolute_error / truth[overlap]) * 100.0)

    # Back-project valid SGBM depth into the left-camera coordinate system.
    rows, cols = np.indices((height, width))
    z = estimated
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    cloud_valid = overlap & (z < 3.0)
    camera_points = np.column_stack(
        (x[cloud_valid], y[cloud_valid], z[cloud_valid])
    ).astype(np.float32)
    world_points = camera_points_to_world(
        camera_points,
        np.asarray(parameters["camera_position_world_m"], dtype=np.float32),
        float(parameters["camera_pitch_rad"]),
    )
    colors_rgb = left_bgr[:, :, ::-1][cloud_valid]

    # Keep the measurement workspace and remove the ground plane. This is a
    # gravity-aligned equivalent of plane segmentation for the known Webots scene.
    workspace = (
        (world_points[:, 0] > 0.65)
        & (world_points[:, 0] < 1.35)
        & (np.abs(world_points[:, 1]) < 0.35)
        & (world_points[:, 2] > 0.015)
        & (world_points[:, 2] < 0.45)
    )
    box_points = world_points[workspace]
    box_colors = colors_rgb[workspace]
    if len(box_points) < 100:
        raise RuntimeError("Too few box points; check depth and scene alignment")

    # Robust percentiles suppress isolated SGBM outliers. Because the box rests
    # on the known ground plane z=0, height is measured from ground to its top.
    x_low, x_high = np.percentile(box_points[:, 0], [2, 98])
    y_low, y_high = np.percentile(box_points[:, 1], [2, 98])
    top_z = float(np.percentile(box_points[:, 2], 98))
    dimensions = np.array([x_high - x_low, y_high - y_low, top_z])
    estimated_volume = float(np.prod(dimensions))
    true_volume = float(parameters["true_volume_m3"])
    volume_error = abs(estimated_volume - true_volume) / true_volume * 100.0

    # Downsample only for a compact, easily opened PLY file.
    step = max(1, len(box_points) // 50000)
    ply_path = OUTPUT / "box_point_cloud.ply"
    write_ascii_ply(ply_path, box_points[::step], box_colors[::step])

    report = {
        "depth_evaluation": {
            "evaluated_pixels": int(overlap.sum()),
            "mae_m": mae,
            "rmse_m": rmse,
            "median_absolute_error_m": median_ae,
            "mean_relative_error_percent": relative_error,
        },
        "volume_estimation": {
            "estimated_dimensions_m": dimensions.tolist(),
            "estimated_volume_m3": estimated_volume,
            "estimated_volume_liters": estimated_volume * 1000.0,
            "true_volume_m3": true_volume,
            "true_volume_liters": true_volume * 1000.0,
            "absolute_relative_error_percent": volume_error,
            "box_point_count": int(len(box_points)),
        },
    }
    report_path = OUTPUT / "depth_volume_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("=== Depth accuracy ===")
    print(f"Evaluated pixels: {overlap.sum()}")
    print(f"MAE: {mae * 1000:.2f} mm")
    print(f"RMSE: {rmse * 1000:.2f} mm")
    print(f"Median absolute error: {median_ae * 1000:.2f} mm")
    print(f"Mean relative error: {relative_error:.2f}%")
    print("=== Box volume ===")
    print(
        "Estimated dimensions:",
        " x ".join(f"{value:.3f} m" for value in dimensions),
    )
    print(f"Estimated volume: {estimated_volume * 1000:.2f} L")
    print(f"True volume: {true_volume * 1000:.2f} L")
    print(f"Volume relative error: {volume_error:.2f}%")
    print("Saved:", ply_path)
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
