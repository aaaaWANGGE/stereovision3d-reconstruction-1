"""Capture synchronized stereo images and Webots ground-truth depth."""

import json
import math
import shutil
import tempfile
from array import array
from pathlib import Path

from controller import Robot


TIME_STEP = 32
BASELINE_M = 0.10
BOX_SIZE_M = (0.40, 0.30, 0.20)
IMAGE_WIDTH = 640
HORIZONTAL_FOV_RAD = 1.0472


def main():
    robot = Robot()

    left_camera = robot.getDevice("left_camera")
    right_camera = robot.getDevice("right_camera")
    depth_sensor = robot.getDevice("ground_truth_depth")

    left_camera.enable(TIME_STEP)
    right_camera.enable(TIME_STEP)
    depth_sensor.enable(TIME_STEP)

    # Allow the rendering sensors to produce a complete first frame.
    for _ in range(5):
        if robot.step(TIME_STEP) == -1:
            return

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Webots' native image writer can fail when the destination path contains
    # non-ASCII characters. Save to the system temp folder first, then move the
    # files with Python, which supports Unicode paths on Windows.
    temp_dir = Path(tempfile.gettempdir()) / "webots_stereo_volume"
    temp_dir.mkdir(parents=True, exist_ok=True)

    image_jobs = (
        (left_camera, "left.png"),
        (right_camera, "right.png"),
        (depth_sensor, "ground_truth_depth.png"),
    )
    for sensor, filename in image_jobs:
        temp_path = temp_dir / filename
        result = sensor.saveImage(str(temp_path), 100)
        if result != 0 or not temp_path.exists():
            print(f"ERROR: failed to save {filename}, Webots result={result}")
            continue
        shutil.copy2(temp_path, output_dir / filename)
        print(f"Saved: {output_dir / filename}")

    # Save the actual metric depth buffer. PNG is only an 8-bit visualization;
    # this binary file contains width * height float32 values in metres.
    depth_values = depth_sensor.getRangeImage()
    temp_depth_path = temp_dir / "ground_truth_depth_m.bin"
    with temp_depth_path.open("wb") as file:
        array("f", depth_values).tofile(file)
    shutil.copy2(temp_depth_path, output_dir / "ground_truth_depth_m.bin")
    print(f"Saved: {output_dir / 'ground_truth_depth_m.bin'}")
    print(
        "Metric depth values:",
        len(depth_values),
        "file bytes:",
        temp_depth_path.stat().st_size,
    )

    focal_length_px = IMAGE_WIDTH / (2.0 * math.tan(HORIZONTAL_FOV_RAD / 2.0))
    parameters = {
        "baseline_m": BASELINE_M,
        "box_size_m": BOX_SIZE_M,
        "true_volume_m3": BOX_SIZE_M[0] * BOX_SIZE_M[1] * BOX_SIZE_M[2],
        "image_width_px": IMAGE_WIDTH,
        "image_height_px": 480,
        "horizontal_fov_rad": HORIZONTAL_FOV_RAD,
        "focal_length_px": focal_length_px,
        "camera_position_world_m": [0.0, 0.05, 0.55],
        "camera_pitch_rad": 0.43,
        "ground_truth_depth_dtype": "float32",
    }

    with (output_dir / "scene_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(parameters, file, ensure_ascii=False, indent=2)

    print("Stereo images saved to:", output_dir)
    print("True box volume: 0.024 m^3 = 24 L")

    # Keep the simulation alive so the user can inspect the scene.
    while robot.step(TIME_STEP) != -1:
        pass


if __name__ == "__main__":
    main()
