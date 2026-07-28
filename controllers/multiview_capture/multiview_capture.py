"""Capture four synchronized stereo views with exact Webots camera poses."""

import json
import math
import shutil
import tempfile
from array import array
from pathlib import Path

from controller import Supervisor


TIME_STEP = 32
BASELINE_M = 0.10
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
HORIZONTAL_FOV_RAD = 1.0472
CAMERA_PITCH_RAD = 0.43

# rig translation (x, y, z), yaw around world Z
VIEWS = (
    ("front", (0.0, 0.0, 0.55), 0.0),
    ("right", (1.0, -1.0, 0.55), math.pi / 2.0),
    ("back", (2.0, 0.0, 0.55), math.pi),
    ("left", (1.0, 1.0, 0.55), -math.pi / 2.0),
)


def camera_world_position(rig_position, yaw):
    # The left camera is +0.05 m along the rig's local Y axis.
    return [
        rig_position[0] - 0.05 * math.sin(yaw),
        rig_position[1] + 0.05 * math.cos(yaw),
        rig_position[2],
    ]


def save_native_image(sensor, output_path, temp_dir):
    temp_path = temp_dir / output_path.name
    result = sensor.saveImage(str(temp_path), 100)
    if result != 0 or not temp_path.exists():
        raise RuntimeError(f"Webots failed to save {output_path.name}")
    shutil.copy2(temp_path, output_path)


def main():
    robot = Supervisor()
    try:
        experiment = json.loads(robot.getCustomData() or "{}")
    except json.JSONDecodeError:
        experiment = {}
    self_node = robot.getSelf()
    translation_field = self_node.getField("translation")
    rotation_field = self_node.getField("rotation")

    left_camera = robot.getDevice("left_camera")
    right_camera = robot.getDevice("right_camera")
    depth_sensor = robot.getDevice("ground_truth_depth")
    for sensor in (left_camera, right_camera, depth_sensor):
        sensor.enable(TIME_STEP)

    project_root = Path(__file__).resolve().parents[2]
    output_root = project_root / "output" / "multiview"
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.gettempdir()) / "webots_multiview_capture"
    temp_dir.mkdir(parents=True, exist_ok=True)

    focal_px = IMAGE_WIDTH / (2.0 * math.tan(HORIZONTAL_FOV_RAD / 2.0))
    manifest = {"views": []}

    for index, (name, rig_position, yaw) in enumerate(VIEWS):
        translation_field.setSFVec3f(list(rig_position))
        rotation_field.setSFRotation([0.0, 0.0, 1.0, yaw])

        # Wait for pose update and fresh GPU sensor frames.
        for _ in range(6):
            if robot.step(TIME_STEP) == -1:
                return

        view_dir = output_root / f"view_{index:02d}_{name}"
        view_dir.mkdir(parents=True, exist_ok=True)
        save_native_image(left_camera, view_dir / "left.png", temp_dir)
        save_native_image(right_camera, view_dir / "right.png", temp_dir)
        save_native_image(
            depth_sensor, view_dir / "ground_truth_depth.png", temp_dir
        )

        depth_values = depth_sensor.getRangeImage()
        temp_depth = temp_dir / "ground_truth_depth_m.bin"
        with temp_depth.open("wb") as file:
            array("f", depth_values).tofile(file)
        shutil.copy2(temp_depth, view_dir / "ground_truth_depth_m.bin")

        parameters = {
            "name": name,
            "view_index": index,
            "baseline_m": BASELINE_M,
            "image_width_px": IMAGE_WIDTH,
            "image_height_px": IMAGE_HEIGHT,
            "horizontal_fov_rad": HORIZONTAL_FOV_RAD,
            "focal_length_px": focal_px,
            "camera_position_world_m": camera_world_position(rig_position, yaw),
            "camera_pitch_rad": CAMERA_PITCH_RAD,
            "camera_yaw_rad": yaw,
        }
        with (view_dir / "parameters.json").open("w", encoding="utf-8") as file:
            json.dump(parameters, file, ensure_ascii=False, indent=2)
        manifest["views"].append(parameters)
        print(
            f"Captured {name}: 307200 metric depths, "
            f"pose={parameters['camera_position_world_m']}, yaw={yaw:.3f}"
        )

    manifest["object_name"] = experiment.get("object_name", "box")
    manifest["true_box_size_m"] = experiment.get(
        "true_box_size_m", [0.4, 0.3, 0.2]
    )
    manifest["true_volume_m3"] = experiment.get("true_volume_m3", 0.024)
    with (output_root / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    print("MULTIVIEW CAPTURE COMPLETE:", output_root)

    while robot.step(TIME_STEP) != -1:
        pass


if __name__ == "__main__":
    main()
