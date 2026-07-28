"""Capture four stereo views from a stereo rig rigidly mounted on Webots Spot.

This is the calibration/measurement stage: Spot is placed at four known poses,
holds a standing posture, waits for fresh sensor frames, and records the exact
camera-to-world transform reported by Webots.  The later walking stage can
replace pose placement without changing the stereo reconstruction pipeline.
"""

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

MOTOR_NAMES = (
    "front left shoulder abduction motor",
    "front left shoulder rotation motor",
    "front left elbow motor",
    "front right shoulder abduction motor",
    "front right shoulder rotation motor",
    "front right elbow motor",
    "rear left shoulder abduction motor",
    "rear left shoulder rotation motor",
    "rear left elbow motor",
    "rear right shoulder abduction motor",
    "rear right shoulder rotation motor",
    "rear right elbow motor",
)
STAND_TARGETS = (-0.10, 0.0, 0.0, 0.10, 0.0, 0.0, -0.10, 0.0, 0.0, 0.10, 0.0, 0.0)

# Spot root pose: (name, translation xyz, yaw).  The mound centre is about
# (0.90, 0.05), while the forward payload offset is about 0.61 m.  These body
# poses are therefore back-calculated so CAMERA positions, not body centres,
# lie about 1 m from the mound.
VIEWS = (
    ("front", (-0.71, 0.00, 0.624), 0.0),
    ("right", (0.97, -1.56, 0.624), math.pi / 2.0),
    ("back", (2.51, 0.11, 0.624), math.pi),
    ("left", (0.84, 1.66, 0.624), -math.pi / 2.0),
)


def save_native_image(sensor, output_path, temp_dir):
    temp_path = temp_dir / output_path.name
    result = sensor.saveImage(str(temp_path), 100)
    if result != 0 or not temp_path.exists():
        raise RuntimeError(f"Webots failed to save {output_path.name}")
    shutil.copy2(temp_path, output_path)


def flatten_orientation(node):
    """Return Webots' 3x3 local-to-world rotation matrix as JSON numbers."""
    return [float(value) for value in node.getOrientation()]


def main():
    robot = Supervisor()
    experiment = json.loads(robot.getCustomData() or "{}")
    spot_node = robot.getSelf()
    translation_field = spot_node.getField("translation")
    rotation_field = spot_node.getField("rotation")

    motors = [robot.getDevice(name) for name in MOTOR_NAMES]
    for motor, target in zip(motors, STAND_TARGETS):
        motor.setPosition(target)
        motor.setVelocity(4.0)

    left_camera = robot.getDevice("left_camera")
    right_camera = robot.getDevice("right_camera")
    depth_sensor = robot.getDevice("ground_truth_depth")
    for sensor in (left_camera, right_camera, depth_sensor):
        sensor.enable(TIME_STEP)

    # A Supervisor node gives the actual camera pose after body motion.  This
    # includes robot yaw, body wobble and the fixed camera mounting transform.
    left_camera_node = robot.getFromDevice(left_camera._tag)
    if left_camera_node is None:
        raise RuntimeError("Cannot obtain the mounted left camera node")

    project_root = Path(__file__).resolve().parents[2]
    output_root = project_root / "output" / "multiview"
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.gettempdir()) / "webots_spot_stereo_capture"
    temp_dir.mkdir(parents=True, exist_ok=True)

    focal_px = IMAGE_WIDTH / (2.0 * math.tan(HORIZONTAL_FOV_RAD / 2.0))
    manifest = {
        "capture_platform": "Boston Dynamics Spot (Webots)",
        "pose_source": "Webots Supervisor exact camera transform",
        "views": [],
    }

    for index, (name, spot_position, yaw) in enumerate(VIEWS):
        translation_field.setSFVec3f(list(spot_position))
        rotation_field.setSFRotation([0.0, 0.0, 1.0, yaw])
        spot_node.resetPhysics()

        # Keep commanding the standing pose while physics settles, then allow
        # two more frames so the GPU camera image is current.
        for _ in range(12):
            for motor, target in zip(motors, STAND_TARGETS):
                motor.setPosition(target)
            if robot.step(TIME_STEP) == -1:
                return

        view_dir = output_root / f"view_{index:02d}_{name}"
        view_dir.mkdir(parents=True, exist_ok=True)
        save_native_image(left_camera, view_dir / "left.png", temp_dir)
        save_native_image(right_camera, view_dir / "right.png", temp_dir)
        save_native_image(depth_sensor, view_dir / "ground_truth_depth.png", temp_dir)

        temp_depth = temp_dir / "ground_truth_depth_m.bin"
        with temp_depth.open("wb") as file:
            array("f", depth_sensor.getRangeImage()).tofile(file)
        shutil.copy2(temp_depth, view_dir / "ground_truth_depth_m.bin")

        parameters = {
            "name": name,
            "view_index": index,
            "baseline_m": BASELINE_M,
            "image_width_px": IMAGE_WIDTH,
            "image_height_px": IMAGE_HEIGHT,
            "horizontal_fov_rad": HORIZONTAL_FOV_RAD,
            "focal_length_px": focal_px,
            "camera_position_world_m": [
                float(value) for value in left_camera_node.getPosition()
            ],
            "camera_rotation_world_from_local": flatten_orientation(left_camera_node),
            "spot_position_command_m": list(spot_position),
            "spot_yaw_command_rad": yaw,
        }
        with (view_dir / "parameters.json").open("w", encoding="utf-8") as file:
            json.dump(parameters, file, ensure_ascii=False, indent=2)
        manifest["views"].append(parameters)
        print(
            f"Spot captured {name}: camera={parameters['camera_position_world_m']}, "
            f"yaw command={yaw:.3f}"
        )
        if index == 0:
            # Export the Webots 3D viewport as the project's reproducible hero
            # image. This is separate from the left/right sensor images.
            hero_path = project_root / "output" / "spot_project_hero.png"
            robot.exportImage(str(hero_path), 100)
            print("Saved project hero:", hero_path)

    manifest["object_name"] = experiment.get("object_name", "soil_pile")
    manifest["true_volume_m3"] = experiment.get("true_volume_m3", 0.0)
    if "height_grid" in experiment:
        manifest["height_grid"] = experiment["height_grid"]
    with (output_root / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    print("SPOT STEREO CAPTURE COMPLETE:", output_root)
    print("Next: run multiview_fusion.py, then irregular_volume.py in PyCharm.")
    while robot.step(TIME_STEP) != -1:
        pass


if __name__ == "__main__":
    main()
