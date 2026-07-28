"""Adaptive next-best-view acquisition for the Spot stereo payload.

The controller uses the metric RangeFinder for online NBV decisions.  The
saved stereo pairs remain the measurement input, so the experiment can later
replace the online depth with SGBM without changing the planner interface.
"""

import csv
import json
import math
import shutil
import tempfile
from array import array
from pathlib import Path

from controller import Supervisor


TIME_STEP = 32
WIDTH, HEIGHT = 640, 480
HFOV = 1.0472
BASELINE_M = 0.10
TARGET = (0.70, -0.24, 0.09)
BODY_Z = 0.624
CAMERA_OFFSET_M = 0.61
VIEW_RADIUS_M = 1.02
VOXEL_M = 0.01
HEIGHT_CELL_M = 0.01
VOLUME_CHANGE_THRESHOLD = 0.01
REQUIRED_STABLE_UPDATES = 2
MIN_OBSERVATIONS = 3

MOTOR_NAMES = (
    "front left shoulder abduction motor", "front left shoulder rotation motor",
    "front left elbow motor", "front right shoulder abduction motor",
    "front right shoulder rotation motor", "front right elbow motor",
    "rear left shoulder abduction motor", "rear left shoulder rotation motor",
    "rear left elbow motor", "rear right shoulder abduction motor",
    "rear right shoulder rotation motor", "rear right elbow motor",
)
STAND_TARGETS = (
    -0.10, 0.0, 0.0, 0.10, 0.0, 0.0,
    -0.10, 0.0, 0.0, 0.10, 0.0, 0.0,
)


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def make_candidates():
    candidates = []
    for index in range(8):
        camera_angle = index * math.pi / 4.0
        camera_x = TARGET[0] + VIEW_RADIUS_M * math.cos(camera_angle)
        camera_y = TARGET[1] + VIEW_RADIUS_M * math.sin(camera_angle)
        yaw = wrap_angle(camera_angle + math.pi)
        body_x = camera_x - CAMERA_OFFSET_M * math.cos(yaw)
        body_y = camera_y - CAMERA_OFFSET_M * math.sin(yaw)
        candidates.append({
            "id": index,
            "name": f"view_{index:02d}_{index * 45:03d}deg",
            "angle_rad": camera_angle,
            "spot_position_m": [body_x, body_y, BODY_Z],
            "yaw_rad": yaw,
            "nominal_camera_xy_m": [camera_x, camera_y],
        })
    return candidates


def predicted_visibility(candidate):
    """Analytic target-in-frustum score, normalized to [0, 1]."""
    cx, cy = candidate["nominal_camera_xy_m"]
    distance = math.hypot(cx - TARGET[0], cy - TARGET[1])
    desired = math.atan2(TARGET[1] - cy, TARGET[0] - cx)
    heading_error = abs(wrap_angle(desired - candidate["yaw_rad"]))
    angular = max(0.0, 1.0 - heading_error / (HFOV / 2.0))
    distance_score = math.exp(-((distance - 1.0) / 0.45) ** 2)
    return angular * distance_score


def novelty_score(candidate, observed_angles):
    if not observed_angles:
        return 1.0
    separation = min(
        abs(wrap_angle(candidate["angle_rad"] - angle))
        for angle in observed_angles
    )
    return min(1.0, separation / (math.pi / 2.0))


def candidate_score(candidate, current_xy, observed_angles):
    travel = math.hypot(
        candidate["spot_position_m"][0] - current_xy[0],
        candidate["spot_position_m"][1] - current_xy[1],
    )
    distance_score = max(0.0, 1.0 - travel / 3.0)
    visibility = predicted_visibility(candidate)
    novelty = novelty_score(candidate, observed_angles)
    total = 0.45 * visibility + 0.40 * novelty + 0.15 * distance_score
    return total, visibility, novelty, travel


def camera_points(depth, position, rotation):
    """Yield target points transformed from RangeFinder pixels to world XYZ."""
    fx = WIDTH / (2.0 * math.tan(HFOV / 2.0))
    fy = fx
    cx, cy = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
    r = rotation
    for row in range(0, HEIGHT, 2):
        base = row * WIDTH
        for col in range(0, WIDTH, 2):
            z_cv = depth[base + col]
            if not math.isfinite(z_cv) or z_cv < 0.55 or z_cv > 2.5:
                continue
            x_cv = (col - cx) * z_cv / fx
            y_cv = (row - cy) * z_cv / fy
            # Webots local = [Zcv, -Xcv, -Ycv].
            lx, ly, lz = z_cv, -x_cv, -y_cv
            wx = r[0] * lx + r[1] * ly + r[2] * lz + position[0]
            wy = r[3] * lx + r[4] * ly + r[5] * lz + position[1]
            wz = r[6] * lx + r[7] * ly + r[8] * lz + position[2]
            if (
                abs(wx - TARGET[0]) <= 0.42
                and abs(wy - TARGET[1]) <= 0.38
                and 0.003 <= wz <= 0.32
            ):
                yield (wx, wy, wz)


def valid_depth_sample_count(depth):
    return sum(
        1
        for row in range(0, HEIGHT, 2)
        for col in range(0, WIDTH, 2)
        if math.isfinite(depth[row * WIDTH + col])
        and 0.55 <= depth[row * WIDTH + col] <= 2.5
    )


def save_ply(path, voxels):
    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write("ply\nformat ascii 1.0\n")
        file.write(f"element vertex {len(voxels)}\n")
        file.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for ix, iy, iz in sorted(voxels):
            file.write(
                f"{(ix + 0.5) * VOXEL_M:.5f} "
                f"{(iy + 0.5) * VOXEL_M:.5f} "
                f"{(iz + 0.5) * VOXEL_M:.5f}\n"
            )


def polyline_svg(path, records, candidates):
    width, height, pad = 900, 520, 55
    all_x = [item["spot_position_m"][0] for item in candidates] + [TARGET[0]]
    all_y = [item["spot_position_m"][1] for item in candidates] + [TARGET[1]]
    xmin, xmax, ymin, ymax = min(all_x), max(all_x), min(all_y), max(all_y)
    scale = min((width - 2 * pad) / (xmax - xmin), (height - 2 * pad) / (ymax - ymin))

    def xy(x, y):
        return pad + (x - xmin) * scale, height - pad - (y - ymin) * scale

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="30" font-size="22">Spot adaptive NBV trajectory</text>',
    ]
    for item in candidates:
        x, y = xy(*item["spot_position_m"][:2])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#bbb"/>')
        parts.append(f'<text x="{x+8:.1f}" y="{y-8:.1f}" font-size="13">{item["id"]}</text>')
    tx, ty = xy(TARGET[0], TARGET[1])
    parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="12" fill="#c44"/>')
    if records:
        points = " ".join(
            f'{xy(*record["spot_position_m"][:2])[0]:.1f},'
            f'{xy(*record["spot_position_m"][:2])[1]:.1f}'
            for record in records
        )
        parts.append(f'<polyline points="{points}" fill="none" stroke="#1769aa" stroke-width="4"/>')
        for order, record in enumerate(records, 1):
            x, y = xy(*record["spot_position_m"][:2])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#1769aa"/>')
            parts.append(f'<text x="{x-4:.1f}" y="{y+4:.1f}" fill="white" font-size="11">{order}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def curves_svg(path, records):
    width, height, pad = 900, 520, 65
    plot_w, plot_h = width - 2 * pad, height - 2 * pad
    n = max(len(records), 2)
    max_volume = max([r["volume_liters"] for r in records] + [1e-6])

    def point(i, value, maximum):
        return pad + i * plot_w / (n - 1), height - pad - value / maximum * plot_h

    volume_points = " ".join(
        f"{point(i, r['volume_liters'], max_volume)[0]:.1f},"
        f"{point(i, r['volume_liters'], max_volume)[1]:.1f}"
        for i, r in enumerate(records)
    )
    coverage_points = " ".join(
        f"{point(i, r['coverage_percent'], 100.0)[0]:.1f},"
        f"{point(i, r['coverage_percent'], 100.0)[1]:.1f}"
        for i, r in enumerate(records)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="24" y="30" font-size="22">Coverage and volume convergence</text>
<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="black"/>
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="black"/>
<polyline points="{volume_points}" fill="none" stroke="#e67e22" stroke-width="4"/>
<polyline points="{coverage_points}" fill="none" stroke="#2c9f45" stroke-width="4"/>
<text x="{pad+10}" y="{pad+20}" fill="#e67e22">volume (L), max={max_volume:.3f}</text>
<text x="{pad+10}" y="{pad+42}" fill="#2c9f45">coverage (%)</text>
<text x="{width/2-50}" y="{height-15}">observation</text>
</svg>"""
    path.write_text(svg, encoding="utf-8")


def main():
    robot = Supervisor()
    spot = robot.getSelf()
    translation = spot.getField("translation")
    rotation = spot.getField("rotation")
    motors = [robot.getDevice(name) for name in MOTOR_NAMES]
    for motor, target in zip(motors, STAND_TARGETS):
        motor.setPosition(target)
        motor.setVelocity(4.0)

    left = robot.getDevice("left_camera")
    right = robot.getDevice("right_camera")
    depth_sensor = robot.getDevice("ground_truth_depth")
    for sensor in (left, right, depth_sensor):
        sensor.enable(TIME_STEP)
    camera_node = robot.getFromDevice(left._tag)

    root = Path(__file__).resolve().parents[2]
    output = root / "output" / "adaptive_nbv"
    output.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.gettempdir()) / "webots_adaptive_nbv"
    temp.mkdir(parents=True, exist_ok=True)

    candidates = make_candidates()
    remaining = list(candidates)
    records, observed_angles = [], []
    fused_voxels, height_cells = set(), {}
    stable_updates = 0
    current_xy = tuple(translation.getSFVec3f()[:2])
    true_volume = json.loads(robot.getCustomData() or "{}").get("true_volume_m3")

    while remaining:
        scored = []
        for item in remaining:
            total, visible, novelty, travel = candidate_score(
                item, current_xy, observed_angles
            )
            scored.append((total, visible, novelty, travel, item))
        score, visibility_prediction, novelty, travel, selected = max(
            scored, key=lambda item: (item[0], -item[4]["id"])
        )

        translation.setSFVec3f(selected["spot_position_m"])
        rotation.setSFRotation([0.0, 0.0, 1.0, selected["yaw_rad"]])
        spot.resetPhysics()
        for _ in range(12):
            for motor, target in zip(motors, STAND_TARGETS):
                motor.setPosition(target)
            if robot.step(TIME_STEP) == -1:
                return

        index = len(records)
        view_dir = output / f"observation_{index:02d}_candidate_{selected['id']:02d}"
        view_dir.mkdir(parents=True, exist_ok=True)
        for sensor, name in ((left, "left.png"), (right, "right.png")):
            temp_file = temp / name
            sensor.saveImage(str(temp_file), 100)
            shutil.copy2(temp_file, view_dir / name)
        depth_values = depth_sensor.getRangeImage()
        depth_bin = temp / "ground_truth_depth_m.bin"
        with depth_bin.open("wb") as file:
            array("f", depth_values).tofile(file)
        shutil.copy2(depth_bin, view_dir / depth_bin.name)

        camera_position = [float(value) for value in camera_node.getPosition()]
        camera_rotation = [float(value) for value in camera_node.getOrientation()]
        points = list(camera_points(depth_values, camera_position, camera_rotation))
        valid_samples = valid_depth_sample_count(depth_values)
        measured_visibility = len(points) / max(valid_samples, 1)
        before = len(fused_voxels)
        for x, y, z in points:
            fused_voxels.add((
                math.floor(x / VOXEL_M),
                math.floor(y / VOXEL_M),
                math.floor(z / VOXEL_M),
            ))
            cell = (
                math.floor((x - TARGET[0]) / HEIGHT_CELL_M),
                math.floor((y - TARGET[1]) / HEIGHT_CELL_M),
            )
            height_cells[cell] = max(height_cells.get(cell, 0.0), z)

        added = len(fused_voxels) - before
        new_coverage = added / max(len(fused_voxels), 1)
        # Mound footprint is 0.612 x 0.492 m; coverage is occupied height cells.
        expected_cells = (0.612 * 0.492) / (HEIGHT_CELL_M ** 2)
        coverage = min(1.0, len(height_cells) / expected_cells)
        volume_m3 = sum(height_cells.values()) * HEIGHT_CELL_M ** 2
        previous = records[-1]["volume_m3"] if records else None
        relative_change = (
            abs(volume_m3 - previous) / max(abs(previous), 1e-9)
            if previous is not None else None
        )
        if (
            relative_change is not None
            and relative_change < VOLUME_CHANGE_THRESHOLD
            and index + 1 >= MIN_OBSERVATIONS
        ):
            stable_updates += 1
        else:
            stable_updates = 0

        record = {
            "observation": index + 1,
            "candidate_id": selected["id"],
            "candidate_name": selected["name"],
            "score": score,
            "predicted_visibility": visibility_prediction,
            "measured_target_visibility_percent": measured_visibility * 100.0,
            "predicted_new_coverage": novelty,
            "travel_distance_m": travel,
            "spot_position_m": selected["spot_position_m"],
            "camera_position_world_m": camera_position,
            "camera_rotation_world_from_local": camera_rotation,
            "target_points": len(points),
            "new_voxels": added,
            "new_coverage_percent": new_coverage * 100.0,
            "coverage_percent": coverage * 100.0,
            "volume_m3": volume_m3,
            "volume_liters": volume_m3 * 1000.0,
            "relative_volume_change": relative_change,
            "stable_updates": stable_updates,
        }
        records.append(record)
        (view_dir / "parameters.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        observed_angles.append(selected["angle_rad"])
        remaining.remove(selected)
        current_xy = tuple(selected["spot_position_m"][:2])
        print(
            f"NBV {index + 1}: candidate={selected['id']}, score={score:.3f}, "
            f"coverage={coverage * 100:.1f}%, volume={volume_m3 * 1000:.3f} L"
        )
        if stable_updates >= REQUIRED_STABLE_UPDATES:
            stop_reason = "two_consecutive_volume_changes_below_threshold"
            break
    else:
        stop_reason = "all_candidates_observed"

    report = {
        "planner": "8-candidate weighted next-best-view",
        "weights": {"visibility": 0.45, "new_coverage": 0.40, "distance": 0.15},
        "volume_change_threshold": VOLUME_CHANGE_THRESHOLD,
        "required_consecutive_stable_updates": REQUIRED_STABLE_UPDATES,
        "stop_reason": stop_reason,
        "candidate_count": len(candidates),
        "observations_taken": len(records),
        "true_volume_m3": true_volume,
        "final_volume_m3": records[-1]["volume_m3"] if records else 0.0,
        "final_coverage_percent": records[-1]["coverage_percent"] if records else 0.0,
        "candidates": candidates,
        "trajectory": records,
    }
    (output / "adaptive_nbv_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = [
            "observation", "candidate_id", "score", "travel_distance_m",
            "target_points", "new_voxels", "new_coverage_percent",
            "coverage_percent", "volume_liters", "relative_volume_change",
        ]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    save_ply(output / "fused_target_cloud.ply", fused_voxels)
    polyline_svg(output / "trajectory.svg", records, candidates)
    curves_svg(output / "convergence.svg", records)
    print("ADAPTIVE NBV COMPLETE:", output, "reason:", stop_reason)
    while robot.step(TIME_STEP) != -1:
        pass


if __name__ == "__main__":
    main()
