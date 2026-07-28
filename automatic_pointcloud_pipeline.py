"""Automatic ground removal, object clustering, and oriented-box measurement.

Pipeline:
    SGBM depth -> world point cloud -> RANSAC ground plane
    -> DBSCAN object clusters -> largest elevated cluster -> OBB -> volume
"""

import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"


def read_image_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def camera_points_to_world(points_camera, position, pitch):
    x_right = points_camera[:, 0]
    y_down = points_camera[:, 1]
    z_forward = points_camera[:, 2]
    c = math.cos(pitch)
    s = math.sin(pitch)

    world = np.empty_like(points_camera)
    world[:, 0] = c * z_forward - s * y_down + position[0]
    world[:, 1] = -x_right + position[1]
    world[:, 2] = -s * z_forward - c * y_down + position[2]
    return world


def make_cloud(points, colors):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return cloud


def find_horizontal_ground(cloud, distance_threshold=0.008):
    """Try large planes until a plane close to horizontal is found."""
    remaining = cloud
    removed_non_ground_planes = []

    for _ in range(4):
        plane, inliers = remaining.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=1500,
        )
        normal = np.asarray(plane[:3], dtype=float)
        normal /= np.linalg.norm(normal)
        candidate = remaining.select_by_index(inliers)

        if abs(normal[2]) >= 0.90:
            # Return the ground plus any points excluded while testing other planes.
            ground_height = -plane[3] / plane[2]
            non_ground = remaining.select_by_index(inliers, invert=True)
            for rejected in removed_non_ground_planes:
                non_ground += rejected
            return plane, ground_height, candidate, non_ground

        removed_non_ground_planes.append(candidate)
        remaining = remaining.select_by_index(inliers, invert=True)

    raise RuntimeError("RANSAC did not find a horizontal ground plane")


def choose_object_cluster(non_ground, ground_height):
    labels = np.asarray(
        non_ground.cluster_dbscan(eps=0.025, min_points=18, print_progress=False)
    )
    if labels.size == 0 or labels.max(initial=-1) < 0:
        raise RuntimeError("DBSCAN found no object cluster")

    points = np.asarray(non_ground.points)
    candidates = []
    for label in range(labels.max() + 1):
        indices = np.flatnonzero(labels == label)
        cluster_points = points[indices]
        if len(indices) < 80:
            continue
        height_98 = np.percentile(cluster_points[:, 2], 98)
        centroid = cluster_points.mean(axis=0)
        distance = float(np.linalg.norm(centroid))
        height_above_ground = float(height_98 - ground_height)
        # Prefer a well-supported, tall foreground object. This avoids choosing
        # a large but shallow distant background strip solely by point count.
        salience = height_above_ground * math.sqrt(len(indices)) / max(distance, 0.1)
        if height_98 <= ground_height + 0.04:
            continue
        candidates.append(
            {
                "label": int(label),
                "indices": indices,
                "points": int(len(indices)),
                "centroid": centroid.tolist(),
                "height_98": float(height_98),
                "distance_from_origin_m": distance,
                "salience_score": salience,
            }
        )

    if not candidates:
        raise RuntimeError("DBSCAN found clusters, but none rises above the ground")

    # In a single-target measurement scene, select the strongest foreground
    # object rather than blindly taking the cluster with the most points.
    selected = max(candidates, key=lambda item: item["salience_score"])
    cluster = non_ground.select_by_index(selected["indices"])
    return cluster, selected, candidates


def percentile_trimmed_obb(cloud, initial_obb, lower=1.0, upper=99.0):
    """Trim points in the initial OBB frame, then recompute the OBB."""
    points = np.asarray(cloud.points)
    local = (points - initial_obb.center) @ initial_obb.R
    low = np.percentile(local, lower, axis=0)
    high = np.percentile(local, upper, axis=0)
    keep = np.all((local >= low) & (local <= high), axis=1)
    trimmed = cloud.select_by_index(np.flatnonzero(keep))
    robust_obb = trimmed.get_minimal_oriented_bounding_box(robust=True)
    return trimmed, robust_obb


def fit_box_from_horizontal_top(cloud, ground_height):
    """Fit a gravity-aligned box from its RANSAC top plane."""
    remaining = cloud
    horizontal_candidates = []

    for _ in range(5):
        if len(remaining.points) < 100:
            break
        plane, inliers = remaining.segment_plane(
            distance_threshold=0.006,
            ransac_n=3,
            num_iterations=1200,
        )
        normal = np.asarray(plane[:3], dtype=float)
        normal /= np.linalg.norm(normal)
        plane_height = -plane[3] / plane[2] if abs(plane[2]) > 1e-9 else -np.inf
        candidate = remaining.select_by_index(inliers)
        if abs(normal[2]) >= 0.92 and plane_height > ground_height + 0.06:
            horizontal_candidates.append((len(inliers), plane, candidate, plane_height))
        remaining = remaining.select_by_index(inliers, invert=True)

    if not horizontal_candidates:
        raise RuntimeError("Could not find a horizontal box top plane")

    _, top_plane, top_cloud, top_height = max(
        horizontal_candidates, key=lambda item: item[0]
    )
    top_xy = np.asarray(top_cloud.points)[:, :2].astype(np.float32)

    # minAreaRect supplies the in-plane orientation. Dimensions are then taken
    # from robust 1st/99th percentiles along those axes to suppress edge spikes.
    rectangle = cv2.minAreaRect(top_xy)
    corners = cv2.boxPoints(rectangle).astype(np.float64)
    edge_a = corners[1] - corners[0]
    edge_b = corners[2] - corners[1]
    axis_a = edge_a / np.linalg.norm(edge_a)
    axis_b = edge_b / np.linalg.norm(edge_b)
    projection_a = top_xy @ axis_a
    projection_b = top_xy @ axis_b
    a_low, a_high = np.percentile(projection_a, [1, 99])
    b_low, b_high = np.percentile(projection_b, [1, 99])
    length_a = float(a_high - a_low)
    length_b = float(b_high - b_low)
    height = float(top_height - ground_height)

    center_xy = (
        axis_a * ((a_low + a_high) / 2.0)
        + axis_b * ((b_low + b_high) / 2.0)
    )
    center = np.array(
        [center_xy[0], center_xy[1], ground_height + height / 2.0]
    )
    rotation = np.column_stack(
        (
            np.array([axis_a[0], axis_a[1], 0.0]),
            np.array([axis_b[0], axis_b[1], 0.0]),
            np.array([0.0, 0.0, 1.0]),
        )
    )
    extents = np.array([length_a, length_b, height])
    fitted_obb = o3d.geometry.OrientedBoundingBox(center, rotation, extents)
    return top_plane, top_cloud, fitted_obb


def save_pipeline_plot(scene, ground, box, obb, path):
    scene_points = np.asarray(scene.points)
    ground_points = np.asarray(ground.points)
    box_points = np.asarray(box.points)
    corners = np.asarray(obb.get_box_points())
    edges = (
        (0, 1), (0, 2), (0, 3), (1, 6), (1, 7), (2, 5),
        (2, 7), (3, 5), (3, 6), (4, 5), (4, 6), (4, 7),
    )

    fig = plt.figure(figsize=(14, 5))
    views = (
        ("RANSAC ground", ground_points, "tab:gray"),
        ("DBSCAN box cluster", box_points, "tab:orange"),
    )
    for index, (title, points, color) in enumerate(views, start=1):
        axis = fig.add_subplot(1, 3, index, projection="3d")
        sample = points[:: max(1, len(points) // 12000)]
        axis.scatter(sample[:, 0], sample[:, 1], sample[:, 2], s=0.4, c=color)
        axis.set_title(title)
        axis.set_xlabel("World X (m)")
        axis.set_ylabel("World Y (m)")
        axis.set_zlabel("World Z (m)")
        axis.set_box_aspect((1.2, 1, 0.7))

    axis = fig.add_subplot(1, 3, 3, projection="3d")
    sample = box_points[:: max(1, len(box_points) // 12000)]
    axis.scatter(sample[:, 0], sample[:, 1], sample[:, 2], s=0.5, c="tab:orange")
    for start, end in edges:
        axis.plot(
            corners[[start, end], 0],
            corners[[start, end], 1],
            corners[[start, end], 2],
            c="tab:blue",
            linewidth=1.5,
        )
    axis.set_title("Oriented bounding box")
    axis.set_xlabel("World X (m)")
    axis.set_ylabel("World Y (m)")
    axis.set_zlabel("World Z (m)")
    axis.set_box_aspect((1.2, 1, 0.7))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    o3d.utility.random.seed(42)
    with (OUTPUT / "scene_parameters.json").open(encoding="utf-8") as file:
        parameters = json.load(file)

    depth = np.load(OUTPUT / "depth_sgbm_m.npy").astype(np.float32)
    image_bgr = read_image_unicode(OUTPUT / "left.png")
    height, width = depth.shape
    fx = float(parameters["focal_length_px"])
    fy = fx
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    rows, cols = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    camera_points = np.column_stack(
        (
            ((cols - cx) * depth / fx)[valid],
            ((rows - cy) * depth / fy)[valid],
            depth[valid],
        )
    )
    world_points = camera_points_to_world(
        camera_points,
        np.asarray(parameters["camera_position_world_m"], dtype=np.float32),
        float(parameters["camera_pitch_rad"]),
    )
    colors_rgb = image_bgr[:, :, ::-1][valid]

    # Broad sensor working volume: removes sky/background, not a box-sized crop.
    workspace = (
        (world_points[:, 0] > 0.15)
        & (world_points[:, 0] < 2.5)
        & (np.abs(world_points[:, 1]) < 1.2)
        & (world_points[:, 2] > -0.15)
        & (world_points[:, 2] < 1.2)
    )
    scene = make_cloud(world_points[workspace], colors_rgb[workspace])
    scene = scene.voxel_down_sample(voxel_size=0.006)
    o3d.io.write_point_cloud(str(OUTPUT / "01_scene_cloud.ply"), scene)

    plane, ground_height, ground, non_ground = find_horizontal_ground(scene)
    o3d.io.write_point_cloud(str(OUTPUT / "02_ransac_ground.ply"), ground)
    o3d.io.write_point_cloud(str(OUTPUT / "03_non_ground.ply"), non_ground)

    box, selected, candidates = choose_object_cluster(non_ground, ground_height)
    box, _ = box.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.0)
    o3d.io.write_point_cloud(str(OUTPUT / "04_dbscan_box.ply"), box)

    # Compare three estimators instead of tuning one estimator to the answer.
    raw_obb = box.get_minimal_oriented_bounding_box(robust=True)
    trimmed_box, trimmed_obb = percentile_trimmed_obb(box, raw_obb)
    top_plane, top_cloud, plane_obb = fit_box_from_horizontal_top(
        box, ground_height
    )
    o3d.io.write_point_cloud(str(OUTPUT / "05_trimmed_box.ply"), trimmed_box)
    o3d.io.write_point_cloud(str(OUTPUT / "06_top_plane.ply"), top_cloud)

    raw_extents = np.sort(np.asarray(raw_obb.extent))[::-1]
    trimmed_extents = np.sort(np.asarray(trimmed_obb.extent))[::-1]
    plane_extents = np.sort(np.asarray(plane_obb.extent))[::-1]
    raw_volume = float(np.prod(raw_extents))
    trimmed_volume = float(np.prod(trimmed_extents))
    plane_volume = float(np.prod(plane_extents))
    true_volume = float(parameters["true_volume_m3"])
    raw_error = abs(raw_volume - true_volume) / true_volume * 100.0
    trimmed_error = abs(trimmed_volume - true_volume) / true_volume * 100.0
    plane_error = abs(plane_volume - true_volume) / true_volume * 100.0
    candidate_summaries = [
        {key: value for key, value in candidate.items() if key != "indices"}
        for candidate in candidates
    ]
    selected_summary = {
        key: value for key, value in selected.items() if key != "indices"
    }

    plot_path = OUTPUT / "automatic_pipeline.png"
    save_pipeline_plot(scene, ground, box, plane_obb, plot_path)

    report = {
        "ransac": {
            "plane_model": [float(value) for value in plane],
            "ground_height_m": float(ground_height),
            "ground_points": len(ground.points),
            "non_ground_points": len(non_ground.points),
            "distance_threshold_m": 0.008,
            "iterations": 1500,
        },
        "dbscan": {
            "eps_m": 0.025,
            "min_points": 18,
            "candidate_clusters": candidate_summaries,
            "selected_cluster": selected_summary,
            "filtered_box_points": len(box.points),
        },
        "obb_comparison": {
            "raw_minimal_obb": {
                "sorted_extents_m": raw_extents.tolist(),
                "volume_liters": raw_volume * 1000.0,
                "relative_error_percent": raw_error,
            },
            "percentile_trimmed_obb": {
                "percentile_range": [1.0, 99.0],
                "sorted_extents_m": trimmed_extents.tolist(),
                "volume_liters": trimmed_volume * 1000.0,
                "relative_error_percent": trimmed_error,
            },
            "top_plane_fitted_obb": {
                "top_plane_model": [float(value) for value in top_plane],
                "top_plane_points": len(top_cloud.points),
                "center_m": np.asarray(plane_obb.center).tolist(),
                "rotation_matrix": np.asarray(plane_obb.R).tolist(),
                "sorted_extents_m": plane_extents.tolist(),
                "volume_liters": plane_volume * 1000.0,
                "relative_error_percent": plane_error,
            },
            "recommended_method": "percentile_trimmed_obb",
            "estimated_volume_m3": trimmed_volume,
            "estimated_volume_liters": trimmed_volume * 1000.0,
            "true_volume_liters": true_volume * 1000.0,
            "relative_error_percent": trimmed_error,
        },
    }
    report_path = OUTPUT / "automatic_pipeline_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("=== RANSAC ground ===")
    print("Plane: " + " ".join(f"{value:+.5f}" for value in plane))
    print(f"Estimated ground height: {ground_height:.4f} m")
    print(f"Ground / non-ground points: {len(ground.points)} / {len(non_ground.points)}")
    print("=== DBSCAN object ===")
    print(f"Candidate clusters: {len(candidates)}")
    print(f"Selected label: {selected['label']}, points: {len(box.points)}")
    print("=== Robust OBB comparison ===")
    print(
        "Raw minimal OBB:",
        " x ".join(f"{value:.3f} m" for value in raw_extents),
        f"= {raw_volume * 1000.0:.2f} L (error {raw_error:.2f}%)",
    )
    print(
        "Percentile-trimmed OBB:",
        " x ".join(f"{value:.3f} m" for value in trimmed_extents),
        f"= {trimmed_volume * 1000.0:.2f} L (error {trimmed_error:.2f}%)",
    )
    print(
        "Top-plane fitted OBB:",
        " x ".join(f"{value:.3f} m" for value in plane_extents),
        f"= {plane_volume * 1000.0:.2f} L (error {plane_error:.2f}%)",
    )
    print(f"True volume: {true_volume * 1000.0:.2f} L")
    print("Recommended for this single-view cloud: percentile-trimmed OBB")
    print("Saved:", plot_path)
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
