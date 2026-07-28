"""Compute four stereo clouds, transform them to world coordinates, and fuse."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from automatic_pointcloud_pipeline import (
    choose_object_cluster,
    find_horizontal_ground,
    fit_box_from_horizontal_top,
    percentile_trimmed_obb,
    save_pipeline_plot,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
MULTIVIEW = OUTPUT / "multiview"


def read_image(path, flags):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def write_image(path, image):
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise RuntimeError(f"Failed to encode {path}")
    encoded.tofile(path)


def compute_disparity(left_gray, right_gray):
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=96,
        blockSize=5,
        P1=8 * 5 * 5,
        P2=32 * 5 * 5,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=80,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0


def camera_to_world(points, position, pitch, yaw):
    """OpenCV (right, down, forward) -> pitched/yawed Webots world frame."""
    x_right = points[:, 0]
    y_down = points[:, 1]
    z_forward = points[:, 2]
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    local_x = cp * z_forward - sp * y_down
    local_y = -x_right
    local_z = -sp * z_forward - cp * y_down

    world = np.empty_like(points)
    world[:, 0] = cy * local_x - sy * local_y + position[0]
    world[:, 1] = sy * local_x + cy * local_y + position[1]
    world[:, 2] = local_z + position[2]
    return world


def camera_to_world_matrix(points, position, rotation_world_from_local):
    """Transform OpenCV camera points with Webots' exact camera orientation.

    OpenCV axes are +X image-right, +Y image-down and +Z optical-forward.
    A Webots Camera looks along local +X; image-right is local -Y and
    image-down is local -Z.  Therefore [Xw, Yw, Zw]local=[Zcv,-Xcv,-Ycv].
    """
    webots_local = np.column_stack(
        (points[:, 2], -points[:, 0], -points[:, 1])
    )
    rotation = np.asarray(rotation_world_from_local, dtype=np.float32).reshape(3, 3)
    return webots_local @ rotation.T + np.asarray(position, dtype=np.float32)


def make_cloud(points, colors):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return cloud


def cross_view_consistency_filter(clouds, threshold_m=0.015):
    """Keep points supported by at least one other view within threshold."""
    filtered = []
    reports = []
    for index, source in enumerate(clouds):
        minimum_distance = np.full(len(source.points), np.inf, dtype=np.float64)
        for other_index, target in enumerate(clouds):
            if index == other_index:
                continue
            distances = np.asarray(source.compute_point_cloud_distance(target))
            minimum_distance = np.minimum(minimum_distance, distances)

        keep = minimum_distance <= threshold_m
        kept_cloud = source.select_by_index(np.flatnonzero(keep))
        filtered.append(kept_cloud)
        reports.append(
            {
                "view_index": index,
                "input_points": int(len(source.points)),
                "kept_points": int(keep.sum()),
                "retained_percent": float(keep.mean() * 100.0),
                "median_cross_view_distance_m": float(
                    np.median(minimum_distance[np.isfinite(minimum_distance)])
                ),
            }
        )
    return filtered, reports


def filter_target_by_view_support(
    target_cloud, view_clouds, threshold_m=0.015, minimum_views=2
):
    """Keep target points observed within tolerance by multiple source views."""
    target_points = np.asarray(target_cloud.points)
    support = np.zeros(len(target_points), dtype=np.uint8)
    trees = [o3d.geometry.KDTreeFlann(cloud) for cloud in view_clouds]
    for tree in trees:
        for index, point in enumerate(target_points):
            count, _, _ = tree.search_radius_vector_3d(point, threshold_m)
            if count:
                support[index] += 1
    keep = np.flatnonzero(support >= minimum_views)
    return target_cloud.select_by_index(keep), support


def choose_low_profile_mound(non_ground, ground_height):
    """Select a broad, low cluster and reject tall robot self-points.

    A soil pile is expected to occupy meaningful area in both horizontal
    directions while remaining close to the ground.  This task prior is more
    suitable than the box selector's preference for the tallest salient blob.
    """
    labels = np.asarray(
        non_ground.cluster_dbscan(
            eps=0.025, min_points=18, print_progress=False
        )
    )
    points = np.asarray(non_ground.points)
    candidates = []
    for label in range(labels.max() + 1):
        indices = np.flatnonzero(labels == label)
        if len(indices) < 100:
            continue
        cluster_points = points[indices]
        low = np.percentile(cluster_points, 2, axis=0)
        high = np.percentile(cluster_points, 98, axis=0)
        span = high - low
        horizontal_aspect = max(span[0], span[1]) / max(
            min(span[0], span[1]), 1e-6
        )
        centroid = cluster_points.mean(axis=0)
        height_98 = float(high[2])
        if (
            height_98 > ground_height + 0.05
            and height_98 < ground_height + 0.30
            and centroid[2] > ground_height + 0.02
            and span[0] > 0.15
            and span[1] > 0.15
            and horizontal_aspect < 3.0
        ):
            candidates.append(
                {
                    "label": int(label),
                    "indices": indices,
                    "points": int(len(indices)),
                    "centroid": centroid.tolist(),
                    "height_98": height_98,
                    "span": span.tolist(),
                    "horizontal_aspect_ratio": float(horizontal_aspect),
                }
            )
    if not candidates:
        raise RuntimeError("Could not find a broad low-profile mound cluster")
    selected = max(candidates, key=lambda item: item["points"])
    return non_ground.select_by_index(selected["indices"]), selected, candidates


def recover_mound_boundary(core_cloud, non_ground, ground_height):
    """Grow a DBSCAN mound core to recover its sparse tapered footprint."""
    core = np.asarray(core_cloud.points)
    scene = np.asarray(non_ground.points)
    low = np.percentile(core[:, :2], 1, axis=0) - 0.035
    high = np.percentile(core[:, :2], 99, axis=0) + 0.035
    keep = (
        (scene[:, 0] >= low[0])
        & (scene[:, 0] <= high[0])
        & (scene[:, 1] >= low[1])
        & (scene[:, 1] <= high[1])
        & (scene[:, 2] >= ground_height + 0.002)
        & (scene[:, 2] <= ground_height + 0.30)
    )
    return non_ground.select_by_index(np.flatnonzero(keep))


def main():
    o3d.utility.random.seed(42)
    manifest_path = MULTIVIEW / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Missing output/multiview/manifest.json. "
            "Run worlds/stereo_box_multiview.wbt first."
        )
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    object_name = manifest.get("object_name", "box")
    capture_platform = manifest.get("capture_platform", "fixed stereo rig")
    # A body-mounted camera can see the robot's own shell/legs.  In this Spot
    # setup those self-points are closer than 0.55 m, while the measured mound
    # begins farther away.  A real deployment can replace this simple near-field
    # gate with a URDF/self-mask, but the geometric purpose is the same.
    minimum_scene_depth_m = (
        0.55 if "Spot" in capture_platform else 0.05
    )

    clouds = []
    view_reports = []
    for view in manifest["views"]:
        view_dir = MULTIVIEW / f"view_{view['view_index']:02d}_{view['name']}"
        left_color = read_image(view_dir / "left.png", cv2.IMREAD_COLOR)
        left_gray = cv2.cvtColor(left_color, cv2.COLOR_BGR2GRAY)
        right_gray = read_image(view_dir / "right.png", cv2.IMREAD_GRAYSCALE)
        disparity = compute_disparity(left_gray, right_gray)

        valid = disparity > 0
        fx = float(view["focal_length_px"])
        baseline = float(view["baseline_m"])
        depth = np.full_like(disparity, np.nan, dtype=np.float32)
        depth[valid] = fx * baseline / disparity[valid]
        np.save(view_dir / "disparity.npy", disparity)
        np.save(view_dir / "depth_sgbm_m.npy", depth)

        visual = np.zeros_like(disparity, dtype=np.uint8)
        if np.any(valid):
            low, high = np.percentile(disparity[valid], [2, 98])
            visual[valid] = np.clip(
                255 * (disparity[valid] - low) / max(high - low, 1e-6), 0, 255
            ).astype(np.uint8)
        color_map = cv2.applyColorMap(visual, cv2.COLORMAP_TURBO)
        color_map[~valid] = 0
        write_image(view_dir / "disparity_color.png", color_map)

        height, width = depth.shape
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        rows, cols = np.indices(depth.shape)
        cloud_valid = (
            np.isfinite(depth)
            & (depth > minimum_scene_depth_m)
            & (depth < 3.0)
        )
        camera_points = np.column_stack(
            (
                ((cols - cx) * depth / fx)[cloud_valid],
                ((rows - cy) * depth / fx)[cloud_valid],
                depth[cloud_valid],
            )
        )
        if "camera_rotation_world_from_local" in view:
            world_points = camera_to_world_matrix(
                camera_points,
                view["camera_position_world_m"],
                view["camera_rotation_world_from_local"],
            )
        else:
            # Backward compatible with the earlier fixed-rig datasets.
            world_points = camera_to_world(
                camera_points,
                np.asarray(view["camera_position_world_m"], dtype=np.float32),
                float(view["camera_pitch_rad"]),
                float(view["camera_yaw_rad"]),
            )
        colors = left_color[:, :, ::-1][cloud_valid]
        workspace = (
            (world_points[:, 0] > -0.3)
            & (world_points[:, 0] < 2.3)
            & (world_points[:, 1] > -1.3)
            & (world_points[:, 1] < 1.3)
            & (world_points[:, 2] > -0.15)
            & (world_points[:, 2] < 1.0)
        )
        cloud = make_cloud(world_points[workspace], colors[workspace])
        cloud = cloud.voxel_down_sample(0.006)
        o3d.io.write_point_cloud(str(view_dir / "world_cloud.ply"), cloud)
        clouds.append(cloud)
        view_reports.append(
            {
                "name": view["name"],
                "valid_disparity_percent": float(valid.mean() * 100.0),
                "world_points": len(cloud.points),
            }
        )
        print(
            f"{view['name']}: valid disparity {valid.mean() * 100:.1f}%, "
            f"world points {len(cloud.points)}"
        )

    raw_fused = o3d.geometry.PointCloud()
    for cloud in clouds:
        raw_fused += cloud
    raw_fused = raw_fused.voxel_down_sample(0.006)
    o3d.io.write_point_cloud(
        str(OUTPUT / "multiview_fused_scene_unfiltered.ply"), raw_fused
    )

    # Require agreement within one 6 mm fusion voxel. A threshold sweep on the
    # current four-view data showed that larger radii retained the thick SGBM
    # boundary shell, while 6 mm still kept over ten thousand object points.
    # Segment the stable raw scene first. Consistency filtering is then applied
    # only to the selected object, so it cannot perturb ground estimation.
    o3d.io.write_point_cloud(str(OUTPUT / "multiview_fused_scene.ply"), raw_fused)
    # Stereo noise on the textured floor is several millimetres.  Eight
    # millimetres keeps those floor bands from fragmenting the mound cluster;
    # sparse mound edges are recovered afterwards around the stable core.
    ground_threshold_m = 0.008
    plane, ground_height, ground, non_ground = find_horizontal_ground(
        raw_fused, distance_threshold=ground_threshold_m
    )
    if object_name == "soil_pile":
        raw_box, selected, candidates = choose_low_profile_mound(
            non_ground, ground_height
        )
        raw_box = recover_mound_boundary(raw_box, non_ground, ground_height)
    else:
        raw_box, selected, candidates = choose_object_cluster(
            non_ground, ground_height
        )
    raw_box, _ = raw_box.remove_statistical_outlier(
        nb_neighbors=28, std_ratio=2.0
    )
    o3d.io.write_point_cloud(
        str(OUTPUT / "multiview_box_cloud_unfiltered.ply"), raw_box
    )

    consistency_threshold_m = 0.006
    minimum_supporting_views = 2
    consistent_box, object_support = filter_target_by_view_support(
        raw_box,
        clouds,
        threshold_m=consistency_threshold_m,
        minimum_views=minimum_supporting_views,
    )
    consistent_box, _ = consistent_box.remove_statistical_outlier(
        nb_neighbors=28, std_ratio=2.0
    )
    # A smooth soil pile tapers continuously to the ground. Its low, sparse
    # boundary may legitimately be visible in only one view, so hard support
    # filtering erodes the footprint. Keep the statistically cleaned fused
    # target and apply soft median-height consensus later instead.
    if object_name == "soil_pile":
        box = raw_box
        consistency_applied = False
        consistency_reason = "preserve sparse tapered soil boundary"
    else:
        box = consistent_box
        consistency_applied = True
        consistency_reason = "remove unsupported thick-edge points"
    o3d.io.write_point_cloud(str(OUTPUT / "multiview_box_cloud.ply"), box)
    o3d.io.write_point_cloud(str(OUTPUT / "multiview_object_cloud.ply"), box)

    raw_obb = box.get_minimal_oriented_bounding_box(robust=True)
    trimmed_box, trimmed_obb = percentile_trimmed_obb(box, raw_obb)
    raw_extents = np.sort(np.asarray(raw_obb.extent))[::-1]
    trimmed_extents = np.sort(np.asarray(trimmed_obb.extent))[::-1]
    true_volume = float(manifest["true_volume_m3"])

    def result(extents):
        volume = float(np.prod(extents))
        return {
            "dimensions_m": extents.tolist(),
            "volume_liters": volume * 1000.0,
            "relative_error_percent": abs(volume - true_volume)
            / true_volume
            * 100.0,
        }

    report = {
        "capture_platform": capture_platform,
        "minimum_scene_depth_m": minimum_scene_depth_m,
        "views": view_reports,
        "consistency_filter": {
            "threshold_m": consistency_threshold_m,
            "minimum_supporting_views": minimum_supporting_views,
            "applied_to_output_object": consistency_applied,
            "strategy_reason": consistency_reason,
            "unfiltered_fused_points": len(raw_fused.points),
            "object_points_before": len(raw_box.points),
            "consistent_candidate_points": len(consistent_box.points),
            "object_points_after": len(box.points),
            "object_retained_percent": len(box.points)
            / max(len(raw_box.points), 1)
            * 100.0,
            "object_support_histogram": {
                str(value): int(np.sum(object_support == value))
                for value in range(1, len(clouds) + 1)
            },
        },
        "fused_points": len(raw_fused.points),
        "ground_plane": [float(value) for value in plane],
        "ground_height_m": float(ground_height),
        "ground_distance_threshold_m": ground_threshold_m,
        "selected_cluster": {
            key: value for key, value in selected.items() if key != "indices"
        },
        "object_name": object_name,
        "raw_obb": result(raw_extents),
        "trimmed_obb": result(trimmed_extents),
        "true_volume_liters": true_volume * 1000.0,
    }
    if object_name == "box":
        top_plane, top_cloud, plane_obb = fit_box_from_horizontal_top(
            box, ground_height
        )
        plane_extents = np.sort(np.asarray(plane_obb.extent))[::-1]
        report["top_plane_obb"] = result(plane_extents)
    report_path = OUTPUT / "multiview_fusion_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    plot_path = OUTPUT / "multiview_pipeline.png"
    save_pipeline_plot(raw_fused, ground, box, trimmed_obb, plot_path)

    print("=== Multiview fusion ===")
    print(
        "Cross-view consistency:",
        f"candidate {len(raw_box.points)} -> {len(consistent_box.points)} points, "
        f"threshold {consistency_threshold_m * 1000:.1f} mm",
    )
    print(
        f"Applied to output object: {consistency_applied} "
        f"({consistency_reason})"
    )
    if object_name != "box":
        print(
            f"Object '{object_name}' is non-cuboid: OBB values below are "
            "envelope diagnostics, not valid object-volume estimates."
        )
    diagnostic_names = ["raw_obb", "trimmed_obb"]
    if "top_plane_obb" in report:
        diagnostic_names.append("top_plane_obb")
    for name in diagnostic_names:
        item = report[name]
        dimensions = " x ".join(f"{value:.3f} m" for value in item["dimensions_m"])
        print(
            f"{name}: {dimensions} = {item['volume_liters']:.2f} L, "
            f"error {item['relative_error_percent']:.2f}%"
        )
    print("Saved:", OUTPUT / "multiview_fused_scene.ply")
    print("Saved:", OUTPUT / "multiview_box_cloud.ply")
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
