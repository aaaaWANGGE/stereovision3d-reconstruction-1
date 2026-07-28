"""Create a k-distance plot that supports DBSCAN parameter selection."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
MIN_POINTS = 18
SELECTED_EPS_M = 0.025


def main():
    cloud = o3d.io.read_point_cloud(str(OUTPUT / "03_non_ground.ply"))
    points = np.asarray(cloud.points)
    tree = o3d.geometry.KDTreeFlann(cloud)

    # The first returned neighbour is the query point itself, so request
    # MIN_POINTS + 1 and take the last distance.
    kth_distances = []
    for point in points:
        count, _, squared_distances = tree.search_knn_vector_3d(
            point, MIN_POINTS + 1
        )
        if count == MIN_POINTS + 1:
            kth_distances.append(squared_distances[-1] ** 0.5)

    kth_distances = np.asarray(kth_distances)
    sorted_distances = np.sort(kth_distances)
    percentiles = {
        str(value): float(np.percentile(kth_distances, value))
        for value in (25, 50, 75, 85, 90, 95, 98, 99)
    }
    core_like_percent = float(np.mean(kth_distances <= SELECTED_EPS_M) * 100)

    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(sorted_distances * 1000.0, linewidth=1.5)
    axis.axhline(
        SELECTED_EPS_M * 1000.0,
        color="tab:red",
        linestyle="--",
        label=f"selected eps = {SELECTED_EPS_M * 1000:.0f} mm",
    )
    axis.set_xlabel("Points sorted by 18th-neighbour distance")
    axis.set_ylabel("18th-neighbour distance (mm)")
    axis.set_title("DBSCAN k-distance curve")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    plot_path = OUTPUT / "dbscan_k_distance.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    report = {
        "point_count": int(len(points)),
        "voxel_size_m": 0.006,
        "min_points": MIN_POINTS,
        "selected_eps_m": SELECTED_EPS_M,
        "18th_neighbor_distance_percentiles_m": percentiles,
        "points_with_18th_neighbor_inside_eps_percent": core_like_percent,
    }
    report_path = OUTPUT / "dbscan_parameter_analysis.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("=== DBSCAN parameter analysis ===")
    print(f"Points: {len(points)}")
    print(f"18-NN p90: {percentiles['90'] * 1000:.2f} mm")
    print(f"18-NN p95: {percentiles['95'] * 1000:.2f} mm")
    print(f"Selected eps: {SELECTED_EPS_M * 1000:.1f} mm")
    print(f"Core-like points at selected eps: {core_like_percent:.1f}%")
    print("Saved:", plot_path)
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
