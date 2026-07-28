"""Estimate an irregular ground-supported object's volume by filled voxels.

The object may have multiple height levels. A top-height grid is built in the
object's own horizontal frame, filled down to the RANSAC ground plane, converted
to occupied voxels, and then converted to a watertight triangle mesh.
"""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from skimage import measure


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
VOXEL_M = 0.005
HEIGHT_CONSENSUS_QUANTILE = 0.5


def object_frame(points_xy):
    rectangle = cv2.minAreaRect(points_xy.astype(np.float32))
    corners = cv2.boxPoints(rectangle).astype(np.float64)
    edge_a = corners[1] - corners[0]
    edge_b = corners[2] - corners[1]
    axis_a = edge_a / np.linalg.norm(edge_a)
    axis_b = edge_b / np.linalg.norm(edge_b)
    return np.column_stack((axis_a, axis_b))


def build_height_grid(points, ground_height):
    rotation_2d = object_frame(points[:, :2])
    local_xy = points[:, :2] @ rotation_2d
    low = np.percentile(local_xy, 0.5, axis=0) - VOXEL_M
    high = np.percentile(local_xy, 99.5, axis=0) + VOXEL_M
    shape = np.ceil((high - low) / VOXEL_M).astype(int)

    indices = np.floor((local_xy - low) / VOXEL_M).astype(int)
    inside = np.all((indices >= 0) & (indices < shape), axis=1)
    indices = indices[inside]
    heights = np.clip(points[inside, 2] - ground_height, 0.0, None)

    grid = np.zeros((shape[1], shape[0]), dtype=np.float32)
    flat_indices = indices[:, 1] * shape[0] + indices[:, 0]
    # Use a robust multiview consensus height in each horizontal cell. Taking
    # the maximum lets one upward SGBM outlier fill an entire voxel column too
    # high and systematically overestimates volume.
    order = np.argsort(flat_indices)
    sorted_indices = flat_indices[order]
    sorted_heights = heights[order]
    unique_indices, starts = np.unique(sorted_indices, return_index=True)
    consensus_heights = np.empty(len(unique_indices), dtype=np.float32)
    for group_index, start in enumerate(starts):
        end = (
            starts[group_index + 1]
            if group_index + 1 < len(starts)
            else len(sorted_heights)
        )
        consensus_heights[group_index] = np.quantile(
            sorted_heights[start:end], HEIGHT_CONSENSUS_QUANTILE
        )
    grid.ravel()[unique_indices] = consensus_heights

    # Close one-cell holes caused by disparity gaps. Newly closed cells receive
    # the maximum neighbouring height, then a median filter suppresses spikes.
    # The mound tapers continuously to zero.  A 20 mm cutoff (useful for
    # block-like objects) removes much of its real footprint, so retain every
    # column at least one voxel high.  RANSAC has already removed the floor.
    mask = (grid >= VOXEL_M).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Retain the single physical mound and discard tiny isolated disparity
    # islands.  Besides improving robustness, this avoids non-manifold voxel
    # contacts caused by remote one-cell specks.
    component_count, component_labels, component_stats, _ = (
        cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
    )
    if component_count > 1:
        largest_label = 1 + int(
            np.argmax(component_stats[1:, cv2.CC_STAT_AREA])
        )
        closed_mask = (component_labels == largest_label).astype(np.uint8)
    neighbour_height = cv2.dilate(grid, kernel, iterations=1)
    grid[(closed_mask > 0) & (mask == 0)] = neighbour_height[
        (closed_mask > 0) & (mask == 0)
    ]
    smoothed = cv2.medianBlur(grid, 3)
    grid[closed_mask > 0] = smoothed[closed_mask > 0]
    grid[closed_mask == 0] = 0.0
    return grid, low, rotation_2d


def occupied_voxels(height_grid):
    occupied = set()
    rows, cols = np.nonzero(height_grid > 0)
    for row, col in zip(rows.tolist(), cols.tolist()):
        layers = max(1, int(np.rint(height_grid[row, col] / VOXEL_M)))
        for layer in range(layers):
            occupied.add((col, row, layer))
    return occupied


def voxel_surface_mesh(occupied, origin, rotation_2d, ground_height):
    vertex_offsets = (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    faces = (
        ((-1, 0, 0), (0, 4, 7, 3)),
        ((1, 0, 0), (1, 2, 6, 5)),
        ((0, -1, 0), (0, 1, 5, 4)),
        ((0, 1, 0), (3, 7, 6, 2)),
        ((0, 0, -1), (0, 3, 2, 1)),
        ((0, 0, 1), (4, 5, 6, 7)),
    )

    vertex_map = {}
    vertices_local = []
    triangles = []

    def vertex_id(grid_vertex):
        if grid_vertex not in vertex_map:
            vertex_map[grid_vertex] = len(vertices_local)
            vertices_local.append(grid_vertex)
        return vertex_map[grid_vertex]

    for voxel in occupied:
        i, j, k = voxel
        for neighbour_offset, quad in faces:
            neighbour = (
                i + neighbour_offset[0],
                j + neighbour_offset[1],
                k + neighbour_offset[2],
            )
            if neighbour in occupied:
                continue
            ids = []
            for corner_index in quad:
                offset = vertex_offsets[corner_index]
                ids.append(
                    vertex_id((i + offset[0], j + offset[1], k + offset[2]))
                )
            triangles.append((ids[0], ids[1], ids[2]))
            triangles.append((ids[0], ids[2], ids[3]))

    vertices_local = np.asarray(vertices_local, dtype=np.float64)
    local_xy = origin + vertices_local[:, :2] * VOXEL_M
    world_xy = local_xy @ rotation_2d.T
    world_z = ground_height + vertices_local[:, 2] * VOXEL_M
    vertices_world = np.column_stack((world_xy, world_z))

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices_world)
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    mesh.compute_vertex_normals()
    return mesh


def marching_cubes_mesh(occupied, origin, rotation_2d, ground_height):
    """Create a manifold isosurface from a padded binary occupancy grid."""
    occupied_array = np.asarray(list(occupied), dtype=np.int32)
    max_i, max_j, max_k = occupied_array.max(axis=0)
    # Array order is Z, Y, X. One empty-cell pad closes the surface on all sides.
    volume = np.zeros((max_k + 3, max_j + 3, max_i + 3), dtype=np.uint8)
    volume[
        occupied_array[:, 2] + 1,
        occupied_array[:, 1] + 1,
        occupied_array[:, 0] + 1,
    ] = 1
    vertices_zyx, faces, _, _ = measure.marching_cubes(
        volume,
        level=0.5,
        spacing=(VOXEL_M, VOXEL_M, VOXEL_M),
        allow_degenerate=False,
    )

    # Padding puts the first true voxel centre at one voxel. Subtract half a
    # voxel so the isosurface bounds align with the original voxel cells.
    local_xy = origin + vertices_zyx[:, [2, 1]] - 0.5 * VOXEL_M
    world_xy = local_xy @ rotation_2d.T
    world_z = ground_height + vertices_zyx[:, 0] - 0.5 * VOXEL_M
    vertices_world = np.column_stack((world_xy, world_z))

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices_world)
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.compute_vertex_normals()
    return mesh


def signed_mesh_volume(mesh):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    return float(abs(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0))


def repair_mesh(mesh):
    """Remove rare local self-intersections and fill the resulting tiny holes."""
    removed_triangles = 0
    for _ in range(6):
        intersections = np.asarray(mesh.get_self_intersecting_triangles())
        if not intersections.size:
            break
        triangle_indices = np.unique(intersections.reshape(-1))
        removed_triangles += int(len(triangle_indices))
        mesh.remove_triangles_by_index(triangle_indices.tolist())
        mesh.remove_unreferenced_vertices()
        tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        mesh = tensor_mesh.fill_holes().to_legacy()
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
    return mesh, removed_triangles


def main():
    cloud_path = OUTPUT / "multiview_box_cloud.ply"
    report_path = OUTPUT / "multiview_fusion_report.json"
    manifest_path = OUTPUT / "multiview" / "manifest.json"
    if not cloud_path.exists():
        raise FileNotFoundError("Run multiview_fusion.py first")

    cloud = o3d.io.read_point_cloud(str(cloud_path))
    points = np.asarray(cloud.points)
    with report_path.open(encoding="utf-8") as file:
        fusion_report = json.load(file)
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    ground_height = float(fusion_report["ground_height_m"])
    true_volume = float(manifest["true_volume_m3"])

    height_grid, origin, rotation_2d = build_height_grid(points, ground_height)
    occupied = occupied_voxels(height_grid)
    voxel_volume = len(occupied) * VOXEL_M**3

    # The exposed-face mesh is exactly the boundary of the occupied voxel
    # union. It is strictly watertight and its signed volume matches the voxel
    # integration, unlike a smoothed Marching Cubes surface that may introduce
    # tiny self-intersections around stepped cells.
    mesh = voxel_surface_mesh(occupied, origin, rotation_2d, ground_height)
    repaired_triangles = 0
    mesh_path = OUTPUT / "irregular_watertight_mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    mesh_volume = signed_mesh_volume(mesh)

    voxel_error = abs(voxel_volume - true_volume) / true_volume * 100.0
    mesh_error = abs(mesh_volume - true_volume) / true_volume * 100.0
    watertight = bool(mesh.is_watertight())

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(
        height_grid * 1000.0,
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
    )
    axis.set_title(f"Object height grid, voxel={VOXEL_M * 1000:.0f} mm")
    axis.set_xlabel("Object-frame X voxel")
    axis.set_ylabel("Object-frame Y voxel")
    figure.colorbar(image, ax=axis, label="Height above ground (mm)")
    figure.tight_layout()
    height_plot = OUTPUT / "irregular_height_grid.png"
    figure.savefig(height_plot, dpi=180)
    plt.close(figure)

    result = {
        "object_name": manifest.get("object_name", "unknown"),
        "voxel_size_m": VOXEL_M,
        "height_consensus_quantile": HEIGHT_CONSENSUS_QUANTILE,
        "occupied_voxels": len(occupied),
        "voxel_volume_liters": voxel_volume * 1000.0,
        "voxel_relative_error_percent": voxel_error,
        "mesh_vertices": len(mesh.vertices),
        "mesh_triangles": len(mesh.triangles),
        "mesh_repaired_intersecting_triangles": repaired_triangles,
        "mesh_is_watertight": watertight,
        "mesh_volume_liters": mesh_volume * 1000.0,
        "mesh_relative_error_percent": mesh_error,
        "true_volume_liters": true_volume * 1000.0,
    }
    result_path = OUTPUT / "irregular_volume_report.json"
    with result_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print("=== Irregular object volume ===")
    print(f"Object: {result['object_name']}")
    print(f"Voxel size: {VOXEL_M * 1000:.1f} mm")
    print(f"Occupied voxels: {len(occupied)}")
    print(
        f"Voxel integration: {voxel_volume * 1000:.2f} L, "
        f"error {voxel_error:.2f}%"
    )
    print(
        f"Watertight mesh: {watertight}, {len(mesh.triangles)} triangles, "
        f"{mesh_volume * 1000:.2f} L, error {mesh_error:.2f}%"
    )
    print(f"True volume: {true_volume * 1000:.2f} L")
    print("Saved:", height_plot)
    print("Saved:", mesh_path)
    print("Saved:", result_path)


if __name__ == "__main__":
    main()
