"""Generate 5 core display images from existing experimental data.

Output: output/github_assets/
  02_stereo_depth_combo.png   — left, right, disparity, depth error
  03_four_view_fusion.png     — 4 camera poses + fused scene + object cloud
  04_height_field_result.png  — height grid with 11.309L / 11.428L / 1.045%
  05_camera_coordinate.png    — Spot body, camera mount, T_WB/T_BC/T_WC
  06_failure_fix_comparison.png — ~24% error (raw OBB) vs 1.045% (final)
"""

import json
import math
from pathlib import Path

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from matplotlib.patches import Arc, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
ASSETS = OUTPUT / "github_assets"
MULTIVIEW = OUTPUT / "multiview"
MANIFEST_PATH = MULTIVIEW / "manifest.json"
VIEWS = ["view_00_front", "view_01_right", "view_02_back", "view_03_left"]
VIEW_LABELS = ["Front", "Right", "Back", "Left"]

ASSETS.mkdir(parents=True, exist_ok=True)

manifest = json.loads(MANIFEST_PATH.read_text())
irregular_report = json.loads((OUTPUT / "irregular_volume_report.json").read_text())
fusion_report = json.loads((OUTPUT / "multiview_fusion_report.json").read_text())
box_report = json.loads((OUTPUT / "automatic_pipeline_report.json").read_text())

TRUE_V = irregular_report["true_volume_liters"]
EST_V = irregular_report["voxel_volume_liters"]
ERR_PCT = irregular_report["voxel_relative_error_percent"]

# ── helpers ──────────────────────────────────────────────────────────────────

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))

def try_font(size=20):
    for name in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()

FONT = try_font(20)
FONT_SM = try_font(14)
FONT_LG = try_font(28)

# ═══════════════════════════════════════════════════════════════════════════════
# Image 2: Stereo input & depth result combo
# ═══════════════════════════════════════════════════════════════════════════════

def make_stereo_combo():
    front = MULTIVIEW / "view_00_front"
    left = load_rgb(front / "left.png")
    right = load_rgb(front / "right.png")
    disp = load_rgb(front / "disparity_color.png")
    gt_depth = load_rgb(front / "ground_truth_depth.png")

    # Load SGBM depth for error map
    depth_sgbm = np.load(front / "depth_sgbm_m.npy")
    gt_bin = np.fromfile(front / "ground_truth_depth_m.bin", dtype=np.float32).reshape(480, 640)
    valid = (depth_sgbm > 0) & (gt_bin > 0)
    error = np.full_like(depth_sgbm, np.nan, dtype=np.float32)
    error[valid] = np.abs(depth_sgbm[valid] - gt_bin[valid])

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    titles = ["Left Image", "Right Image", "Disparity (SGBM)",
              "Ground Truth Depth", "SGBM Depth", "|Error| (m)"]
    imgs = [left, right, disp, gt_depth, depth_sgbm, error]

    for ax, img, title in zip(axes.flat, imgs, titles):
        ax.imshow(img, cmap="inferno" if len(img.shape) == 2 else None)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")

    for idx, (img, title) in enumerate(zip(imgs[3:], titles[3:])):
        if idx == 2:
            im = axes.flat[5].imshow(error, cmap="hot")
            cbar = fig.colorbar(im, ax=axes.flat[5], fraction=0.046, pad=0.04)
            cbar.set_label("Absolute Error (m)", fontsize=10)

    # Add a false-color SGBM depth
    depth_vis = depth_sgbm.copy()
    depth_vis[depth_vis <= 0] = np.nan
    im = axes.flat[4].imshow(depth_vis, cmap="viridis")
    cbar = fig.colorbar(im, ax=axes.flat[4], fraction=0.046, pad=0.04)
    cbar.set_label("Depth (m)", fontsize=10)

    fig.suptitle("Binocular Stereo Input & Depth Result — Front View", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ASSETS / "02_stereo_depth_combo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  -> 02_stereo_depth_combo.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Image 3: Four-view point cloud fusion
# ═══════════════════════════════════════════════════════════════════════════════

def make_four_view_fusion():
    fig = plt.figure(figsize=(20, 10))

    # --- Subplot A: top-down view of camera positions + object ---
    ax_a = fig.add_subplot(2, 3, (1, 2))
    ax_a.set_aspect("equal")

    camera_positions = []
    for v in manifest["views"]:
        pos = np.array(v["camera_position_world_m"])
        camera_positions.append(pos)
        ax_a.plot(pos[0], pos[1], "s", markersize=10, zorder=5)
        # Draw a small arrow indicating viewing direction
        rot = np.array(v["camera_rotation_world_from_local"]).reshape(3, 3)
        forward = rot[:, 2]
        yaw = math.atan2(forward[0], forward[2])
        dx = 0.08 * math.sin(yaw)
        dy = -0.08 * math.cos(yaw)
        ax_a.arrow(pos[0], pos[1], dx, dy, head_width=0.03, head_length=0.04,
                   fc="black", ec="black", zorder=5)

    soil_center = [0.7 + 0.3, -0.24 + 0.25]  # translation + half soil extents approx
    ax_a.add_patch(plt.Circle((0.93, 0.01), 0.35, ec="saddlebrown", fc="sandybrown",
                              alpha=0.4, lw=2, ls="--", label="Soil Pile Region"))
    ax_a.set_xlim(-0.4, 2.4)
    ax_a.set_ylim(-1.5, 1.5)
    ax_a.set_xlabel("X (m)")
    ax_a.set_ylabel("Y (m)")
    ax_a.set_title("Top-Down: Camera Positions & Viewing Directions", fontsize=13, fontweight="bold")
    ax_a.legend(loc="lower right")
    ax_a.grid(True, alpha=0.3)

    # --- Subplot B: fused scene point cloud (projection) ---
    ax_b = fig.add_subplot(2, 3, 3)
    fused = load_ply_xyz(OUTPUT / "multiview_fused_scene.ply")
    xs, ys, zs = fused[:, 0], fused[:, 1], fused[:, 2]
    z_clip = np.clip(zs, 0, 0.3)
    ax_b.scatter(xs, ys, c=z_clip, s=0.05, cmap="viridis", rasterized=True)
    ax_b.set_aspect("equal")
    ax_b.set_title("Fused Scene Point Cloud\n(colored by height)", fontsize=13, fontweight="bold")
    ax_b.set_xlabel("X (m)")
    ax_b.set_ylabel("Y (m)")

    # --- Subplot C: extracted soil pile point cloud ---
    ax_c = fig.add_subplot(2, 3, 5)
    obj = load_ply_xyz(OUTPUT / "multiview_object_cloud.ply")
    xs_o, ys_o, zs_o = obj[:, 0], obj[:, 1], obj[:, 2]
    z_clip_o = np.clip(zs_o, 0, 0.2)
    ax_c.scatter(xs_o, ys_o, c=z_clip_o, s=0.5, cmap="YlOrBr", rasterized=True)
    ax_c.set_aspect("equal")
    ax_c.set_title("Extracted Soil Pile Point Cloud\n(colored by height)", fontsize=13, fontweight="bold")
    ax_c.set_xlabel("X (m)")
    ax_c.set_ylabel("Y (m)")

    # --- Subplot D: object point cloud 3D view ---
    ax_d = fig.add_subplot(2, 3, 6, projection="3d")
    sample = obj[::10] if len(obj) > 5000 else obj
    ax_d.scatter(sample[:, 0], sample[:, 1], sample[:, 2],
                 c=np.clip(sample[:, 2], 0, 0.2), s=0.3, cmap="YlOrBr", rasterized=True)
    ax_d.set_xlabel("X"); ax_d.set_ylabel("Y"); ax_d.set_zlabel("Z")
    ax_d.set_title("3D Object Point Cloud", fontsize=13, fontweight="bold")

    # --- Subplot E: side projection ---
    ax_e = fig.add_subplot(2, 3, 4)
    ax_e.scatter(xs_o, zs_o, c=zs_o, s=0.5, cmap="YlOrBr", rasterized=True)
    ax_e.set_aspect("equal")
    ax_e.set_title("Side View — Soil Pile Profile", fontsize=13, fontweight="bold")
    ax_e.set_xlabel("X (m)")
    ax_e.set_ylabel("Z (m)")

    fig.suptitle("Four-View Point Cloud Fusion & Object Extraction", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ASSETS / "03_four_view_fusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  -> 03_four_view_fusion.png")


def load_ply_xyz(path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points)


# ═══════════════════════════════════════════════════════════════════════════════
# Image 4: Height field with final result numbers
# ═══════════════════════════════════════════════════════════════════════════════

def make_height_result():
    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(18, 7),
                                      gridspec_kw={"width_ratios": [1.6, 1]})

    # Height field from irregular_volume.py data
    obj = load_ply_xyz(OUTPUT / "multiview_object_cloud.ply")
    xs, ys, zs = obj[:, 0], obj[:, 1], obj[:, 2]
    ground_z = 0.0

    # Build height grid in object frame
    from irregular_volume import object_frame
    rotation = object_frame(obj[:, :2])
    local_xy = obj[:, :2] @ rotation
    voxel_m = 0.005
    low = np.percentile(local_xy, 0.5, axis=0) - voxel_m
    high = np.percentile(local_xy, 99.5, axis=0) + voxel_m
    shape = np.ceil((high - low) / voxel_m).astype(int)
    indices = np.floor((local_xy - low) / voxel_m).astype(int)
    inside = np.all((indices >= 0) & (indices < shape), axis=1)
    indices = indices[inside]
    heights = np.clip(obj[inside, 2] - ground_z, 0.0, None)

    grid = np.full((shape[1], shape[0]), np.nan, dtype=np.float32)
    flat = indices[:, 1] * shape[0] + indices[:, 0]
    order = np.argsort(flat)
    sorted_flat = flat[order]
    sorted_h = heights[order]
    uniq, starts = np.unique(sorted_flat, return_index=True)
    for g, s in enumerate(starts):
        e = starts[g + 1] if g + 1 < len(starts) else len(sorted_h)
        grid.flat[uniq[g]] = np.quantile(sorted_h[s:e], 0.5)

    extent = [low[0], high[0], low[1], high[1]]
    im = ax_h.imshow(grid, origin="lower", extent=extent, cmap="YlOrBr", aspect="equal")
    ax_h.set_title("2D Height Field (Top View)", fontsize=14, fontweight="bold")
    ax_h.set_xlabel("Local X (m)")
    ax_h.set_ylabel("Local Y (m)")
    cbar = fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)
    cbar.set_label("Height Above Ground (m)", fontsize=11)

    # Right panel: three big numbers
    ax_t.axis("off")
    y_positions = [0.72, 0.48, 0.24]
    values = [f"{TRUE_V:.3f} L", f"{EST_V:.3f} L", f"{ERR_PCT:.3f}%"]
    labels = ["Ground Truth Volume", "Estimated Volume", "Relative Error"]
    colors = ["#333333", "#E37222", "#228B22"]
    sizes = [36, 40, 48]

    for y, val, lbl, clr, sz in zip(y_positions, values, labels, colors, sizes):
        ax_t.text(0.5, y + 0.08, lbl, ha="center", va="bottom", fontsize=14,
                  color="#666666", fontweight="normal")
        ax_t.text(0.5, y, val, ha="center", va="center", fontsize=sz,
                  color=clr, fontweight="bold")

    ax_t.text(0.5, 0.05, f"Voxel: 5 mm  |  Occupied Voxels: 90,470\n"
                          f"Method: SGBM → Fusion → RANSAC → DBSCAN → Height Grid → Voxel Integration",
              ha="center", va="center", fontsize=10, color="#888888")

    fig.suptitle("Volume Measurement — Final Result", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS / "04_height_field_result.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  -> 04_height_field_result.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Image 5: Camera installation & coordinate relationship diagram
# ═══════════════════════════════════════════════════════════════════════════════

def make_camera_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 2.0)
    ax.set_ylim(-0.3, 1.4)

    # Spot body (simplified rectangle)
    body = mpatches.FancyBboxPatch((-0.35, 0.58), 0.7, 0.18, boxstyle="round,pad=0.05",
                                    fc="gold", ec="darkgoldenrod", lw=2, zorder=2)
    ax.add_patch(body)
    ax.text(0.0, 0.67, "Spot Body\n(Center of Mass)", ha="center", va="center",
            fontsize=9, fontweight="bold")

    # Leg stubs
    for dx in [-0.25, -0.1, 0.1, 0.25]:
        ax.plot([dx, dx], [0.58, 0.0], "k-", lw=3, zorder=1)
        ax.plot(dx, 0.0, "ko", ms=5, zorder=1)

    # Ground plane
    ax.axhline(y=0.0, color="saddlebrown", lw=3, alpha=0.5)
    ax.text(1.8, 0.02, "Ground", fontsize=10, color="saddlebrown")

    # Camera mount
    cam_origin = np.array([0.58 + (-0.45), 0.18 + 0.624])  # translation + Spot position
    # Spot at (-0.45, 0.624), camera forward 0.58, up 0.18
    body_origin = np.array([-0.45, 0.624])
    cam_pos = body_origin + np.array([0.58, 0.18])
    ax.plot(cam_pos[0], cam_pos[1], "ro", ms=8, zorder=5)
    ax.annotate("Camera Optical Center\n(Left & Right)", cam_pos + np.array([0.08, 0.05]),
                fontsize=9, fontweight="bold", color="red",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    # Baseline
    baseline_left = cam_pos + np.array([0.0, -0.05])
    baseline_right = cam_pos + np.array([0.0, 0.05])
    ax.plot([baseline_left[0], baseline_right[0]],
            [baseline_left[1], baseline_right[1]], "r-", lw=4, zorder=5)
    ax.annotate("Baseline B = 0.10 m", (cam_pos[0] + 0.05, cam_pos[1] - 0.08),
                fontsize=9, color="red", fontstyle="italic")

    # Forward offset arrow
    ax.annotate("", xy=(cam_pos[0], body_origin[1]),
                xytext=(body_origin[0], body_origin[1]),
                arrowprops=dict(arrowstyle="<->", color="blue", lw=2))
    ax.text(0.0, 0.72, "Forward\noffset\n0.58 m", ha="center", va="bottom",
            fontsize=9, color="blue")

    # Height offset arrow
    ax.annotate("", xy=(cam_pos[0], cam_pos[1]),
                xytext=(cam_pos[0], body_origin[1]),
                arrowprops=dict(arrowstyle="<->", color="blue", lw=2))
    ax.text(cam_pos[0] + 0.06, body_origin[1] + 0.04, "Height\noffset\n0.18 m",
            fontsize=9, color="blue", va="center")

    # Coordinate frames
    def draw_frame(origin, R, label, color, scale=0.20):
        for i, (axis_name, clr) in enumerate(zip(["X", "Y", "Z"], ["red", "green", "blue"])):
            direction = R[:, i] * scale
            ax.arrow(origin[0], origin[1], direction[0], direction[1],
                     head_width=0.015, head_length=0.025, fc=clr, ec=clr, lw=1.5, zorder=6)
        ax.text(origin[0] - 0.05, origin[1] - 0.05, label, fontsize=9,
                fontweight="bold", color=color, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    # World frame
    R_w = np.eye(3)
    draw_frame(np.array([-0.3, 1.15]), R_w, "{W} World", "black")

    # Body frame at Spot COM
    R_b = np.eye(3)
    draw_frame(body_origin, R_b, "{B} Body", "darkgoldenrod")

    # Camera frame
    # Camera pitch = 0.58 rad downward
    pitch = 0.58
    R_c = np.array([[1, 0, 0],
                    [0, math.cos(pitch), -math.sin(pitch)],
                    [0, math.sin(pitch), math.cos(pitch)]])
    draw_frame(cam_pos, R_c, "{C} Camera", "red")

    # Transform labels
    ax.annotate("$T_{WB}$", (0.05, 0.52), fontsize=11, fontweight="bold", color="darkgreen",
                bbox=dict(boxstyle="round", fc="lightgreen", alpha=0.6))
    ax.annotate("$T_{BC}$", (0.33, 0.88), fontsize=11, fontweight="bold", color="darkgreen",
                bbox=dict(boxstyle="round", fc="lightgreen", alpha=0.6))
    ax.annotate("$T_{WC} = T_{WB} \\cdot T_{BC}$", (0.6, 1.05), fontsize=11,
                fontweight="bold", color="darkgreen",
                bbox=dict(boxstyle="round", fc="lightgreen", alpha=0.6))

    # Field of view indication
    fov_half = 1.0472 / 2
    fov_dir_down = np.array([math.sin(pitch + fov_half), -math.cos(pitch + fov_half)])
    fov_dir_up = np.array([math.sin(pitch - fov_half), -math.cos(pitch - fov_half)])
    for direction in [fov_dir_down, fov_dir_up]:
        endpoint = cam_pos + direction * 0.9
        ax.plot([cam_pos[0], endpoint[0]], [cam_pos[1], endpoint[1]],
                "gray", lw=1, ls="--", alpha=0.5)

    ax.text(1.6, 0.35, "Camera FOV\n~60° horizontal", fontsize=8, color="gray")

    # Soil pile region
    ax.add_patch(mpatches.FancyBboxPatch((0.6, 0.0), 0.6, 0.19, boxstyle="round,pad=0.02",
                                          fc="sandybrown", ec="saddlebrown", lw=1.5, alpha=0.5, zorder=0))
    ax.text(0.9, 0.10, "Soil\nPile", ha="center", va="center", fontsize=9, fontweight="bold",
            color="saddlebrown")

    ax.set_title("Camera Installation & Coordinate Frames on Spot", fontsize=15, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(ASSETS / "05_camera_coordinate.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  -> 05_camera_coordinate.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Image 6: Failure/fix comparison
# ═══════════════════════════════════════════════════════════════════════════════

def make_failure_comparison():
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    ax.axis("off")

    # Layout: two columns, three rows
    col_labels = ["Before Fix", "After Fix"]
    row_labels = ["Problem", "Method", "Result"]
    cell_text = [
        [
            "• Robot body visible in camera view\n"
            "• Back/left viewpoints missed soil pile\n"
            "• Camera optical center confused\n  with body center of mass\n"
            "• Single viewpoint → large blind zones",
            "• Four orthogonal viewpoints\n  (front/right/back/left)\n"
            "• Correct camera extrinsics:\n"
            "  T_WC = T_WB × T_BC\n"
            "• Forward offset 0.58 m accounted\n"
            "• Height offset 0.18 m accounted"
        ],
        [
            "Raw minimal OBB on box:\n"
            "• 29.59 L estimated vs 24.00 L true\n"
            "• Relative error: 23.29%\n"
            "• No ground removal\n"
            "• No DBSCAN clustering",
            "Full pipeline:\n"
            "StereoSGBM → 4-view fusion →\n"
            "RANSAC ground removal →\n"
            "DBSCAN clustering →\n"
            "Height field → Voxel integration"
        ],
        [
            "Volume Error: ~24%\n"
            "Unable to separate\n"
            "object from background\n"
            "System-level failure:\n"
            "  pose + viewpoint issue",
            "True: 11.428 L\n"
            "Estimated: 11.309 L\n"
            "Relative Error: 1.045%\n\n"
            "System-level fix:\n"
            "  correct extrinsics +\n"
            "  multi-view coverage"
        ]
    ]

    # Draw boxes
    col_width = 0.42
    row_height = 0.28
    x_starts = [0.06, 0.52]
    y_starts = [0.68, 0.38, 0.08]

    colors_bg = ["#FFE4E1", "#E0F5E0"]  # before=pink, after=green

    for col_idx, (x0, bg) in enumerate(zip(x_starts, colors_bg)):
        for row_idx, y0 in enumerate(y_starts):
            rect = mpatches.FancyBboxPatch((x0, y0), col_width, row_height - 0.03,
                                            boxstyle="round,pad=0.02",
                                            fc=bg, ec="gray", lw=1.5, alpha=0.6)
            ax.add_patch(rect)
            ax.text(x0 + col_width / 2, y0 + row_height - 0.05, row_labels[row_idx],
                    ha="center", va="center", fontsize=13, fontweight="bold")
            ax.text(x0 + 0.02, y0 + row_height - 0.10, cell_text[row_idx][col_idx],
                    ha="left", va="top", fontsize=10, fontfamily="monospace")

    # Big arrow
    ax.annotate("", xy=(0.50, 0.50), xytext=(0.48, 0.50),
                xycoords="figure fraction", textcoords="figure fraction",
                arrowprops=dict(arrowstyle="->", lw=3, color="darkorange"))
    ax.text(0.49, 0.52, "FIX", transform=fig.transFigure, fontsize=14,
            fontweight="bold", color="darkorange", ha="center")

    ax.set_title("From System-Level Failure to Working Solution",
                 fontsize=15, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(ASSETS / "06_failure_fix_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  -> 06_failure_fix_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating GitHub/PPT assets...")
    make_stereo_combo()
    make_four_view_fusion()
    make_height_result()
    make_camera_diagram()
    make_failure_comparison()
    print(f"\nAll assets saved to {ASSETS}")
