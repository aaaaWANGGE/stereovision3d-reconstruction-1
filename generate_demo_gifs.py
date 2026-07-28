"""Generate demo GIFs from existing data for GitHub.

Creates:
  1. demo_pointcloud_rotate.gif — rotating 3D view of the extracted soil pile
  2. demo_pipeline.gif — pipeline stages animation
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
ASSETS = OUTPUT / "github_assets"

# ── Load point cloud ──────────────────────────────────────────────────────────

pcd = o3d.io.read_point_cloud(str(OUTPUT / "multiview_object_cloud.ply"))
points = np.asarray(pcd.points)
colors = np.asarray(pcd.colors) if pcd.has_colors() else None

# Center the cloud
center = points.mean(axis=0)
points_centered = points - center
zs = points_centered[:, 2]
z_norm = np.clip(zs / (zs.max() + 1e-6), 0, 1)

# Subsample for rendering speed
n_sample = min(8000, len(points))
idx = np.random.RandomState(42).choice(len(points), n_sample, replace=False)
pts = points_centered[idx]
z_sample = z_norm[idx]


def make_rotation_gif():
    print("Generating rotating point cloud GIF...")
    fig = plt.figure(figsize=(8, 8), facecolor="#1A1A2E")
    ax = fig.add_subplot(111, projection="3d", facecolor="#1A1A2E")

    ax.set_axis_off()
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(-0.35, 0.35)
    ax.set_zlim(-0.05, 0.25)

    # Ground plane
    xx, yy = np.meshgrid(np.linspace(-0.4, 0.4, 5), np.linspace(-0.4, 0.4, 5))
    ax.plot_wireframe(xx, yy, np.zeros_like(xx), color="#333355", lw=0.5, alpha=0.5)

    scatter = ax.scatter([], [], [], c=[], s=2, cmap="YlOrBr", alpha=0.8, rasterized=True)

    title_text = ax.text2D(0.5, 0.95, "", transform=ax.transAxes,
                           ha="center", fontsize=16, fontweight="bold",
                           color="white")
    info_text = ax.text2D(0.5, 0.02, "Soil Pile Point Cloud  |  11.309 L  |  1.045% Error",
                          transform=ax.transAxes, ha="center", fontsize=11,
                          color="#8888AA")

    frames = []
    angles = np.linspace(0, 360, 72, endpoint=False)  # 72 frames, 5° each
    elev_angles = np.concatenate([
        np.full(18, 25),      # hold at 25° for 1/4 turn
        np.linspace(25, 60, 18),  # rise to 60°
        np.linspace(60, 25, 18),  # lower back
        np.full(18, 25),      # hold again
    ])

    for i, (azim, elev) in enumerate(zip(angles, elev_angles)):
        ax.view_init(elev=elev, azim=azim)
        scatter.remove()
        scatter = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                             c=z_sample, s=2, cmap="YlOrBr", alpha=0.85, rasterized=True)
        title_text.set_text(f"3D Point Cloud — Extracted Soil Pile")
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())
        frames.append(Image.fromarray(frame))
        if i % 18 == 0:
            print(f"  frame {i + 1}/{len(angles)}")

    plt.close(fig)

    path = ASSETS / "demo_pointcloud_rotate.gif"
    frames[0].save(
        str(path), save_all=True, append_images=frames[1:],
        duration=80, loop=0, optimize=True
    )
    print(f"  -> {path.name}  ({len(frames)} frames)")


def make_pipeline_gif():
    """Animate the pipeline stages using text + color transitions."""
    print("Generating pipeline stages GIF...")

    stages = [
        ("1. Stereo Capture", "Left + Right Images\nfrom Spot's Front Cameras", "#E37222"),
        ("2. StereoSGBM", "Disparity Map → Depth Map\nZ = f·B / d", "#CC6600"),
        ("3. Point Cloud", "Pixel → Camera → World\nFour Viewpoints Fused", "#228B22"),
        ("4. Ground Removal", "RANSAC Plane Fitting\nSeparate Ground from Object", "#2277AA"),
        ("5. DBSCAN Clustering", "Find Soil Pile Core\n+ Recover Slope Edges", "#8822AA"),
        ("6. Height Grid", "5 mm Grid × Median Height\nFill Down to Ground", "#CC2288"),
        ("7. Voxel Integration", "Occupied Voxels × (5mm)³\n→ 11.309 Liters", "#E32222"),
        ("8. Result", "True: 11.428 L  |  Est: 11.309 L\nError: 1.045%", "#22AA22"),
    ]

    frames = []
    for i, (title, desc, color) in enumerate(stages):
        fig, ax = plt.subplots(1, 1, figsize=(10, 6), facecolor="#1A1A2E")
        ax.set_facecolor("#1A1A2E")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Progress bar
        progress = (i + 1) / len(stages)
        ax.add_patch(plt.Rectangle((1, 8.5), 8, 0.3, fc="#333355", ec="none"))
        ax.add_patch(plt.Rectangle((1, 8.5), 8 * progress, 0.3, fc=color, ec="none"))

        # Stage number
        ax.text(5, 9.5, f"Stage {i + 1} / {len(stages)}", ha="center", fontsize=11,
                color="#666688")

        # Title
        ax.text(5, 7.0, title, ha="center", va="center", fontsize=28, fontweight="bold",
                color=color)

        # Description
        ax.text(5, 5.0, desc, ha="center", va="center", fontsize=16, color="#CCCCDD",
                linespacing=1.6)

        # Arrow
        if i < len(stages) - 1:
            ax.text(5, 3.2, "▼", ha="center", fontsize=24, color="#444466")

        # Bottom label
        ax.text(5, 1.5, "Spot Stereo Vision · Irregular Soil Pile Volume Measurement",
                ha="center", fontsize=10, color="#555577")

        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())
        frames.append(Image.fromarray(frame))

        # Hold longer on first and last
        if i == 0 or i == len(stages) - 1:
            for _ in range(4):
                frames.append(Image.fromarray(frame.copy()))

        plt.close(fig)

    path = ASSETS / "demo_pipeline.gif"
    frames[0].save(
        str(path), save_all=True, append_images=frames[1:],
        duration=500, loop=0, optimize=True
    )
    print(f"  -> {path.name}  ({len(frames)} frames)")


if __name__ == "__main__":
    print("Generating demo GIFs...")
    make_rotation_gif()
    make_pipeline_gif()
    print("Done.")
