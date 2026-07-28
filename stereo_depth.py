"""从 Webots 同步双目图像计算视差和深度。

核心关系：
    disparity = x_left - x_right
    depth = focal_length_px * baseline_m / disparity

前提是左右相机已经完成极线校正。同一空间点在两张图中应位于近似相同
的行，因此匹配算法只需要沿水平方向寻找对应像素。
"""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"


def read_image_unicode(path, flags):
    """Read an image when OpenCV cannot open a Unicode Windows path."""
    encoded = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(encoded, flags)


def write_image_unicode(path, image):
    """Write an image to a Unicode Windows path."""
    extension = path.suffix or ".png"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError(f"Failed to encode image: {path}")
    encoded.tofile(path)


def main():
    left_path = OUTPUT / "left.png"
    right_path = OUTPUT / "right.png"

    left = read_image_unicode(left_path, cv2.IMREAD_GRAYSCALE)
    right = read_image_unicode(right_path, cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise FileNotFoundError("Missing output/left.png or output/right.png")
    if left.shape != right.shape:
        raise ValueError("The left and right images must have the same size")

    # 1) 读取灰度图。
    # 双目匹配主要依赖局部亮度/纹理差异，灰度图能降低计算量。

    # 2) 配置 StereoSGBM。
    # 预计视差 d = fB/Z。当前 f≈554 px、B=0.1 m、Z≈1 m，
    # 所以箱子附近视差约为 55 px。numDisparities 取 96，既覆盖预计
    # 范围，又满足 OpenCV 要求的“16 的整数倍”。
    matcher_parameters = {
        "minDisparity": 0,
        "numDisparities": 16 * 6,
        "blockSize": 5,
        "P1": 8 * 5 * 5,
        "P2": 32 * 5 * 5,
        "disp12MaxDiff": 1,
        "uniquenessRatio": 8,
        "speckleWindowSize": 80,
        "speckleRange": 2,
        "preFilterCap": 31,
    }
    matcher = cv2.StereoSGBM_create(
        **matcher_parameters,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    # 3) 计算视差。
    # OpenCV 返回放大 16 倍的定点数，除以 16 得到带亚像素精度的视差。
    disparity = matcher.compute(left, right).astype(np.float32) / 16.0
    valid = disparity > 0
    np.save(OUTPUT / "disparity.npy", disparity)

    # 4) 仅为方便观察，把有效视差映射成彩色图。
    # 注意：彩色 PNG 不是原始测量值，后续计算必须使用 disparity.npy。
    visualization = np.zeros_like(disparity, dtype=np.uint8)
    if np.any(valid):
        low, high = np.percentile(disparity[valid], [2, 98])
        if high > low:
            clipped = np.clip(disparity, low, high)
            visualization[valid] = (
                255.0 * (clipped[valid] - low) / (high - low)
            ).astype(np.uint8)

    color = cv2.applyColorMap(visualization, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    write_image_unicode(OUTPUT / "disparity_color.png", color)

    # 5) 根据针孔双目模型将视差换算成米制深度。
    with (OUTPUT / "scene_parameters.json").open(encoding="utf-8") as file:
        parameters = json.load(file)
    focal_px = float(parameters["focal_length_px"])
    baseline_m = float(parameters["baseline_m"])

    depth = np.full_like(disparity, np.nan, dtype=np.float32)
    depth[valid] = focal_px * baseline_m / disparity[valid]
    np.save(OUTPUT / "depth_sgbm_m.npy", depth)

    # 6) 生成一张便于汇报的“输入—输出”总览图。
    left_color = read_image_unicode(left_path, cv2.IMREAD_COLOR)
    right_color = read_image_unicode(right_path, cv2.IMREAD_COLOR)
    panels = []
    for title, panel in (
        ("LEFT IMAGE", left_color),
        ("RIGHT IMAGE", right_color),
        ("SGBM DISPARITY", color),
    ):
        panel = panel.copy()
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 38), (0, 0, 0), -1)
        cv2.putText(
            panel,
            title,
            (14, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel)
    overview = np.hstack(panels)
    write_image_unicode(OUTPUT / "stereo_overview.png", overview)

    with (OUTPUT / "sgbm_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(matcher_parameters, file, ensure_ascii=False, indent=2)

    expected_disparity = focal_px * baseline_m / 1.0
    print("=== StereoSGBM processing report ===")
    print(f"Image size: {left.shape[1]} x {left.shape[0]}")
    print(f"Focal length: {focal_px:.2f} px")
    print(f"Baseline: {baseline_m:.3f} m")
    print(f"Expected disparity at 1 m: {expected_disparity:.2f} px")
    print(f"Valid disparity pixels: {valid.mean() * 100:.1f}%")
    if np.any(valid):
        print(
            "Disparity range:",
            f"{np.percentile(disparity[valid], 2):.2f}",
            "to",
            f"{np.percentile(disparity[valid], 98):.2f}",
            "pixels",
        )
    print("Saved:", OUTPUT / "disparity_color.png")
    print("Saved:", OUTPUT / "disparity.npy")
    print("Saved:", OUTPUT / "depth_sgbm_m.npy")
    print("Saved:", OUTPUT / "stereo_overview.png")


if __name__ == "__main__":
    main()
