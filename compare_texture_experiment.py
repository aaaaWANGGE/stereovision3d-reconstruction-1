"""Compare plain-box and textured-box disparity validity."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
BASELINE = OUTPUT / "baseline_plain"

# Fixed scene and camera make these ROIs repeatable.
BOX_ROI = (250, 150, 490, 345)
TOP_SURFACE_ROI = (260, 158, 445, 230)


def validity_metrics(disparity):
    valid = disparity > 0

    def percent(roi):
        x1, y1, x2, y2 = roi
        return float(valid[y1:y2, x1:x2].mean() * 100.0)

    return {
        "whole_image_valid_percent": float(valid.mean() * 100.0),
        "box_roi_valid_percent": percent(BOX_ROI),
        "top_surface_valid_percent": percent(TOP_SURFACE_ROI),
    }


def main():
    baseline_path = BASELINE / "disparity.npy"
    textured_path = OUTPUT / "disparity.npy"
    if not baseline_path.exists():
        raise FileNotFoundError("Missing output/baseline_plain/disparity.npy")
    if not textured_path.exists():
        raise FileNotFoundError("Run stereo_depth.py on the textured images first")

    plain = validity_metrics(np.load(baseline_path))
    textured = validity_metrics(np.load(textured_path))
    comparison = {
        "plain_box": plain,
        "textured_box": textured,
        "improvement_percentage_points": {
            key: textured[key] - plain[key] for key in plain
        },
        "box_roi_xyxy": BOX_ROI,
        "top_surface_roi_xyxy": TOP_SURFACE_ROI,
    }

    report_path = OUTPUT / "texture_comparison.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, ensure_ascii=False, indent=2)

    print("=== Plain vs textured box ===")
    for key, label in (
        ("whole_image_valid_percent", "Whole image"),
        ("box_roi_valid_percent", "Box ROI"),
        ("top_surface_valid_percent", "Top surface"),
    ):
        gain = textured[key] - plain[key]
        print(
            f"{label}: {plain[key]:.1f}% -> {textured[key]:.1f}% "
            f"({gain:+.1f} percentage points)"
        )
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
