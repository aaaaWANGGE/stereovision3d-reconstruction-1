"""Generate a deterministic, non-repeating texture for stereo matching."""

from pathlib import Path

import cv2
import numpy as np


def main():
    output = Path(__file__).resolve().parent / "textures" / "box_texture.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20260727)
    size = 512
    image = np.full((size, size, 3), (45, 80, 210), dtype=np.uint8)

    # Random dots and short line segments provide unique local neighborhoods.
    for _ in range(260):
        center = tuple(rng.integers(8, size - 8, size=2).tolist())
        radius = int(rng.integers(2, 8))
        value = int(rng.choice([25, 60, 180, 235]))
        color = (value, value, value)
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)

    for _ in range(70):
        start = tuple(rng.integers(0, size, size=2).tolist())
        delta = rng.integers(-35, 36, size=2)
        end = tuple(np.clip(np.array(start) + delta, 0, size - 1).tolist())
        value = int(rng.choice([30, 240]))
        cv2.line(image, start, end, (value, value, value), 2, cv2.LINE_AA)

    cv2.putText(
        image,
        "STEREO-BOX-024L",
        (32, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "0.40 x 0.30 x 0.20 m",
        (38, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode texture")
    encoded.tofile(output)
    print("Saved:", output)


if __name__ == "__main__":
    main()

