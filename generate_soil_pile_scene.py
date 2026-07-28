"""Generate a textured Webots soil-pile scene with known discrete volume."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
TEXTURE_PATH = ROOT / "textures" / "soil_texture.png"
WORLD_PATH = ROOT / "worlds" / "stereo_soil_pile_multiview.wbt"

NX = 51
NY = 41
DX = 0.012
DY = 0.012
RADIUS_X = 0.28
RADIUS_Y = 0.21
MAX_HEIGHT = 0.18
ROTATION_RAD = math.radians(20)


def create_texture():
    rng = np.random.default_rng(20260728)
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    base = np.array([48, 82, 118], dtype=np.float32)  # BGR brown
    noise = rng.normal(0, 20, image.shape[:2])
    for channel, scale in enumerate((0.8, 1.0, 1.15)):
        image[:, :, channel] = np.clip(
            base[channel] * scale + noise, 10, 220
        ).astype(np.uint8)
    for _ in range(900):
        center = tuple(rng.integers(0, 512, 2).tolist())
        radius = int(rng.integers(1, 5))
        shade = int(rng.integers(25, 175))
        cv2.circle(image, center, radius, (shade, shade, shade), -1)
    TEXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode soil texture")
    encoded.tofile(TEXTURE_PATH)


def height_function(x, y):
    radius_squared = (x / RADIUS_X) ** 2 + (y / RADIUS_Y) ** 2
    if radius_squared >= 1.0:
        return 0.0
    # Smooth mound with zero slope near the boundary plus two small humps.
    base = MAX_HEIGHT * (1.0 - radius_squared) ** 2
    bump_a = 0.025 * math.exp(
        -((x - 0.07) ** 2 / 0.003 + (y + 0.035) ** 2 / 0.002)
    )
    bump_b = 0.014 * math.exp(
        -((x + 0.09) ** 2 / 0.004 + (y - 0.055) ** 2 / 0.003)
    )
    return base + bump_a + bump_b


def create_height_grid():
    xs = (np.arange(NX) - (NX - 1) / 2.0) * DX
    ys = (np.arange(NY) - (NY - 1) / 2.0) * DY
    heights = np.array(
        [[height_function(x, y) for x in xs] for y in ys],
        dtype=np.float64,
    )
    # ElevationGrid is piecewise bilinear. Integrate each cell using the
    # average of its four corner heights for an exact discrete-scene reference.
    cell_means = (
        heights[:-1, :-1]
        + heights[1:, :-1]
        + heights[:-1, 1:]
        + heights[1:, 1:]
    ) / 4.0
    volume = float(cell_means.sum() * DX * DY)
    return heights, volume


def create_world(heights, true_volume):
    height_text = "\n".join(
        "      " + " ".join(f"{value:.6f}" for value in row)
        for row in heights
    )
    origin_x = 1.0 - (NX - 1) * DX / 2.0
    origin_y = -(NY - 1) * DY / 2.0
    custom_data = json.dumps(
        {
            "object_name": "soil_pile",
            "true_volume_m3": true_volume,
            "height_grid": {
                "nx": NX,
                "ny": NY,
                "dx_m": DX,
                "dy_m": DY,
                "max_height_m": float(heights.max()),
            },
        },
        separators=(",", ":"),
    ).replace('"', '\\"')

    world = f"""#VRML_SIM R2025a utf8

EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/backgrounds/protos/TexturedBackground.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/backgrounds/protos/TexturedBackgroundLight.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/floors/protos/RectangleArena.proto"

WorldInfo {{ basicTimeStep 32 }}
Viewpoint {{
  orientation 0.338 0.916 0.216 2.05
  position 2.8 2.0 3.6
}}
TexturedBackground {{ }}
TexturedBackgroundLight {{ }}
RectangleArena {{ floorSize 4 5 }}

Solid {{
  translation {origin_x:.6f} {origin_y:.6f} 0
  rotation 0 0 1 {ROTATION_RAD:.6f}
  name "soil_pile"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{ url [ "../textures/soil_texture.png" ] }}
        textureTransform TextureTransform {{ scale 7 7 }}
        roughness 1
        metalness 0
      }}
      geometry ElevationGrid {{
        xDimension {NX}
        yDimension {NY}
        xSpacing {DX}
        ySpacing {DY}
        height [
{height_text}
        ]
        thickness 0.002
      }}
    }}
  ]
}}

Robot {{
  translation 0 0 0.55
  name "fixed_stereo_rig"
  controller "multiview_capture"
  supervisor TRUE
  customData "{custom_data}"
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor 0.08 0.12 0.18 roughness 0.4 }}
      geometry Box {{ size 0.08 0.22 0.08 }}
    }}
    Camera {{
      translation 0 0.05 0
      rotation 0 1 0 0.43
      name "left_camera"
      fieldOfView 1.0472
      width 640
      height 480
      near 0.05
      far 10
    }}
    Camera {{
      translation 0 -0.05 0
      rotation 0 1 0 0.43
      name "right_camera"
      fieldOfView 1.0472
      width 640
      height 480
      near 0.05
      far 10
    }}
    RangeFinder {{
      translation 0 0.05 0
      rotation 0 1 0 0.43
      name "ground_truth_depth"
      fieldOfView 1.0472
      width 640
      height 480
      minRange 0.05
      maxRange 10
    }}
  ]
  boundingObject Box {{ size 0.08 0.22 0.08 }}
}}
"""
    WORLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    WORLD_PATH.write_text(world, encoding="utf-8")


def main():
    create_texture()
    heights, volume = create_height_grid()
    create_world(heights, volume)
    print(f"Maximum soil height: {heights.max():.4f} m")
    print(f"Discrete true volume: {volume * 1000:.3f} L")
    print("Saved:", TEXTURE_PATH)
    print("Saved:", WORLD_PATH)


if __name__ == "__main__":
    main()
