"""Generate the Spot-mounted stereo version of the existing soil-pile world."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "worlds" / "stereo_soil_pile_multiview.wbt"
TARGET = ROOT / "worlds" / "spot_stereo_soil_pile.wbt"

SPOT_HEADER = (
    'EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/'
    'projects/robots/boston_dynamics/spot/protos/Spot.proto"\n'
)

SPOT_NODE = r'''
Spot {
  translation -0.45 -0.24 0.624
  name "spot_stereo_robot"
  controller "spot_stereo_capture"
  supervisor TRUE
  customData "{\"object_name\":\"soil_pile\",\"true_volume_m3\":0.01142813469353262,\"height_grid\":{\"nx\":51,\"ny\":41,\"dx_m\":0.012,\"dy_m\":0.012,\"max_height_m\":0.18605656031493922}}"
  middleExtension [
    # Spot.proto rotates extension nodes into its payload frame.  This inverse
    # rotation restores the normal robot frame: +X front, +Y left, +Z up.
    Pose {
      rotation 0.577350 -0.577354 -0.577346 -2.094389
      children [
        Pose {
          # Push the optical center ahead of Spot's body.  This prevents the
          # downward-looking cameras from imaging the robot's own yellow shell.
          translation 0.58 0 0.18
          rotation 0 1 0 0.58
          children [
            Shape {
              appearance PBRAppearance {
                baseColor 0.05 0.08 0.12
                roughness 0.35
                metalness 0.4
              }
              geometry Box { size 0.10 0.24 0.08 }
            }
            Camera {
              translation 0 0.05 0
              name "left_camera"
              fieldOfView 1.0472
              width 640
              height 480
              near 0.05
              far 10
            }
            Camera {
              translation 0 -0.05 0
              name "right_camera"
              fieldOfView 1.0472
              width 640
              height 480
              near 0.05
              far 10
            }
            RangeFinder {
              translation 0 0.05 0
              name "ground_truth_depth"
              fieldOfView 1.0472
              width 640
              height 480
              minRange 0.05
              maxRange 10
            }
          ]
        }
      ]
    }
  ]
}
'''


def find_node_end(text, start):
    depth = 0
    opened = False
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
            opened = True
        elif text[index] == "}":
            depth -= 1
            if opened and depth == 0:
                return index + 1
    raise ValueError("Unbalanced Robot node in source world")


def main():
    text = SOURCE.read_text(encoding="utf-8")
    if "Spot.proto" not in text:
        insert_at = text.find("\n\n", text.find("EXTERNPROTO"))
        text = text[: insert_at + 2] + SPOT_HEADER + text[insert_at + 2 :]

    robot_start = text.rfind("\nRobot {")
    if robot_start < 0:
        raise ValueError("Could not find the fixed stereo Robot node")
    robot_start += 1
    robot_end = find_node_end(text, robot_start)
    generated = text[:robot_start] + SPOT_NODE.strip() + text[robot_end:]
    TARGET.write_text(generated, encoding="utf-8")
    print("Generated:", TARGET)


if __name__ == "__main__":
    main()
