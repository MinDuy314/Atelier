"""Keypoint and 3D pose estimation utility using MediaPipe PoseLandmarker."""

import argparse
import json
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from tryon_frame import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    ensure_pose_model,
)

# Subset of upper-body connections for clean skeleton visualization
TORSO_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 23),  # left torso
    (12, 24),  # right torso
    (23, 24),  # hips
    (11, 13),  # left upper arm
    (13, 15),  # left forearm
    (12, 14),  # right upper arm
    (14, 16),  # right forearm
]


def compute_torso_euler(world_landmarks: list) -> dict[str, float]:
    """Compute torso yaw, pitch, and roll (in degrees) from 3D world landmarks."""
    ls = np.array([world_landmarks[LEFT_SHOULDER].x, -world_landmarks[LEFT_SHOULDER].y, -world_landmarks[LEFT_SHOULDER].z])
    rs = np.array([world_landmarks[RIGHT_SHOULDER].x, -world_landmarks[RIGHT_SHOULDER].y, -world_landmarks[RIGHT_SHOULDER].z])
    lh = np.array([world_landmarks[LEFT_HIP].x, -world_landmarks[LEFT_HIP].y, -world_landmarks[LEFT_HIP].z])
    rh = np.array([world_landmarks[RIGHT_HIP].x, -world_landmarks[RIGHT_HIP].y, -world_landmarks[RIGHT_HIP].z])

    x_axis = ls - rs
    x_axis /= np.linalg.norm(x_axis) + 1e-8

    up_approx = ((ls + rs) * 0.5) - ((lh + rh) * 0.5)
    up_approx /= np.linalg.norm(up_approx) + 1e-8

    z_axis = np.cross(x_axis, up_approx)
    z_axis /= np.linalg.norm(z_axis) + 1e-8

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis) + 1e-8

    yaw = math.degrees(math.atan2(z_axis[0], z_axis[2]))
    pitch = math.degrees(math.asin(np.clip(-z_axis[1], -1.0, 1.0)))
    roll = math.degrees(math.atan2(x_axis[1], x_axis[0]))

    return {"yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2), "roll_deg": round(roll, 2)}


def estimate_pose(image_path: Path, out_img: Path, out_json: Path) -> None:
    model_path = ensure_pose_model()
    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks or not result.pose_world_landmarks:
        raise RuntimeError("No pose detected.")

    lm2d = result.pose_landmarks[0]
    lm3d = result.pose_world_landmarks[0]
    euler = compute_torso_euler(lm3d)

    # Draw skeleton & keypoints
    vis = frame_bgr.copy()
    for a, b in TORSO_CONNECTIONS:
        pa = (int(lm2d[a].x * w), int(lm2d[a].y * h))
        pb = (int(lm2d[b].x * w), int(lm2d[b].y * h))
        cv2.line(vis, pa, pb, (0, 220, 180), 3)

    for idx in range(11, 25):
        px, py = int(lm2d[idx].x * w), int(lm2d[idx].y * h)
        cv2.circle(vis, (px, py), 6, (255, 120, 40), -1)
        cv2.circle(vis, (px, py), 6, (255, 255, 255), 1)

    label = f"Yaw: {euler['yaw_deg']}  Pitch: {euler['pitch_deg']}  Roll: {euler['roll_deg']}"
    cv2.rectangle(vis, (16, 16), (480, 56), (20, 24, 32), -1)
    cv2.putText(vis, label, (26, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), vis)

    payload = {
        "torso_orientation": euler,
        "keypoints_2d": [
            {"id": i, "x": round(p.x, 4), "y": round(p.y, 4), "visibility": round(p.visibility, 3)}
            for i, p in enumerate(lm2d)
        ],
        "keypoints_3d_meters": [
            {"id": i, "x": round(p.x, 4), "y": round(p.y, 4), "z": round(p.z, 4)}
            for i, p in enumerate(lm3d)
        ],
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved pose visualization -> {out_img}")
    print(f"Saved 3D keypoints JSON -> {out_json}")
    print(f"Torso orientation: {euler}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Keypoint & 3D pose estimation.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument("--out-img", type=Path, default=Path("samples/pose_debug.png"))
    parser.add_argument("--out-json", type=Path, default=Path("samples/pose_keypoints.json"))
    args = parser.parse_args()
    estimate_pose(args.image, args.out_img, args.out_json)


if __name__ == "__main__":
    main()
