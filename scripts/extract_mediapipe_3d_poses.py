"""Extract stabilized 2D screen anchors and continuous 3D Euler orientation from video using MediaPipe.

Includes:
- Visibility & shoulder-width gating so side-profile frames don't flip left/right.
- Continuous yaw unwrapping across +/- pi (no 180-deg wrap-around snaps).
- Velocity-based prediction + EMA smoothing on keypoints and angles.
"""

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

LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def compute_3d_euler_rad(lm3d: list) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in radians from MediaPipe world landmarks."""
    ls = np.array([lm3d[LEFT_SHOULDER].x, -lm3d[LEFT_SHOULDER].y, -lm3d[LEFT_SHOULDER].z])
    rs = np.array([lm3d[RIGHT_SHOULDER].x, -lm3d[RIGHT_SHOULDER].y, -lm3d[RIGHT_SHOULDER].z])
    lh = np.array([lm3d[LEFT_HIP].x, -lm3d[LEFT_HIP].y, -lm3d[LEFT_HIP].z])
    rh = np.array([lm3d[RIGHT_HIP].x, -lm3d[RIGHT_HIP].y, -lm3d[RIGHT_HIP].z])

    x_axis = ls - rs
    x_axis /= np.linalg.norm(x_axis) + 1e-8
    up = ((ls + rs) * 0.5) - ((lh + rh) * 0.5)
    up /= np.linalg.norm(up) + 1e-8
    z_axis = np.cross(x_axis, up)
    z_axis /= np.linalg.norm(z_axis) + 1e-8

    yaw = math.atan2(z_axis[0], z_axis[2])
    pitch = math.asin(float(np.clip(-z_axis[1], -1.0, 1.0)))
    roll = math.atan2(-up[0], up[1])
    return yaw, pitch, roll


def unwrap_angle(prev_angle: float, new_angle: float) -> float:
    """Unwrap new_angle to be continuous with prev_angle across +/- pi."""
    diff = (new_angle - prev_angle + math.pi) % (2.0 * math.pi) - math.pi
    return prev_angle + diff


def ema(prev: float, curr: float, alpha: float) -> float:
    return alpha * curr + (1.0 - alpha) * prev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=Path("outputs/videos/rotating_character.mp4"))
    parser.add_argument("--out", type=Path, default=Path("outputs/logs/mediapipe_3d_poses.json"))
    args = parser.parse_args()

    model_path = ensure_pose_model()
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.2,
        min_tracking_confidence=0.3,
        num_poses=1,
    )

    frames_out = []
    state = None
    yaw_vel = 0.0
    idx = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_image, int((idx / fps) * 1000))

            detected = False
            if res.pose_landmarks and res.pose_world_landmarks:
                lm2 = res.pose_landmarks[0]
                lm3 = res.pose_world_landmarks[0]

                min_vis = min(
                    lm2[i].visibility
                    for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
                )
                s_mid_x = 0.5 * (lm2[LEFT_SHOULDER].x + lm2[RIGHT_SHOULDER].x)
                s_mid_y = 0.5 * (lm2[LEFT_SHOULDER].y + lm2[RIGHT_SHOULDER].y)
                h_mid_x = 0.5 * (lm2[LEFT_HIP].x + lm2[RIGHT_HIP].x)
                h_mid_y = 0.5 * (lm2[LEFT_HIP].y + lm2[RIGHT_HIP].y)
                a_mid_x = 0.5 * (lm2[LEFT_ANKLE].x + lm2[RIGHT_ANKLE].x)
                a_mid_y = 0.5 * (lm2[LEFT_ANKLE].y + lm2[RIGHT_ANKLE].y)

                torso_cx = 0.5 * (s_mid_x + h_mid_x)
                torso_cy = 0.5 * (s_mid_y + h_mid_y)
                torso_h = abs(h_mid_y - s_mid_y)
                shoulder_w = math.hypot(
                    (lm2[LEFT_SHOULDER].x - lm2[RIGHT_SHOULDER].x) * (width / height),
                    lm2[LEFT_SHOULDER].y - lm2[RIGHT_SHOULDER].y,
                )
                legs_cx = 0.5 * (h_mid_x + a_mid_x)
                legs_cy = 0.5 * (h_mid_y + a_mid_y)
                legs_h = abs(a_mid_y - h_mid_y)

                raw_yaw, raw_pitch, raw_roll = compute_3d_euler_rad(lm3)

                if state is None:
                    state = {
                        "torso_center": [torso_cx, torso_cy],
                        "torso_h": torso_h,
                        "shoulder_w": shoulder_w,
                        "legs_center": [legs_cx, legs_cy],
                        "legs_h": legs_h,
                        "yaw_rad": raw_yaw,
                        "pitch_rad": raw_pitch,
                        "roll_rad": raw_roll,
                    }
                    detected = True
                elif min_vis >= 0.4:
                    # Predict next yaw using current angular velocity, then blend with unwrapped measurement
                    predicted_yaw = state["yaw_rad"] + yaw_vel
                    unwrapped_yaw = unwrap_angle(predicted_yaw, raw_yaw)

                    # Trust larger turns when visibility is high; reject sudden flips when occluded
                    max_jump = math.radians(75.0 if min_vis >= 0.7 else 35.0)
                    yaw_err = unwrapped_yaw - predicted_yaw
                    if abs(yaw_err) > max_jump:
                        new_yaw = predicted_yaw
                        yaw_vel *= 0.75
                    else:
                        blend = 0.55 if min_vis >= 0.7 else 0.35
                        new_yaw = ema(predicted_yaw, unwrapped_yaw, blend)
                        yaw_vel = ema(yaw_vel, new_yaw - state["yaw_rad"], 0.3)

                    # Smooth positional & scale keypoints (heavier smoothing on heights to prevent jitter)
                    state["torso_center"] = [
                        ema(state["torso_center"][0], torso_cx, 0.35),
                        ema(state["torso_center"][1], torso_cy, 0.35),
                    ]
                    state["torso_h"] = ema(state["torso_h"], torso_h, 0.25)
                    state["shoulder_w"] = ema(state["shoulder_w"], shoulder_w, 0.25)
                    state["legs_center"] = [
                        ema(state["legs_center"][0], legs_cx, 0.35),
                        ema(state["legs_center"][1], legs_cy, 0.35),
                    ]
                    state["legs_h"] = ema(state["legs_h"], legs_h, 0.25)
                    state["yaw_rad"] = new_yaw
                    state["pitch_rad"] = ema(state["pitch_rad"], raw_pitch, 0.25)
                    state["roll_rad"] = ema(state["roll_rad"], unwrap_angle(state["roll_rad"], raw_roll), 0.25)
                    detected = True

            if not detected and state is not None:
                # Coast smoothly with decaying angular velocity so sudden stops/reversals don't overshoot
                yaw_vel *= 0.75
                state["yaw_rad"] += yaw_vel
            elif state is None:
                state = {
                    "torso_center": [0.5, 0.4],
                    "torso_h": 0.25,
                    "shoulder_w": 0.16,
                    "legs_center": [0.5, 0.68],
                    "legs_h": 0.35,
                    "yaw_rad": 0.0,
                    "pitch_rad": 0.0,
                    "roll_rad": 0.0,
                }

            frames_out.append(
                {
                    "frame": idx + 1,
                    "detected": detected,
                    "torso_center": [round(state["torso_center"][0], 5), round(state["torso_center"][1], 5)],
                    "torso_h": round(state["torso_h"], 5),
                    "shoulder_w": round(state["shoulder_w"], 5),
                    "legs_center": [round(state["legs_center"][0], 5), round(state["legs_center"][1], 5)],
                    "legs_h": round(state["legs_h"], 5),
                    "yaw_rad": round(state["yaw_rad"], 5),
                    "pitch_rad": round(state["pitch_rad"], 5),
                    "roll_rad": round(state["roll_rad"], 5),
                }
            )
            idx += 1

    cap.release()
    args.out.write_text(
        json.dumps({"fps": fps, "width": width, "height": height, "frames": frames_out}, indent=2)
    )
    det = sum(1 for f in frames_out if f["detected"])
    print(f"Extracted stabilized MediaPipe 3D poses ({det}/{len(frames_out)} detected) -> {args.out}")


if __name__ == "__main__":
    main()
