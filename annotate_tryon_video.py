"""Render an MP4 video that applies garment warping AND annotates keypoints + 3D torso angles.

Uses MediaPipe PoseLandmarker on real human videos, and can optionally fall back to
Blender's ground-truth rig_keypoints_log.json for synthetic mannequin renders.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from pose_estimator import TORSO_CONNECTIONS, compute_torso_euler
from tryon_frame import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    ensure_pose_model,
    extract_garment_rgba,
    warp_and_blend_garment,
)
from tryon_video import smooth_landmarks

BLENDER_CONNECTIONS = [
    ("upper_arm.L", "upper_arm.R"),
    ("upper_arm.L", "thigh.L"),
    ("upper_arm.R", "thigh.R"),
    ("thigh.L", "thigh.R"),
    ("upper_arm.L", "forearm.L"),
    ("upper_arm.R", "forearm.R"),
    ("pelvis", "chest"),
    ("chest", "head"),
]


def annotate_mediapipe_frame(
    frame_bgr: np.ndarray,
    lm2d: list,
    euler: dict[str, float],
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw MediaPipe skeleton connections, keypoints, and torso orientation HUD."""
    h, w = frame_bgr.shape[:2]
    vis = frame_bgr.copy()

    for a, b in TORSO_CONNECTIONS:
        pa = (int(lm2d[a].x * w), int(lm2d[a].y * h))
        pb = (int(lm2d[b].x * w), int(lm2d[b].y * h))
        cv2.line(vis, pa, pb, (0, 230, 180), 3)

    for idx in range(11, 25):
        px, py = int(lm2d[idx].x * w), int(lm2d[idx].y * h)
        cv2.circle(vis, (px, py), 5, (255, 130, 40), -1)
        cv2.circle(vis, (px, py), 5, (255, 255, 255), 1)

    hud = (
        f"Frame {frame_idx + 1}/{total_frames} [MediaPipe] | "
        f"Yaw: {euler['yaw_deg']}  Pitch: {euler['pitch_deg']}  Roll: {euler['roll_deg']}"
    )
    cv2.rectangle(vis, (14, 14), (w - 14, 52), (20, 24, 32), -1)
    cv2.putText(vis, hud, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return vis


def annotate_rig_frame(
    frame_bgr: np.ndarray,
    rig_entry: dict,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw Blender rig bone keypoints and yaw HUD onto a frame."""
    h, w = frame_bgr.shape[:2]
    vis = frame_bgr.copy()
    bones = rig_entry["bones"]

    for a, b in BLENDER_CONNECTIONS:
        if a in bones and b in bones:
            pa = tuple(int(v) for v in bones[a]["head_2d_px"])
            pb = tuple(int(v) for v in bones[b]["head_2d_px"])
            cv2.line(vis, pa, pb, (0, 230, 180), 3)

    for bdata in bones.values():
        px, py = int(bdata["head_2d_px"][0]), int(bdata["head_2d_px"][1])
        cv2.circle(vis, (px, py), 5, (255, 130, 40), -1)
        cv2.circle(vis, (px, py), 5, (255, 255, 255), 1)

    hud = (
        f"Frame {frame_idx + 1}/{total_frames} [Rig GT] | "
        f"Yaw: {rig_entry['yaw_deg']} deg"
    )
    cv2.rectangle(vis, (14, 14), (w - 14, 52), (20, 24, 32), -1)
    cv2.putText(vis, hud, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    return vis


def rig_to_torso_landmarks(rig_entry: dict) -> dict[int, tuple[float, float, float]]:
    """Map Blender rig bone 2D/3D positions to MediaPipe torso landmark indices."""
    bones = rig_entry["bones"]
    ls = bones["upper_arm.L"]["head_2d_px"]
    rs = bones["upper_arm.R"]["head_2d_px"]
    lh = bones["thigh.L"]["head_2d_px"]
    rh = bones["thigh.R"]["head_2d_px"]
    # Ensure left/right in screen space match front-facing convention
    if rs[0] > ls[0]:
        ls, rs = rs, ls
        lh, rh = rh, lh
    return {
        LEFT_SHOULDER: (ls[0], ls[1], bones["upper_arm.L"]["head_3d"][1]),
        RIGHT_SHOULDER: (rs[0], rs[1], bones["upper_arm.R"]["head_3d"][1]),
        LEFT_HIP: (lh[0], lh[1], bones["thigh.L"]["head_3d"][1]),
        RIGHT_HIP: (rh[0], rh[1], bones["thigh.R"]["head_3d"][1]),
    }


def run(video_path: Path, garment_path: Path, out_path: Path, rig_log: Path | None) -> None:
    model_path = ensure_pose_model()
    garment_rgba = extract_garment_rgba(garment_path)

    rig_frames = []
    if rig_log and rig_log.exists():
        rig_frames = json.loads(rig_log.read_text()).get("frames", [])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_segmentation_masks=True,
        min_pose_detection_confidence=0.2,
        num_poses=1,
    )

    prev_landmarks = None
    mp_count = 0
    rig_count = 0
    frame_times = []
    frame_idx = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((frame_idx / fps) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks and result.pose_world_landmarks:
                mp_count += 1
                lm2d = result.pose_landmarks[0]
                lm3d = result.pose_world_landmarks[0]
                raw_lm = {
                    idx: (lm2d[idx].x * width, lm2d[idx].y * height, lm2d[idx].z)
                    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
                }
                prev_landmarks = smooth_landmarks(prev_landmarks, raw_lm, alpha=0.5)
                seg_mask = (
                    result.segmentation_masks[0].numpy_view()
                    if result.segmentation_masks
                    else np.ones((height, width), dtype=np.float32)
                )
                if seg_mask.shape[:2] != (height, width):
                    seg_mask = cv2.resize(
                        seg_mask, (width, height), interpolation=cv2.INTER_LINEAR
                    )
                blended = warp_and_blend_garment(
                    frame_bgr, garment_rgba, prev_landmarks, seg_mask
                )
                euler = compute_torso_euler(lm3d)
                out_frame = annotate_mediapipe_frame(
                    blended, lm2d, euler, frame_idx, total_frames
                )
            elif frame_idx < len(rig_frames):
                rig_count += 1
                rig_entry = rig_frames[frame_idx]
                raw_lm = rig_to_torso_landmarks(rig_entry)
                prev_landmarks = smooth_landmarks(prev_landmarks, raw_lm, alpha=0.7)
                full_mask = np.ones((height, width), dtype=np.float32)
                blended = warp_and_blend_garment(
                    frame_bgr, garment_rgba, prev_landmarks, full_mask
                )
                out_frame = annotate_rig_frame(blended, rig_entry, frame_idx, total_frames)
            else:
                out_frame = frame_bgr

            writer.write(out_frame)
            frame_times.append((time.perf_counter() - t0) * 1000.0)
            frame_idx += 1

    cap.release()
    writer.release()

    avg_ms = sum(frame_times) / max(len(frame_times), 1)
    print(
        f"Saved annotated video -> {out_path} | "
        f"MediaPipe: {mp_count}/{frame_idx}, Rig fallback: {rig_count}/{frame_idx} | "
        f"Avg: {avg_ms:.1f} ms/frame ({1000.0 / max(avg_ms, 1e-6):.1f} FPS)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotated try-on video renderer.")
    parser.add_argument(
        "--video", type=Path, default=Path("synth_output/rotating_character.mp4")
    )
    parser.add_argument("--garment", type=Path, default=Path("samples/garment.jpg"))
    parser.add_argument(
        "--out", type=Path, default=Path("synth_output/annotated_tryon.mp4")
    )
    parser.add_argument(
        "--rig-log", type=Path, default=Path("synth_output/rig_keypoints_log.json")
    )
    args = parser.parse_args()
    run(args.video, args.garment, args.out, args.rig_log)


if __name__ == "__main__":
    main()
