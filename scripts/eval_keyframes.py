"""Fast 8-keyframe visual inspection grid generator for Sample_1.mov and Sample_2.mov."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar import load_garment_bundle
from garment_ar.device_utils import get_torch_device, resolve_repo_path
from pose_estimator import compute_torso_euler


def _draw_pose_skeleton(img: np.ndarray, lm2d: list, euler: dict) -> np.ndarray:
    """Draw MediaPipe torso/arm/leg landmarks onto conditioning panel."""
    out = img.copy()
    h, w = out.shape[:2]
    edges = ((11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16))
    for a, b in edges:
        if a < len(lm2d) and b < len(lm2d):
            pa = (int(lm2d[a].x * w), int(lm2d[a].y * h))
            pb = (int(lm2d[b].x * w), int(lm2d[b].y * h))
            cv2.line(out, pa, pb, (0, 255, 220), 2, cv2.LINE_AA)
    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24):
        if idx < len(lm2d):
            pt = (int(lm2d[idx].x * w), int(lm2d[idx].y * h))
            cv2.circle(out, pt, 4, (255, 180, 40), -1, cv2.LINE_AA)
    yaw = euler.get("yaw_deg", 0.0)
    cv2.putText(out, f"yaw={yaw:.0f}deg", (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 240, 255), 2, cv2.LINE_AA)
    return out
from tryon_frame import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    PROXY_WIDTH,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    create_image_segmenter,
    ensure_pose_model,
    ensure_segmenter_model,
    extract_landmarks_dict,
    make_proxy_rgb,
    make_proxy_rgba,
    warp_and_blend_bundle,
)
from tryon_video import _extract_video_skin_masks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


CANONICAL_SLOTS = [
    ("Frontal Arms-Down", 0.00),
    ("T-Pose", 0.05),
    ("Raised Arms", 0.14),
    ("45-Deg Turn", 0.28),
    ("90-Deg Side", 0.44),
    ("Crossed Arms", 0.58),
    ("180-Deg Back", 0.78),
    ("Recovery", 0.92),
]


def _select_8_keyframes(video_path: Path, model_path: Path) -> list[tuple[str, int, np.ndarray]]:
    """Select 8 canonical keyframes covering frontal, T-pose, raised, 45°, 90°, crossed, 180° back, recovery."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Sample ~32 candidate frames uniformly across the video to match canonical poses quickly
    sample_indices = sorted({min(total - 1, max(0, int(round(i * (total - 1) / 31.0)))) for i in range(32)})
    candidates: list[tuple[int, np.ndarray, dict, dict]] = []

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(pose_opts) as lm:
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, fr = cap.read()
            if not ret:
                continue
            mp_img = make_proxy_rgb(fr, PROXY_WIDTH)
            res = lm.detect_for_video(mp_img, int((idx / fps) * 1000) + idx)
            if not res.pose_landmarks:
                continue
            lmd = extract_landmarks_dict(res.pose_landmarks[0], w, h)
            euler = compute_torso_euler(res.pose_world_landmarks[0]) if res.pose_world_landmarks else {}
            candidates.append((idx, fr, lmd, euler))
    cap.release()

    if not candidates:
        raise RuntimeError(f"No pose detected in sampled frames of {video_path}")

    used_idx: set[int] = set()

    def pick_best(score_fn, fallback_frac: float) -> tuple[int, np.ndarray]:
        best = None
        best_s = -1e9
        for idx, fr, lmd, euler in candidates:
            if idx in used_idx:
                continue
            s = float(score_fn(idx, lmd, euler))
            if s > best_s:
                best_s = s
                best = (idx, fr)
        if best is None:
            target = int(round(fallback_frac * (len(candidates) - 1)))
            best = (candidates[target][0], candidates[target][1])
        used_idx.add(best[0])
        return best

    results: list[tuple[str, int, np.ndarray]] = []
    # 1. Frontal Arms-Down (low yaw, wrists below shoulders, early frame)
    i0, f0 = pick_best(
        lambda idx, lm, e: -abs(e.get("yaw_deg", 0.0)) + (lm[LEFT_WRIST][1] + lm[RIGHT_WRIST][1] - lm[LEFT_SHOULDER][1] - lm[RIGHT_SHOULDER][1]) * 0.2 - idx * 0.1,
        0.0,
    )
    results.append(("1. Frontal", i0, f0))

    # 2. T-Pose (low yaw, wrists near shoulder Y, wide horizontal span)
    i1, f1 = pick_best(
        lambda idx, lm, e: -abs(e.get("yaw_deg", 0.0)) * 2.0 + abs(lm[LEFT_WRIST][0] - lm[RIGHT_WRIST][0]) - abs(lm[LEFT_WRIST][1] - lm[LEFT_SHOULDER][1]) * 1.5 - abs(lm[RIGHT_WRIST][1] - lm[RIGHT_SHOULDER][1]) * 1.5,
        0.08,
    )
    results.append(("2. T-Pose", i1, f1))

    # 3. Raised Arms (wrists above shoulders)
    i2, f2 = pick_best(
        lambda idx, lm, e: (lm[LEFT_SHOULDER][1] - lm[LEFT_WRIST][1]) + (lm[RIGHT_SHOULDER][1] - lm[RIGHT_WRIST][1]) - abs(e.get("yaw_deg", 0.0)),
        0.18,
    )
    results.append(("3. Raised Arms", i2, f2))

    # 4. 45-Deg Turn
    i3, f3 = pick_best(lambda idx, lm, e: -abs(abs(e.get("yaw_deg", 0.0)) - 45.0), 0.30)
    results.append(("4. 45-Deg Turn", i3, f3))

    # 5. 90-Deg Side Profile
    i4, f4 = pick_best(lambda idx, lm, e: -abs(abs(e.get("yaw_deg", 0.0)) - 90.0), 0.45)
    results.append(("5. 90-Deg Side", i4, f4))

    # 6. Crossed Arms in Front (wrists close horizontally & in front of torso)
    i5, f5 = pick_best(
        lambda idx, lm, e: -abs(lm[LEFT_WRIST][0] - lm[RIGHT_WRIST][0]) - abs(e.get("yaw_deg", 0.0)) * 1.5 - (lm[LEFT_WRIST][2] + lm[RIGHT_WRIST][2]) * 200.0,
        0.58,
    )
    results.append(("6. Crossed Arms", i5, f5))

    # 7. 180-Deg Back Turn
    i6, f6 = pick_best(lambda idx, lm, e: abs(e.get("yaw_deg", 0.0)), 0.78)
    results.append(("7. 180-Deg Back", i6, f6))

    # 8. Recovery (late frontal frame)
    i7, f7 = pick_best(lambda idx, lm, e: idx * 0.2 - abs(e.get("yaw_deg", 0.0)) * 2.0, 0.92)
    results.append(("8. Recovery", i7, f7))

    return results


def build_keyframe_grid(
    video_path: Path,
    out_grid_path: Path,
    bundle,
    model_path: Path,
    segmenter_path: Path | None,
    device,
    tile_h: int = 270,
) -> None:
    """Run `tryon_frame` pipeline on 8 canonical keyframes and save labeled 3-column grid."""
    t0 = time.perf_counter()
    keyframes = _select_8_keyframes(video_path, model_path)

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        output_segmentation_masks=True,
        num_poses=1,
    )
    seg_ctx = create_image_segmenter(segmenter_path, running_mode=vision.RunningMode.IMAGE)

    rows: list[np.ndarray] = []
    try:
        with vision.PoseLandmarker.create_from_options(pose_opts) as lm:
            for slot_label, f_idx, frame_bgr in keyframes:
                h, w = frame_bgr.shape[:2]
                mp_img = make_proxy_rgb(frame_bgr, PROXY_WIDTH)
                res = lm.detect(mp_img)
                if res.pose_landmarks:
                    lm2d = res.pose_landmarks[0]
                    lmd = extract_landmarks_dict(lm2d, w, h)
                    seg_mask = (
                        np.squeeze(res.segmentation_masks[0].numpy_view())
                        if res.segmentation_masks
                        else np.ones((h, w), dtype=np.float32)
                    )
                    if seg_mask.shape[:2] != (h, w):
                        seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    body_skin = face_skin = None
                    if seg_ctx is not None:
                        seg_res = seg_ctx.segment(make_proxy_rgba(frame_bgr, 256))
                        if seg_res.confidence_masks and len(seg_res.confidence_masks) >= 4:
                            body_skin = np.clip(np.squeeze(seg_res.confidence_masks[2].numpy_view()).astype(np.float32), 0.0, 1.0)
                            face_skin = np.clip(np.squeeze(seg_res.confidence_masks[3].numpy_view()).astype(np.float32), 0.0, 1.0)
                    euler = compute_torso_euler(res.pose_world_landmarks[0]) if res.pose_world_landmarks else {}
                    cond_vis = np.zeros_like(frame_bgr)
                    cond_vis[:, :, 1] = np.clip(seg_mask * 90.0, 0, 90).astype(np.uint8)
                    cond_vis = _draw_pose_skeleton(cond_vis, lm2d, euler)
                    tryon_out = warp_and_blend_bundle(
                        frame_bgr,
                        bundle,
                        lmd,
                        seg_mask,
                        body_skin=body_skin,
                        face_skin=face_skin,
                        euler=euler,
                        device=device,
                    )
                else:
                    cond_vis = np.zeros_like(frame_bgr)
                    tryon_out = frame_bgr.copy()

                tile_w = max(64, int(round(w * (tile_h / float(h)))))
                c0 = cv2.resize(frame_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                c1 = cv2.resize(cond_vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                c2 = cv2.resize(tryon_out, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

                cv2.putText(c0, f"{slot_label} (f{f_idx})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(c1, "Pose + Mask Cond", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 220), 2, cv2.LINE_AA)
                cv2.putText(c2, "Try-On Output", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 160), 2, cv2.LINE_AA)
                rows.append(np.hstack([c0, c1, c2]))
    finally:
        if seg_ctx is not None:
            seg_ctx.close()

    # Arrange 8 rows into 2 columns x 4 rows for compact visual inspection
    left_col = np.vstack(rows[:4])
    right_col = np.vstack(rows[4:8])
    divider = np.full((left_col.shape[0], 6, 3), (45, 50, 60), dtype=np.uint8)
    grid = np.hstack([left_col, divider, right_col])

    out_grid_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_grid_path), grid)
    elapsed = time.perf_counter() - t0
    print(f"[EvalKeyframes] Saved 8-frame grid -> {out_grid_path} ({elapsed:.2f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 8-keyframe visual inspection grid generator.")
    parser.add_argument("--bundle", type=Path, default=resolve_repo_path("assets/ar_garments/default"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_torch_device(args.device)
    bundle = load_garment_bundle(resolve_repo_path(args.bundle))
    model_path = ensure_pose_model()
    segmenter_path = ensure_segmenter_model()

    targets = [
        (resolve_repo_path("assets/samples/Sample_1.mov"), resolve_repo_path("outputs/frames/keyframe_grid_sample1.png")),
        (resolve_repo_path("assets/samples/Sample_2.mov"), resolve_repo_path("outputs/frames/keyframe_grid_sample2.png")),
    ]
    for vpath, out_grid in targets:
        if vpath.exists():
            build_keyframe_grid(vpath, out_grid, bundle, model_path, segmenter_path, device)
        else:
            print(f"[EvalKeyframes] Skipping missing video: {vpath}")


if __name__ == "__main__":
    main()
