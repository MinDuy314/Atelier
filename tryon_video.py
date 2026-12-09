"""Video virtual try-on pipeline: loads a 2.5D AR garment bundle, tracks pose + skin occlusion, and renders video."""

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from garment_ar import load_garment_bundle
from garment_ar.device_utils import export_downscaled_hevc, get_torch_device, resolve_repo_path
from garment_ar.pipeline import DEFAULT_AR_GARMENTS_ROOT, prepare_garment_bundle
from pose_estimator import compute_torso_euler
from tryon_frame import (
    PROXY_WIDTH,
    create_image_segmenter,
    ensure_pose_model,
    ensure_segmenter_model,
    extract_landmarks_dict,
    make_proxy_rgb,
    make_proxy_rgba,
    smooth_landmarks_adaptive,
    warp_and_blend_bundle,
)


def smooth_landmarks(
    prev: dict[int, tuple[float, float, float]] | None,
    curr: dict[int, tuple[float, float, float]],
    alpha: float = 0.5,
) -> dict[int, tuple[float, float, float]]:
    """Exponential moving average on tracked landmarks to reduce frame-to-frame jitter."""
    if prev is None:
        return curr
    return {
        idx: (
            alpha * curr[idx][0] + (1.0 - alpha) * prev[idx][0],
            alpha * curr[idx][1] + (1.0 - alpha) * prev[idx][1],
            alpha * curr[idx][2] + (1.0 - alpha) * prev[idx][2],
        )
        for idx in curr
    }


def _extract_video_skin_masks(
    segmenter: vision.ImageSegmenter | None,
    mp_image: mp.Image,
    timestamp_ms: int,
    w: int,
    h: int,
    resize_to_frame: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if segmenter is None:
        return None, None
    try:
        seg_res = segmenter.segment_for_video(mp_image, timestamp_ms)
        if not seg_res.confidence_masks or len(seg_res.confidence_masks) < 4:
            return None, None
        body_skin = np.squeeze(seg_res.confidence_masks[2].numpy_view()).astype(np.float32)
        face_skin = np.squeeze(seg_res.confidence_masks[3].numpy_view()).astype(np.float32)
        if resize_to_frame and body_skin.shape[:2] != (h, w):
            body_skin = cv2.resize(body_skin, (w, h), interpolation=cv2.INTER_LINEAR)
        if resize_to_frame and face_skin.shape[:2] != (h, w):
            face_skin = cv2.resize(face_skin, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(body_skin, 0.0, 1.0), np.clip(face_skin, 0.0, 1.0)
    except Exception:
        return None, None


def process_video(
    video_path: Path,
    out_path: Path,
    bundle_dir: Path | None = None,
    garment_path: Path | None = None,
    device: str | None = None,
    export_hevc: bool = False,
) -> None:
    active_device = get_torch_device(device)
    model_path = ensure_pose_model()
    segmenter_path = ensure_segmenter_model()

    t_prep0 = time.perf_counter()
    if bundle_dir is not None:
        bundle = load_garment_bundle(bundle_dir)
    elif garment_path is not None:
        bundle = prepare_garment_bundle(
            garment_path, garment_id=garment_path.stem, out_root=DEFAULT_AR_GARMENTS_ROOT
        )
    else:
        raise ValueError("Provide either bundle_dir or garment_path.")
    t_prep1 = time.perf_counter()
    print(f"Garment bundle ready (cached once): {(t_prep1 - t_prep0) * 1000:.1f} ms")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_segmentation_masks=True,
        num_poses=1,
    )

    seg_ctx = create_image_segmenter(segmenter_path, running_mode=vision.RunningMode.VIDEO)

    frame_times = []
    prev_landmarks = None
    prev_grid_verts = None
    cached_body_skin = None
    cached_face_skin = None
    frame_idx = 0

    try:
        with vision.PoseLandmarker.create_from_options(pose_options) as landmarker:
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                t0 = time.perf_counter()
                mp_image = make_proxy_rgb(frame_bgr, PROXY_WIDTH)
                timestamp_ms = int((frame_idx / fps) * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                if result.pose_landmarks:
                    raw_lm = extract_landmarks_dict(result.pose_landmarks[0], width, height)
                    prev_landmarks = smooth_landmarks_adaptive(prev_landmarks, raw_lm)
                    seg_mask = (
                        np.squeeze(result.segmentation_masks[0].numpy_view())
                        if result.segmentation_masks
                        else np.ones((height, width), dtype=np.float32)
                    )
                    if seg_mask.shape[:2] != (height, width):
                        seg_mask = cv2.resize(
                            seg_mask, (width, height), interpolation=cv2.INTER_LINEAR
                        )
                    if frame_idx % 2 == 0 or cached_body_skin is None:
                        seg_img = make_proxy_rgba(frame_bgr, 256)
                        cached_body_skin, cached_face_skin = _extract_video_skin_masks(
                            seg_ctx, seg_img, timestamp_ms, width, height, resize_to_frame=False
                        )
                    euler = (
                        compute_torso_euler(result.pose_world_landmarks[0])
                        if result.pose_world_landmarks
                        else None
                    )
                    out_frame, diag = warp_and_blend_bundle(
                        frame_bgr,
                        bundle,
                        prev_landmarks,
                        seg_mask,
                        body_skin=cached_body_skin,
                        face_skin=cached_face_skin,
                        euler=euler,
                        return_diagnostics=True,
                        prev_grid_verts=prev_grid_verts,
                        grid_smooth_alpha=0.55,
                        device=active_device,
                    )
                    prev_grid_verts = diag["dst_verts_px"]
                else:
                    prev_grid_verts = None
                    out_frame = frame_bgr

                writer.write(out_frame)
                frame_times.append((time.perf_counter() - t0) * 1000.0)
                frame_idx += 1
    finally:
        if seg_ctx is not None:
            seg_ctx.close()
        cap.release()
        writer.release()

    avg_ms = sum(frame_times) / max(len(frame_times), 1)
    print(
        f"Processed {frame_idx} frames -> {out_path} | "
        f"Avg per frame: {avg_ms:.1f} ms ({1000.0 / max(avg_ms, 1e-6):.1f} FPS)"
    )
    if export_hevc:
        down_path = out_path.parent / f"downscale_{out_path.name}"
        enc = export_downscaled_hevc(out_path, down_path, device=active_device, max_height=540)
        print(f"Exported downscaled H.265 ({enc}) -> {down_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="2.5D AR video virtual try-on pipeline.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument("--bundle", type=Path, default=None, help="AR garment bundle directory.")
    parser.add_argument("--garment", type=Path, default=None, help="Raw garment image (auto-prepared if --bundle omitted).")
    parser.add_argument(
        "--out", type=Path, default=resolve_repo_path("outputs/videos/output_tryon.mp4"), help="Output video."
    )
    parser.add_argument("--device", type=str, default=None, help="Compute device override: auto, cuda, mps, cpu.")
    parser.add_argument("--export-hevc", action="store_true", help="Also export downscaled 540p H.265 video.")
    args = parser.parse_args()
    if args.bundle is None and args.garment is None:
        parser.error("Provide either --bundle or --garment.")
    process_video(
        args.video,
        args.out,
        bundle_dir=args.bundle,
        garment_path=args.garment,
        device=args.device,
        export_hevc=args.export_hevc,
    )


if __name__ == "__main__":
    main()
