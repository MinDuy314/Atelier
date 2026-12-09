"""FastAPI backend for 2D/2.5D real-time AR virtual try-on."""

import base64
import time
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

from annotate_tryon_video import annotate_mediapipe_frame
from garment_ar import GarmentBundle, load_garment_bundle
from garment_ar.device_utils import get_torch_device, resolve_repo_path
from garment_ar.pipeline import DEFAULT_AR_GARMENTS_ROOT, prepare_garment_bundle
from pose_estimator import compute_torso_euler
from tryon_frame import (
    PROXY_WIDTH,
    create_image_segmenter,
    ensure_pose_model,
    ensure_segmenter_model,
    extract_landmarks_dict,
    extract_multiclass_skin_masks,
    make_proxy_rgb,
    make_proxy_rgba,
    smooth_landmarks_adaptive,
    warp_and_blend_bundle,
)

app = FastAPI(title="Atelier 2.5D AR Virtual Try-On API")

BUNDLE_CACHE: dict[str, GarmentBundle] = {}
DEFAULT_GARMENT_PATH = resolve_repo_path("assets/samples/garment.jpg")
AR_GARMENTS_ROOT = DEFAULT_AR_GARMENTS_ROOT
ACTIVE_DEVICE = get_torch_device()
MODEL_PATH = ensure_pose_model()
SEGMENTER_PATH = ensure_segmenter_model()


def get_garment_bundle(garment_id: str = "default") -> GarmentBundle:
    """Load and cache an AR garment bundle by ID, auto-preparing `default` from sample if needed."""
    if garment_id in BUNDLE_CACHE:
        return BUNDLE_CACHE[garment_id]

    bundle_dir = AR_GARMENTS_ROOT / garment_id
    if bundle_dir.is_dir():
        bundle = load_garment_bundle(bundle_dir)
        BUNDLE_CACHE[garment_id] = bundle
        return bundle

    if garment_id == "default" and DEFAULT_GARMENT_PATH.exists():
        bundle = prepare_garment_bundle(
            DEFAULT_GARMENT_PATH, garment_id="default", out_root=AR_GARMENTS_ROOT
        )
        BUNDLE_CACHE["default"] = bundle
        return bundle

    raise HTTPException(status_code=404, detail=f"AR garment bundle '{garment_id}' not found.")


def decode_b64_image(data_url: str) -> np.ndarray:
    payload = data_url.split(",", 1)[-1]
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image data")
    return img


def encode_b64_jpeg(frame_bgr: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_backend_keypoints_view(
    h: int, w: int, lm2d: list | None, euler: dict | None, frame_idx: int
) -> np.ndarray:
    """Render a dedicated dark canvas showing exactly what the backend MediaPipe sees."""
    canvas = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
    if lm2d is None:
        cv2.putText(
            canvas, "No pose detected by backend", (24, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 160, 160), 2,
        )
        return canvas
    return annotate_mediapipe_frame(canvas, lm2d, euler or {}, frame_idx, frame_idx + 1)


def process_frame_with_result(
    frame_bgr: np.ndarray,
    mp_image: mp.Image,
    result,
    garment_id: str,
    prev_landmarks: dict | None,
    annotate: bool,
    frame_idx: int = 0,
    segmenter: vision.ImageSegmenter | None = None,
    ts_ms: int | None = None,
    prev_grid_verts: np.ndarray | None = None,
    cached_skin_pair: tuple[np.ndarray | None, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict | None, dict | None, bool, np.ndarray | None, tuple[np.ndarray | None, np.ndarray | None]]:
    h, w = frame_bgr.shape[:2]
    if not result.pose_landmarks or not result.pose_world_landmarks:
        kp_view = render_backend_keypoints_view(h, w, None, None, frame_idx)
        return frame_bgr, kp_view, prev_landmarks, None, False, None, (None, None)

    lm2d = result.pose_landmarks[0]
    lm3d = result.pose_world_landmarks[0]
    raw_lm = extract_landmarks_dict(lm2d, w, h)
    smoothed = smooth_landmarks_adaptive(prev_landmarks, raw_lm)

    seg_mask = (
        np.squeeze(result.segmentation_masks[0].numpy_view())
        if result.segmentation_masks
        else np.ones((h, w), dtype=np.float32)
    )
    if seg_mask.shape[:2] != (h, w):
        seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    body_skin, face_skin = cached_skin_pair if cached_skin_pair is not None else (None, None)
    if segmenter is not None and (ts_ms is None or frame_idx % 2 == 0 or body_skin is None):
        seg_img = make_proxy_rgba(frame_bgr, 256)
        if ts_ms is not None:
            try:
                seg_res = segmenter.segment_for_video(seg_img, ts_ms)
                if seg_res.confidence_masks and len(seg_res.confidence_masks) >= 4:
                    bs = np.squeeze(seg_res.confidence_masks[2].numpy_view()).astype(np.float32)
                    fs = np.squeeze(seg_res.confidence_masks[3].numpy_view()).astype(np.float32)
                    body_skin, face_skin = np.clip(bs, 0.0, 1.0), np.clip(fs, 0.0, 1.0)
            except Exception:
                body_skin, face_skin = None, None
        else:
            body_skin, face_skin = extract_multiclass_skin_masks(segmenter, seg_img, w, h)

    euler = compute_torso_euler(lm3d)
    bundle = get_garment_bundle(garment_id)
    blended, diag = warp_and_blend_bundle(
        frame_bgr,
        bundle,
        smoothed,
        seg_mask,
        body_skin=body_skin,
        face_skin=face_skin,
        euler=euler,
        return_diagnostics=True,
        prev_grid_verts=prev_grid_verts,
        grid_smooth_alpha=0.55,
        device=ACTIVE_DEVICE,
    )
    if annotate:
        blended = annotate_mediapipe_frame(blended, lm2d, euler, frame_idx, frame_idx + 1)
    kp_view = render_backend_keypoints_view(h, w, lm2d, euler, frame_idx)
    return blended, kp_view, smoothed, euler, True, diag["dst_verts_px"], (body_skin, face_skin)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "cached_garments": list(BUNDLE_CACHE.keys()),
        "model_ready": MODEL_PATH.exists(),
        "segmenter_ready": SEGMENTER_PATH is not None and SEGMENTER_PATH.exists(),
    }


@app.get("/garments")
def list_garments() -> dict:
    items = []
    if AR_GARMENTS_ROOT.is_dir():
        items.extend(sorted(p.name for p in AR_GARMENTS_ROOT.iterdir() if p.is_dir()))
    if DEFAULT_GARMENT_PATH.exists() and "default" not in items:
        items.append("default")
    for k in BUNDLE_CACHE:
        if k not in items:
            items.append(k)
    return {"garments": items}


@app.post("/garments/upload")
async def upload_garment(
    garment_id: str = Form("custom"),
    file: UploadFile = File(...),
) -> dict:
    raw = await file.read()
    pil_img = Image.open(BytesIO(raw)).convert("RGBA")
    try:
        bundle = prepare_garment_bundle(pil_img, garment_id=garment_id, out_root=AR_GARMENTS_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    BUNDLE_CACHE[garment_id] = bundle
    return {
        "garment_id": garment_id,
        "cached": True,
        "category": bundle.metadata["category"],
        "sleeve_type": bundle.metadata["sleeve_type"],
    }


@app.post("/tryon/frame")
async def tryon_single_frame(
    file: UploadFile = File(...),
    garment_id: str = Form("default"),
    annotate: bool = Form(True),
) -> dict:
    t0 = time.perf_counter()
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        output_segmentation_masks=True,
        num_poses=1,
    )
    mp_image = make_proxy_rgb(frame_bgr, PROXY_WIDTH)
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    segmenter = create_image_segmenter(SEGMENTER_PATH, running_mode=vision.RunningMode.IMAGE)

    try:
        out_bgr, kp_bgr, _, euler, detected, _, _ = process_frame_with_result(
            frame_bgr, mp_image, result, garment_id, None, annotate, segmenter=segmenter
        )
    finally:
        if segmenter is not None:
            segmenter.close()

    return {
        "detected": detected,
        "pose": euler,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "image": encode_b64_jpeg(out_bgr),
        "keypoints_image": encode_b64_jpeg(kp_bgr),
    }


@app.websocket("/ws/tryon")
async def ws_tryon(websocket: WebSocket) -> None:
    await websocket.accept()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        output_segmentation_masks=True,
        min_pose_detection_confidence=0.3,
        num_poses=1,
    )
    segmenter = create_image_segmenter(SEGMENTER_PATH, running_mode=vision.RunningMode.VIDEO)

    prev_landmarks = None
    prev_grid_verts = None
    cached_skin_pair = (None, None)
    frame_idx = 0
    last_ts = -1

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                msg = await websocket.receive_json()
                t0 = time.perf_counter()

                garment_id = msg.get("garment_id", "default")
                annotate = bool(msg.get("annotate", True))

                frame_bgr = decode_b64_image(msg["frame"])
                mp_image = make_proxy_rgb(frame_bgr, PROXY_WIDTH)

                ts_ms = int(time.monotonic() * 1000)
                if ts_ms <= last_ts:
                    ts_ms = last_ts + 1
                last_ts = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)
                out_bgr, kp_bgr, prev_landmarks, euler, detected, prev_grid_verts, cached_skin_pair = process_frame_with_result(
                    frame_bgr,
                    mp_image,
                    result,
                    garment_id,
                    prev_landmarks,
                    annotate,
                    frame_idx=frame_idx,
                    segmenter=segmenter,
                    ts_ms=ts_ms,
                    prev_grid_verts=prev_grid_verts,
                    cached_skin_pair=cached_skin_pair,
                )
                frame_idx += 1

                await websocket.send_json(
                    {
                        "detected": detected,
                        "pose": euler,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "frame": encode_b64_jpeg(out_bgr),
                        "keypoints_frame": encode_b64_jpeg(kp_bgr),
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        if segmenter is not None:
            segmenter.close()


if Path("assets").exists():
    app.mount("/assets", StaticFiles(directory="assets"), name="assets")


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse("web_app/index.html")
