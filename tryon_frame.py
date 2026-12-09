"""2.5D Volumetric Surface & Cylindrical Wrap AR Virtual Try-On Pipeline."""

import argparse
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from garment_ar import GarmentBundle, load_garment_bundle
from garment_ar.device_utils import get_torch_device, resolve_repo_path
from garment_ar.pipeline import DEFAULT_AR_GARMENTS_ROOT, prepare_garment_bundle
from garment_ar.preprocess import extract_garment_rgba

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEFAULT_MODEL_PATH = resolve_repo_path("models/pose_landmarker_lite.task")

SELFIE_MULTICLASS_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
DEFAULT_SEGMENTER_PATH = resolve_repo_path("models/selfie_multiclass_256x256.tflite")

PROXY_WIDTH = 384
WARP_WIDTH = 512

# MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

ALL_POSE_LANDMARKS = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)


def ensure_pose_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the MediaPipe PoseLandmarker Lite model if it is not present locally."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose model to {model_path}...")
        urllib.request.urlretrieve(POSE_MODEL_URL, model_path)
    return model_path


def ensure_segmenter_model(model_path: Path = DEFAULT_SEGMENTER_PATH) -> Path | None:
    """Download the MediaPipe Multi-Class Selfie Segmenter if missing; return None if offline."""
    if model_path.exists():
        return model_path
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading multi-class selfie segmenter to {model_path}...")
        urllib.request.urlretrieve(SELFIE_MULTICLASS_URL, model_path)
        return model_path
    except Exception:
        return None


def make_proxy_rgb(frame_bgr: np.ndarray, proxy_width: int = PROXY_WIDTH) -> mp.Image:
    """Downscale `frame_bgr` to `proxy_width` for fast MediaPipe inference and wrap as `mp.Image`."""
    h, w = frame_bgr.shape[:2]
    if w > proxy_width:
        ph = max(64, int(round(h * (proxy_width / float(w)))))
        small = cv2.resize(frame_bgr, (proxy_width, ph), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def make_proxy_rgba(frame_bgr: np.ndarray, proxy_width: int = 256) -> mp.Image:
    """Downscale `frame_bgr` to `proxy_width` as `SRGBA` (supported by both Metal GPU and CPU delegates)."""
    h, w = frame_bgr.shape[:2]
    if w > proxy_width:
        ph = max(64, int(round(h * (proxy_width / float(w)))))
        small = cv2.resize(frame_bgr, (proxy_width, ph), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    rgba = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGBA))
    return mp.Image(image_format=mp.ImageFormat.SRGBA, data=rgba)


def create_image_segmenter(
    segmenter_path: Path | None,
    running_mode: vision.RunningMode = vision.RunningMode.VIDEO,
):
    """Create MediaPipe ImageSegmenter trying GPU delegate first with automatic CPU fallback."""
    if segmenter_path is None or not segmenter_path.exists():
        return None
    for delegate in (mp_python.BaseOptions.Delegate.GPU, mp_python.BaseOptions.Delegate.CPU):
        try:
            opts = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(segmenter_path), delegate=delegate),
                running_mode=running_mode,
                output_confidence_masks=True,
            )
            return vision.ImageSegmenter.create_from_options(opts)
        except Exception:
            continue
    return None


def extract_landmarks_dict(lm2d: list, w: int, h: int) -> dict[int, tuple[float, float, float]]:
    """Extract all tracked 2D full-res pixel coordinates + z-depth from MediaPipe pose landmarks."""
    return {
        idx: (lm2d[idx].x * w, lm2d[idx].y * h, lm2d[idx].z)
        for idx in ALL_POSE_LANDMARKS
    }


def smooth_landmarks_adaptive(
    prev: dict[int, tuple[float, float, float]] | None,
    curr: dict[int, tuple[float, float, float]],
    fast_alpha: float = 0.65,
    idle_alpha: float = 0.28,
    speed_thresh_px: float = 8.0,
) -> dict[int, tuple[float, float, float]]:
    """Velocity-adaptive EMA on pose landmarks: responsive on fast motion, steady when idle."""
    if prev is None:
        return curr
    disp = [
        float(np.hypot(curr[idx][0] - prev[idx][0], curr[idx][1] - prev[idx][1]))
        for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
        if idx in prev and idx in curr
    ]
    mean_disp = sum(disp) / max(len(disp), 1)
    t = float(np.clip(mean_disp / max(speed_thresh_px, 1e-4), 0.0, 1.0))
    alpha = idle_alpha + t * (fast_alpha - idle_alpha)

    return {
        idx: (
            alpha * curr[idx][0] + (1.0 - alpha) * prev[idx][0],
            alpha * curr[idx][1] + (1.0 - alpha) * prev[idx][1],
            alpha * curr[idx][2] + (1.0 - alpha) * prev[idx][2],
        )
        for idx in curr
    }


def extract_multiclass_skin_masks(
    segmenter: vision.ImageSegmenter | None,
    mp_image: mp.Image,
    w: int,
    h: int,
    resize_to_frame: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(body_skin, face_skin)` probability maps in [0, 1] (kept at 256px unless `resize_to_frame`)."""
    if segmenter is None:
        return None, None
    try:
        seg_res = segmenter.segment(mp_image)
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


def extract_multiclass_skin_mask(
    segmenter: vision.ImageSegmenter | None,
    mp_image: mp.Image,
    w: int,
    h: int,
) -> np.ndarray | None:
    """Combined `(body_skin + face_skin)` compatibility helper."""
    body, face = extract_multiclass_skin_masks(segmenter, mp_image, w, h)
    if body is None or face is None:
        return None
    return np.clip(body + face, 0.0, 1.0)


def compute_arm_occlusion_fallback(
    frame_bgr: np.ndarray,
    landmarks: dict[int, tuple[float, float, float]],
    person_mask: np.ndarray,
) -> np.ndarray:
    """Lightweight fallback: skin-tone + elbow->wrist bone capsule when wrist z is in front of torso z."""
    h, w = frame_bgr.shape[:2]
    torso_z = 0.25 * (
        landmarks[LEFT_SHOULDER][2]
        + landmarks[RIGHT_SHOULDER][2]
        + landmarks[LEFT_HIP][2]
        + landmarks[RIGHT_HIP][2]
    )

    capsule_mask = np.zeros((h, w), dtype=np.float32)
    thickness = max(14, int(round(0.035 * max(h, w))))
    for elbow_idx, wrist_idx in ((LEFT_ELBOW, LEFT_WRIST), (RIGHT_ELBOW, RIGHT_WRIST)):
        if elbow_idx not in landmarks or wrist_idx not in landmarks:
            continue
        if landmarks[wrist_idx][2] < torso_z + 0.02:
            p0 = (int(round(landmarks[elbow_idx][0])), int(round(landmarks[elbow_idx][1])))
            p1 = (int(round(landmarks[wrist_idx][0])), int(round(landmarks[wrist_idx][1])))
            cv2.line(capsule_mask, p0, p1, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
            cv2.circle(capsule_mask, p1, int(thickness * 0.75), 1.0, -1, lineType=cv2.LINE_AA)

    if capsule_mask.max() <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    skin_bin = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127])).astype(np.float32) / 255.0
    skin_bin = cv2.GaussianBlur(skin_bin, (5, 5), 0)
    return np.clip(capsule_mask * skin_bin * np.clip(person_mask, 0.0, 1.0), 0.0, 1.0)


def gate_skin_occlusion_by_z(
    body_skin: np.ndarray | None,
    face_skin: np.ndarray | None,
    landmarks: dict[int, tuple[float, float, float]],
    frame_shape: tuple[int, int],
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Gate `body_skin` by arm z-depth relative to torso; optionally evaluate only inside `roi` `(x0, y0, x1, y1)`."""
    if body_skin is None or face_skin is None:
        return None
    h, w = frame_shape
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        rh, rw = ry1 - ry0, rx1 - rx0
        sh, sw = body_skin.shape[:2]
        sx0 = max(0, int(math.floor(rx0 * sw / float(w))))
        sy0 = max(0, int(math.floor(ry0 * sh / float(h))))
        sx1 = min(sw, int(math.ceil(rx1 * sw / float(w))))
        sy1 = min(sh, int(math.ceil(ry1 * sh / float(h))))
        if sx1 <= sx0 or sy1 <= sy0:
            return np.zeros((rh, rw), dtype=np.float32)
        b_roi = cv2.resize(body_skin[sy0:sy1, sx0:sx1], (rw, rh), interpolation=cv2.INTER_LINEAR)
        f_roi = cv2.resize(face_skin[sy0:sy1, sx0:sx1], (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        rx0, ry0, rw, rh = 0, 0, w, h
        b_roi = cv2.resize(body_skin, (w, h), interpolation=cv2.INTER_LINEAR) if body_skin.shape[:2] != (h, w) else body_skin
        f_roi = cv2.resize(face_skin, (w, h), interpolation=cv2.INTER_LINEAR) if face_skin.shape[:2] != (h, w) else face_skin

    z_torso = 0.25 * (
        landmarks[LEFT_SHOULDER][2]
        + landmarks[RIGHT_SHOULDER][2]
        + landmarks[LEFT_HIP][2]
        + landmarks[RIGHT_HIP][2]
    )

    behind_suppress = np.ones((rh, rw), dtype=np.float32)
    radius = max(18, int(round(0.06 * max(h, w))))
    for el_idx, wr_idx in ((LEFT_ELBOW, LEFT_WRIST), (RIGHT_ELBOW, RIGHT_WRIST)):
        if wr_idx in landmarks and landmarks[wr_idx][2] > z_torso + 0.02:
            p0 = (int(round(landmarks[el_idx][0] - rx0)), int(round(landmarks[el_idx][1] - ry0)))
            p1 = (int(round(landmarks[wr_idx][0] - rx0)), int(round(landmarks[wr_idx][1] - ry0)))
            cv2.line(behind_suppress, p0, p1, 0.0, thickness=radius * 2, lineType=cv2.LINE_AA)
            cv2.circle(behind_suppress, p1, int(radius * 1.2), 0.0, -1, lineType=cv2.LINE_AA)

    return np.clip(f_roi + b_roi * behind_suppress, 0.0, 1.0)


def detect_pose_and_mask(
    frame_bgr: np.ndarray,
    model_path: Path,
    segmenter_path: Path | None = None,
) -> tuple[dict[int, tuple[float, float, float]], np.ndarray, np.ndarray | None, np.ndarray | None, list | None]:
    """Run MediaPipe PoseLandmarker and Multi-Class Segmenter on a `384px` proxy frame."""
    h, w = frame_bgr.shape[:2]
    mp_image = make_proxy_rgb(frame_bgr, PROXY_WIDTH)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_segmentation_masks=True,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        raise RuntimeError("No person pose detected in the frame.")

    landmarks = extract_landmarks_dict(result.pose_landmarks[0], w, h)
    lm3d = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

    if result.segmentation_masks:
        seg_mask = np.squeeze(result.segmentation_masks[0].numpy_view())
        if seg_mask.shape[:2] != (h, w):
            seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        seg_mask = np.ones((h, w), dtype=np.float32)

    body_skin, face_skin = None, None
    if segmenter_path is not None and segmenter_path.exists():
        seg_opts = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(segmenter_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
        )
        with vision.ImageSegmenter.create_from_options(seg_opts) as segmenter:
            body_skin, face_skin = extract_multiclass_skin_masks(segmenter, mp_image, w, h)

    return landmarks, seg_mask, body_skin, face_skin, lm3d


def _euler_to_rot_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix from torso yaw (Y), pitch (X), and roll (Z) in degrees."""
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ rx @ ry


class NeuralTryOnRunner:
    """Runs trained two-stage neural VTON locally (`models/*.onnx` primary, TorchScript `models/*.pt` fallback)."""

    def __init__(self, models_dir: Path | None = None, device: torch.device | None = None) -> None:
        self.models_dir = models_dir or resolve_repo_path("models")
        self.warper_onnx = self.models_dir / "cloth_warper.onnx"
        self.blender_onnx = self.models_dir / "tryon_blender.onnx"
        self.warper_pt = self.models_dir / "cloth_warper.pt"
        self.blender_pt = self.models_dir / "tryon_blender.pt"
        self.device = device or get_torch_device()
        self.warper_sess = None
        self.blender_sess = None
        self.warper_ts = None
        self.blender_ts = None
        self._backend: str | None = None
        self.img_h = 384
        self.img_w = 288

    def is_ready(self) -> bool:
        has_onnx = self.warper_onnx.exists() and self.blender_onnx.exists()
        has_pt = self.warper_pt.exists() and self.blender_pt.exists()
        return has_onnx or has_pt

    def _ensure_sessions(self) -> None:
        if self._backend is not None:
            return
        if self.warper_onnx.exists() and self.blender_onnx.exists():
            try:
                import onnxruntime as ort

                avail = ort.get_available_providers()
                providers = []
                if self.device.type == "cuda" and "CUDAExecutionProvider" in avail:
                    providers.append("CUDAExecutionProvider")
                elif self.device.type == "mps" and "CoreMLExecutionProvider" in avail:
                    providers.append("CoreMLExecutionProvider")
                providers.append("CPUExecutionProvider")

                self.warper_sess = ort.InferenceSession(str(self.warper_onnx), providers=providers)
                self.blender_sess = ort.InferenceSession(str(self.blender_onnx), providers=providers)
                self._backend = "onnx"
                return
            except Exception:
                pass

        if self.warper_pt.exists() and self.blender_pt.exists():
            self.warper_ts = torch.jit.load(str(self.warper_pt), map_location=self.device).eval()
            self.blender_ts = torch.jit.load(str(self.blender_pt), map_location=self.device).eval()
            self._backend = "torchscript"
            return

        raise FileNotFoundError(f"No trained neural VTON weights found in {self.models_dir}")

    def infer(
        self,
        frame_bgr: np.ndarray,
        bundle: GarmentBundle,
        landmarks: dict[int, tuple[float, float, float]],
        person_mask: np.ndarray,
        skin_matte: np.ndarray,
    ) -> np.ndarray:
        """Run two-stage neural cloth warping + blending and composite onto `frame_bgr`."""
        self._ensure_sessions()
        h, w = frame_bgr.shape[:2]
        wh = (self.img_w, self.img_h)

        p_rgb = cv2.cvtColor(cv2.resize(frame_bgr, wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        p_norm = (p_rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]

        c_rgba = cv2.resize(bundle.albedo_512, wh, interpolation=cv2.INTER_AREA)
        c_rgb = (c_rgba[:, :, :3].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
        c_m = (c_rgba[:, :, 3:4].astype(np.float32) / 255.0).transpose(2, 0, 1)
        cloth_in = np.concatenate([c_rgb, c_m], axis=0)[None, ...]

        xs = [landmarks[i][0] / max(w, 1) for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)]
        ys = [landmarks[i][1] / max(h, 1) for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)]
        ag_mask = np.zeros((1, 1, self.img_h, self.img_w), dtype=np.float32)
        x0 = max(0, int((min(xs) - 0.08) * self.img_w))
        x1 = min(self.img_w, int((max(xs) + 0.08) * self.img_w))
        y0 = max(0, int((min(ys) - 0.04) * self.img_h))
        y1 = min(self.img_h, int((max(ys) + 0.06) * self.img_h))
        ag_mask[0, 0, y0:y1, x0:x1] = 1.0
        ag_rgb = p_norm * (1.0 - ag_mask)

        kpts = np.zeros((len(ALL_POSE_LANDMARKS), 3), dtype=np.float32)
        for k_i, lm_id in enumerate(ALL_POSE_LANDMARKS):
            if lm_id in landmarks:
                kpts[k_i, 0] = landmarks[lm_id][0] / max(float(w), 1.0)
                kpts[k_i, 1] = landmarks[lm_id][1] / max(float(h), 1.0)
                kpts[k_i, 2] = 1.0
        from training.model import build_pose_heatmaps

        hm = build_pose_heatmaps(torch.from_numpy(kpts), self.img_h, self.img_w).unsqueeze(0).numpy()

        person_cond = np.concatenate([ag_rgb, ag_mask, hm], axis=1)
        skin_rs = cv2.resize(skin_matte.astype(np.float32), wh, interpolation=cv2.INTER_LINEAR)[None, None, ...]

        if self._backend == "onnx":
            _, _, warped_cloth = self.warper_sess.run(None, {"cloth_rgba": cloth_in, "person_cond": person_cond})
            b_outs = self.blender_sess.run(
                None, {"agnostic_rgb": ag_rgb, "warped_cloth": warped_cloth, "skin_mask": skin_rs}
            )
            refined_cloth, cloth_alpha = b_outs[0], b_outs[1]
            body_rec = b_outs[2] if len(b_outs) >= 3 else p_norm
        else:
            with torch.no_grad():
                c_t = torch.from_numpy(cloth_in).to(self.device)
                pc_t = torch.from_numpy(person_cond).to(self.device)
                ag_t = torch.from_numpy(ag_rgb).to(self.device)
                sk_t = torch.from_numpy(skin_rs).to(self.device)
                _, _, warped_t = self.warper_ts(c_t, pc_t)
                b_outs = self.blender_ts(ag_t, warped_t, sk_t)
                refined_cloth = b_outs[0].cpu().numpy()
                cloth_alpha = b_outs[1].cpu().numpy()
                body_rec = b_outs[2].cpu().numpy() if len(b_outs) >= 3 else p_norm

        base_person = body_rec * ag_mask + p_norm * (1.0 - ag_mask)
        final_t = refined_cloth * cloth_alpha + base_person * (1.0 - cloth_alpha)
        out_rgb = ((final_t[0].transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        out_bgr_small = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        out_bgr_full = cv2.resize(out_bgr_small, (w, h), interpolation=cv2.INTER_LINEAR)
        blend_mask = np.clip(cloth_alpha[0, 0] + ag_mask[0, 0] * (1.0 - cloth_alpha[0, 0]), 0.0, 1.0)
        alpha_full = cv2.resize(blend_mask, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        pm_full = cv2.resize(np.squeeze(person_mask), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        blend = np.clip(alpha_full * pm_full, 0.0, 1.0)
        return np.clip(out_bgr_full.astype(np.float32) * blend + frame_bgr.astype(np.float32) * (1.0 - blend), 0, 255).astype(np.uint8)


_NEURAL_RUNNER: NeuralTryOnRunner | None = None


def get_neural_runner(device: torch.device | None = None) -> NeuralTryOnRunner:
    global _NEURAL_RUNNER
    if _NEURAL_RUNNER is None:
        _NEURAL_RUNNER = NeuralTryOnRunner(device=device)
    return _NEURAL_RUNNER


def build_pose_anchored_mesh(
    bundle: GarmentBundle,
    landmarks: dict[int, tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Lightweight pose-anchored 2D control-grid fallback when trained ONNX weights are not yet present."""
    gh, gw = bundle.albedo_rgba.shape[:2]
    l_sh = np.array(landmarks[LEFT_SHOULDER][:2], dtype=np.float32)
    r_sh = np.array(landmarks[RIGHT_SHOULDER][:2], dtype=np.float32)
    l_hip = np.array(landmarks[LEFT_HIP][:2], dtype=np.float32)
    r_hip = np.array(landmarks[RIGHT_HIP][:2], dtype=np.float32)

    sh_mid = 0.5 * (l_sh + r_sh)
    hip_mid = 0.5 * (l_hip + r_hip)
    torso_vec = hip_mid - sh_mid
    sh_vec = l_sh - r_sh
    torso_h = max(float(np.linalg.norm(torso_vec)), 10.0)
    sh_w = max(float(np.linalg.norm(sh_vec)), 10.0)
    u_down = torso_vec / torso_h
    u_right = sh_vec / sh_w

    span_w = max(1.45 * sh_w, 0.85 * torso_h)
    top_c = sh_mid - 0.16 * torso_h * u_down
    bot_c = hip_mid + 0.06 * torso_h * u_down

    nx, ny = 9, 9
    src_list, dst_list, tri_list = [], [], []
    for j in range(ny):
        v = j / float(ny - 1)
        row_c = (1.0 - v) * top_c + v * bot_c
        for i in range(nx):
            u = i / float(nx - 1)
            src_list.append([u * (gw - 1), v * (gh - 1)])
            dst_list.append(row_c + (u - 0.5) * span_w * u_right)

    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            tri_list.append([a, b, d])
            tri_list.append([a, d, c])
    return np.array(src_list, dtype=np.float32), np.array(dst_list, dtype=np.float32), tri_list


def _get_bundle_device_tex(bundle: GarmentBundle, device: torch.device) -> torch.Tensor:
    """Cache 8-channel `[albedo_rgba, normal_rgb, ao]` 512x512 float32 tensor on `device`."""
    key = str(device)
    cached = bundle._device_tex_cache.get(key)
    if cached is not None:
        return cached
    pack_np = np.concatenate(
        [
            bundle.albedo_512.astype(np.float32) / 255.0,
            bundle.pbr_pack_512.astype(np.float32) / 255.0,
        ],
        axis=-1,
    )  # (512, 512, 8)
    tex = torch.from_numpy(pack_np).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
    bundle._device_tex_cache[key] = tex
    return tex


def warp_and_shade_roi_torch(
    bundle: GarmentBundle,
    src_verts_mip: np.ndarray,
    dst_verts_px: np.ndarray,
    triangles: list[list[int]] | np.ndarray,
    work_shape: tuple[int, int],
    full_shape: tuple[int, int],
    scale_w: float,
    landmarks: dict[int, tuple[float, float, float]],
    body_gate: np.ndarray,
    frame_bgr: np.ndarray,
    skin_mask: np.ndarray | None,
    body_skin: np.ndarray | None,
    face_skin: np.ndarray | None,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    device: torch.device,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None, np.ndarray | None, list[bool]]:
    """Vectorized GPU/MPS/CPU 2.5D barycentric grid_sample, PBR lighting, and skin-occlusion blend."""
    wh, ww = work_shape
    h, w = full_shape
    tris_arr = np.asarray(triangles, dtype=np.int32)
    if len(tris_arr) == 0:
        return None, None, None, []

    s_tris = src_verts_mip[tris_arr].astype(np.float32)  # (T, 3, 2)
    d_tris = dst_verts_px[tris_arr].astype(np.float32)  # (T, 3, 2)

    s_cross = (s_tris[:, 1, 0] - s_tris[:, 0, 0]) * (s_tris[:, 2, 1] - s_tris[:, 0, 1]) - (
        s_tris[:, 2, 0] - s_tris[:, 0, 0]
    ) * (s_tris[:, 1, 1] - s_tris[:, 0, 1])
    d_cross = (d_tris[:, 1, 0] - d_tris[:, 0, 0]) * (d_tris[:, 2, 1] - d_tris[:, 0, 1]) - (
        d_tris[:, 2, 0] - d_tris[:, 0, 0]
    ) * (d_tris[:, 1, 1] - d_tris[:, 0, 1])
    vis_mask = (np.abs(s_cross) >= 0.5) & (np.abs(d_cross) >= 0.5) & ((s_cross * d_cross) > 0.0)
    if not np.any(vis_mask):
        return None, None, None, []

    s_vis = s_tris[vis_mask]
    d_vis = d_tris[vis_mask]
    det_vis = d_cross[vis_mask]

    # Tight working bounding box from visible triangles
    wx0 = max(0, int(math.floor(float(d_vis[:, :, 0].min()))))
    wy0 = max(0, int(math.floor(float(d_vis[:, :, 1].min()))))
    wx1 = min(ww, int(math.ceil(float(d_vis[:, :, 0].max()))) + 1)
    wy1 = min(wh, int(math.ceil(float(d_vis[:, :, 1].max()))) + 1)
    w_rw, w_rh = wx1 - wx0, wy1 - wy0
    if w_rw <= 1 or w_rh <= 1:
        return None, None, None, []

    # Rasterize triangle ID buffer in working ROI (~0.15ms)
    tri_id_map = np.full((w_rh, w_rw), -1, dtype=np.int32)
    d_local = d_vis - np.array([[[wx0, wy0]]], dtype=np.float32)
    d_local_int = np.int32(np.round(d_local))
    for t_idx in range(len(d_local_int)):
        cv2.fillConvexPoly(tri_id_map, d_local_int[t_idx], int(t_idx))

    valid_np = tri_id_map >= 0
    if not np.any(valid_np):
        return None, None, None, []

    # Vectorized inverse 2x2 affine Jacobian per visible triangle: dp = [v1-v0, v2-v0] @ [b1, b2]^T
    e1 = d_local[:, 1, :] - d_local[:, 0, :]  # (T_vis, 2)
    e2 = d_local[:, 2, :] - d_local[:, 0, :]  # (T_vis, 2)
    inv_det = 1.0 / np.where(np.abs(det_vis) > 1e-6, det_vis, 1e-6)
    m_inv_np = np.empty((len(d_local), 2, 2), dtype=np.float32)
    m_inv_np[:, 0, 0] = e2[:, 1] * inv_det
    m_inv_np[:, 0, 1] = -e2[:, 0] * inv_det
    m_inv_np[:, 1, 0] = -e1[:, 1] * inv_det
    m_inv_np[:, 1, 1] = e1[:, 0] * inv_det

    mip_max = float(max(bundle.albedo_512.shape[1] - 1, 1))
    s_norm = (s_vis / mip_max) * 2.0 - 1.0  # [-1, 1] for grid_sample(align_corners=True)
    s0_np = s_norm[:, 0, :]
    ds1_np = s_norm[:, 1, :] - s0_np
    ds2_np = s_norm[:, 2, :] - s0_np
    d0_np = d_local[:, 0, :]

    # Full-res ROI (+14px shadow pad)
    inv_s = 1.0 / max(scale_w, 1e-6)
    pad_full = 14
    rx0 = max(0, int(math.floor(wx0 * inv_s)) - pad_full)
    ry0 = max(0, int(math.floor(wy0 * inv_s)) - pad_full)
    rx1 = min(w, int(math.ceil(wx1 * inv_s)) + pad_full)
    ry1 = min(h, int(math.ceil(wy1 * inv_s)) + pad_full)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw <= 0 or rh <= 0:
        return None, None, None, []

    # Compute ROI skin occlusion mask on CPU (fast 256x256 LUT + arm fallback)
    gate_roi = body_gate[ry0:ry1, rx0:rx1]
    if skin_mask is not None:
        sm_roi = np.clip(np.squeeze(skin_mask), 0.0, 1.0)[ry0:ry1, rx0:rx1]
    elif body_skin is not None and face_skin is not None:
        sm_roi = gate_skin_occlusion_by_z(body_skin, face_skin, landmarks, (h, w), roi=(rx0, ry0, rx1, ry1))
    else:
        sm_roi = compute_arm_occlusion_fallback(
            frame_bgr[ry0:ry1, rx0:rx1],
            {k: (v[0] - rx0, v[1] - ry0, v[2]) for k, v in landmarks.items()},
            gate_roi,
        )
    if skin_mask is None:
        fast_arm = compute_arm_occlusion_fallback(
            frame_bgr[ry0:ry1, rx0:rx1],
            {k: (v[0] - rx0, v[1] - ry0, v[2]) for k, v in landmarks.items()},
            gate_roi,
        )
        sm_roi = np.maximum(sm_roi, fast_arm)

    wrist_occluded_checks: list[bool] = []
    z_torso = 0.25 * (
        landmarks[LEFT_SHOULDER][2] + landmarks[RIGHT_SHOULDER][2]
        + landmarks[LEFT_HIP][2] + landmarks[RIGHT_HIP][2]
    )
    for wr_idx in (LEFT_WRIST, RIGHT_WRIST):
        wx_p, wy_p, wz_p = landmarks[wr_idx]
        if wz_p < z_torso - 0.03 and rx0 <= wx_p < rx1 and ry0 <= wy_p < ry1:
            wrist_occluded_checks.append(float(sm_roi[int(wy_p) - ry0, int(wx_p) - rx0]) > 0.20)

    # Batched GPU/MPS rasterization + PBR shading + skin-occlusion blend
    tex_pack = _get_bundle_device_tex(bundle, device)
    tri_id_t = torch.from_numpy(tri_id_map).to(device=device, dtype=torch.long)
    d0_t = torch.from_numpy(d0_np).to(device=device)
    m_inv_t = torch.from_numpy(m_inv_np).to(device=device)
    s0_t = torch.from_numpy(s0_np).to(device=device)
    ds1_t = torch.from_numpy(ds1_np).to(device=device)
    ds2_t = torch.from_numpy(ds2_np).to(device=device)

    with torch.no_grad():
        ys_g = torch.arange(w_rh, device=device, dtype=torch.float32)
        xs_g = torch.arange(w_rw, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys_g, xs_g, indexing="ij")
        valid_f = (tri_id_t >= 0).to(torch.float32)
        t_ids = tri_id_t.clamp(min=0)

        d0_px = d0_t[t_ids]  # (w_rh, w_rw, 2)
        dx = gx - d0_px[..., 0]
        dy = gy - d0_px[..., 1]
        minv_px = m_inv_t[t_ids]  # (w_rh, w_rw, 2, 2)
        b1 = minv_px[..., 0, 0] * dx + minv_px[..., 0, 1] * dy
        b2 = minv_px[..., 1, 0] * dx + minv_px[..., 1, 1] * dy
        uv_grid = (
            s0_t[t_ids]
            + b1.unsqueeze(-1) * ds1_t[t_ids]
            + b2.unsqueeze(-1) * ds2_t[t_ids]
        ).unsqueeze(0)  # (1, w_rh, w_rw, 2)

        sampled = F.grid_sample(tex_pack, uv_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled * valid_f.unsqueeze(0).unsqueeze(0)

        rgb = sampled[0, 0:3]  # (3, w_rh, w_rw)
        w_alpha = sampled[0, 3]  # (w_rh, w_rw)
        normals = sampled[0, 4:7] * 2.0 - 1.0
        normals = normals / (normals.norm(dim=0, keepdim=True) + 1e-6)
        ao = sampled[0, 7].clamp(0.35, 1.0)

        r_mat = _euler_to_rot_matrix(yaw_deg * 0.65, pitch_deg * 0.5, roll_deg)
        r_mat_t = torch.from_numpy(r_mat).to(device=device, dtype=torch.float32)
        n_rot = torch.einsum("ij,jhw->ihw", r_mat_t, normals)

        light_dir = np.array([0.25, -0.35, 0.90], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        light_t = torch.from_numpy(light_dir).to(device=device).view(3, 1, 1)

        ndotl = (n_rot * light_t).sum(dim=0)
        ndotl_wrap = ((ndotl + 0.35) / 1.35).clamp(0.0, 1.0)
        nz = n_rot[2].clamp(0.0, 1.0)
        fresnel = 0.14 * (1.0 - nz).pow(2.2)
        shade = ((0.55 + 0.52 * ndotl_wrap) * ao + fresnel).unsqueeze(0)

        shaded_bgr_work = (rgb[[2, 1, 0]] * shade * 255.0).clamp(0.0, 255.0)

        # Pad/embed working crop into full-res ROI grid and upsample + skin blend on device
        full_wx0 = wx0 * inv_s - rx0
        full_wy0 = wy0 * inv_s - ry0
        full_wx1 = wx1 * inv_s - rx0
        full_wy1 = wy1 * inv_s - ry0
        dst_x0 = max(0, int(round(full_wx0)))
        dst_y0 = max(0, int(round(full_wy0)))
        dst_x1 = min(rw, int(round(full_wx1)))
        dst_y1 = min(rh, int(round(full_wy1)))
        sub_w, sub_h = max(1, dst_x1 - dst_x0), max(1, dst_y1 - dst_y0)

        packed_work = torch.cat([shaded_bgr_work, w_alpha.unsqueeze(0)], dim=0).unsqueeze(0)  # (1, 4, w_rh, w_rw)
        packed_sub = F.interpolate(packed_work, size=(sub_h, sub_w), mode="bilinear", align_corners=False)[0]

        full_bgr_t = torch.zeros((3, rh, rw), device=device, dtype=torch.float32)
        full_alpha_t = torch.zeros((rh, rw), device=device, dtype=torch.float32)
        full_bgr_t[:, dst_y0:dst_y1, dst_x0:dst_x1] = packed_sub[:3]
        full_alpha_t[dst_y0:dst_y1, dst_x0:dst_x1] = packed_sub[3]

        sm_t = torch.from_numpy(sm_roi).to(device=device, dtype=torch.float32)
        skin_matte = ((sm_t - 0.35) / 0.35).clamp(0.0, 1.0)
        final_alpha_t = full_alpha_t * (1.0 - skin_matte)

        w_bgr_u8 = full_bgr_t.permute(1, 2, 0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
        final_alpha_np = final_alpha_t.cpu().numpy()

    return (rx0, ry0, rx1, ry1), w_bgr_u8, final_alpha_np, wrist_occluded_checks


def warp_triangle_mesh_25d(
    src_rgba: np.ndarray,
    src_pbr_pack: np.ndarray,
    src_verts_px: np.ndarray,
    dst_verts_px: np.ndarray,
    triangles: list[list[int]],
    out_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy CPU affine-triangle warp helper retained for backwards compatibility."""
    out_h, out_w = out_shape
    warped_rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    warped_pbr = np.full((out_h, out_w, 4), (128, 128, 255, 255), dtype=np.uint8)
    sh, sw = src_rgba.shape[:2]

    src_crop_alpha = src_rgba[:, :, 3]
    for tri in triangles:
        s_tri = src_verts_px[tri].astype(np.float32)
        d_tri = dst_verts_px[tri].astype(np.float32)

        s_cross = (s_tri[1, 0] - s_tri[0, 0]) * (s_tri[2, 1] - s_tri[0, 1]) - (s_tri[2, 0] - s_tri[0, 0]) * (s_tri[1, 1] - s_tri[0, 1])
        d_cross = (d_tri[1, 0] - d_tri[0, 0]) * (d_tri[2, 1] - d_tri[0, 1]) - (d_tri[2, 0] - d_tri[0, 0]) * (d_tri[1, 1] - d_tri[0, 1])
        if abs(s_cross) < 0.5 or abs(d_cross) < 0.5 or (s_cross * d_cross) <= 0.0:
            continue

        sx, sy, sw_box, sh_box = cv2.boundingRect(s_tri)
        dx, dy, dw_box, dh_box = cv2.boundingRect(d_tri)
        if sw_box <= 0 or sh_box <= 0 or dw_box <= 0 or dh_box <= 0:
            continue

        dx0, dy0 = max(0, dx), max(0, dy)
        dx1, dy1 = min(out_w, dx + dw_box), min(out_h, dy + dh_box)
        if dx1 <= dx0 or dy1 <= dy0:
            continue

        sx0, sy0 = max(0, sx), max(0, sy)
        sx1, sy1 = min(sw, sx + sw_box), min(sh, sy + sh_box)
        if sx1 <= sx0 or sy1 <= sy0 or not np.any(src_crop_alpha[sy0:sy1, sx0:sx1] > 4):
            continue

        s_local = s_tri - np.array([sx0, sy0], dtype=np.float32)
        d_local = d_tri - np.array([dx0, dy0], dtype=np.float32)

        roi_w, roi_h = dx1 - dx0, dy1 - dy0
        mat = cv2.getAffineTransform(s_local, d_local)

        w_rgba = cv2.warpAffine(
            src_rgba[sy0:sy1, sx0:sx1], mat, (roi_w, roi_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        w_pbr = cv2.warpAffine(
            src_pbr_pack[sy0:sy1, sx0:sx1], mat, (roi_w, roi_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )

        tri_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.int32(np.round(d_local)), 255)
        mask_bool = tri_mask > 0

        warped_rgba[dy0:dy1, dx0:dx1][mask_bool] = w_rgba[mask_bool]
        warped_pbr[dy0:dy1, dx0:dx1][mask_bool] = w_pbr[mask_bool]

    return warped_rgba, warped_pbr


def apply_pbr_fabric_shading(
    warped_bgr: np.ndarray,
    warped_pbr: np.ndarray,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """Apply 3-component 2.5D PBR-lite fabric lighting from packed `[nx, ny, nz, ao]`."""
    normals = (warped_pbr[:, :, :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-6

    r_mat = _euler_to_rot_matrix(yaw_deg * 0.65, pitch_deg * 0.5, roll_deg)
    n_rot = normals @ r_mat.T

    light_dir = np.array([0.25, -0.35, 0.90], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    ndotl = np.sum(n_rot * light_dir[None, None, :], axis=-1)
    ndotl_wrap = np.clip((ndotl + 0.35) / 1.35, 0.0, 1.0)
    nz = np.clip(n_rot[..., 2], 0.0, 1.0)
    fresnel = 0.14 * ((1.0 - nz) ** 2.2)
    ao_factor = np.clip(warped_pbr[:, :, 3].astype(np.float32) / 255.0, 0.35, 1.0)

    shade = ((0.55 + 0.52 * ndotl_wrap) * ao_factor + fresnel)[..., None]
    shaded = warped_bgr.astype(np.float32) * shade
    return np.clip(shaded, 0, 255).astype(np.uint8)


def smooth_grid_verts(
    prev_verts: np.ndarray | None,
    curr_verts: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Temporal EMA smoothing on deformed mesh vertices; resets on 180-deg front/back flips."""
    if prev_verts is None or prev_verts.shape != curr_verts.shape:
        return curr_verts
    # Detect horizontal left-right flip between front view and back view (edges swap X sides)
    prev_dir = float(prev_verts[8, 0] - prev_verts[0, 0])
    curr_dir = float(curr_verts[8, 0] - curr_verts[0, 0])
    if prev_dir * curr_dir < 0.0 or float(np.median(np.linalg.norm(curr_verts - prev_verts, axis=1))) > 35.0:
        return curr_verts
    return (alpha * curr_verts + (1.0 - alpha) * prev_verts).astype(np.float32)


def warp_and_blend_bundle(
    frame_bgr: np.ndarray,
    bundle: GarmentBundle,
    landmarks: dict[int, tuple[float, float, float]],
    person_mask: np.ndarray,
    skin_mask: np.ndarray | None = None,
    body_skin: np.ndarray | None = None,
    face_skin: np.ndarray | None = None,
    clothes_mask: np.ndarray | None = None,  # unused; never hides shirtless users
    euler: dict[str, float] | None = None,
    return_diagnostics: bool = False,
    prev_grid_verts: np.ndarray | None = None,
    grid_smooth_alpha: float = 0.55,
    device=None,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Run trained neural VTON (`models/cloth_warper.onnx` + `tryon_blender.onnx`) or pose-anchored fallback."""
    h, w = frame_bgr.shape[:2]
    body_gate = np.clip(np.squeeze(person_mask), 0.0, 1.0)
    active_device = device if device is not None else get_torch_device()

    runner = get_neural_runner(device=active_device)
    if runner.is_ready():
        if skin_mask is not None:
            sm_full = np.clip(np.squeeze(skin_mask), 0.0, 1.0)
        elif body_skin is not None and face_skin is not None:
            sm_full = gate_skin_occlusion_by_z(body_skin, face_skin, landmarks, (h, w))
        else:
            sm_full = compute_arm_occlusion_fallback(frame_bgr, landmarks, body_gate)
        out_bgr = runner.infer(frame_bgr, bundle, landmarks, body_gate, sm_full)
        if not return_diagnostics:
            return out_bgr
        return out_bgr, {
            "warp_mode": "neural_vton_onnx",
            "src_verts_px": np.zeros((0, 2), dtype=np.float32),
            "dst_verts_px": np.zeros((0, 2), dtype=np.float32),
            "dst_full_px": np.zeros((0, 2), dtype=np.float32),
            "triangles": [],
            "total_tris": 0,
            "wrist_occluded_checks": [],
        }

    scale_w = min(1.0, float(WARP_WIDTH) / float(w))
    ww = max(64, int(round(w * scale_w)))
    wh = max(64, int(round(h * scale_w)))

    lm_work = {idx: (pt[0] * scale_w, pt[1] * scale_w, pt[2]) for idx, pt in landmarks.items()}
    src_verts_px, dst_verts_px, triangles = build_pose_anchored_mesh(bundle, lm_work)
    dst_verts_px = smooth_grid_verts(prev_grid_verts, dst_verts_px, alpha=grid_smooth_alpha)

    src_rgba_mip = bundle.albedo_512
    mip_scale = float(src_rgba_mip.shape[1] - 1) / float(max(bundle.albedo_rgba.shape[1] - 1, 1))
    src_verts_mip = src_verts_px * mip_scale

    yaw_deg = float(euler.get("yaw_deg", 0.0)) if euler else 0.0
    pitch_deg = float(euler.get("pitch_deg", 0.0)) if euler else 0.0
    sh_mid_2d = 0.5 * (np.array(landmarks[LEFT_SHOULDER][:2]) + np.array(landmarks[RIGHT_SHOULDER][:2]))
    hip_mid_2d = 0.5 * (np.array(landmarks[LEFT_HIP][:2]) + np.array(landmarks[RIGHT_HIP][:2]))
    u_down_2d = hip_mid_2d - sh_mid_2d
    roll_deg = math.degrees(math.atan2(-float(u_down_2d[0]), float(u_down_2d[1])))

    roi_box, shaded_roi_bgr, final_alpha, wrist_occluded_checks = warp_and_shade_roi_torch(
        bundle=bundle,
        src_verts_mip=src_verts_mip,
        dst_verts_px=dst_verts_px,
        triangles=triangles,
        work_shape=(wh, ww),
        full_shape=(h, w),
        scale_w=scale_w,
        landmarks=landmarks,
        body_gate=body_gate,
        frame_bgr=frame_bgr,
        skin_mask=skin_mask,
        body_skin=body_skin,
        face_skin=face_skin,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        device=active_device,
    )

    out_bgr = frame_bgr.copy()
    if roi_box is not None and shaded_roi_bgr is not None and final_alpha is not None:
        rx0, ry0, rx1, ry1 = roi_box
        gate_roi = body_gate[ry0:ry1, rx0:rx1]
        alpha_3 = cv2.GaussianBlur(final_alpha, (3, 3), 0.65)[..., None]

        ox, oy = 3, 6
        shadow_shift = np.roll(final_alpha, shift=(oy, ox), axis=(0, 1))
        shadow_shift[:oy, :] = 0.0
        shadow_shift[:, :ox] = 0.0
        shadow_ring = np.clip(cv2.GaussianBlur(shadow_shift, (13, 13), 2.8) - final_alpha, 0.0, 1.0)
        shadow_factor = (1.0 - 0.30 * shadow_ring * gate_roi)[..., None]

        base_roi = frame_bgr[ry0:ry1, rx0:rx1].astype(np.float32) * shadow_factor
        comp_roi = shaded_roi_bgr.astype(np.float32) * alpha_3 + base_roi * (1.0 - alpha_3)
        out_bgr[ry0:ry1, rx0:rx1] = np.clip(comp_roi, 0, 255).astype(np.uint8)

    if not return_diagnostics:
        return out_bgr

    dst_full_px = dst_verts_px / max(scale_w, 1e-6)
    diag = {
        "warp_mode": "25d_cylindrical_pbr",
        "src_verts_px": src_verts_px,
        "dst_verts_px": dst_verts_px,
        "dst_full_px": dst_full_px,
        "triangles": triangles,
        "total_tris": len(triangles),
        "wrist_occluded_checks": wrist_occluded_checks,
    }
    return out_bgr, diag


def draw_debug_mesh(
    frame_bgr: np.ndarray,
    dst_verts_px: np.ndarray,
    triangles: list[list[int]],
) -> np.ndarray:
    """Draw the deformed 3D-projected cylindrical mesh triangles onto `frame_bgr`."""
    vis = frame_bgr.copy()
    for tri in triangles:
        pts = np.int32(np.round(dst_verts_px[tri]))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 220), thickness=1, lineType=cv2.LINE_AA)
    for pt in dst_verts_px:
        px, py = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(vis, (px, py), 2, (255, 180, 40), -1, lineType=cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-frame 2.5D cylindrical AR virtual try-on.")
    parser.add_argument("--person", type=Path, required=True, help="Path to person image.")
    parser.add_argument("--bundle", type=Path, default=None, help="Path to AR garment bundle directory.")
    parser.add_argument("--garment", type=Path, default=None, help="Raw garment image (auto-prepared if --bundle omitted).")
    parser.add_argument("--out", type=Path, default=Path("outputs/images/output_tryon.png"), help="Output path.")
    parser.add_argument("--debug-mesh", type=Path, default=None, help="Optional path to save deformed mesh wireframe.")
    parser.add_argument("--device", type=str, default=None, help="Compute device override: auto, cuda, mps, cpu.")
    args = parser.parse_args()

    if args.bundle is None and args.garment is None:
        parser.error("Provide either --bundle or --garment.")

    active_device = get_torch_device(args.device)
    model_path = ensure_pose_model()
    segmenter_path = ensure_segmenter_model()

    t0 = time.perf_counter()
    if args.bundle is not None:
        bundle = load_garment_bundle(args.bundle)
    else:
        bundle = prepare_garment_bundle(args.garment, garment_id=args.garment.stem, out_root=DEFAULT_AR_GARMENTS_ROOT)
    t1 = time.perf_counter()

    frame_bgr = cv2.imread(str(args.person))
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not read person image: {args.person}")

    landmarks, person_mask, body_skin, face_skin, lm3d = detect_pose_and_mask(
        frame_bgr, model_path, segmenter_path
    )
    t2 = time.perf_counter()

    euler = None
    if lm3d is not None:
        from pose_estimator import compute_torso_euler
        euler = compute_torso_euler(lm3d)

    output, diag = warp_and_blend_bundle(
        frame_bgr,
        bundle,
        landmarks,
        person_mask,
        body_skin=body_skin,
        face_skin=face_skin,
        euler=euler,
        return_diagnostics=True,
        device=active_device,
    )
    t3 = time.perf_counter()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), output)
    print(f"Saved result to {args.out}")
    if args.debug_mesh is not None:
        debug_img = draw_debug_mesh(output, diag["dst_full_px"], diag["triangles"])
        args.debug_mesh.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.debug_mesh), debug_img)
        print(f"Saved debug mesh wireframe to {args.debug_mesh}")

    print(f"Quality -> Mode: {diag['warp_mode']} | Triangles: {diag['total_tris']}")
    print(
        f"Timing -> Bundle load/prep: {(t1 - t0) * 1000:.1f} ms | "
        f"Pose + seg (384px proxy): {(t2 - t1) * 1000:.1f} ms | "
        f"2.5D Warp (512px) + PBR + composite: {(t3 - t2) * 1000:.1f} ms"
    )


if __name__ == "__main__":
    main()
