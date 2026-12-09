"""Offline 2.5D AI depth, high-frequency fold fusion, tangent normal, and AO map generation."""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def _run_depth_subprocess(comp_rgb: np.ndarray) -> np.ndarray:
    """Run Depth Anything V2 Small in a clean subprocess to avoid torch/onnxruntime OpenMP conflicts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.png"
        out_path = Path(tmpdir) / "depth.npy"
        Image.fromarray(comp_rgb, mode="RGB").save(in_path)

        from garment_ar.device_utils import get_torch_device
        dev_str = get_torch_device().type
        code = (
            "import sys, torch, numpy as np\n"
            "from PIL import Image\n"
            "from transformers import pipeline\n"
            f"device = {dev_str!r}\n"
            f"pipe = pipeline('depth-estimation', model='{DEPTH_MODEL_ID}', device=device)\n"
            "res = pipe(Image.open(sys.argv[1]).convert('RGB'))\n"
            "np.save(sys.argv[2], np.array(res['depth'], dtype=np.float32))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, str(in_path), str(out_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"Depth subprocess failed: {proc.stderr[-300:]}")
        return np.load(out_path)


def estimate_garment_depth(canvas_rgba: np.ndarray) -> tuple[np.ndarray, str]:
    """Estimate macro depth map in [0, 1] using Depth Anything V2 Small (or fallback if offline)."""
    mask = (canvas_rgba[:, :, 3] > 20).astype(np.uint8)
    try:
        # Composite on neutral mid-gray so background doesn't skew depth normalization
        bg = np.full((canvas_rgba.shape[0], canvas_rgba.shape[1], 3), 128.0, dtype=np.float32)
        alpha = canvas_rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = np.clip(canvas_rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

        depth_raw = _run_depth_subprocess(comp)
        if depth_raw.shape[:2] != canvas_rgba.shape[:2]:
            depth_raw = cv2.resize(
                depth_raw,
                (canvas_rgba.shape[1], canvas_rgba.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        fg_vals = depth_raw[mask > 0]
        if len(fg_vals) > 0:
            d_min, d_max = float(np.percentile(fg_vals, 2)), float(np.percentile(fg_vals, 98))
            depth_norm = np.clip((depth_raw - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
        else:
            depth_norm = np.zeros_like(depth_raw)
        return depth_norm * mask.astype(np.float32), "depth_anything_v2_small"
    except Exception:
        return _fallback_cylindrical_depth(canvas_rgba), "fallback_cylindrical"


def _fallback_cylindrical_depth(canvas_rgba: np.ndarray) -> np.ndarray:
    """Fallback cylindrical dome depth when offline weights cannot be downloaded."""
    mask = (canvas_rgba[:, :, 3] > 20).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = float(dist.max())
    norm_dist = np.clip(dist / max_dist, 0.0, 1.0) if max_dist > 1e-6 else np.zeros_like(dist)
    dome = np.sin(norm_dist * (np.pi * 0.5)) ** 0.75
    return dome * mask.astype(np.float32)


def _extract_bilateral_fold_detail(canvas_rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract high-frequency collar ribbing, seams, and cloth wrinkles via bilateral luminance residual."""
    rgb = canvas_rgba[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    base = cv2.bilateralFilter(gray, d=9, sigmaColor=0.08, sigmaSpace=12.0)
    residual = gray - base
    # Normalize residual into [0, 1] centered at 0.5
    detail = np.clip(0.5 + residual * 3.0, 0.0, 1.0)
    return detail * mask.astype(np.float32)


def depth_to_normal_map(depth_u8: np.ndarray, mask: np.ndarray, strength: float = 5.5) -> np.ndarray:
    """Derive a high-contrast tangent-space RGB normal map (`strength=5.5`) from `depth_u8`."""
    depth_f = depth_u8.astype(np.float32) / 255.0
    smooth = cv2.GaussianBlur(depth_f, (5, 5), 1.2)

    dz_dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dz_dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * strength

    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(smooth)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm
    ny /= norm
    nz /= norm

    normal_rgb = np.stack(
        [
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    neutral = np.array([128, 128, 255], dtype=np.uint8)
    normal_rgb[mask == 0] = neutral
    return normal_rgb


def generate_ao_map(depth_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Bake 1024x1024 grayscale Ambient Occlusion map darkening valleys, neck cavity, and underarms."""
    depth_blur = cv2.GaussianBlur(depth_norm.astype(np.float32), (31, 31), 10.0)
    # Valleys where local depth dips below neighborhood average
    cavity = np.clip(depth_blur - depth_norm, 0.0, 0.5) * 2.2

    # Subtle darkening near silhouette/armpit seams and top collar cavity
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5).astype(np.float32)
    edge_ao = np.clip(dist / 28.0, 0.65, 1.0)

    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    neck_ao = np.ones((h, w), dtype=np.float32)
    if len(ys) > 0:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        cx = int(round(0.5 * (x0 + x1)))
        cy = int(round(y0 + 0.10 * (y1 - y0)))
        rx = max(12, int(round(0.14 * (x1 - x0))))
        ry = max(12, int(round(0.10 * (y1 - y0))))
        yy, xx = np.ogrid[:h, :w]
        ell = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
        neck_ao = np.where(ell < 1.0, 0.72 + 0.28 * ell, 1.0).astype(np.float32)

    ao = np.clip((1.0 - cavity) * edge_ao * neck_ao, 0.35, 1.0)
    ao_u8 = np.clip(ao * 255.0, 0, 255).astype(np.uint8)
    ao_u8[mask == 0] = 255
    return ao_u8


def generate_depth_and_normal(canvas_rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate fused `depth_map.png` (70% AI + 30% fold), `normal_map.png` (strength 5.5), and `ao_map.png`."""
    mask = (canvas_rgba[:, :, 3] > 20).astype(np.uint8)
    macro_depth, backend = estimate_garment_depth(canvas_rgba)
    fold_detail = _extract_bilateral_fold_detail(canvas_rgba, mask)

    fused = np.clip(0.70 * macro_depth + 0.30 * fold_detail, 0.0, 1.0) * mask.astype(np.float32)
    depth_u8 = np.clip(fused * 255.0, 0, 255).astype(np.uint8)
    depth_u8[mask == 0] = 0

    normal_rgb = depth_to_normal_map(depth_u8, mask, strength=5.5)
    ao_u8 = generate_ao_map(fused, mask)
    return depth_u8, normal_rgb, ao_u8, backend
