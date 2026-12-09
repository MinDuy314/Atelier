"""Garment image preprocessing: background removal, upright alignment, and 1024x1024 normalization."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rembg import remove

from garment_ar import CANVAS_SIZE


def extract_garment_rgba(garment_source: Path | Image.Image) -> np.ndarray:
    """Remove background from a garment image and crop tightly to non-transparent bounds."""
    if isinstance(garment_source, Path):
        pil_img = Image.open(garment_source).convert("RGBA")
    else:
        pil_img = garment_source.convert("RGBA")

    rgba = np.array(remove(pil_img))
    return crop_tight_rgba(rgba, alpha_threshold=20)


def crop_tight_rgba(rgba: np.ndarray, alpha_threshold: int = 20) -> np.ndarray:
    """Crop an RGBA image tightly to the bounding box of pixels above `alpha_threshold`."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > alpha_threshold)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No foreground garment pixels found after background removal.")
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def clean_alpha_edges(rgba: np.ndarray) -> np.ndarray:
    """Remove stray alpha specks and anti-alias silhouette edges cleanly."""
    out = rgba.copy()
    alpha = out[:, :, 3]

    # Keep only the largest connected foreground component to drop floating tags/artifacts
    binary = (alpha > 20).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep_mask = (labels == largest_label).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        keep_mask = cv2.morphologyEx(keep_mask, cv2.MORPH_CLOSE, kernel)
        alpha = np.where(keep_mask > 0, alpha, 0).astype(np.uint8)

    # Sharpen alpha ramp to avoid semi-transparent halos, keeping only a crisp ~1.5px AA edge
    alpha[alpha < 24] = 0
    alpha[alpha > 220] = 255
    feathered = cv2.GaussianBlur(alpha, (3, 3), 0.5)
    interior = alpha > 240
    out[:, :, 3] = np.where(interior, alpha, feathered)
    return out


def align_upright(rgba: np.ndarray, max_tilt_deg: float = 25.0) -> np.ndarray:
    """Rotate a slightly tilted flat-lay garment upright using its principal axis."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 32)
    if len(xs) < 100:
        return rgba

    pts = np.column_stack((xs - xs.mean(), ys - ys.mean())).astype(np.float64)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]  # (dx, dy)

    # Angle relative to vertical axis (0, 1)
    if principal[1] < 0:
        principal = -principal
    tilt_deg = float(np.degrees(np.arctan2(principal[0], principal[1])))

    if abs(tilt_deg) < 2.0 or abs(tilt_deg) > max_tilt_deg:
        return rgba

    h, w = rgba.shape[:2]
    diag = int(np.ceil(np.hypot(w, h)))
    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, -tilt_deg, 1.0)
    mat[0, 2] += (diag - w) * 0.5
    mat[1, 2] += (diag - h) * 0.5

    rotated = cv2.warpAffine(
        rgba,
        mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return crop_tight_rgba(rotated, alpha_threshold=20)


def normalize_to_canvas(
    rgba: np.ndarray,
    canvas_size: int = CANVAS_SIZE,
    pad_ratio: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Scale and center an upright RGBA garment onto a square `canvas_size` RGBA canvas."""
    h, w = rgba.shape[:2]
    aspect_ratio = round(w / max(h, 1), 4)

    usable = int(round(canvas_size * (1.0 - 2.0 * pad_ratio)))
    scale = usable / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgba, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    x0 = (canvas_size - new_w) // 2
    y0 = (canvas_size - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, aspect_ratio


def extract_silhouette_features(canvas_rgba: np.ndarray) -> dict:
    """Compute normalized [0, 1] silhouette bounding box, contours, and row-width profile."""
    h, w = canvas_rgba.shape[:2]
    mask = (canvas_rgba[:, :, 3] > 32).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Normalized garment canvas has empty foreground mask.")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox_w = max(1, x_max - x_min + 1)
    bbox_h = max(1, y_max - y_min + 1)

    # Sample row extents at normalized vertical fractions v in [0..1] of bbox
    row_extents: dict[float, tuple[float, float, float]] = {}
    for frac in np.linspace(0.0, 1.0, 21):
        ry = min(y_max, max(y_min, int(round(y_min + frac * (bbox_h - 1)))))
        row_xs = np.where(mask[ry, :] > 0)[0]
        if len(row_xs) > 0:
            row_extents[round(float(frac), 2)] = (
                float(row_xs.min()) / w,
                float(row_xs.max()) / w,
                float(len(row_xs)) / bbox_w,
            )
        else:
            row_extents[round(float(frac), 2)] = (0.5, 0.5, 0.0)

    # Check bottom-center gap (detects pant legs vs solid hem)
    center_band_x0 = int(round(x_min + 0.42 * bbox_w))
    center_band_x1 = int(round(x_min + 0.58 * bbox_w))
    lower_y0 = int(round(y_min + 0.58 * bbox_h))
    lower_center = mask[lower_y0 : y_max + 1, center_band_x0 : center_band_x1 + 1]
    bottom_center_fill = float(lower_center.mean()) if lower_center.size > 0 else 1.0

    return {
        "bbox_px": (x_min, y_min, x_max, y_max),
        "bbox_norm": (x_min / w, y_min / h, x_max / w, y_max / h),
        "bbox_aspect": bbox_w / bbox_h,
        "row_extents": row_extents,
        "bottom_center_fill": bottom_center_fill,
        "mask": mask,
    }


def preprocess_garment(
    garment_source: Path | Image.Image,
    canvas_size: int = CANVAS_SIZE,
) -> tuple[np.ndarray, float, dict]:
    """Run full preprocessing: rembg cutout -> clean alpha -> upright align -> 1024x1024 canvas."""
    rgba = extract_garment_rgba(garment_source)
    rgba = clean_alpha_edges(rgba)
    rgba = align_upright(rgba)
    canvas_rgba, aspect_ratio = normalize_to_canvas(rgba, canvas_size=canvas_size)
    features = extract_silhouette_features(canvas_rgba)
    return canvas_rgba, aspect_ratio, features
