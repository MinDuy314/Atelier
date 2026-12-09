"""Automatic garment category & sleeve classification and MediaPipe landmark bindings."""

import numpy as np

from garment_ar.preprocess import extract_silhouette_features

CATEGORIES = ("tshirt", "longsleeve", "hoodie", "pants", "dress")
SLEEVE_TYPES = ("sleeveless", "short", "long")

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


def classify_garment(
    canvas_rgba: np.ndarray,
    features: dict | None = None,
    category_override: str | None = None,
    sleeve_override: str | None = None,
) -> tuple[str, str]:
    """Classify garment category (`tshirt`, `longsleeve`, `hoodie`, `pants`, `dress`) and sleeve type."""
    if features is None:
        features = extract_silhouette_features(canvas_rgba)

    mask = features["mask"]
    x_min, y_min, x_max, y_max = features["bbox_px"]
    bbox_w = max(1, x_max - x_min + 1)
    bbox_h = max(1, y_max - y_min + 1)
    aspect = features["bbox_aspect"]
    bottom_center_fill = features["bottom_center_fill"]

    # 1. Detect pants via split between legs in the lower half
    is_pants = bottom_center_fill < 0.28 and aspect < 0.95

    if is_pants:
        inferred_cat = "pants"
        inferred_sleeve = "sleeveless"
    else:
        # Analyze upper-body width vs torso width to infer sleeve length
        # Torso core width at 60%-75% height
        torso_rows = [
            np.where(mask[int(y_min + f * (bbox_h - 1)), :] > 0)[0]
            for f in (0.60, 0.70, 0.75)
        ]
        torso_widths = [len(r) for r in torso_rows if len(r) > 0]
        torso_w = float(np.median(torso_widths)) if torso_widths else float(bbox_w)

        # Upper span width at 20%-35% height (shoulders + sleeves)
        upper_rows = [
            np.where(mask[int(y_min + f * (bbox_h - 1)), :] > 0)[0]
            for f in (0.20, 0.25, 0.35)
        ]
        upper_widths = [(r.max() - r.min() + 1) for r in upper_rows if len(r) > 0]
        upper_span = float(np.max(upper_widths)) if upper_widths else float(bbox_w)

        # Lower-mid span at 55% height (catches long sleeves hanging alongside torso)
        mid_row = np.where(mask[int(y_min + 0.55 * (bbox_h - 1)), :] > 0)[0]
        mid_span = float(mid_row.max() - mid_row.min() + 1) if len(mid_row) > 0 else torso_w

        sleeve_ratio = upper_span / max(torso_w, 1.0)
        long_sleeve_ratio = mid_span / max(torso_w, 1.0)

        # Check top-center peak for hoodie hood
        top_band = mask[y_min : y_min + int(0.14 * bbox_h), int(x_min + 0.35 * bbox_w) : int(x_min + 0.65 * bbox_w)]
        top_fill = float(top_band.mean()) if top_band.size > 0 else 0.0

        if sleeve_ratio < 1.15 and long_sleeve_ratio < 1.15:
            inferred_sleeve = "sleeveless"
        elif long_sleeve_ratio > 1.32 or sleeve_ratio > 1.72:
            inferred_sleeve = "long"
        else:
            inferred_sleeve = "short"

        if aspect < 0.62 and sleeve_ratio < 1.55:
            inferred_cat = "dress"
        elif inferred_sleeve == "long" and top_fill > 0.55:
            inferred_cat = "hoodie"
        elif inferred_sleeve == "long":
            inferred_cat = "longsleeve"
        else:
            inferred_cat = "tshirt"

    category = category_override if category_override in CATEGORIES else inferred_cat
    sleeve_type = sleeve_override if sleeve_override in SLEEVE_TYPES else inferred_sleeve
    return category, sleeve_type


def default_landmark_bindings(category: str) -> dict[str, dict]:
    """Return MediaPipe Pose landmark binding weights for each semantic anchor."""
    if category == "pants":
        return {
            "waist_left": {"landmarks": [LEFT_HIP], "weights": [1.0]},
            "waist_center": {"landmarks": [LEFT_HIP, RIGHT_HIP], "weights": [0.5, 0.5]},
            "waist_right": {"landmarks": [RIGHT_HIP], "weights": [1.0]},
            "crotch": {"landmarks": [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE], "weights": [0.35, 0.35, 0.15, 0.15]},
            "left_knee": {"landmarks": [LEFT_KNEE], "weights": [1.0]},
            "right_knee": {"landmarks": [RIGHT_KNEE], "weights": [1.0]},
            "left_ankle": {"landmarks": [LEFT_ANKLE], "weights": [1.0]},
            "right_ankle": {"landmarks": [RIGHT_ANKLE], "weights": [1.0]},
        }

    return {
        "neck_center": {"landmarks": [LEFT_SHOULDER, RIGHT_SHOULDER], "weights": [0.5, 0.5]},
        "neck_right": {"landmarks": [RIGHT_SHOULDER, LEFT_SHOULDER], "weights": [0.75, 0.25]},
        "neck_left": {"landmarks": [LEFT_SHOULDER, RIGHT_SHOULDER], "weights": [0.75, 0.25]},
        "left_shoulder": {"landmarks": [LEFT_SHOULDER], "weights": [1.0]},
        "right_shoulder": {"landmarks": [RIGHT_SHOULDER], "weights": [1.0]},
        "left_armpit": {"landmarks": [LEFT_SHOULDER, LEFT_HIP], "weights": [0.75, 0.25]},
        "right_armpit": {"landmarks": [RIGHT_SHOULDER, RIGHT_HIP], "weights": [0.75, 0.25]},
        "left_elbow": {"landmarks": [LEFT_ELBOW], "weights": [1.0]},
        "right_elbow": {"landmarks": [RIGHT_ELBOW], "weights": [1.0]},
        "left_cuff": {"landmarks": [LEFT_WRIST], "weights": [1.0]},
        "right_cuff": {"landmarks": [RIGHT_WRIST], "weights": [1.0]},
        "hem_left": {"landmarks": [LEFT_HIP], "weights": [1.0]},
        "hem_center": {"landmarks": [LEFT_HIP, RIGHT_HIP], "weights": [0.5, 0.5]},
        "hem_right": {"landmarks": [RIGHT_HIP], "weights": [1.0]},
    }
