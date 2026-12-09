"""Build and fit a 2D triangulated control cage (`control_mesh.json`) to a normalized garment."""

import numpy as np

from garment_ar import SCHEMA_VERSION
from garment_ar.preprocess import extract_silhouette_features

TOP_REQUIRED_ANCHORS = (
    "neck_center",
    "left_shoulder",
    "right_shoulder",
    "left_armpit",
    "right_armpit",
    "left_elbow",
    "right_elbow",
    "left_cuff",
    "right_cuff",
    "hem_left",
    "hem_center",
    "hem_right",
)

PANTS_REQUIRED_ANCHORS = (
    "waist_left",
    "waist_center",
    "waist_right",
    "crotch",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _row_x_span(mask: np.ndarray, y_norm: float) -> tuple[float, float] | None:
    """Return normalized (x_left, x_right) of foreground pixels at vertical fraction `y_norm`."""
    h, w = mask.shape[:2]
    ry = min(h - 1, max(0, int(round(y_norm * (h - 1)))))
    xs = np.where(mask[ry, :] > 0)[0]
    if len(xs) == 0:
        return None
    return float(xs.min()) / w, float(xs.max()) / w


def _build_top_cage(features: dict, sleeve_type: str) -> dict:
    """Build a triangulated 2D control cage for tops and dresses."""
    mask = features["mask"]
    x_min, y_min, x_max, y_max = features["bbox_norm"]
    bw = max(1e-4, x_max - x_min)
    bh = max(1e-4, y_max - y_min)

    # Estimate torso core width from lower-mid body (62%..78% height)
    torso_spans = [
        _row_x_span(mask, y_min + f * bh) for f in (0.62, 0.70, 0.78)
    ]
    valid_spans = [s for s in torso_spans if s is not None]
    if valid_spans:
        torso_l = float(np.median([s[0] for s in valid_spans]))
        torso_r = float(np.median([s[1] for s in valid_spans]))
    else:
        torso_l, torso_r = x_min + 0.18 * bw, x_max - 0.18 * bw

    cx = 0.5 * (torso_l + torso_r)
    half_tw = max(0.06, 0.5 * (torso_r - torso_l))

    # Detect front-collar dip along center column (either open neck cutout or ~0.14*bh dip)
    cx_px = min(mask.shape[1] - 1, max(0, int(round(cx * mask.shape[1]))))
    col_fg = np.where(mask[:, cx_px] > 0)[0]
    first_fg_y = float(col_fg.min()) / mask.shape[0] if len(col_fg) > 0 else y_min
    y_neck_dip = max(first_fg_y, y_min + 0.14 * bh)
    y_neck_peak = y_min + 0.015 * bh
    y_shoulder = y_min + 0.09 * bh
    # Detect actual armpit notch (lowest y of sleeve inner hem, or ~0.40*bh)
    y_armpit = y_min + 0.40 * bh
    y_mid = y_min + 0.64 * bh
    y_hem = y_max - 0.015 * bh

    # Torso 3x4 grid: columns [image_left (wearer right), center, image_right (wearer left)]
    # Rows: top (shoulder/neck), armpit, mid, hem
    r_sh_x = max(x_min + 0.02, cx - half_tw * 1.06)
    l_sh_x = min(x_max - 0.02, cx + half_tw * 1.06)
    r_arm_x = cx - half_tw
    l_arm_x = cx + half_tw

    mid_span = _row_x_span(mask, y_mid)
    r_mid_x = max(r_arm_x - 0.04, mid_span[0]) if mid_span else r_arm_x
    l_mid_x = min(l_arm_x + 0.04, mid_span[1]) if mid_span else l_arm_x

    hem_span = _row_x_span(mask, y_hem - 0.02 * bh)
    r_hem_x = hem_span[0] if hem_span else r_arm_x
    l_hem_x = hem_span[1] if hem_span else l_arm_x

    # Detect outer sleeve tip and lower sleeve cuff corner on each side
    # Image-left = wearer's right; image-right = wearer's left
    upper_half_h = max(1, int((y_min + 0.62 * bh) * mask.shape[0]))
    top_y_px = max(0, int(y_min * mask.shape[0]))
    sub_mask = mask[top_y_px:upper_half_h, :]
    ys_s, xs_s = np.where(sub_mask > 0)

    if len(xs_s) > 0 and sleeve_type != "sleeveless":
        leftmost_idx = int(np.argmin(xs_s))
        rightmost_idx = int(np.argmax(xs_s))
        r_cuff_x = float(xs_s[leftmost_idx]) / mask.shape[1]
        r_cuff_y = float(ys_s[leftmost_idx] + top_y_px) / mask.shape[0]
        l_cuff_x = float(xs_s[rightmost_idx]) / mask.shape[1]
        l_cuff_y = float(ys_s[rightmost_idx] + top_y_px) / mask.shape[0]

        # Clamp cuff inside reasonable range relative to shoulders
        r_cuff_x = min(r_cuff_x, r_sh_x - 0.03)
        l_cuff_x = max(l_cuff_x, l_sh_x + 0.03)

        # Find lowest foreground pixel in each sleeve band (outside torso core) for sleeve inner hem
        r_band = (xs_s / mask.shape[1]) < (r_arm_x - 0.015)
        if np.any(r_band):
            r_low_idx = int(np.argmax(ys_s[r_band]))
            r_elb_bot_x = float(xs_s[r_band][r_low_idx]) / mask.shape[1]
            r_elb_bot_y = float(ys_s[r_band][r_low_idx] + top_y_px) / mask.shape[0]
        else:
            r_elb_bot_x, r_elb_bot_y = r_cuff_x + 0.05, max(r_cuff_y + 0.08, y_armpit + 0.05)

        l_band = (xs_s / mask.shape[1]) > (l_arm_x + 0.015)
        if np.any(l_band):
            l_low_idx = int(np.argmax(ys_s[l_band]))
            l_elb_bot_x = float(xs_s[l_band][l_low_idx]) / mask.shape[1]
            l_elb_bot_y = float(ys_s[l_band][l_low_idx] + top_y_px) / mask.shape[0]
        else:
            l_elb_bot_x, l_elb_bot_y = l_cuff_x - 0.05, max(l_cuff_y + 0.08, y_armpit + 0.05)

        # Snap armpit y to the detected sleeve inner-hem y so [shoulder, armpit, sleeve_under] stays 100% opaque
        y_armpit = max(y_armpit, min(r_elb_bot_y, l_elb_bot_y) - 0.02 * bh)
    else:
        r_cuff_x, r_cuff_y = r_sh_x - 0.02, y_shoulder + 0.05 * bh
        l_cuff_x, l_cuff_y = l_sh_x + 0.02, y_shoulder + 0.05 * bh
        r_elb_bot_x, r_elb_bot_y = r_arm_x - 0.02, y_armpit + 0.02 * bh
        l_elb_bot_x, l_elb_bot_y = l_arm_x + 0.02, y_armpit + 0.02 * bh

    r_elbow_x = 0.5 * (r_sh_x + r_cuff_x)
    r_elbow_y = 0.5 * (y_shoulder + r_cuff_y)
    l_elbow_x = 0.5 * (l_sh_x + l_cuff_x)
    l_elbow_y = 0.5 * (y_shoulder + l_cuff_y)

    vertices = [
        # Torso row 0 (top): 0..2
        [r_sh_x, y_shoulder],   # 0: right_shoulder
        [cx, y_neck_dip],       # 1: neck_center (front collar scoop)
        [l_sh_x, y_shoulder],   # 2: left_shoulder
        # Torso row 1 (armpit): 3..5
        [r_arm_x, y_armpit],    # 3: right_armpit
        [cx, y_armpit],         # 4: chest_center
        [l_arm_x, y_armpit],    # 5: left_armpit
        # Torso row 2 (mid): 6..8
        [r_mid_x, y_mid],       # 6: mid_right
        [cx, y_mid],            # 7: mid_center
        [l_mid_x, y_mid],       # 8: mid_left
        # Torso row 3 (hem): 9..11
        [r_hem_x, y_hem],       # 9: hem_right
        [cx, y_hem],            # 10: hem_center
        [l_hem_x, y_hem],       # 11: hem_left
        # Right sleeve (image left): 12..14
        [r_elbow_x, r_elbow_y],     # 12: right_elbow
        [r_cuff_x, r_cuff_y],       # 13: right_cuff
        [r_elb_bot_x, r_elb_bot_y], # 14: right_sleeve_under
        # Left sleeve (image right): 15..17
        [l_elbow_x, l_elbow_y],     # 15: left_elbow
        [l_cuff_x, l_cuff_y],       # 16: left_cuff
        [l_elb_bot_x, l_elb_bot_y], # 17: left_sleeve_under
        # Collar peaks: 18..19
        [cx - half_tw * 0.42, y_neck_peak], # 18: neck_right
        [cx + half_tw * 0.42, y_neck_peak], # 19: neck_left
    ]

    # Clamp all vertices strictly to [0.0, 1.0]
    vertices = [[round(float(np.clip(x, 0.0, 1.0)), 5), round(float(np.clip(y, 0.0, 1.0)), 5)] for x, y in vertices]

    # Deterministic torso 3x4 grid + scooped collar triangulation
    triangles = [
        # Row 0-1 (scooped collar + upper chest)
        [0, 18, 3], [18, 1, 3], [1, 4, 3],
        [1, 19, 4], [19, 5, 4], [19, 2, 5],
        # Row 1-2
        [3, 4, 6], [4, 7, 6],
        [4, 5, 7], [5, 8, 7],
        # Row 2-3
        [6, 7, 9], [7, 10, 9],
        [7, 8, 10], [8, 11, 10],
        # Right sleeve (image left)
        [0, 3, 14], [0, 14, 12], [12, 14, 13],
        # Left sleeve (image right)
        [2, 15, 17], [2, 17, 5], [15, 16, 17],
    ]

    anchors = {
        "neck_center": 1,
        "neck_right": 18,
        "neck_left": 19,
        "left_shoulder": 2,
        "right_shoulder": 0,
        "left_armpit": 5,
        "right_armpit": 3,
        "left_elbow": 15,
        "right_elbow": 12,
        "left_cuff": 16,
        "left_cuff_outer": 16,
        "left_cuff_inner": 17,
        "right_cuff": 13,
        "right_cuff_outer": 13,
        "right_cuff_inner": 14,
        "hem_left": 11,
        "hem_center": 10,
        "hem_right": 9,
    }

    # Measure true garment proportions in UV space
    sh_r = np.array(vertices[anchors["right_shoulder"]], dtype=np.float64)
    sh_l = np.array(vertices[anchors["left_shoulder"]], dtype=np.float64)
    hem_r = np.array(vertices[anchors["hem_right"]], dtype=np.float64)
    hem_l = np.array(vertices[anchors["hem_left"]], dtype=np.float64)
    hem_c = np.array(vertices[anchors["hem_center"]], dtype=np.float64)
    arm_r = np.array(vertices[anchors["right_armpit"]], dtype=np.float64)
    arm_l = np.array(vertices[anchors["left_armpit"]], dtype=np.float64)
    rc_out = np.array(vertices[anchors["right_cuff_outer"]], dtype=np.float64)
    rc_in = np.array(vertices[anchors["right_cuff_inner"]], dtype=np.float64)
    lc_out = np.array(vertices[anchors["left_cuff_outer"]], dtype=np.float64)
    lc_in = np.array(vertices[anchors["left_cuff_inner"]], dtype=np.float64)

    garment_shoulder_w = float(abs(sh_l[0] - sh_r[0]))
    sh_mid_y = 0.5 * (sh_r[1] + sh_l[1])
    garment_torso_h = float(abs(hem_c[1] - sh_mid_y))
    torso_aspect_ratio = garment_torso_h / max(garment_shoulder_w, 1e-4)

    r_cuff_mid = 0.5 * (rc_out + rc_in)
    l_cuff_mid = 0.5 * (lc_out + lc_in)
    r_slv_len = float(np.linalg.norm(r_cuff_mid - sh_r))
    l_slv_len = float(np.linalg.norm(l_cuff_mid - sh_l))
    sleeve_length_ratio = (0.5 * (r_slv_len + l_slv_len)) / max(garment_torso_h, 1e-4)

    r_cuff_w = float(np.linalg.norm(rc_out - rc_in))
    l_cuff_w = float(np.linalg.norm(lc_out - lc_in))
    sleeve_width_ratio = (0.5 * (r_cuff_w + l_cuff_w)) / max(garment_shoulder_w, 1e-4)
    hem_width_ratio = float(np.linalg.norm(hem_l - hem_r)) / max(garment_shoulder_w, 1e-4)

    proportions = {
        "garment_shoulder_w": round(garment_shoulder_w, 5),
        "garment_torso_h": round(garment_torso_h, 5),
        "torso_aspect_ratio": round(torso_aspect_ratio, 5),
        "sleeve_length_ratio": round(sleeve_length_ratio, 5),
        "sleeve_width_ratio": round(sleeve_width_ratio, 5),
        "hem_width_ratio": round(hem_width_ratio, 5),
    }

    uv_partitions = {
        "u_armpit_R": round(float(arm_r[0]), 5),
        "u_armpit_L": round(float(arm_l[0]), 5),
        "v_armpit": round(float(0.5 * (arm_r[1] + arm_l[1])), 5),
        "v_cuff": round(float(0.5 * (r_cuff_mid[1] + l_cuff_mid[1])), 5),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "vertices": vertices,
        "triangles": triangles,
        "anchors": anchors,
        "proportions": proportions,
        "uv_partitions": uv_partitions,
    }


def _build_pants_cage(features: dict) -> dict:
    """Build a triangulated 2D control cage for pants."""
    mask = features["mask"]
    x_min, y_min, x_max, y_max = features["bbox_norm"]
    bw = max(1e-4, x_max - x_min)
    bh = max(1e-4, y_max - y_min)

    y_waist = y_min + 0.03 * bh
    y_crotch = y_min + 0.36 * bh
    y_knee = y_min + 0.66 * bh
    y_ankle = y_max - 0.02 * bh

    waist_span = _row_x_span(mask, y_waist + 0.02 * bh) or (x_min + 0.1 * bw, x_max - 0.1 * bw)
    w_r, w_l = waist_span
    w_c = 0.5 * (w_r + w_l)

    hip_span = _row_x_span(mask, y_crotch) or (x_min, x_max)
    h_r, h_l = hip_span

    # Split mask into image-left (wearer right leg) and image-right (wearer left leg)
    mid_px = int(round(w_c * mask.shape[1]))

    def leg_span(y_norm: float, is_left_img: bool) -> tuple[float, float]:
        ry = min(mask.shape[0] - 1, max(0, int(round(y_norm * (mask.shape[0] - 1)))))
        row = mask[ry, :mid_px] if is_left_img else mask[ry, mid_px:]
        offset = 0 if is_left_img else mid_px
        xs = np.where(row > 0)[0]
        if len(xs) == 0:
            return (w_r, w_c - 0.02) if is_left_img else (w_c + 0.02, w_l)
        return float(xs.min() + offset) / mask.shape[1], float(xs.max() + offset) / mask.shape[1]

    rk_out, rk_in = leg_span(y_knee, True)
    lk_in, lk_out = leg_span(y_knee, False)
    ra_out, ra_in = leg_span(y_ankle - 0.02 * bh, True)
    la_in, la_out = leg_span(y_ankle - 0.02 * bh, False)

    vertices = [
        # Waist: 0..2
        [w_r, y_waist],   # 0: waist_right
        [w_c, y_waist],   # 1: waist_center
        [w_l, y_waist],   # 2: waist_left
        # Crotch/hips: 3..5
        [h_r, y_crotch],  # 3: hip_right_outer
        [w_c, y_crotch],  # 4: crotch
        [h_l, y_crotch],  # 5: hip_left_outer
        # Right leg (image left): 6..11
        [rk_out, y_knee],                  # 6
        [0.5 * (rk_out + rk_in), y_knee],  # 7: right_knee
        [rk_in, y_knee],                   # 8
        [ra_out, y_ankle],                 # 9
        [0.5 * (ra_out + ra_in), y_ankle], # 10: right_ankle
        [ra_in, y_ankle],                  # 11
        # Left leg (image right): 12..17
        [lk_in, y_knee],                   # 12
        [0.5 * (lk_in + lk_out), y_knee],  # 13: left_knee
        [lk_out, y_knee],                  # 14
        [la_in, y_ankle],                  # 15
        [0.5 * (la_in + la_out), y_ankle], # 16: left_ankle
        [la_out, y_ankle],                 # 17
    ]
    vertices = [[round(float(np.clip(x, 0.0, 1.0)), 5), round(float(np.clip(y, 0.0, 1.0)), 5)] for x, y in vertices]

    triangles = [
        # Pelvis
        [0, 1, 3], [1, 4, 3],
        [1, 2, 4], [2, 5, 4],
        # Right leg upper
        [3, 4, 6], [4, 7, 6], [4, 8, 7],
        # Right leg lower
        [6, 7, 9], [7, 10, 9], [7, 8, 10], [8, 11, 10],
        # Left leg upper
        [4, 5, 13], [4, 13, 12], [5, 14, 13],
        # Left leg lower
        [12, 13, 15], [13, 16, 15], [13, 14, 16], [14, 17, 16],
    ]

    anchors = {
        "waist_left": 2,
        "waist_center": 1,
        "waist_right": 0,
        "crotch": 4,
        "left_knee": 13,
        "right_knee": 7,
        "left_ankle": 16,
        "right_ankle": 10,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "vertices": vertices,
        "triangles": triangles,
        "anchors": anchors,
    }


def build_control_mesh(
    canvas_rgba: np.ndarray,
    category: str,
    sleeve_type: str,
    features: dict | None = None,
) -> dict:
    """Build a 2D triangulated `control_mesh.json` fitted to the normalized garment."""
    if features is None:
        features = extract_silhouette_features(canvas_rgba)

    if category == "pants":
        return _build_pants_cage(features)
    return _build_top_cage(features, sleeve_type)
