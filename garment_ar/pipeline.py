"""End-to-end offline garment ingestion pipeline producing `assets/ar_garments/<garment_id>/`."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from garment_ar import CANVAS_SIZE, SCHEMA_VERSION, GarmentBundle, load_garment_bundle
from garment_ar.classify import classify_garment, default_landmark_bindings
from garment_ar.depth_normal import generate_depth_and_normal
from garment_ar.device_utils import resolve_repo_path
from garment_ar.mesh_cage import build_control_mesh
from garment_ar.preprocess import preprocess_garment
from garment_ar.validate import validate_bundle

DEFAULT_AR_GARMENTS_ROOT = resolve_repo_path("assets/ar_garments")


def render_keypoint_preview(canvas_rgba: np.ndarray, control_mesh: dict) -> np.ndarray:
    """Render `albedo.png` with labeled semantic keypoints and cage lines for visual verification."""
    h, w = canvas_rgba.shape[:2]
    # Composite onto neutral dark-slate background so light and dark garments are both clear
    bg = np.full((h, w, 3), (32, 36, 44), dtype=np.float32)
    alpha = canvas_rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = canvas_rgba[:, :, :3].astype(np.float32)
    comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    vis_bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)

    verts = control_mesh["vertices"]
    tris = control_mesh["triangles"]
    anchors = control_mesh["anchors"]

    pts_px = [(int(round(u * (w - 1))), int(round(v * (h - 1)))) for u, v in verts]
    for tri in tris:
        poly = np.array([pts_px[i] for i in tri], dtype=np.int32)
        cv2.polylines(vis_bgr, [poly], isClosed=True, color=(80, 220, 190), thickness=2, lineType=cv2.LINE_AA)

    for name, idx in anchors.items():
        if name in ("left_cuff", "right_cuff"):
            continue
        if 0 <= idx < len(pts_px):
            px, py = pts_px[idx]
            color = (60, 140, 255) if "neck" in name else (40, 220, 255) if "cuff" in name else (80, 110, 255)
            cv2.circle(vis_bgr, (px, py), 7, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(vis_bgr, (px, py), 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)
            cv2.putText(
                vis_bgr,
                name,
                (px + 9, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return vis_bgr


def prepare_garment_bundle(
    garment_source: Path | Image.Image,
    garment_id: str,
    out_root: Path = DEFAULT_AR_GARMENTS_ROOT,
    category_override: str | None = None,
    sleeve_override: str | None = None,
) -> GarmentBundle:
    """Ingest a 2D garment photo into a validated canonical AR Garment Asset Bundle."""
    bundle_dir = out_root / garment_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    canvas_rgba, aspect_ratio, features = preprocess_garment(garment_source, canvas_size=CANVAS_SIZE)
    category, sleeve_type = classify_garment(
        canvas_rgba,
        features=features,
        category_override=category_override,
        sleeve_override=sleeve_override,
    )
    control_mesh = build_control_mesh(canvas_rgba, category, sleeve_type, features=features)
    depth_u8, normal_rgb, ao_u8, depth_backend = generate_depth_and_normal(canvas_rgba)

    proportions = control_mesh.get("proportions", {})
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "garment_id": garment_id,
        "category": category,
        "sleeve_type": sleeve_type,
        "aspect_ratio": aspect_ratio,
        "canvas_size": CANVAS_SIZE,
        "depth_backend": depth_backend,
        "landmark_bindings": default_landmark_bindings(category),
        **proportions,
    }

    Image.fromarray(canvas_rgba, mode="RGBA").save(bundle_dir / "albedo.png")
    cv2.imwrite(str(bundle_dir / "depth_map.png"), depth_u8)
    Image.fromarray(normal_rgb, mode="RGB").save(bundle_dir / "normal_map.png")
    cv2.imwrite(str(bundle_dir / "ao_map.png"), ao_u8)
    cv2.imwrite(str(bundle_dir / "keypoint_preview.png"), render_keypoint_preview(canvas_rgba, control_mesh))
    (bundle_dir / "control_mesh.json").write_text(json.dumps(control_mesh, indent=2))
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    errors = validate_bundle(bundle_dir)
    if errors:
        raise ValueError(f"Generated AR garment bundle failed validation: {errors}")

    return load_garment_bundle(bundle_dir)
