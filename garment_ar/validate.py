"""Validator for canonical 2D/2.5D AR garment asset bundles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from garment_ar import CANVAS_SIZE
from garment_ar.classify import CATEGORIES, SLEEVE_TYPES
from garment_ar.mesh_cage import PANTS_REQUIRED_ANCHORS, TOP_REQUIRED_ANCHORS

REQUIRED_FILES = (
    "albedo.png",
    "control_mesh.json",
    "depth_map.png",
    "normal_map.png",
    "ao_map.png",
    "metadata.json",
)


def validate_bundle(bundle_dir: Path) -> list[str]:
    """Validate an AR garment bundle directory and return a list of error strings (empty = valid)."""
    errors: list[str] = []
    if not bundle_dir.is_dir():
        return [f"Bundle directory does not exist: {bundle_dir}"]

    for fname in REQUIRED_FILES:
        if not (bundle_dir / fname).is_file():
            errors.append(f"Missing required file: {fname}")
    if errors:
        return errors

    # 1. Validate images
    albedo = np.array(Image.open(bundle_dir / "albedo.png"))
    if albedo.shape != (CANVAS_SIZE, CANVAS_SIZE, 4):
        errors.append(f"albedo.png must be {CANVAS_SIZE}x{CANVAS_SIZE} RGBA, got {albedo.shape}")
    elif int((albedo[:, :, 3] > 20).sum()) == 0:
        errors.append("albedo.png has empty foreground alpha mask")

    depth = cv2.imread(str(bundle_dir / "depth_map.png"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != (CANVAS_SIZE, CANVAS_SIZE):
        errors.append(
            f"depth_map.png must be {CANVAS_SIZE}x{CANVAS_SIZE} grayscale, got {None if depth is None else depth.shape}"
        )

    normal = np.array(Image.open(bundle_dir / "normal_map.png"))
    if normal.shape != (CANVAS_SIZE, CANVAS_SIZE, 3):
        errors.append(f"normal_map.png must be {CANVAS_SIZE}x{CANVAS_SIZE} RGB, got {normal.shape}")

    ao = cv2.imread(str(bundle_dir / "ao_map.png"), cv2.IMREAD_UNCHANGED)
    if ao is None or ao.shape != (CANVAS_SIZE, CANVAS_SIZE):
        errors.append(
            f"ao_map.png must be {CANVAS_SIZE}x{CANVAS_SIZE} grayscale, got {None if ao is None else ao.shape}"
        )

    # 2. Validate metadata.json
    try:
        meta = json.loads((bundle_dir / "metadata.json").read_text())
    except Exception as exc:
        return errors + [f"Invalid metadata.json: {exc}"]

    for key in ("schema_version", "garment_id", "category", "sleeve_type", "aspect_ratio", "landmark_bindings"):
        if key not in meta:
            errors.append(f"metadata.json missing key: {key}")

    category = meta.get("category")
    if category not in CATEGORIES:
        errors.append(f"Invalid category '{category}', expected one of {CATEGORIES}")
    if meta.get("sleeve_type") not in SLEEVE_TYPES:
        errors.append(f"Invalid sleeve_type '{meta.get('sleeve_type')}', expected one of {SLEEVE_TYPES}")

    # 3. Validate control_mesh.json
    try:
        mesh = json.loads((bundle_dir / "control_mesh.json").read_text())
    except Exception as exc:
        return errors + [f"Invalid control_mesh.json: {exc}"]

    vertices = mesh.get("vertices", [])
    triangles = mesh.get("triangles", [])
    anchors = mesh.get("anchors", {})

    if not vertices or not triangles:
        errors.append("control_mesh.json must contain non-empty vertices and triangles")
        return errors

    num_v = len(vertices)
    for idx, v in enumerate(vertices):
        if not isinstance(v, list) or len(v) != 2:
            errors.append(f"Vertex {idx} must be [u, v]")
            break
        if not (0.0 <= float(v[0]) <= 1.0 and 0.0 <= float(v[1]) <= 1.0):
            errors.append(f"Vertex {idx} out of [0, 1] bounds: {v}")
            break

    for t_idx, tri in enumerate(triangles):
        if not isinstance(tri, list) or len(tri) != 3:
            errors.append(f"Triangle {t_idx} must have 3 indices")
            break
        if len(set(tri)) != 3 or any(not (0 <= i < num_v) for i in tri):
            errors.append(f"Triangle {t_idx} has invalid vertex indices: {tri}")
            break
        p0, p1, p2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
        if area2 < 1e-8:
            errors.append(f"Triangle {t_idx} is degenerate (zero area): {tri}")
            break

    req_anchors = PANTS_REQUIRED_ANCHORS if category == "pants" else TOP_REQUIRED_ANCHORS
    for anchor_name in req_anchors:
        if anchor_name not in anchors:
            errors.append(f"Missing required anchor '{anchor_name}' for category '{category}'")
        else:
            v_idx = anchors[anchor_name]
            if not isinstance(v_idx, int) or not (0 <= v_idx < num_v):
                errors.append(f"Anchor '{anchor_name}' points to invalid vertex index {v_idx}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an AR garment asset bundle.")
    parser.add_argument("bundle_dir", type=Path, help="Path to assets/ar_garments/<garment_id>/")
    args = parser.parse_args()

    errs = validate_bundle(args.bundle_dir)
    if errs:
        for e in errs:
            print(f"[ERROR] {e}")
        raise SystemExit(1)
    print(f"[OK] Valid AR garment bundle: {args.bundle_dir}")


if __name__ == "__main__":
    main()
