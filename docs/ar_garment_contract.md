# Canonical 2D/2.5D AR Garment Asset Contract

**Version:** `1.0.0`  
**Location:** `assets/ar_garments/<garment_id>/`

Each ingested garment is stored as a self-contained directory containing 5 files:

```
assets/ar_garments/<garment_id>/
├── albedo.png        # 1024x1024 RGBA cutout (upright, centered, padded)
├── control_mesh.json # 2D triangulated control cage + semantic anchors
├── depth_map.png     # 1024x1024 8-bit grayscale height map [0..255]
├── normal_map.png    # 1024x1024 tangent-space RGB normal map
├── ao_map.png        # 1024x1024 8-bit grayscale ambient occlusion map
└── metadata.json     # Category, sleeve type, aspect ratio, landmark bindings
```

---

## 1. `albedo.png`
- **Format:** PNG, 4 channels (`RGBA`), `1024x1024` pixels.
- **Normalization:**
  - Background removed (`rembg` + alpha edge anti-aliasing).
  - Garment is upright-aligned, centered, and uniformly scaled to fit inside a `1024x1024` square canvas with clean margin padding (`~8%` border).
  - Pixels with alpha `0` are transparent background.

## 2. `control_mesh.json`
A 2D triangulated control cage in normalized `[0.0, 1.0]` UV coordinates (`(0, 0)` = top-left of `1024x1024`, `(1, 1)` = bottom-right).

```json
{
  "schema_version": "1.0.0",
  "vertices": [[0.5, 0.12], ...],
  "triangles": [[0, 1, 2], ...],
  "anchors": {
    "neck_center": 0,
    "left_shoulder": 1,
    ...
  }
}
```

### Required Semantic Anchors
- **Tops & Dresses (`tshirt`, `longsleeve`, `hoodie`, `dress`):**
  - `neck_center`
  - `left_shoulder`, `right_shoulder`
  - `left_armpit`, `right_armpit`
  - `left_elbow`, `right_elbow`
  - `left_cuff`, `right_cuff`
  - `hem_left`, `hem_center`, `hem_right`
- **Pants (`pants`):**
  - `waist_left`, `waist_center`, `waist_right`
  - `crotch`
  - `left_knee`, `right_knee`
  - `left_ankle`, `right_ankle`

> Note on anatomical left/right: `left_*` refers to the **wearer's left** (which appears on the **right** side of a front-facing product photo, and maps to MediaPipe `LEFT_*` landmarks).

## 3. `depth_map.png` & `normal_map.png`
- **`depth_map.png`:** `1024x1024` 8-bit grayscale (`L`). Values `[0, 255]` inside the garment alpha mask (`0` outside). Generated offline via Depth Anything V2 Small (when available) or a deterministic luminance + distance-transform cylindrical fallback.
- **`normal_map.png`:** `1024x1024` RGB tangent-space normal map derived from smoothed `depth_map.png` gradients:
  - `R = (nx * 0.5 + 0.5) * 255`
  - `G = (ny * 0.5 + 0.5) * 255`
  - `B = (nz * 0.5 + 0.5) * 255`
  - Neutral flat normal `(0, 0, 1)` encodes as `(128, 128, 255)`.

## 4. `metadata.json`
```json
{
  "schema_version": "1.0.0",
  "garment_id": "default",
  "category": "tshirt",
  "sleeve_type": "short",
  "aspect_ratio": 0.85,
  "canvas_size": 1024,
  "depth_backend": "fallback_cylindrical",
  "landmark_bindings": {
    "neck_center": { "landmarks": [11, 12], "weights": [0.5, 0.5] },
    "left_shoulder": { "landmarks": [11], "weights": [1.0] }
  }
}
```
- `category`: one of `tshirt`, `longsleeve`, `hoodie`, `pants`, `dress`.
- `sleeve_type`: one of `sleeveless`, `short`, `long`.
- `landmark_bindings`: maps each semantic anchor name to MediaPipe Pose landmark indices (`0..32`) and blend weights for runtime cage deformation.
