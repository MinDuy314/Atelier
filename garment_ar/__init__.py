"""Canonical 2D/2.5D AR garment asset pipeline and bundle loader."""

from dataclasses import dataclass, field
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image

SCHEMA_VERSION = "1.0.0"
CANVAS_SIZE = 1024


@dataclass
class GarmentBundle:
    """In-memory representation of an `assets/ar_garments/<garment_id>/` bundle."""

    garment_id: str
    root: Path
    albedo_rgba: np.ndarray
    depth_map: np.ndarray
    normal_map: np.ndarray
    ao_map: np.ndarray
    pbr_pack: np.ndarray
    albedo_512: np.ndarray
    pbr_pack_512: np.ndarray
    control_mesh: dict
    metadata: dict
    static_uv_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    static_triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    _device_tex_cache: dict = field(default_factory=dict, repr=False)


def _precompute_static_mesh_topology() -> tuple[np.ndarray, np.ndarray]:
    """Precompute the static 116-triangle garment UV topology once at bundle load time."""
    nx_t, ny_t = 9, 9
    v_ts = [0.0, 0.10, 0.20, 0.30, 0.44, 0.58, 0.72, 0.86, 1.0]
    uvs: list[tuple[float, float]] = []
    tris: list[list[int]] = []
    for v_t in v_ts:
        for i in range(nx_t):
            uvs.append((i / float(nx_t - 1), v_t))
    for j in range(ny_t - 1):
        for i in range(nx_t - 1):
            a = j * nx_t + i
            b = a + 1
            c = a + nx_t
            d = c + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    # Append placeholder vertices for right/left sleeve patches (6x3 each = 36 verts -> 116 tris total)
    base_idx = len(uvs)
    for _ in range(36):
        uvs.append((0.0, 0.0))
    for s_offset in (base_idx, base_idx + 18):
        for r in range(2):
            for c_i in range(5):
                a = s_offset + r * 6 + c_i
                b = a + 1
                c = a + 6
                d = c + 1
                tris.append([a, b, d])
                tris.append([a, d, c])
    return np.array(uvs, dtype=np.float32), np.array(tris, dtype=np.int32)


def load_garment_bundle(bundle_dir: Path) -> GarmentBundle:
    """Load and return all assets from a canonical AR garment bundle directory."""
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"AR garment bundle not found: {bundle_dir}")

    albedo = np.array(Image.open(bundle_dir / "albedo.png").convert("RGBA"))
    depth = cv2.imread(str(bundle_dir / "depth_map.png"), cv2.IMREAD_GRAYSCALE)
    normal = np.array(Image.open(bundle_dir / "normal_map.png").convert("RGB"))
    ao_path = bundle_dir / "ao_map.png"
    ao = (
        cv2.imread(str(ao_path), cv2.IMREAD_GRAYSCALE)
        if ao_path.exists()
        else np.full(depth.shape if depth is not None else (CANVAS_SIZE, CANVAS_SIZE), 255, dtype=np.uint8)
    )
    control_mesh = json.loads((bundle_dir / "control_mesh.json").read_text())
    metadata = json.loads((bundle_dir / "metadata.json").read_text())

    if depth is None:
        raise FileNotFoundError(f"Missing or unreadable depth_map.png in {bundle_dir}")

    pbr_pack = np.dstack([normal, ao])
    albedo_512 = cv2.resize(albedo, (512, 512), interpolation=cv2.INTER_AREA)
    pbr_pack_512 = cv2.resize(pbr_pack, (512, 512), interpolation=cv2.INTER_AREA)
    static_uvs, static_tris = _precompute_static_mesh_topology()
    return GarmentBundle(
        garment_id=metadata.get("garment_id", bundle_dir.name),
        root=bundle_dir,
        albedo_rgba=albedo,
        depth_map=depth,
        normal_map=normal,
        ao_map=ao,
        pbr_pack=pbr_pack,
        albedo_512=albedo_512,
        pbr_pack_512=pbr_pack_512,
        control_mesh=control_mesh,
        metadata=metadata,
        static_uv_verts=static_uvs,
        static_triangles=static_tris,
    )


__all__ = [
    "CANVAS_SIZE",
    "SCHEMA_VERSION",
    "GarmentBundle",
    "load_garment_bundle",
]
