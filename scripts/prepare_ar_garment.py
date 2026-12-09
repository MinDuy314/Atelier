"""CLI to ingest a flat-lay/product photo into an `assets/ar_garments/<garment_id>/` bundle."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar.classify import CATEGORIES, SLEEVE_TYPES
from garment_ar.pipeline import DEFAULT_AR_GARMENTS_ROOT, prepare_garment_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a canonical 2D/2.5D AR garment asset bundle from a 2D image."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to garment photo.")
    parser.add_argument("--id", dest="garment_id", type=str, required=True, help="Output garment ID.")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_AR_GARMENTS_ROOT,
        help="Root directory for AR garment bundles.",
    )
    parser.add_argument(
        "--category",
        choices=CATEGORIES,
        default=None,
        help="Optional category override (auto-detected if omitted).",
    )
    parser.add_argument(
        "--sleeve",
        choices=SLEEVE_TYPES,
        default=None,
        help="Optional sleeve type override (auto-detected if omitted).",
    )
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Garment image not found: {args.image}")

    bundle = prepare_garment_bundle(
        garment_source=args.image,
        garment_id=args.garment_id,
        out_root=args.out_root,
        category_override=args.category,
        sleeve_override=args.sleeve,
    )
    print(
        f"[OK] Prepared AR garment '{bundle.garment_id}' -> {bundle.root} | "
        f"category={bundle.metadata['category']} sleeve={bundle.metadata['sleeve_type']} "
        f"depth={bundle.metadata['depth_backend']} "
        f"verts={len(bundle.control_mesh['vertices'])} tris={len(bundle.control_mesh['triangles'])}"
    )


if __name__ == "__main__":
    main()
