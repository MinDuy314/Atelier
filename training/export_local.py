"""Export trained `NeuralTryOnPipeline` checkpoints to ONNX Runtime & TorchScript in `models/`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar.device_utils import resolve_repo_path
from training.model import POSE_COND_CH, NeuralTryOnPipeline


def export_models(
    checkpoint_path: Path | None,
    out_dir: Path,
    img_h: int = 384,
    img_w: int = 288,
    opset: int = 18,
) -> dict[str, Path]:
    """Export `ClothFlowNet` and `TryOnBlenderNet` to single-file ONNX (plus TorchScript `.pt` fallback)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = NeuralTryOnPipeline().eval().cpu()
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu")
        pipeline.load_state_dict(state["model"] if "model" in state else state)
        print(f"[Export] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[Export] No checkpoint provided; exporting initialized architecture for pipeline verification.")

    cloth_dummy = torch.randn(1, 4, img_h, img_w)
    cond_dummy = torch.randn(1, POSE_COND_CH, img_h, img_w)
    ag_dummy = torch.randn(1, 3, img_h, img_w)
    warped_dummy = torch.randn(1, 4, img_h, img_w)
    skin_dummy = torch.zeros(1, 1, img_h, img_w)

    exported: dict[str, Path] = {}
    with torch.no_grad():
        warper_ts = out_dir / "cloth_warper.pt"
        blender_ts = out_dir / "tryon_blender.pt"
        torch.jit.trace(pipeline.warper, (cloth_dummy, cond_dummy)).save(str(warper_ts))
        torch.jit.trace(pipeline.blender, (ag_dummy, warped_dummy, skin_dummy)).save(str(blender_ts))
        exported["warper_ts"] = warper_ts
        exported["blender_ts"] = blender_ts

        try:
            import onnx

            warper_onnx = out_dir / "cloth_warper.onnx"
            blender_onnx = out_dir / "tryon_blender.onnx"
            torch.onnx.export(
                pipeline.warper,
                (cloth_dummy, cond_dummy),
                str(warper_onnx),
                opset_version=opset,
                input_names=["cloth_rgba", "person_cond"],
                output_names=["flow", "shade_gain", "warped_cloth"],
                external_data=False,
            )
            torch.onnx.export(
                pipeline.blender,
                (ag_dummy, warped_dummy, skin_dummy),
                str(blender_onnx),
                opset_version=opset,
                input_names=["agnostic_rgb", "warped_cloth", "skin_mask"],
                output_names=["refined_cloth_rgb", "cloth_alpha", "body_reconstruct_rgb"],
                external_data=False,
            )
            for p_onnx in (warper_onnx, blender_onnx):
                model_proto = onnx.load(str(p_onnx), load_external_data=True)
                onnx.save_model(model_proto, str(p_onnx), save_as_external_data=False)
                data_sidecar = p_onnx.with_suffix(".onnx.data")
                if data_sidecar.exists():
                    data_sidecar.unlink()
            exported["warper_onnx"] = warper_onnx
            exported["blender_onnx"] = blender_onnx
        except ImportError:
            print("[Export] `onnx` package not installed in this environment; saved TorchScript (.pt) weights.")

    for name, p in exported.items():
        mb = p.stat().st_size / (1024.0 * 1024.0)
        print(f"  -> {name}: {p} ({mb:.2f} MB)")
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained VTON checkpoint to ONNX/TorchScript.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained `.pt` checkpoint.")
    parser.add_argument("--out-dir", type=Path, default=resolve_repo_path("models"))
    parser.add_argument("--img-h", type=int, default=384)
    parser.add_argument("--img-w", type=int, default=288)
    args = parser.parse_args()
    export_models(args.checkpoint, args.out_dir, img_h=args.img_h, img_w=args.img_w)


if __name__ == "__main__":
    main()
