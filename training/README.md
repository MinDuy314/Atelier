# Atelier Neural Try-On Training Guide

Train the lightweight two-stage neural VTON pipeline (`ClothFlowNet` + `TryOnBlenderNet`, `~0.94M` params) and export ONNX / TorchScript weights for local real-time inference (`models/cloth_warper.onnx` & `models/tryon_blender.onnx`).

## 1. Local Smoke-Test (Subset Only)
Download ~60 paired VITON-HD samples locally (~25 MB) and verify the dataloader:
```bash
python training/download_dataset.py --subset-only
python training/train.py --data-root data/viton_hd --dataset-type viton_hd --split train --epochs 1 --batch-size 4
```

## 2. Turnkey Cloud GPU Training (RunPod / Vast.ai)
On a fresh CUDA GPU instance (e.g., RTX 3090 / 4090 / A10G):
```bash
git clone <your-repo-url> Atelier && cd Atelier
bash training/setup_cloud.sh
```
Optional environment overrides:
- `EPOCHS=30 BATCH_SIZE=16 bash training/setup_cloud.sh`
- `DRESSCODE_URL="https://..." bash training/setup_cloud.sh` (also downloads & normalizes DressCode `upper_body` into `data/dresscode/`)

When finished, copy `models/cloth_warper.onnx` and `models/tryon_blender.onnx` back to `Atelier/models/` locally, then inspect all 16 keyframes:
```bash
python scripts/eval_keyframes.py
```
