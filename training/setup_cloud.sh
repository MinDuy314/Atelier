#!/usr/bin/env bash
set -euo pipefail

# Turnkey cloud GPU setup, dataset download, FP16 training, and ONNX export (RunPod / Vast.ai)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

EPOCHS="${EPOCHS:-25}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-2e-4}"
START_TS="$(date +%s)"

echo "[Atelier Cloud] 1/4 Installing dependencies..."
if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi
pip install -r requirements.txt

echo "[Atelier Cloud] 2/4 Downloading & verifying VITON-HD dataset..."
DL_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
    echo "[Atelier Cloud] Using HF_TOKEN for authenticated Hugging Face Hub downloads."
    DL_ARGS+=(--hf-token "${HF_TOKEN}")
fi
if [ -n "${DRESSCODE_URL:-}" ]; then
    DL_ARGS+=(--dresscode-url "${DRESSCODE_URL}")
fi
python3 training/download_dataset.py "${DL_ARGS[@]}"

echo "[Atelier Cloud] 3/4 Training NeuralTryOnPipeline (epochs=${EPOCHS}, batch=${BATCH_SIZE}, fp16)..."
RESUME_FLAG=""
if [ -f "checkpoints/best.pt" ] && [ "${RESUME:-0}" = "1" ]; then
    RESUME_FLAG="--resume checkpoints/best.pt"
fi

python3 training/train.py \
    --data-root data/viton_hd \
    --dataset-type viton_hd \
    --split train \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --val-ratio 0.05 \
    --fp16 \
    --save-dir checkpoints \
    --device cuda \
    ${RESUME_FLAG}

BEST_CKPT="checkpoints/best.pt"
if [ ! -f "${BEST_CKPT}" ]; then
    BEST_CKPT="$(printf "checkpoints/vton_epoch_%03d.pt" "${EPOCHS}")"
fi

echo "[Atelier Cloud] 4/4 Exporting ONNX weights from ${BEST_CKPT} -> models/..."
python3 training/export_local.py --checkpoint "${BEST_CKPT}" --out-dir models

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
echo "[Atelier Cloud] Done in ${ELAPSED}s! Download models/cloth_warper.onnx and models/tryon_blender.onnx to your local machine."
