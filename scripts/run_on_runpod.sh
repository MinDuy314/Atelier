#!/usr/bin/env bash
set -euo pipefail

# One-command RunPod trainer: creates Pod -> clones /workspace/Atelier -> runs setup_cloud.sh -> downloads weights -> deletes Pod
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

REPO_URL="${REPO_URL:-https://github.com/MinDuy314/Atelier.git}"
POD_NAME="${POD_NAME:-atelier-vton-train}"
GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
FALLBACK_GPU_ID="${FALLBACK_GPU_ID:-NVIDIA A40}"
IMAGE="${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}"
VOLUME_GB="${VOLUME_GB:-60}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
EPOCHS="${EPOCHS:-25}"
BATCH_SIZE="${BATCH_SIZE:-16}"

if ! command -v runpodctl >/dev/null 2>&1; then
    echo "runpodctl not found on PATH." >&2
    exit 1
fi

POD_ID=""
cleanup() {
    if [ -n "${POD_ID}" ]; then
        echo "[RunPod] Deleting Pod ${POD_ID} so billing stops immediately..."
        runpodctl pod delete "${POD_ID}" >/dev/null 2>&1 || echo "[RunPod] Warning: failed to delete ${POD_ID}; verify in RunPod console."
        POD_ID=""
    fi
}
trap cleanup EXIT INT TERM

echo "[RunPod] Creating Pod (${GPU_ID}, image=${IMAGE}, volume=${VOLUME_GB} GB)..."
CREATE_JSON="$(
    runpodctl pod create \
        --name "${POD_NAME}" \
        --gpu-id "${GPU_ID}" \
        --image "${IMAGE}" \
        --volume-in-gb "${VOLUME_GB}" \
        --volume-mount-path "/workspace" \
        --ports "22/tcp" \
        --ssh \
        --wait \
        -o json 2>/dev/null || true
)"

POD_ID="$(python3 -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
    print(d.get("id") or d.get("pod", {}).get("id") or "")
except Exception:
    print("")
' <<< "${CREATE_JSON}")"

if [ -z "${POD_ID}" ] && [ -n "${FALLBACK_GPU_ID}" ] && [ "${FALLBACK_GPU_ID}" != "${GPU_ID}" ]; then
    echo "[RunPod] ${GPU_ID} unavailable, retrying with ${FALLBACK_GPU_ID}..."
    CREATE_JSON="$(
        runpodctl pod create \
            --name "${POD_NAME}" \
            --gpu-id "${FALLBACK_GPU_ID}" \
            --image "${IMAGE}" \
            --volume-in-gb "${VOLUME_GB}" \
            --volume-mount-path "/workspace" \
            --ports "22/tcp" \
            --ssh \
            --wait \
            -o json
    )"
    POD_ID="$(python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
print(d.get("id") or d.get("pod", {}).get("id") or "")
' <<< "${CREATE_JSON}")"
fi

if [ -z "${POD_ID}" ]; then
    echo "[RunPod] Failed to create Pod or extract POD_ID. Response: ${CREATE_JSON}" >&2
    exit 1
fi
echo "[RunPod] Pod ready: ${POD_ID}"

SSH_INFO_JSON="$(runpodctl ssh info "${POD_ID}" -o json)"
read -r SSH_HOST SSH_PORT SSH_USER <<< "$(python3 -c '
import json, re, sys
info = json.loads(sys.stdin.read())
cmd = info.get("ssh_command") or info.get("command") or info.get("ssh") or ""
host = info.get("host") or info.get("ip") or ""
port = str(info.get("port") or "")
user = info.get("user") or "root"
if cmd and (not host or not port):
    m_hp = re.search(r"(?:(?P<u>[^@\s]+)@)?(?P<h>[0-9a-zA-Z\.\-]+)", cmd.split()[-1])
    m_p = re.search(r"-p\s*(\d+)", cmd)
    if m_hp:
        host = host or m_hp.group("h")
        if m_hp.group("u"): user = m_hp.group("u")
    if m_p:
        port = port or m_p.group(1)
print(host, port or "22", user)
' <<< "${SSH_INFO_JSON}")"

if [ -z "${SSH_HOST}" ]; then
    echo "[RunPod] Could not parse SSH host from: ${SSH_INFO_JSON}" >&2
    exit 1
fi
echo "[RunPod] SSH target: ${SSH_USER}@${SSH_HOST}:${SSH_PORT}"

SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" -p "${SSH_PORT}")
SCP_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" -P "${SSH_PORT}")

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /workspace
cd /workspace
if [ -d /workspace/Atelier/.git ]; then
    cd /workspace/Atelier && git pull origin main
else
    git clone "${REPO_URL}" /workspace/Atelier
    cd /workspace/Atelier
fi
HF_TOKEN="${HF_TOKEN:-}" EPOCHS="${EPOCHS}" BATCH_SIZE="${BATCH_SIZE}" DRESSCODE_URL="${DRESSCODE_URL:-}" bash training/setup_cloud.sh
EOF
)

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "${REMOTE_CMD}"

echo "[RunPod] Downloading trained weights into local models/..."
mkdir -p "${REPO_ROOT}/models"
scp "${SCP_OPTS[@]}" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/models/cloth_warper.onnx" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/models/tryon_blender.onnx" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/checkpoints/best.pt" \
    "${REPO_ROOT}/models/"

echo "[RunPod] Weights downloaded to ${REPO_ROOT}/models/:"
ls -lh "${REPO_ROOT}/models/cloth_warper.onnx" "${REPO_ROOT}/models/tryon_blender.onnx" "${REPO_ROOT}/models/best.pt"
