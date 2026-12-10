#!/usr/bin/env bash
set -euo pipefail

# One-command RunPod trainer: creates best p/p Pod -> clones /workspace/Atelier -> runs setup_cloud.sh -> downloads weights -> deletes Pod
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

REPO_URL="${REPO_URL:-https://github.com/MinDuy314/Atelier.git}"
POD_NAME="${POD_NAME:-atelier-vton-train}"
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

# Ordered by price/performance: Community 4090 ($0.34/h) -> Community 3090 ($0.22/h) -> Community 4000 Ada ($0.20/h) -> Community A4500 ($0.19/h) -> Community A4000 ($0.17/h) -> Secure fallbacks
if [ -n "${GPU_ID:-}" ]; then
    CANDIDATES=("${CLOUD_TYPE:-COMMUNITY}|${GPU_ID}")
else
    CANDIDATES=(
        "COMMUNITY|NVIDIA GeForce RTX 4090"
        "COMMUNITY|NVIDIA GeForce RTX 3090"
        "COMMUNITY|NVIDIA RTX 4000 Ada Generation"
        "COMMUNITY|NVIDIA RTX A4500"
        "COMMUNITY|NVIDIA RTX A4000"
        "SECURE|NVIDIA RTX A4000"
        "SECURE|NVIDIA RTX A4500"
        "SECURE|NVIDIA RTX 4000 Ada Generation"
        "SECURE|NVIDIA GeForce RTX 3090"
    )
fi

for entry in "${CANDIDATES[@]}"; do
    CTYPE="${entry%%|*}"
    GID="${entry#*|}"
    echo "[RunPod] Trying ${GID} (${CTYPE} cloud, volume=${VOLUME_GB} GB)..."
    TMP_ID=""
    CREATE_OUT="$(
        runpodctl pod create \
            --name "${POD_NAME}" \
            --cloud-type "${CTYPE}" \
            --gpu-id "${GID}" \
            --image "${IMAGE}" \
            --volume-in-gb "${VOLUME_GB}" \
            --volume-mount-path "/workspace" \
            --ports "22/tcp" \
            --ssh \
            --wait \
            --wait-timeout "3m" \
            -o json 2>&1 || true
    )"
    TMP_ID="$(python3 -c '
import json, re, sys
raw = sys.stdin.read()
try:
    d = json.loads(raw)
    print(d.get("id") or d.get("pod", {}).get("id") or "")
except Exception:
    m = re.search(r"\"id\"\s*:\s*\"([a-z0-9]{10,20})\"|pod\s+([a-z0-9]{10,20})", raw)
    print((m.group(1) or m.group(2)) if m else "")
' <<< "${CREATE_OUT}")"

    if [ -n "${TMP_ID}" ]; then
        SSH_INFO_JSON="$(runpodctl ssh info "${TMP_ID}" -o json 2>/dev/null || echo '{}')"
        POD_GET_JSON="$(runpodctl pod get "${TMP_ID}" -o json 2>/dev/null || echo '{}')"
        SSH_PARSED="$(python3 -c '
import json, re, sys
info = json.loads(sys.argv[1])
pod = json.loads(sys.argv[2])
text = json.dumps(info) + " " + json.dumps(pod)
host = info.get("host") or info.get("ip") or pod.get("publicIp") or ""
pm = pod.get("portMappings") or {}
port = str(info.get("port") or pm.get("22") or "")
user = info.get("user") or "root"
m_uh = re.search(r"([A-Za-z0-9_.-]+)@((?:\d{1,3}\.){3}\d{1,3}|[A-Za-z0-9.-]+runpod\.io)", text)
if m_uh:
    user = m_uh.group(1)
    host = host or m_uh.group(2)
m_p = re.search(r"-p\s+(\d+)", text)
if m_p and not port:
    port = m_p.group(1)
print(f"{host}|{port or 22}|{user}")
' "${SSH_INFO_JSON}" "${POD_GET_JSON}")"
        IFS='|' read -r TEST_HOST TEST_PORT TEST_USER <<< "${SSH_PARSED}"
        if [ -n "${TEST_HOST}" ]; then
            POD_ID="${TMP_ID}"
            SSH_HOST="${TEST_HOST}"
            SSH_PORT="${TEST_PORT}"
            SSH_USER="${TEST_USER}"
            echo "[RunPod] Pod ready: ${POD_ID} (${GID}, ${CTYPE}) -> ${SSH_USER}@${SSH_HOST}:${SSH_PORT}"
            break
        fi
        echo "[RunPod] Pod ${TMP_ID} has no public SSH port mapped; deleting and trying next option..."
        runpodctl pod delete "${TMP_ID}" >/dev/null 2>&1 || true
    fi
done

if [ -z "${POD_ID}" ]; then
    echo "[RunPod] Could not provision any candidate GPU with public SSH." >&2
    exit 1
fi

SSH_OPTS=(-o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o TCPKeepAlive=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" -p "${SSH_PORT}")
SCP_OPTS=(-o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o TCPKeepAlive=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" -P "${SSH_PORT}")

REMOTE_BOOTSTRAP=$(cat <<EOF
set -euo pipefail
mkdir -p /workspace
cd /workspace
if [ -d /workspace/Atelier/.git ]; then
    cd /workspace/Atelier && git pull origin main
else
    git clone "${REPO_URL}" /workspace/Atelier
    cd /workspace/Atelier
fi
rm -f /workspace/Atelier/.train_exit /workspace/train.log
nohup bash -c 'cd /workspace/Atelier && HF_TOKEN="${HF_TOKEN:-}" EPOCHS="${EPOCHS}" BATCH_SIZE="${BATCH_SIZE}" DRESSCODE_URL="${DRESSCODE_URL:-}" bash training/setup_cloud.sh; echo \$? > /workspace/Atelier/.train_exit' > /workspace/train.log 2>&1 </dev/null &
echo \$! > /workspace/Atelier/.train_pid
echo "[RunPod] Started detached training PID \$(cat /workspace/Atelier/.train_pid)"
EOF
)

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "${REMOTE_BOOTSTRAP}"

echo "[RunPod] Streaming detached training log (auto-reconnects on SSH drops)..."
LAST_LINE=0
while true; do
    STATUS_OUT="$(ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "
        TOTAL=\$(wc -l < /workspace/train.log 2>/dev/null || echo 0)
        if [ \"\$TOTAL\" -gt \"${LAST_LINE}\" ]; then
            sed -n \"\$((${LAST_LINE} + 1)),\${TOTAL}p\" /workspace/train.log
        fi
        echo \"__META__:\${TOTAL}:\$(cat /workspace/Atelier/.train_exit 2>/dev/null || echo RUNNING)\"
    " 2>/dev/null || echo "__SSH_RETRY__")"

    if [ "${STATUS_OUT}" = "__SSH_RETRY__" ]; then
        echo "[RunPod] Transient SSH disconnect; reconnecting in 15s (training continues in /workspace)..."
        sleep 15
        continue
    fi

    META_LINE="$(printf '%s\n' "${STATUS_OUT}" | grep '^__META__:' | tail -n 1 || true)"
    LOG_LINES="$(printf '%s\n' "${STATUS_OUT}" | grep -v '^__META__:' || true)"
    if [ -n "${LOG_LINES}" ]; then
        printf '%s\n' "${LOG_LINES}"
    fi
    if [ -n "${META_LINE}" ]; then
        LAST_LINE="${META_LINE#__META__:}"
        LAST_LINE="${LAST_LINE%%:*}"
        TRAIN_STATE="${META_LINE##*:}"
        if [ "${TRAIN_STATE}" != "RUNNING" ]; then
            echo "[RunPod] Remote training finished with exit code: ${TRAIN_STATE}"
            if [ "${TRAIN_STATE}" != "0" ]; then
                exit "${TRAIN_STATE}"
            fi
            break
        fi
    fi
    sleep 20
done

echo "[RunPod] Downloading trained weights into local models/..."
mkdir -p "${REPO_ROOT}/models"
scp "${SCP_OPTS[@]}" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/models/cloth_warper.onnx" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/models/tryon_blender.onnx" \
    "${SSH_USER}@${SSH_HOST}:/workspace/Atelier/checkpoints/best.pt" \
    "${REPO_ROOT}/models/"

echo "[RunPod] Weights downloaded to ${REPO_ROOT}/models/:"
ls -lh "${REPO_ROOT}/models/cloth_warper.onnx" "${REPO_ROOT}/models/tryon_blender.onnx" "${REPO_ROOT}/models/best.pt"
