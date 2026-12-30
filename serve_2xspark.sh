#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:?usage: serve_2xspark.sh <up|down|status> [port]}"
PORT="${2:-8888}"

# Two-node NVIDIA DGX Spark (GB10 SM12.1, 128 GB unified each) launcher over
# dual-rail 200 GbE ConnectX-7 RoCE RDMA. Run from Rank 0 (head node).
TF_BIN="${TF_BIN:-$HOME/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"
NAME="${NAME:-Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"

MASTER_IP="${MASTER_IP:?set MASTER_IP to rank 0 RoCE IP address}"
WORKER_SSH="${WORKER_SSH:?set WORKER_SSH to rank 1 ssh destination}"
MASTER_PORT="${MASTER_PORT:-29537}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"

# Dual-rail QSFP ConnectX-7 RoCE defaults on DGX Spark (adjust if your HCAs differ).
NCCL_IFACE="${NCCL_IFACE:-enp1s0f1np1}"
ROCE_HCAS="${ROCE_HCAS:-rocep1s0f1,roceP2p1s0f1}"

CONTEXT="${CONTEXT:-131072}"
PARALLEL="${PARALLEL:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0}"
VISION="${VISION:-1}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"

RANK_SECRET_FILE="${TF_RANK_SECRET_FILE:-$HOME/.config/tensorfold-hy41-rank.secret}"
API_KEY_FILE="${API_KEY_FILE:-}"
LOG_R0="${LOG_R0:-$HOME/hy41-fitq2-2p5-r0.log}"
LOG_R1="${LOG_R1:-$HOME/hy41-fitq2-2p5-r1.log}"

ensure_secret() {
  if [ ! -f "$RANK_SECRET_FILE" ]; then
    mkdir -p "$(dirname "$RANK_SECRET_FILE")"
    umask 077
    openssl rand -hex 32 > "$RANK_SECRET_FILE"
  fi
  ssh "$WORKER_SSH" "mkdir -p \"$(dirname "$RANK_SECRET_FILE")\""
  scp -q "$RANK_SECRET_FILE" "${WORKER_SSH}:${RANK_SECRET_FILE}"
  ssh "$WORKER_SSH" "chmod 600 \"$RANK_SECRET_FILE\""
}

build_env() {
  local env_str="NCCL_SOCKET_IFNAME=${NCCL_IFACE} NCCL_IB_HCA=${ROCE_HCAS} TF_ROCE=1 TF_ROCE_HCA=${ROCE_HCAS} TF_HY4_ENGRAM_MODE=${TF_HY4_ENGRAM_MODE:-resident} CUDA_MODULE_LOADING=LAZY TENSORFOLD_NO_UPDATE_CHECK=1"
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    env_str="TENSORFOLD_API_KEY=${TENSORFOLD_API_KEY} ${env_str}"
  fi
  if [ -n "${EXTRA_ENV:-}" ]; then
    env_str="${env_str} ${EXTRA_ENV}"
  fi
  echo "$env_str"
}

build_args() {
  local rank="$1"
  local host_bind="$2"
  local args="serve ${MODEL} --name ${NAME} --tp 2 --rank ${rank} --master ${MASTER_IP} --master-port ${MASTER_PORT} --rank-secret ${RANK_SECRET_FILE} --context ${CONTEXT} --parallel ${PARALLEL} --prompt-cache-gib ${PROMPT_CACHE_GIB} --host ${host_bind} --port ${PORT} --no-update-check"
  if [ "$VISION" = "1" ]; then
    args="${args} --vision"
  fi
  if [ "$rank" = "0" ] && [ -n "$API_KEY_FILE" ]; then
    args="${args} --api-key-file ${API_KEY_FILE}"
  fi
  echo "$args"
}

case "$ACTION" in
  up)
    pkill -9 -f "serve.*Hy4.1-flash-FITQ2-2.5bpw-dense4bpw" 2>/dev/null || true
    ssh "$WORKER_SSH" "pkill -9 -f 'serve.*Hy4.1-flash-FITQ2-2.5bpw-dense4bpw' 2>/dev/null || true"
    sleep 1
    ensure_secret

    ENV_STR="$(build_env)"
    R0_ARGS="$(build_args 0 "$BIND_HOST")"
    R1_ARGS="$(build_args 1 127.0.0.1)"

    ssh "$WORKER_SSH" "nohup env ${ENV_STR} ${TF_BIN} ${R1_ARGS} > ${LOG_R1} 2>&1 < /dev/null &"
    sleep 1
    nohup env ${ENV_STR} ${TF_BIN} ${R0_ARGS} > "${LOG_R0}" 2>&1 < /dev/null &

    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "${NAME} ready on ${BIND_HOST}:${PORT} in ${i}s"
        exit 0
      fi
      sleep 1
    done
    echo "${NAME} timed out waiting for health on :${PORT}" >&2
    tail -n 30 "${LOG_R0}" >&2 || true
    exit 1
    ;;
  down)
    pkill -9 -f "serve.*Hy4.1-flash-FITQ2-2.5bpw-dense4bpw" 2>/dev/null || true
    ssh "$WORKER_SSH" "pkill -9 -f 'serve.*Hy4.1-flash-FITQ2-2.5bpw-dense4bpw' 2>/dev/null || true"
    echo "${NAME} stopped on both ranks"
    ;;
  status)
    curl -sf -m 2 "http://127.0.0.1:${PORT}/health" && echo ""
    if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
      curl -sf -m 2 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    elif [ -n "$API_KEY_FILE" ] && [ -f "$API_KEY_FILE" ]; then
      curl -sf -m 2 -H "Authorization: Bearer $(cat "$API_KEY_FILE")" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    else
      curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" && echo ""
    fi
    ;;
  *)
    echo "usage: serve_2xspark.sh <up|down|status> [port]" >&2
    exit 2
    ;;
esac
