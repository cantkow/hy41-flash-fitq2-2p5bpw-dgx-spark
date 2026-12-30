#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:?usage: serve_1xspark.sh <up|down|status|foreground> [port]}"
PORT="${2:-8888}"

# Single-node NVIDIA DGX Spark (GB10 SM12.1, 128 GB unified) launcher for Hy4.1-flash-FITQ2-2.5bpw-dense4bpw.
# Runs the 2.5 bpw experts + 4-bit->FP8G backbone + 36.88 GiB resident 4-bit Engram + built-in DFly2.1
# + BF16 SigLIP2 ViT at 131,072 context inside 128 GB unified RAM with zero swap.
TF_BIN="${TF_BIN:-$HOME/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"
NAME="${NAME:-Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"
CONTEXT="${CONTEXT:-131072}"
PARALLEL="${PARALLEL:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0}"
VISION="${VISION:-1}"
API_KEY_FILE="${API_KEY_FILE:-}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"

STATE_DIR="${STATE_DIR:-$HOME/.cache/tensorfold-hy41-fitq2-2p5-1x}"
mkdir -p "$STATE_DIR"
PIDFILE="${PIDFILE:-$STATE_DIR/server.pid}"
LOGFILE="${LOGFILE:-$STATE_DIR/server.log}"

build_args() {
  SERVE_ARGS=(
    serve "$MODEL"
    --name "$NAME"
    --host "$BIND_HOST"
    --port "$PORT"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --prompt-cache-gib "$PROMPT_CACHE_GIB"
    --no-update-check
  )
  if [ "$VISION" = "1" ]; then
    SERVE_ARGS+=(--vision)
  fi
  if [ -n "$API_KEY_FILE" ]; then
    SERVE_ARGS+=(--api-key-file "$API_KEY_FILE")
  fi

  ENV_ARGS=(
    "TF_HY4_ENGRAM_MODE=${TF_HY4_ENGRAM_MODE:-resident}"
    "TENSORFOLD_NO_UPDATE_CHECK=1"
  )
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    ENV_ARGS+=("TENSORFOLD_API_KEY=$TENSORFOLD_API_KEY")
  fi
}

case "$ACTION" in
  foreground)
    build_args
    exec env "${ENV_ARGS[@]}" "$TF_BIN" "${SERVE_ARGS[@]}"
    ;;
  up)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "$NAME already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    build_args
    nohup env "${ENV_ARGS[@]}" "$TF_BIN" "${SERVE_ARGS[@]}" > "$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "$NAME ready on ${BIND_HOST}:${PORT} in ${i}s (PID $(cat "$PIDFILE"))"
        exit 0
      fi
      if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "$NAME exited early:" >&2
        tail -n 30 "$LOGFILE" >&2
        exit 1
      fi
      sleep 1
    done
    echo "$NAME timed out waiting for health on :${PORT}" >&2
    tail -n 30 "$LOGFILE" >&2 || true
    exit 1
    ;;
  down)
    if [ -f "$PIDFILE" ]; then
      pid="$(cat "$PIDFILE")"
      kill "$pid" 2>/dev/null || true
      rm -f "$PIDFILE"
      echo "$NAME stopped (PID $pid)"
    else
      pkill -f "serve.*Hy4.1-flash-FITQ2-2.5bpw-dense4bpw" 2>/dev/null || true
      echo "$NAME stopped"
    fi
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
    echo "usage: serve_1xspark.sh <up|down|status|foreground> [port]" >&2
    exit 2
    ;;
esac
