#!/bin/zsh
set -euo pipefail
setopt NO_BG_NICE

ACTION="${1:?usage: serve_target.sh <up|down|status|foreground> [port]}"
PORT="${2:-8888}"

# Single-node Apple M5 Ultra (512 GB unified, Metal 4 NAX) launcher for GLM-5.4 EXL3 2.0 bpw MoE + 3.0 bpw dense (mcg) + DFlash2.
# TF_GLM_LOOP_DFLASH2_QUANT=q8 quantizes the DFlash2 drafter weights to Q8 SK=4 (2018 MiB, block_ms=3.83) at load.
TF_BIN="${TF_BIN:-$HOME/github/TensorFold/zig-out/native/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/GLM-5.4-EXL3-2.0bpw-dense3bpw-mcg}"
DRAFTER="${DRAFTER:-$HOME/models/GLM-5.4-DFlash2}"
NAME="${NAME:-GLM-5.4}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"
CONTEXT="${CONTEXT:-131072}"
PARALLEL="${PARALLEL:-1}"
VISION="${VISION:-1}"
API_KEY_FILE="${API_KEY_FILE:-}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-360}"

STATE_DIR="${STATE_DIR:-$HOME/.cache/tensorfold-glm54-exl3-2p0bpw-mcg}"
mkdir -p "$STATE_DIR"
PIDFILE="${PIDFILE:-$STATE_DIR/server.pid}"
LOGFILE="${LOGFILE:-$STATE_DIR/server.log}"

build_args() {
  SERVE_ARGS=(
    serve "$MODEL"
    --name "$NAME"
    --host "$BIND_HOST"
    --port "$PORT"
    --parallel "$PARALLEL"
    --context "$CONTEXT"
    --drafter "$DRAFTER"
    --no-update-check
  )
  if [ "$VISION" = "1" ]; then
    SERVE_ARGS+=(--vision)
  fi
  if [ -n "$API_KEY_FILE" ]; then
    SERVE_ARGS+=(--api-key-file "$API_KEY_FILE")
  fi

  ENV_ARGS=(
    "TF_GLM_LOOP_DFLASH2_QUANT=${TF_GLM_LOOP_DFLASH2_QUANT:-q8}"
    "TENSORFOLD_NO_UPDATE_CHECK=1"
  )
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    ENV_ARGS+=("TENSORFOLD_API_KEY=$TENSORFOLD_API_KEY")
  fi
}

case "$ACTION" in
  foreground)
    build_args
    exec env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}"
    ;;
  up)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "$NAME already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    build_args
    nohup env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}" \
      > "$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null; then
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
    exit 1
    ;;
  down)
    if [ -f "$PIDFILE" ]; then
      PID="$(cat "$PIDFILE")"
      if kill -0 "$PID" 2>/dev/null; then
        pkill -P "$PID" 2>/dev/null || true
        kill "$PID" 2>/dev/null || true
        for i in $(seq 1 30); do
          kill -0 "$PID" 2>/dev/null || break
          sleep 0.5
        done
        pkill -9 -P "$PID" 2>/dev/null || true
        kill -9 "$PID" 2>/dev/null || true
      fi
      rm -f "$PIDFILE"
    fi
    echo "$NAME stopped"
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
    echo "usage: serve_target.sh <up|down|status|foreground> [port]" >&2
    exit 2
    ;;
esac
