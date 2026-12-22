#!/usr/bin/env bash
# Launch the local PantryPilot model gateway (D-023) and print the PantryPilot start command.
# Does not start PantryPilot itself.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG_PATH="${DEMO_CONFIG:-configs/demo.yaml}"
HOST="${DEMO_HOST:-127.0.0.1}"
PORT="${DEMO_PORT:-8081}"
PANTRYPILOT_DIR="${PANTRYPILOT_DIR:-$HOME/pantry-pilot/pantry-pilot}"
HEALTH_URL="http://${HOST}:${PORT}/health"
MODEL_BASE_URL="http://${HOST}:${PORT}/v1"
HEALTH_TIMEOUT_SECONDS="${DEMO_HEALTH_TIMEOUT:-120}"

echo "Starting PantryPilot local model gateway on ${HOST}:${PORT} (config: ${CONFIG_PATH})..."
DEMO_CONFIG="$CONFIG_PATH" uv run --group demo --group rag \
  uvicorn pantry_pilot_models.demo.gateway:create_app_from_config \
  --factory --host "$HOST" --port "$PORT" &
GATEWAY_PID=$!

cleanup() {
  if kill -0 "$GATEWAY_PID" 2>/dev/null; then
    kill "$GATEWAY_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

elapsed=0
until curl -fsS "$HEALTH_URL" >/dev/null 2>&1; do
  if ! kill -0 "$GATEWAY_PID" 2>/dev/null; then
    echo "Gateway process exited before becoming healthy." >&2
    exit 1
  fi
  if [ "$elapsed" -ge "$HEALTH_TIMEOUT_SECONDS" ]; then
    echo "Timed out after ${HEALTH_TIMEOUT_SECONDS}s waiting for ${HEALTH_URL}." >&2
    exit 1
  fi
  sleep 1
  elapsed=$((elapsed + 1))
done

echo ""
echo "Gateway is healthy: $(curl -fsS "$HEALTH_URL")"
echo ""
echo "Start PantryPilot in another terminal with:"
echo "  cd \"$PANTRYPILOT_DIR\" && DEMO_DB=state/demo.db MODEL_PROVIDER=hybrid MODEL_BASE_URL=${MODEL_BASE_URL} PANTRY_SOFT_TARGETS=1 GLM_TEXT_MODEL=glm-4.7-flashx PANTRY_LOCAL_COACH=1 python -m uvicorn app.main:create_app --factory --port 8000"
echo "Then open http://127.0.0.1:8000/mobile (setup: README.md, \"Run the demo\")."
echo ""
echo "Gateway running (PID ${GATEWAY_PID}). Press Ctrl-C to stop."

wait "$GATEWAY_PID"
