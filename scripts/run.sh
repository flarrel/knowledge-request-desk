#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

model_port=${DESK_MODEL_PORT:-8081}
desk_port=${DESK_PORT:-38765}
export DESK_MODEL_URL="http://127.0.0.1:$model_port/v1"
export DESK_MODEL_KEY
DESK_MODEL_KEY=$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(24))')
(umask 077 && printf '%s\n' "$DESK_MODEL_KEY" > .local/model.key)
export TOKENIZERS_PARALLELISM=false LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false

.local/runner/llama-server --model .local/models/qwen.gguf --host 127.0.0.1 --port "$model_port" \
  --alias desk-local --ctx-size 4096 --parallel 1 --reasoning off --no-ui --no-slots \
  --api-key "$DESK_MODEL_KEY" > .local/model.log 2>&1 &
model_pid=$!

cleanup() {
  kill "$model_pid" 2>/dev/null || true
  wait "$model_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

attempts=0
until curl --noproxy '*' --fail --silent --max-time 2 \
    --header "Authorization: Bearer $DESK_MODEL_KEY" \
    "http://127.0.0.1:$model_port/health" > /dev/null; do
  attempts=$((attempts + 1))
  if ! kill -0 "$model_pid" 2>/dev/null || [ "$attempts" -ge 60 ]; then
    echo "Local model failed to become ready. See .local/model.log." >&2
    exit 1
  fi
  sleep 1
done

echo "Open http://127.0.0.1:$desk_port/"
.venv/bin/python -m uvicorn desk.api:create_app --factory --host 127.0.0.1 --port "$desk_port"
