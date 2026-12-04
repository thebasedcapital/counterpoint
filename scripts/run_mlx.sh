#!/usr/bin/env bash
# 1-command Apple Silicon (MLX) Live Routing HUD & OpenAI SSE launcher for Counterpoint-135M-Max.
# Zero PyTorch required!
set -euo pipefail

MODEL_DIR="${1:-./hf_instruct_v7}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --no-project --with mlx --with transformers --with safetensors --with tokenizers \
  python "${SCRIPT_DIR}/counterpoint/hud_mlx.py" --model-dir "${MODEL_DIR}" --trace-stream "$@"
