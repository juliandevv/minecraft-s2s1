#!/usr/bin/env bash
# Start local Tactical System 2 (Qwen3-VL-4B-Instruct Q4_K_M) via llama-server on CUDA.
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/tools/llama.cpp/llama-b13722/llama-server}"
MODEL_GGUF="${LOCAL_S2_MODEL:-$HOME/tools/models/Qwen3VL-4B-Instruct-Q4_K_M.gguf}"
MMPROJ_GGUF="${LOCAL_S2_MMPROJ:-$HOME/tools/models/mmproj-Qwen3VL-4B-Instruct-F16.gguf}"
PORT="${LOCAL_S2_PORT:-8080}"

exec "$LLAMA_SERVER" \
  -m "$MODEL_GGUF" \
  --mmproj "$MMPROJ_GGUF" \
  -ngl 99 \
  -fa on \
  -c 2048 \
  -t 4 \
  --threads-batch 4 \
  -np 1 \
  --host 127.0.0.1 \
  --port "$PORT" \
  --no-webui
