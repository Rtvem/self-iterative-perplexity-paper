#!/usr/bin/env sh
# Run in the foreground so the caller can stop the server and GPU workers.
set -eu
venv=${QWEN4_VENV:-"$HOME/qwen4-live"}
model=${QWEN4_MODEL_DIR:-"$HOME/Qwen4-35B-A3B-NVFP4"}
export HF_HUB_OFFLINE=1
exec "$venv/bin/vllm" serve "$model" \
  --host 127.0.0.1 --port 8017 --served-model-name qwen4-support \
  --tokenizer "$model/tokenizer-compat" --tokenizer-mode hf \
  --chat-template "$model/tokenizer-compat/chat_template.jinja" \
  --language-model-only --kv-cache-dtype fp8 --max-model-len 4096 \
  --max-num-seqs 4 --gpu-memory-utilization 0.85 --enforce-eager
