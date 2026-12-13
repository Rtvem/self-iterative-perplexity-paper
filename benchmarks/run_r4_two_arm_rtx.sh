#!/usr/bin/env sh
# Matched two-arm continued-training launcher from identical R3B checkpoint:
#   Arm A (control):   R4_unfiltered_cont  (all 794 traces, no 768 filter)
#   Arm B (treatment): R4_filtered768_cont (751 traces <= 768 tokens)
# Run with DRY_RUN=1 on CPU to verify filtering, checkpoint hash, batches and token budget.
set -eu

PY="${PYTHON_BIN:-python}"
MODEL_DIR="${MODEL_DIR:-$HOME/Qwen4-35B-A3B-NVFP4}"
DATA_PATH="${DATA_PATH:-$HOME/math_fresh_pool.jsonl}"
MATH500_PATH="${MATH500_PATH:-$HOME/math500-darwin/test.jsonl}"
INIT_LORA="${INIT_LORA:-audit/qwen4-star-sft-r3b-rtx/lora_state.pt}"
SFT_DATA="${SFT_DATA:-audit/qwen4-star-r3-combined/sft_794.jsonl}"
OUT_ROOT="${OUT_ROOT:-audit/qwen4-star-compression-r4}"
TOKEN_BUDGET="${TOKEN_BUDGET:-40000}"

DRY_FLAG=""
if [ "${DRY_RUN:-0}" = "1" ]; then
  DRY_FLAG="--dry-run"
fi

export PYTHONPATH="benchmarks:${PYTHONPATH:-}"

"$PY" -u benchmarks/train_qwen4_star_dpo_lora.py \
  --model "$MODEL_DIR" --sft "$SFT_DATA" --init-lora "$INIT_LORA" \
  --output "$OUT_ROOT/arm_unfiltered_cont" --mode R4_unfiltered_cont \
  --seed 707 --rank 32 --alpha 64 --steps 200 --grad-accum 2 --lr 8e-5 \
  --dpo-weight 0.0 --token-budget "$TOKEN_BUDGET" --eval-caps 768 1024 \
  ${DRY_FLAG:+$DRY_FLAG} \
  $( [ -z "$DRY_FLAG" ] && printf '%s' "--fused-out $HOME/qwen4-r4-unfiltered-fused --capture" )

"$PY" -u benchmarks/train_qwen4_star_dpo_lora.py \
  --model "$MODEL_DIR" --sft "$SFT_DATA" --init-lora "$INIT_LORA" \
  --output "$OUT_ROOT/arm_filtered768_cont" --mode R4_filtered768_cont \
  --seed 707 --rank 32 --alpha 64 --steps 200 --grad-accum 2 --lr 8e-5 \
  --dpo-weight 0.0 --max-comp-tokens 768 --token-budget "$TOKEN_BUDGET" --eval-caps 768 1024 \
  ${DRY_FLAG:+$DRY_FLAG} \
  $( [ -z "$DRY_FLAG" ] && printf '%s' "--fused-out $HOME/qwen4-r4-filtered768-fused --capture" )

if [ -z "$DRY_FLAG" ]; then
  export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8
  for pair in "R4_unfiltered_cont:$HOME/qwen4-r4-unfiltered-fused" "R4_filtered768_cont:$HOME/qwen4-r4-filtered768-fused"; do
    lbl="${pair%%:*}"; mdl="${pair#*:}"
    "$PY" -u benchmarks/eval_fused_checkpoint_200.py \
      --model "$mdl" --data "$DATA_PATH" \
      --confirm-manifest audit/qwen4-darwin-confirm200-rtx/manifest.json \
      --frozen-ledger audit/qwen4-darwin-confirm200-rtx/problem_results.jsonl \
      --output "$OUT_ROOT/eval200" --label "$lbl" --max-tokens 768 --capture
    "$PY" -u benchmarks/eval_qwen4_ood_math500.py \
      --model "$mdl" --data "$MATH500_PATH" \
      --output "$OUT_ROOT/eval_math500" --label "${lbl}_math500" --n-items 300 --max-tokens 1024 --capture
  done
fi
