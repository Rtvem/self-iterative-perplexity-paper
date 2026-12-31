#!/usr/bin/env sh
# STEP=eval   frozen (and R3B if FUSED_R3B is set) on both sets, texts kept, cap 4096.
# STEP=train  first round from the frozen model; ARMS defaults to vote and random: reference and
#             unchecked select almost the same traces as vote on these questions.
# STEP=plan   CPU dry run of every arm: needs only $MODEL_DIR/tokenizer-compat.
# Run eval first: train only if the repaired scores leave room for a measurable gain.
set -eu
PY="${PYTHON_BIN:-python}"; MODEL_DIR="${MODEL_DIR:-$HOME/Qwen4-35B-A3B-NVFP4}"
DATA_PATH="${DATA_PATH:-$HOME/math_fresh_pool.jsonl}"
MATH500_PATH="${MATH500_PATH:-$HOME/math500-darwin/test.jsonl}"
OUT="${OUT_ROOT:-audit/qwen4-repaired-eval}"
export PYTHONPATH="benchmarks:${PYTHONPATH:-}" VLLM_ENABLE_V1_MULTIPROCESSING=0
evaluate() {
  "$PY" -u benchmarks/eval_repaired_grader.py run --model "$2" --label "$1" --data "$DATA_PATH" \
    --manifest audit/qwen4-darwin-confirm200-rtx/manifest.json --output "$OUT/holdout200"
  "$PY" -u benchmarks/eval_repaired_grader.py run --model "$2" --label "$1" --data "$MATH500_PATH" \
    --n-items 300 --output "$OUT/math500"
}
case "${STEP:-eval}" in
  eval)
    evaluate frozen "$MODEL_DIR"
    if [ -n "${FUSED_R3B:-}" ]; then
      evaluate r3b "$FUSED_R3B"
      for s in holdout200 math500; do
        "$PY" benchmarks/eval_repaired_grader.py compare "$OUT/$s/frozen.jsonl" "$OUT/$s/r3b.jsonl"
      done
    fi ;;
  plan)
    for arm in ${ARMS:-reference vote unchecked random}; do
      "$PY" -u benchmarks/train_qwen4_star_dpo_lora.py --model "$MODEL_DIR" \
        --sft "audit/cycle1-arms/sft_$arm.jsonl" --output "audit/cycle1-arms/plan_$arm" --mode "cycle1_$arm" \
        --seed 707 --rank 32 --alpha 64 --steps 60 --grad-accum 2 --lr 1.6e-4 --dpo-weight 0.0 --dry-run
    done ;;
  train)
    for arm in ${ARMS:-vote random}; do
      "$PY" -u benchmarks/train_qwen4_star_dpo_lora.py --model "$MODEL_DIR" \
        --sft "audit/cycle1-arms/sft_$arm.jsonl" --output "audit/cycle1-arms/$arm" --mode "cycle1_$arm" \
        --seed 707 --rank 32 --alpha 64 --steps 60 --grad-accum 2 --lr 1.6e-4 --dpo-weight 0.0 \
        --fused-out "$HOME/qwen4-cycle1-$arm"
      evaluate "cycle1_$arm" "$HOME/qwen4-cycle1-$arm"
    done ;;
esac
