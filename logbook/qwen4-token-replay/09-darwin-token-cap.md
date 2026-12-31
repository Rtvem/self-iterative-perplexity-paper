# Does the math completion cap hide correct answers?

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

In the previous [64-problem comparison](07-darwin-reference-likelihood.md), 38 frozen-base, 36 binary-selected and 37 likelihood-selected responses used exactly the 384-token limit; none of those limit-reaching outputs met the boxed-answer grader. Those traces recorded token counts, not finish reasons. They motivate a controlled cap check but do not show what longer generations would have answered.

This diagnostic freezes Qwen4 and the original binary-selected LoRA. It compares caps of 384 and 1,024 greedy completion tokens on the same 32 integer-answer problems, disjoint from both prior runs' manifests. Use the same prompt, tokenizer, scorer, vLLM build and NVFP4 model. Both inference settings here have caching disabled. Run in blocks of eight; alternate configurations in a reproducibly shuffled order. Record each result and its model-reported finish reason as it completes. This run evaluates inference only and does not choose new weights on the test problems.

```sh
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8 \
  python -u benchmarks/eval_qwen4_darwin_token_caps.py \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --data /path/to/MATH-500/test.jsonl \
  --original audit/qwen4-darwin-math-rtx-merged --dense audit/qwen4-darwin-dense-rtx \
  --output audit/qwen4-darwin-caps-example
```

## Results on the 32 paired prompts

| Checkpoint | Cap | Correct | `length` stops | Completion tokens |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 384 | 3/32 | 23 | 11,202 |
| Frozen | 1,024 | 17/32 | 4 | 18,949 |
| Binary-selected LoRA | 384 | 6/32 | 25 | 11,292 |
| Binary-selected LoRA | 1,024 | 17/32 | 5 | 19,065 |

Increasing the cap added 14 correct answers for the frozen base and 11 for the LoRA, with no losses relative to the lower cap (two-sided exact paired p = 0.00012 and 0.00098, respectively). Both spent about 69% more completion tokens. At 1,024, the LoRA and base each solve 17 problems, with five LoRA-only and five base-only solves; the aggregate tie is not proof of equivalence. The strongest measured intervention here is a larger inference allowance, not a checkpoint change. It establishes no parity with Opus. See the [public comparator audit](08-opus-public-comparators.md) for the mismatches.

The [manifest](../../audit/qwen4-darwin-caps-rtx/manifest.json), [per-problem ledger](../../audit/qwen4-darwin-caps-rtx/problem_results.jsonl), and [summary](../../audit/qwen4-darwin-caps-rtx/summary.json) reproduce these totals. Runtime including load was 490 seconds.
