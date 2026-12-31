# Darwin selection at the corrected output-token cap

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

The [cap diagnostic](09-darwin-token-cap.md) found that frozen Qwen4 and a previously selected LoRA each reached 17/32 correct at a 1,024-token cap. Because that adapter was selected at 384 tokens, the diagnostic did not test training directly at the longer cap. This run does.

Before model loading, fix the split seed at 80213 and reserve 16 selection, 32 held-out, and six fixed-anchor problems from the integer-answer MATH-500 population. Exclude every ID in the prior binary, likelihood and cap-run manifests. Train two generations of mirrored rank-four attention updates, with four candidates per generation, at 1,024 tokens. Keep a candidate only if it improves the selection exact-answer count and its mean fixed-token anchor k3 is at most 0.06. Checkpoint candidate weights and per-problem observations during the run.

Evaluate the selected candidate and frozen Qwen4 once under identical 1,024-token caps. Promotion requires a positive net gain and a two-sided paired exact p < 0.05. This gate does not establish equivalence if it fails. The question is whether this preregistered long-cap search finds a transferable adapter, not whether changing the selection cap alone caused an across-run difference: the split and mutation seed also changed. Neither this small test nor a public score under a different harness assesses parity with Opus 5.5. The [separate reproduction audit](08-opus-public-comparators.md#reproduction-gate) describes the missing benchmark fields.

```sh
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8 \
  python -u benchmarks/train_qwen4_darwin_math.py \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --data /path/to/MATH-500/test.jsonl \
  --selection-size 16 --holdout-size 32 --seed 80213 --generations 2 --max-tokens 1024 \
  --exclude-manifest audit/qwen4-darwin-math-rtx-merged/manifest.json \
  --exclude-manifest audit/qwen4-darwin-dense-rtx/manifest.json \
  --exclude-manifest audit/qwen4-darwin-caps-rtx/manifest.json \
  --output audit/qwen4-darwin-long-selection-example
```

## Results

One of eight candidates passed the fixed-token drift threshold. That candidate, `g0-candidate-1`, scored 10/16 on selection against 8/16 for the frozen base. Its mean anchor k3 was 0.03467 nats/token across 384 fixed tokens; the zero update scored zero. None of the second-generation candidates improved on this parent under the selection rules.

On the 32 held-out problems, the frozen base solved 12 with 18,171 completion tokens, and the selected adapter solved 11 with 15,277. The adapter gained two solves and lost three (paired exact p = 1.00). It did not pass promotion. The improvement on the selection set did not carry over even though selection and testing both used the corrected cap. This run neither proves equivalence nor rules out different adaptation methods.

The [summary](../../audit/qwen4-darwin-long-selection-rtx/summary.json), [manifest](../../audit/qwen4-darwin-long-selection-rtx/manifest.json), [ledger](../../audit/qwen4-darwin-long-selection-rtx/problem_results.jsonl), and [unpromoted adapter](../../audit/qwen4-darwin-long-selection-rtx/adapters/g0-candidate-1/) are archived. Runtime including model load was 513 seconds. The frozen Qwen4 remains the reference; the broader Opus comparison remains unmeasured under the available benchmark access.
