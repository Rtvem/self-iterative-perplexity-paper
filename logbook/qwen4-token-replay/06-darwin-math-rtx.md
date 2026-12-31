# Evolutionary LoRA training on Qwen4 NVFP4

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

This pilot asks whether a small Darwin-style population can improve exact-answer math without updating the NVFP4 base weights. It tests one pretrained checkpoint (`primitive-ai/Qwen4-35B-A3B-NVFP4`, revision `5e97d1942e826550f81f3b22035fa66c219897c4`) on one preemptible RTX PRO 6000. It does not compare to Opus or use security tasks.

## Protocol

Integer-answer records from the public MATH-500 dataset are deduplicated by problem text, shuffled reproducibly within difficulty levels and interleaved. The run reserves 24 problems for mutation selection, 48 for a single held-out evaluation and six for the anchor check. The held-out split is unseen by the search, but the underlying public problems may have appeared in model pretraining. The split manifest records hashed problem IDs and the dataset checksum. All measured candidates use greedy decoding and the same completion-token cap. The score requires the output to end with the correct integer inside `\boxed{...}`; format compliance is part of the score.

The checkpoint stays frozen. Rank-four LoRAs target `q_proj` and `v_proj` of each full-attention layer. The input projection is fixed and orthonormal; the output projection starts at zero and receives mirrored Gaussian perturbations with decaying step size and a per-row norm clip. Each generation proposes two mirrored pairs. A child must beat the existing parent's selection score and pass the anchor check; otherwise the parent is retained. The anchor check compares base and candidate probabilities on the **same teacher-forced tokens** from fixed base continuations. The mean `expm1(log p_candidate - log p_base) - (log p_candidate - log p_base)` is used as a drift diagnostic, with a 0.06 threshold and a zero-weight control. This is not a population KL guarantee: the diagnostic uses a small, deterministic anchor set, and the threshold was borrowed as a conservative filter rather than validated for this run.

A child retained during selection is still provisional. Only the final selected checkpoint is evaluated on the untouched split against frozen Qwen4. The fixed-sample paired exact test uses discordant prompt outcomes and an improvement threshold of p < 0.05; it is not an anytime-valid sequential test. In this protocol both arms face the same completion-token **cap**, not necessarily the same realized token count.

```sh
python -m unittest discover -s tests -p test_qwen4_darwin_math.py -v
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8 \
  python -u benchmarks/train_qwen4_darwin_math.py \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --data /path/to/MATH-500/test.jsonl \
  --output audit/qwen4-darwin-math-example
```

Run with vLLM `0.35.0rc1.dev352+ge634a0db6` and the model's bundled `tokenizer-compat`. Native vLLM LoRA forced the MoE path to Marlin (which failed with an unsupported PTX version), and forcing Cutlass with native LoRA was rejected. The run therefore uses the native NVFP4 Cutlass experts with LoRA mode disabled. It verifies the fused attention slices against original BF16 checkpoint rows, applies the candidate's BA update in FP32, casts back to BF16 and restores the original attention slices after each measurement. Prefix caching is disabled to prevent reuse across different weights. The quantized expert weights are not modified; attention remains BF16 as in the base checkpoint. The script writes fresh adapter directories, per-problem scores, a selection checkpoint and a final summary. Pass `--capture` inside Qualia to record aggregate measurements during training.

## Results and decision

| Evaluation | Frozen Qwen4 | Selected LoRA |
| --- | ---: | ---: |
| Selection problems (n=24) | 7/24, 6,986 completion tokens | 10/24, 6,610 completion tokens |
| Held-out problems (n=48) | 16/48, 14,214 completion tokens | 15/48, 13,478 completion tokens |

Over three generations and twelve candidate evaluations, generation 1 candidate 0 was the only child retained. Its mean anchor k3 was 0.04473 nats/token, below the 0.06 filter. The zero-delta control was exactly zero on the 384 aligned anchor tokens. On held-out problems, the adapter solved three prompts that the base missed and missed four that the base solved (two-sided exact paired p = 1.00). The result does not establish equivalence. It gives no reason to replace the frozen model, despite an improvement on the problems used for selection.

The successful run took 333 seconds, including model loading. The [summary](../../audit/qwen4-darwin-math-rtx-merged/summary.json), [partition manifest](../../audit/qwen4-darwin-math-rtx-merged/manifest.json) and [per-problem ledger](../../audit/qwen4-darwin-math-rtx-merged/problem_results.jsonl) record the run. The [candidate checkpoint](../../audit/qwen4-darwin-math-rtx-merged/adapters/g1-candidate-0/) is retained for reproducibility, not promotion. The weights are low-rank factors only; no base checkpoint weights are distributed here.

A follow-up should test a denser selection signal, such as the likelihood of verified solution tokens, against the same frozen baseline on a fresh validation set. Increasing the number of mutations against these same 24 problems would not resolve the transfer failure. The experiment does not measure code, agentic ability or parity with Opus 5.5.
