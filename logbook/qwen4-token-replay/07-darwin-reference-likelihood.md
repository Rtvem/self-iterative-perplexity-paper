# Darwin selection with reference-token likelihood

The [first RTX run](06-darwin-math-rtx.md) selected candidates by the number of exact answers and did not transfer its selection gain to held-out problems. This run replaces that sparse signal with the mean negative log-probability of the supplied MATH-500 solutions. It keeps the low-rank parameterization, proposal seed and schedule, selection and anchor partitions, and drift threshold. The original exact-answer adapter is frozen before this run as an additional comparator.

For each selection problem, include the supplied solution only when its last boxed integer agrees with the dataset answer and the full prompt and solution fit the context. Matching the answer checks the reference key, not the reasoning proof. Replay the exact reference tokens without sampling. Score the mean negative log-probability over solution tokens within each problem, then average equally across problems. Keep a candidate only when it reduces this score by more than 0.001 nats/token and its separate mean fixed-token anchor k3 does not exceed 0.06. Verify a zero-weight update before selecting any candidate.

Test once on 64 deterministic, integer-answer problems that exclude all 78 IDs from the first run's selection, test and anchor partitions. The protocol compares base, binary-selected adapter and, if selected, likelihood-selected adapter with greedy decoding and a 384-completion-token cap per problem. Report exact-answer outcomes, realized tokens and paired wins/losses versus the frozen base. Fresh means held out from these two searches; it does not imply that public MATH-500 problems were excluded from pretraining. This small comparison is exploratory; any candidate advancement requires an independent confirmation.

```sh
python -m unittest discover -s tests -p 'test_qwen4_darwin_*.py' -v
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8 \
  python -u benchmarks/train_qwen4_darwin_dense.py \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --data /path/to/MATH-500/test.jsonl \
  --original audit/qwen4-darwin-math-rtx-merged --output audit/qwen4-darwin-dense-example
```

[Anthropic lists `claude-opus-5-5`](https://platform.claude.com/docs/en/about-claude/models/overview), but that model was not called here and its model page does not report the matched protocol above. No parity conclusion follows without direct matched results and separate code and tool-use evaluations.

## Results

All 24 selection references were eligible (3,943 solution tokens). The selected adapter, `dense-g2-candidate-3`, reduced mean reference NLL from 0.86979 to 0.85882 nats/token, with fixed-anchor k3 of 0.04264 nats/token. The binary-selected adapter already had lower reference NLL (0.84903) when scored after its selection. These scores use the same selection solutions and are not evidence of generalization.

| Checkpoint | Exact answers / 64 | Completion tokens | Wins / losses vs frozen | Paired exact p |
| --- | ---: | ---: | ---: | ---: |
| Frozen Qwen4 | 12 | 19,782 | — | — |
| Binary-selected adapter | 17 | 20,253 | 7 / 2 | 0.180 |
| Likelihood-selected adapter | 14 | 19,553 | 5 / 3 | 0.727 |

Neither adapter met a two-sided p < 0.05 promotion criterion, even without adjustment for the two comparisons. The earlier binary adapter also lost one net solve on the first run's distinct holdout. These exploratory results support retaining frozen Qwen4 and do not establish that the variants are equivalent. The run took 167 seconds including load. The [summary](../../audit/qwen4-darwin-dense-rtx/summary.json), [split manifest](../../audit/qwen4-darwin-dense-rtx/manifest.json), [per-problem ledger](../../audit/qwen4-darwin-dense-rtx/problem_results.jsonl), and [experimental adapter](../../audit/qwen4-darwin-dense-rtx/adapters/dense-g2-candidate-3/) are included for reproduction.
