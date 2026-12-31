# Darwin crossover: per-parameter random choice vs. random averaging

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

This study tests a specific amendment to Darwin LoRA evolution: replacing per-parameter random convex averaging (`u * a + (1 - u) * b`, `u ~ U(0, 1)`) with per-parameter discrete random choice (`a` or `b` with probability 0.5) so parent coordinate magnitudes are not diluted.

## Controlled CPU benchmark (20 seeds)

Using [the crossover module](../../darwin_code_evo/crossover.py) and [controlled neural LoRA benchmark](../../benchmarks/bench_darwin_crossover_cpu.py), five strategies were compared across three structural regimes on a 2-layer SiLU MLP with rank-4 LoRA (best of four offspring per crossover):

| Regime | Strategy | Mean eval MSE | Gain over base | B variance ratio | Anchor MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| `shared_basis_sparse` | `random_choice` | 0.6323 | +54.35% | 1.095 | 0.747 |
| `shared_basis_sparse` | `random_mean` | 0.4413 | +68.11% | 0.741 | 0.500 |
| `shared_basis_sparse` | `linear` | 0.3933 | +71.76% | 0.500 | 0.335 |
| `shared_basis_sparse` | `block_choice` | 0.6334 | +54.06% | 1.084 | 0.754 |
| `shared_basis_sparse` | `ties_0.5` | 0.1117 | +91.83% | 2.000 | 1.318 |
| `unshared_permuted_rank` | `random_choice` | 7.4590 | +23.53% | 1.073 | 2.164 |
| `unshared_permuted_rank` | `random_mean` | 6.6410 | +32.28% | 0.710 | 0.902 |
| `unshared_permuted_rank` | `linear` | 6.7456 | +31.38% | 0.500 | 0.415 |
| `unshared_permuted_rank` | `block_choice` | 4.1940 | +56.96% | 1.207 | 5.416 |
| `unshared_permuted_rank` | `ties_0.5` | 0.2503 | +97.37% | 1.933 | 9.224 |
| `nonconvex_bimodal_barrier` | `random_choice` | 2.0494 | -46.60% | 1.000 | 1.806 |
| `nonconvex_bimodal_barrier` | `random_mean` | 1.4904 | -6.41% | 0.333 | 0.568 |
| `nonconvex_bimodal_barrier` | `linear` | 1.4034 | 0.00% | 0.000 | 0.000 |
| `nonconvex_bimodal_barrier` | `block_choice` | 1.6032 | -14.56% | 1.000 | 1.954 |

Per-parameter random choice preserves parent variance (~1.0x vs ~0.71–0.74x for `random_mean` and 0.50x for `linear`). However, when innovations are sparse against zero backgrounds, an unbiased 50/50 coin flip drops half of each parent's active entries, and when `(A, B)` rank factors are not shared, elementwise choice breaks rank-1 coupling (`+23.5%` vs `+57.0%` for coupled `block_choice`).

## Live Qwen4-35B-A3B-NVFP4 RTX PRO 6000 protocol

To test the hypothesis on real Qwen4 weights without rank-permutation mismatch, [the live crossover script](../../benchmarks/train_qwen4_darwin_crossover.py) uses a shared fixed orthonormal `A` basis on all 20 full-attention `q_proj`/`v_proj` layers and compares `random_choice` vs `random_mean` from the **exact same two initial elite parents**.

- **Disjoint partitions**: 20 selection, 48 held-out, and 6 anchor integer-answer MATH-500 prompts excluding all 228 IDs from the four prior Darwin math runs (seed 91427).
- **Cost-aware Darwin fitness**: maximize exact boxed-integer solves, break ties by **fewer completion tokens** (keeping inference cost bounded), subject to fixed-token anchor `k3 <= 0.06` and a 768-token greedy cap.
- **Reproduce**:

```sh
python -m unittest discover -s tests -p 'test_*darwin*crossover*.py' -v
HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=8 \
  python -u benchmarks/train_qwen4_darwin_crossover.py \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --data /path/to/MATH-500/test.jsonl \
  --exclude-manifest audit/qwen4-darwin-math-rtx-merged/manifest.json \
  --exclude-manifest audit/qwen4-darwin-dense-rtx/manifest.json \
  --exclude-manifest audit/qwen4-darwin-caps-rtx/manifest.json \
  --exclude-manifest audit/qwen4-darwin-long-selection-rtx/manifest.json \
  --output audit/qwen4-darwin-crossover-rtx
```

## Live Qwen4-35B-A3B-NVFP4 results (RTX PRO 6000, 785s)

From the same two initial elites (`frozen-selection`: 11/20, 10,108 tokens, `k3=0.0`; `init-parent-2`: 10/20, 8,787 tokens, `k3=0.0517`), each arm generated six children across two generations:

| Arm | Selection children passing `k3 <= 0.06` | Mean selection `k3` (nats/tok) | Selected checkpoint | Held-out solves (/48) | Held-out completion tokens | Paired vs frozen (W/L, exact p) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Frozen Qwen4 | — | 0.000 | `frozen-selection` | 22/48 (45.8%) | 22,644 | — |
| `random_choice` | 0/6 | 0.681 | `frozen-selection` (fallback) | 22/48 (45.8%) | 22,644 | 0 / 0 (p = 1.00) |
| `random_mean` | 1/6 | 0.319 | `random_mean-g1-c0` (`k3=0.0371`) | **26/48 (54.2%)** | **22,206 (-1.9%)** | **8 / 4 (p = 0.388)** |

**Interpretation and next step.** Consistent with the CPU benchmark, elementwise `random_choice` preserves coordinate variance without smoothing and breaks intra-layer attention coherence, causing every offspring (`k3` from 0.231 to 1.356) to breach the 0.06 fixed-anchor guard. By contrast, `random_mean` dampens variance enough to stay inside the trust region (`k3 = 0.0371`), and the cost-aware tie-breaker selected a shorter-output adapter (`9,366` vs `10,108` selection tokens) that gained four net solves on the 48 fresh held-out prompts while reducing completion tokens by 1.9%. Because `p = 0.388` does not meet the `p < 0.05` promotion gate, `selected-random_mean` is archived as a promising candidate for a larger paired evaluation (e.g., full disjoint MATH-500 + LiveCodeBench) rather than promoted as Opus 5 parity.

Artifacts: [summary](../../audit/qwen4-darwin-crossover-rtx/summary.json), [manifest](../../audit/qwen4-darwin-crossover-rtx/manifest.json), [per-problem ledger](../../audit/qwen4-darwin-crossover-rtx/problem_results.jsonl), [CPU benchmark](../../audit/darwin_crossover_cpu_results.json), and [candidate adapter](../../audit/qwen4-darwin-crossover-rtx/adapters/selected-random_mean/).
