# Norm- and rank-matched (r=32) comparison of LoRA merge operators on real Qwen4 R3A/R3B weights

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Motivation

In [run 14](14-lora-forensics-and-svd-block-crossover.md), the synthetic CPU benchmark did not normalize Frobenius norm across operators (`svd_block_choice` had `1.796x` parent energy vs `0.910x` for `block_choice`), confounding spectral alignment with update magnitude. To isolate the merge operator cleanly on **real trained Qwen4-35B-A3B-NVFP4 weights**, [eval_norm_matched_svd_on_r3ab.py](../../benchmarks/eval_norm_matched_svd_on_r3ab.py) evaluates four rank-32 operators across all **250 real `R3A` and `R3B` LoRA modules** (5 seeds for stochastic operators) after rescaling every merged `ΔW` to the **exact same Frobenius norm** `0.5 * (||ΔW_A||_F + ||ΔW_B||_F)`.

## Results across all 250 real Qwen4 modules (and by module family)

| Method (`r=32`, matched `||ΔW||_F`) | Scope | Top-4 mode retention (mean ± std) | Min-parent top-4 retention | Cosine to `ΔW_A + ΔW_B` | Mean `erank` (/32) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`svd_block_choice`** | All 250 modules | **59.48% ± 3.84%** | **58.55%** | 0.9322 | **11.19** |
| | `gdn_linear_attn` (90) | **60.17% ± 4.24%** | **59.03%** | 0.9319 | 10.50 |
| | `shared_expert_mlp` (120) | **59.44% ± 3.25%** | **58.60%** | 0.9298 | 11.79 |
| | `full_attention` (40) | **58.04% ± 4.14%** | **57.35%** | 0.9401 | 10.95 |
| **`svd_truncated_avg`** | All 250 modules | 56.97% ± 2.76% | 56.09% | **0.9507** | 12.23 |
| | `gdn_linear_attn` (90) | 58.12% ± 3.22% | 57.03% | **0.9469** | 11.33 |
| | `shared_expert_mlp` (120) | 56.58% ± 2.00% | 55.80% | **0.9511** | 12.99 |
| | `full_attention` (40) | 55.55% ± 2.61% | 54.88% | **0.9581** | 11.97 |
| `block_choice` (unaligned) | All 250 modules | 28.07% ± 3.10% | 21.02% | 0.7430 | 13.18 |
| `linear_factors` (50/50) | All 250 modules | 27.87% ± 3.85% | 26.97% | 0.7323 | 13.61 |

## Key takeaways and scope boundary

- **Spectral alignment — not norm inflation — accounts for the >2× retention gain**: at strictly identical rank (`r=32`) and Frobenius norm on real Qwen4 weights, both SVD-aligned operators (`svd_block_choice`: 59.48%, `svd_truncated_avg`: 56.97%) retain more than twice the dominant top-4 singular energy of unaligned `block_choice` (28.07%) and `linear_factors` (27.87%) across every module family.
- **Operator trade-off**: `svd_block_choice` retains slightly more top-4 dominant mode energy (+2.51 pp mean, +2.46 pp min-parent) at lower effective rank (11.19 vs 12.23), whereas `svd_truncated_avg` achieves higher global cosine to `ΔW_A + ΔW_B` (0.9507 vs 0.9322).
- **CPU weight-space metric vs. live accuracy**: this evaluation measures weight-space mode preservation on CPU ($0 GPU cost). Whether `svd_block_choice` or `svd_truncated_avg` improves live Qwen4-35B-A3B-NVFP4 held-out accuracy over `star_sft_r3b` (86.0% / 84.0% OOD) remains to be tested on GPU when compute credits are available.

Artifact: [r3ab_norm_matched_merge.json](../../audit/qwen4-star-eval200-rtx/r3ab_norm_matched_merge.json).
