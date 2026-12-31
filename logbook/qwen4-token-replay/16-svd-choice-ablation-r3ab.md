# Ablation: deterministic spectral selection (16+16) vs. random choice in SVD space on real Qwen4 R3A/R3B weights

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Motivation

In [run 15](15-norm-matched-r3ab-svd-merge.md), `svd_block_choice` (`elite_k = 8`) doubled top-4 mode retention at matched rank (`r = 32`) and Frobenius norm, but that metric evaluated modes already protected deterministically. To separate the contribution of **discrete random choice** from **deterministic elite protection**, [ablate_svd_choice_on_r3ab.py](../../benchmarks/ablate_svd_choice_on_r3ab.py) compares four rank-32 norm-matched operators across all **250 real trained `R3A/R3B` modules** (same 5 seeds `11, 22, 33, 44, 55`):

1. `svd_det_top16`: deterministic balanced selection (top-16 singular modes from A + top-16 from B, zero randomness).
2. `svd_block_elite8`: top-8 protected from each parent + discrete random choice on the 16 tail slots.
3. `svd_rand_k0`: pure discrete random choice in the SVD basis across all 32 slots (**zero protected modes**).
4. `svd_truncated_avg`: exact rank-32 SVD truncation of `0.5 * (ΔW_A + ΔW_B)`.

## Results (all 250 real Qwen4 modules, r = 32, identical Frobenius norm)

| Method | Modes `1..8` mean (min-parent) | Tail `9..32` mean (min-parent) | Full `1..32` mean (min-parent) | Cosine to `ΔW_A + ΔW_B` | Mean `erank` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`svd_det_top16`** (deterministic 16+16) | 57.64% (56.81%) | **29.59% (29.08%)** | **50.88% (49.93%)** | 0.9439 | 11.85 |
| `svd_block_elite8` (elite 8+8 + random tail) | **59.15% (58.31%)** | 23.53% (18.35%) | 50.64% (49.07%) | 0.9322 | 11.19 |
| `svd_truncated_avg` (optimal L2 avg) | 56.44% (55.66%) | 25.77% (17.14%) | 49.11% (46.72%) | **0.9507** | 12.23 |
| `svd_rand_k0` (pure random, 0 protected) | 46.07% (**15.13%**) | **45.95% (35.63%)** | 46.04% (**22.19%**) | 0.7304 | 10.44 |

Per-family breakdowns (`gdn_linear_attn`, `shared_expert_mlp`, `full_attention`) follow the exact same ordering and are stored in [r3ab_svd_ablation.json](../../audit/qwen4-star-eval200-rtx/r3ab_svd_ablation.json).

## Conclusion and scope boundary

- **Deterministic elite protection, not random choice, drove the gain**: pure SVD random choice (`svd_rand_k0`) collapses min-parent retention on modes `1..8` to **15.13%** (full-spectrum min-parent **22.19%**, cosine **0.7304**), whereas purely deterministic `svd_det_top16` achieves the highest full-spectrum retention (**50.88%**, min-parent **49.93%**) and tail retention (**29.59%** vs 23.53% for `svd_block_elite8`).
- **Design rule**: use deterministic `svd_det_top16` (or `svd_truncated_avg`) for single-shot merging; reserve tail randomness (`svd_block_elite8`) strictly for multi-offspring evolutionary search where diversity across children is selected on a validation set.
- **CPU weight-space vs. live accuracy**: these numbers measure weight-space mode preservation on CPU ($0 GPU spend) and do not constitute a live Qwen4 accuracy gain, which requires GPU evaluation.
