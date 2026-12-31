# Paired audit of the R4 cap-768 filter vs. R3B: zero within-problem savings and selection bias on 43 hard problems

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Correction to run 17

In [run 17](17-star-proof-compression-curriculum.md), comparing `shortest_correct_cap768` (`272.29` mean tokens on 751 problems) against `shortest_correct_R3B_cap1024` (`305.01` mean tokens on 794 problems) reported a `-10.73%` (`-32.72` token) reduction. Pairing R4 and R3B **by `problem_id`** in [audit_r4_filter_vs_r3b.py](../../benchmarks/audit_r4_filter_vs_r3b.py) isolates what the filter actually changes:

- **Within the 751 common problems**: **751 / 751 exact SHA-256 trace matches**, `within_common_mean_token_diff = 0.0000` (`0.00%` within-problem token savings).
- **Selection effect of excluding 43 problems (`shortest_tokens > 768`)**: accounts for **100%** of the `-32.72` token (`-10.73%`) mean difference.

## Profile of the 43 excluded training problems (training traces only)

| Group | Problems | Mean shortest tokens (median) | Mean `K=8` pass rate | Hard (`<= 2/8`) | All-pass (`8/8`) | Harvest round (R1 / R2 / R3) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `all_794_R3B` | 794 | 305.01 (239.5) | 76.83% | 12.09% | 47.48% | 234 / 276 / 284 |
| `retained_751_common` | 751 | 272.29 (225.0) | 79.51% | 8.92% | 49.93% | 220 / 261 / 270 |
| **`excluded_43_gt768`** | **43** | **876.40 (861.0)** | **29.94%** | **67.44%** | **4.65%** | **14 / 15 / 14** |

The 43 excluded items are **7.6× more concentrated in hard problems (`<= 2/8` solves: 67.44% vs 8.92%)** and evenly distributed across all three harvest waves (`14 / 15 / 14`). A naive `<= 768` filter therefore drops the hardest training problems rather than compressing their proofs.

## Updated controlled two-arm GPU protocol (verified on CPU)

To separate the effect of the 768 filter from the effect of an additional STaR training round, [curriculum_manifest.json](../../audit/qwen4-star-compression-r4/curriculum_manifest.json) now specifies two matched arms starting from the **exact same `R3B` checkpoint (`audit/qwen4-star-sft-r3b-rtx/lora_state.pt`)** at identical training-token budget (`40,000` completion tokens) and identical inference caps (`768` on 200 items, `1024` on 300 OOD `MATH-500` items):

1. **Control (`R4_unfiltered_cont`)**: continued training on all 794 R3B traces (no 768 filter).
2. **Treatment (`R4_filtered768_cont`)**: continued training on the 751 `<= 768` traces.

Manifest zero-overlap and paired metric helpers (`wilson_ci`, `paired_diff_ci`) are verified on CPU by [test_r4_filter_audit.py](../../tests/test_r4_filter_audit.py). Artifact: [r4_filter_audit.json](../../audit/qwen4-star-compression-r4/r4_filter_audit.json).
