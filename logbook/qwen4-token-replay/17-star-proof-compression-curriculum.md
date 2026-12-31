# Offline STaR proof-compression study across 7,200 archived Qwen4-35B-A3B-NVFP4 rollouts

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Motivation

In [run 14](14-lora-forensics-and-svd-block-crossover.md), **78.6% (22/28)** of `star_sft_r3b`'s remaining failures on the 200-item holdout (and **54.2%**, 26/48, on OOD `MATH-500`) were pure token-cap truncations. Using only the **7,200 archived training rollouts** (`900` problems × `K=8` across harvest rounds R1–R3, strictly verified to have **zero overlap** with the 200-item holdout and `MATH-500`), [analyze_star_compression_curriculum.py](../../benchmarks/analyze_star_compression_curriculum.py) quantifies offline trace-level token savings and problem retention across selection policies.

## Offline trace comparison (900 training problems, 794 solved at K=8)

| Selection policy | Retained /794 | Mean tokens | Median | P90 | Savings vs `first_correct` (1024) | Savings vs R3B (`shortest` 1024) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `first_correct_cap1024` (standard STaR) | 794 (100.0%) | 396.92 | 344.5 | 793.1 | 0.00% | -30.14% |
| `median_correct_cap1024` | 794 (100.0%) | 405.26 | 347.0 | 790.4 | -2.10% | -32.87% |
| **`shortest_correct_R3B_cap1024`** (used in R1–R3) | **794 (100.0%)** | **305.01** | **239.5** | **652.4** | **+23.16%** | 0.00% |
| `first_correct_cap768` | 698 (87.9%) | 329.50 | 302.5 | 607.6 | +16.99% | -8.03% |
| **`shortest_correct_cap768`** (R4 manifest) | **751 (94.6%)** | **272.29** | **225.0** | **553.0** | **+31.40%** | **+10.73%** |
| `shortest_correct_cap640` | 711 (89.6%) | 247.98 | 209.0 | 488.0 | +37.53% | +18.70% |

- **Intra-problem compression headroom** (`n = 745` problems with ≥2 verified-correct rollouts): mean gap between longest and shortest verified-correct proof is **212.1 tokens** (**P90 = 439.8 tokens**).
- Only **43/794 (5.4%)** solved problems lack any verified-correct trace `<= 768` tokens; selecting the shortest trace recovers **+53 problems** at cap 768 compared to `first_correct_cap768` (`751` vs `698`).

## Frozen R4 vs. R3B comparison protocol (pending GPU credits)

- **Curriculum manifest**: [curriculum_manifest.json](../../audit/qwen4-star-compression-r4/curriculum_manifest.json) (`n = 751` training items, `SHA-256 = 6e8d38a8b19f33788cd4aa52087ec33c061f2be53aff502fe27b20d8fb0b2ff4`, zero test overlap).
- **Matched training & inference**: rank `32`, `alpha = 64`, `110` steps, `grad_accum = 2`, `lr = 1.6e-4`, evaluated directly against `star_sft_r3b` (`172/200` at `max_tokens = 768`; `252/300` OOD `MATH-500` at `max_tokens = 1024`) on exact accuracy, paired McNemar `p`, truncation count, completion tokens, and wall time.
- **Scope boundary**: the `-10.73%` to `-31.40%` reductions above are **offline training-trace measurements** ($0 GPU spend) and do not establish a live accuracy gain on Qwen4 until evaluated on GPU.

Artifacts: [offline_compression_summary.json](../../audit/qwen4-star-compression-r4/offline_compression_summary.json), [curriculum_manifest.json](../../audit/qwen4-star-compression-r4/curriculum_manifest.json).
