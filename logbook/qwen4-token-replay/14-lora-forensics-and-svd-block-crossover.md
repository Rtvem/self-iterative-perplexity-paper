# Mechanistic forensics of Qwen4-35B-A3B-NVFP4 STaR LoRA weights and SVD-aligned block crossover

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. L'analyse des normes LoRA par couche porte sur les poids, pas sur ces scores : elle reste valide. Voir le [carnet 23](23-correction-notation-et-vote.md).

## 1. Where the +36 pp gain landed inside Qwen4's hybrid architecture

Analyzing all 250 real gradient-trained LoRA modules (`r=32`, 38.3M parameters) from `star_sft_r3b` (+36.0 pp on 200 fresh items, +31.0 pp OOD on 300 `MATH-500` items) and `star_sft_r3a` via [the forensics script](../../benchmarks/analyze_qwen4_lora_forensics.py):

| Module family | Modules | Frobenius energy share | RMS `||ΔW||_F` / mod | Effective rank (/32) | Top-4 SV energy | `cos(R3A, R3B)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gdn_linear_attn`** (Gated DeltaNet) | 90 | **64.99%** | 0.5649 | 10.17 | 67.61% | 0.0336 |
| `shared_expert_mlp` | 120 | 17.80% | 0.2560 | 11.19 | 64.39% | 0.0242 |
| `full_attention` | 40 | 17.21% | 0.4360 | 10.28 | 69.37% | 0.0250 |

- **Depth profile**: 40.70% of Frobenius energy lands in early layers (`0–13`), 29.64% in middle layers (`14–26`), and 29.66% in late layers (`27–39`).
- **Implication for training methods**: Targeting only full-attention `q_proj`/`v_proj` misses **82.8%** of the trainable update energy (in particular the **65.0%** in GDN linear attention). Moreover, because the effective rank is `10.2–11.2`, rank-4 adapters are structurally bottlenecked while `r=16–32` captures the full reasoning subspace.
- **Near-orthogonality of independent runs**: All pairwise global cosines between `R1`, `R2`, `R3A`, and `R3B` are **`0.029–0.041`** (`cos(R3A, R3B) = 0.0327`), even though `R3A` and `R3B` both solve 81.5–86.0% of held-out problems.

## 2. Error-mode collapse across 500 evaluated items

| Split (cap) | Model | Solved | Wrong before cap | Truncated at cap | Truncation share of failures | Conditional precision (finished) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Holdout 200 (768 tok) | Frozen Qwen4 | 100/200 | 63 | 37 | 37.0% | 61.3% |
| Holdout 200 (768 tok) | **`star_sft_r3b`** | **172/200** | **6 (-90.5%)** | 22 | **78.6%** | **96.6%** |
| OOD MATH-500 (1024 tok) | Frozen Qwen4 | 159/300 | 111 | 30 | 21.3% | 58.9% |
| OOD MATH-500 (1024 tok) | **`star_sft_r3b`** | **252/300** | **22 (-80.2%)** | 26 | **54.2%** | **92.0%** |

On OOD `MATH-500`, `star_sft_r3b` achieves **100 wins vs 7 losses** (`p < 1e-20`) over frozen Qwen4. Because **78.6%** of remaining failures on the 200-item holdout (and **54.2%** on `MATH-500`) are pure token-cap truncations, the highest-leverage next training curriculum is **proof-compression STaR**: harvesting verified-correct solutions at a higher cap (`max_tokens=2048`) on the truncated subset and distilling their shortest verified proofs back into `<768` tokens.

## 3. New crossover operator: `merge_lora_svd_block_choice` (Paper I Thm 4.3 + discrete block choice)

Because independent gradient-trained LoRA lineages are near-orthogonal (`cos ≈ 0.03`) with 64–69% of energy in their top-4 singular vectors, naive linear averaging shrinks norm by `1/sqrt(2)` and unaligned `block_choice` randomly drops dominant singular vectors. In [darwin_code_evo/crossover.py](../../darwin_code_evo/crossover.py), `merge_lora_svd_block_choice` computes exact `O(d r^2)` compact QR+SVD factors of each parent's `ΔW = B @ A`, preserves the top-`k` dominant singular blocks from both parents intact, and applies discrete random choice on the remaining spectral tail modes.

Controlled 20-seed CPU benchmark on Qwen4-matched orthogonal spectra ([bench_svd_block_crossover_cpu.py](../../benchmarks/bench_svd_block_crossover_cpu.py)):

| Strategy | Mean gain over base (20 seeds) | Energy vs parent | Top-4 recall (both parents) |
| --- | ---: | ---: | ---: |
| **`svd_block_choice`** | **89.93% ± 0.50%** | 1.796 | **100.00%** |
| `block_choice` (unaligned) | 62.75% ± 2.96% | 0.910 | 34.78% |
| `linear` | 40.16% ± 0.62% | 0.200 | 6.25% |
| `ties_0.5` | 35.12% ± 2.19% | 1.615 | 34.85% |
| `random_mean` | 34.92% ± 0.67% | 0.331 | 6.62% |
| `random_choice` | 17.35% ± 1.21% | 0.691 | 6.91% |

Artifacts: [lora_forensics_summary.json](../../audit/qwen4-star-eval200-rtx/lora_forensics_summary.json), [svd_block_crossover_cpu_results.json](../../audit/svd_block_crossover_cpu_results.json), and unit tests in [test_darwin_random_choice_crossover.py](../../tests/test_darwin_random_choice_crossover.py).
