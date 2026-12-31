# k3-controlled multi-seed Darwin crossover on Qwen4-35B-A3B-NVFP4: rank-block choice vs elementwise choice vs random mean

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Motivation

In [run 11](11-darwin-random-choice-crossover.md), elementwise `random_choice` breached the `k3 <= 0.06` fixed-anchor guard on 6/6 children because discrete coordinate selection preserves full parent variance without smoothing and disrupts intra-layer coherence. To isolate the crossover operator from mutation amplitude and test our structural amendment (**coupled rank-column discrete choice**, `block_choice`), [the k3-controlled script](../../benchmarks/train_qwen4_darwin_k3matched.py) applies closed-loop Paper II anchor damping (`k3 <= 0.06`) to every parent and child and separates crossover from a small controlled mutation (`sigma_mut = 0.003`).

## Fresh disjoint evaluation pool

- **Source**: `DigitalLearningGmbH/MATH-lighteval` test split, filtered to exact-integer boxed answers and strictly deduplicated against all 500 `MATH-500` prompts (2,786 unique problems remaining).
- **Fixed split (seed `314159`)**: 24 selection, **96 held-out**, and 8 anchor prompts (512 anchor tokens, zero-update control `k3 = 0.0`), greedy `max_tokens = 768`.
- **Opus 5 comparator**: No authorized Opus 5/5.5 endpoint or protocol-matched public item manifest is available in this workspace; all gains below are reported strictly against frozen Qwen4-35B-A3B-NVFP4 under identical inference budget, without claiming Opus parity.

## Live RTX PRO 6000 results (1,221 s total)

| Seed | Arm | Selected checkpoint | `k3` (nats/tok) | Held-out solves (/96) | Wilson 95% CI | vs Frozen (W/L, diff, 95% CI, exact p) | Completion tokens | Wall time (s) |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| — | Frozen Qwen4 | `frozen-holdout` | 0.0000 | 43/96 (44.8%) | [35.2%, 54.8%] | — | 42,883 | 71.91 |
| `104729` | **`block_choice`** | `s104729-block_choice-c2` | 0.0448 | **49/96 (51.0%)** | [41.2%, 60.8%] | 15/9, **+6.25 pp** [-3.7, +16.2], p=0.307 | 46,397 (+8.2%) | 74.21 (+3.2%) |
| `104729` | `random_choice` | `s104729-random_choice-c1` | 0.0573 | 40/96 (41.7%) | [32.3%, 51.7%] | 10/13, -3.12 pp [-12.9, +6.7], p=0.678 | 43,452 (+1.3%) | 70.45 (-2.0%) |
| `104729` | `random_mean` | `s104729-random_mean-c2` | 0.0529 | 41/96 (42.7%) | [33.3%, 52.7%] | 11/13, -2.08 pp [-12.1, +7.9], p=0.839 | 44,697 (+4.2%) | 73.21 (+1.8%) |
| `209441` | **`block_choice`** | `s209441-block_choice-c1` | 0.0290 | **47/96 (49.0%)** | [39.2%, 58.8%] | 14/10, **+4.17 pp** [-5.8, +14.1], p=0.541 | 44,843 (+4.6%) | **69.78 (-3.0%)** |
| `209441` | `random_choice` | `frozen-selection` (fallback) | 0.0000 | 43/96 (44.8%) | [35.2%, 54.8%] | 0/0, 0.00 pp, p=1.000 | 42,883 (0.0%) | 71.11 (-1.1%) |

*Note*: `random_mean` on seed `209441` was skipped by the `--seconds 1400` wall-time safety guard after `random_choice` completed.

### Direct paired inter-arm comparisons (n = 96)

- Seed `104729`: `block_choice` vs `random_choice` → **15 wins / 6 losses (+9 net, +9.4 pp, McNemar exact `p = 0.0784`)**.
- Seed `104729`: `block_choice` vs `random_mean` → **14 wins / 6 losses (+8 net, +8.3 pp, McNemar exact `p = 0.1153`)**.
- Seed `209441`: `block_choice` vs `random_choice` → **14 wins / 10 losses (+4 net, +4.2 pp, McNemar exact `p = 0.5413`)**.

## Conclusion

Discrete random choice works on live Qwen4-35B-A3B-NVFP4 **when applied at the coupled rank-column block level (`block_choice`) rather than elementwise (`random_choice`)**. On both independent seeds, `block_choice` stayed naturally inside `k3 <= 0.06` (`damping = 1.0` on seed 1) and improved held-out accuracy (+6.25 pp and +4.17 pp) at essentially identical inference wall time (`72.0 s` mean vs `71.9 s` frozen). Because individual seed p-values remain above `0.05` (n = 96), the two `block_choice` checkpoints are archived as the leading candidates for a larger-N confirmatory evaluation (`n >= 250`) rather than declared statistically proven or Opus-equivalent.

Artifacts: [summary](../../audit/qwen4-darwin-k3matched-rtx/summary.json), [manifest](../../audit/qwen4-darwin-k3matched-rtx/manifest.json), [per-item ledger](../../audit/qwen4-darwin-k3matched-rtx/problem_results.jsonl), [seed-1 block_choice adapter](../../audit/qwen4-darwin-k3matched-rtx/adapters/s104729/selected-block_choice/), and [seed-2 block_choice adapter](../../audit/qwen4-darwin-k3matched-rtx/adapters/s209441/selected-block_choice/).
