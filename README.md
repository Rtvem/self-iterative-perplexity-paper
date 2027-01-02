# Repository Split Index

This workspace has been split into **two standalone Git repositories** in `/home/agent/workspace/`. The previous unified description has been retired.

## The Two Repositories

| Repository | Scope | Key Documents |
|---|---|---|
| **[`Rtvem/rsi-lora-posttraining`](https://github.com/Rtvem/rsi-lora-posttraining)** | **Recursive Self-Improvement (RSI), LoRA Post-Training & LoRA Merging** — Fisher-whitened & `HC-FMerge` adapter merging, `consensus_fisher_svd`, `LoRA+`/`rsLoRA`, Perplexity Paradox, Goodhart stopping & damped anchors, Halo 1.3.0 async RLVR & `DOP-GRPO`, correlated Pass@$K$ & tricritical TTC, shortest-correct STaR deadline theory, Two-Regime Wake–Sleep laws, `COSTAR-SI`, heterogeneous minimax verification, all `Qwen3.5-9B` / `Qwen4-35B` (22 logbooks) / `darwin_code_evo` / `Mistral 5 Nano` experiments, binary oracles, and `data/train/` (`8,933` verified examples). | [`main.tex`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/main.tex) · [`PAPER_FULL.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/PAPER_FULL.md) · [`README.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/README.md) · [`README_FR.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/README_FR.md) |
| **[`Rtvem/lora-memory-packing`](https://github.com/Rtvem/lora-memory-packing)** | **Packing User Memory, Conversations & Context into LoRA Adapters (KV-Cache & Memory Savings)** — `TurnLoRA` (integrated from `turnlora-v0.1`: exact rank-2 circle-code adapters `4.6 KB – 7.2 KB`, rank-1 min-Frobenius contextual transfer, KV-cache vs. LoRA pilot `36.04 MB` vs. `21.75 MB` vs. `4.67 KB`), `CONVERSE-CL` three-tier Bilinear-LoRA (`slow`/`fast`/`user`, Ville MDL truth gate, `FG-CSD`, Markov topic-burst Fisher consolidation), Wake–Sleep associative capacity & Bessel–Jensen floors, and zero-latency Fisher-Eckart–Young rank-$r$ compression. | [`main.tex`](https://github.com/Rtvem/lora-memory-packing/blob/main/main.tex) · [`PAPER_FULL.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/PAPER_FULL.md) · [`README.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/README.md) · [`README_FR.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/README_FR.md) |

## Theorem Provenance (Zero Omissions)

- **All theorems are preserved** across the two repositories, with cross-repo summaries placed in the companion appendices (`rsi-lora-posttraining` Appendix C and `lora-memory-packing` Appendix B), and the 12 excluded-literature items preserved in `rsi-lora-posttraining` Appendix B.
- **No original Git history or local branch was deleted:** `main`, `audit/cleanup`, and `turnlora-v0.1` remain intact here.

## Local Caches Retained in Place

To avoid duplicating multi-gigabyte caches or leaking private evaluation splits, the following directories remain untouched inside `/home/agent/workspace/self-iterative-perplexity-paper/`:
- `verifiers/` (`7.8 GB` precompiled Lean 4 / Mathlib cache)
- `data/benchmarks_holdout/` (private gitignored evaluation vault, `4,338` items)

---

*For the French index, see [`README_FR.md`](README_FR.md).*
