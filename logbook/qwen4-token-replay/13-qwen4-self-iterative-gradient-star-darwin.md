# Self-iterative gradient LoRA training + Darwin rank-block crossover on Qwen4-35B-A3B-NVFP4

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Why we pivoted from gradient-free Darwin to real backpropagated gradients

On a fresh 200-item confirmatory competition-math holdout strictly disjoint from `MATH-500` and all prior runs, the gradient-free `block_choice` adapters from [run 12](12-darwin-block-choice-k3matched.md) regressed below frozen Qwen4 (`93/200`, `92/200`, and `97/200` vs `100/200` frozen). Isotropic Gaussian search without gradients is noise-limited on a frontier-optimized 35B MoE.

To tap Qwen4-35B-A3B-NVFP4's large latent `Pass@1 → Pass@8` headroom (`48.5% → 78.0%`, +29.5 pp) at **zero extra model weight size and zero extra inference latency**, we built [a full-autograd PyTorch NVFP4 LoRA trainer](../../benchmarks/train_qwen4_star_dpo_lora.py):

- Loads all 40 layers of `Qwen4ExpForCausalLM` on a single 96 GB RTX PRO 6000 (~60 GiB VRAM with activation checkpointing) by keeping the 256 routed MoE experts per layer in packed NVFP4 and dequantizing only active experts on-the-fly (`max diff vs compressed_tensors = 8.4e-4`).
- Trains **250 native BF16 LoRA adapters** across all 40 layers (10 full-attention `q/k/v/o`, 30 GDN linear-attention `in_proj_qkv/in_proj_z/out_proj`, 40 shared-expert `gate/up/down`, and 40 MoE routers `mlp.gate`) using difficulty-weighted STaR SFT strictly on the **shortest verified-correct** self-generated reasoning traces (zero external teacher).
- Fuses the trained LoRA deltas directly back into the 2 BF16 safetensors shards, producing a standard vLLM Cutlass NVFP4 checkpoint with identical size and faster inference.

## Self-iterative scaling across 3 rounds (RTX PRO 6000)

### 1. Frozen 200-item disjoint competition-math holdout (`max_tokens = 768`)

| Model | Rank / Steps / Traces | Solved /200 | Accuracy (Wilson 95% CI) | vs Frozen (W/L, Δ, exact p) | Tokens (Δ%) | Wall time (s) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Frozen Qwen4-35B-A3B-NVFP4 | — | 100/200 | 50.0% [43.1, 56.9] | — | 84,445 (0.0%) | 123.86 |
| Gradient-free `s104729 block_choice` | r=4, no grad | 93/200 | 46.5% [39.7, 53.4] | 24/31, -3.5 pp, p=0.427 | 83,704 (-0.9%) | 124.36 |
| **Round 1 (`star_sft_v1`)** | r=16, 55 steps, 234 | 148/200 | 74.0% [67.5, 79.6] | 52/4, **+24.0 pp**, p<1e-11 | 79,761 (-5.6%) | 119.83 |
| **Round 2 (`star_sft_r2a`)** | r=16, 90 steps, 510 | 160/200 | 80.0% [73.9, 85.0] | 64/4, **+30.0 pp**, p<1e-15 | 70,130 (-17.0%) | 111.15 |
| **Round 3A (`star_sft_r3_rank32`)** | r=32, 110 steps, 794 | 163/200 | 81.5% [75.5, 86.3] | 65/2, **+31.5 pp**, p<1e-17 | 66,604 (-21.1%) | 105.44 |
| **Round 3B (`star_sft_r3b`, lr=1.6e-4)** | r=32, 110 steps, 794 | **172/200** | **86.0% [80.5, 90.1]** | **73/1, +36.0 pp, p<1e-20** | 66,612 (-21.1%) | 105.76 |
| Darwin `block_choice` (`r3a × r3b`) | r=32 coupled blocks | 162/200 | 81.0% [75.0, 85.8] | 65/3, +31.0 pp, p<1e-16 | **62,208 (-26.3%)** | **95.01** |
| Darwin `concat_avg` (`r3a × r3b`) | 50/50 weight avg | 167/200 | 83.5% [77.7, 88.0] | 72/5, +33.5 pp, p<1e-16 | 65,008 (-23.0%) | 104.80 |

### 2. Out-of-distribution `MATH-500` (300 integer problems, `max_tokens = 1024`)

| Model | Solved /300 | Accuracy | Completion tokens | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Frozen Qwen4-35B-A3B-NVFP4 | 159/300 | 53.0% | 150,253 | 211.05 |
| Round 1 (`star_sft_v1`) | 217/300 | 72.3% (+19.3 pp) | 143,085 (-4.8%) | 203.45 |
| Round 2 (`star_sft_r2a`) | 228/300 | 76.0% (+23.0 pp) | 121,104 (-19.4%) | 178.44 |
| Round 3A (`star_sft_r3_rank32`) | 246/300 | 82.0% (+29.0 pp) | 112,817 (-24.9%) | 170.04 |
| **Round 3B (`star_sft_r3b`)** | **252/300** | **84.0% (+31.0 pp)** | 116,766 (-22.3%) | 173.62 |
| Darwin `block_choice` (`r3a × r3b`) | 246/300 | **82.0% (+29.0 pp)** | **111,186 (-26.0%)** | **167.20** |
| Darwin `concat_avg` (`r3a × r3b`) | 237/300 | 79.0% (+26.0 pp) | 114,579 (-23.7%) | 170.57 |

### 3. Self-iterative Pass@8 progression on disjoint 300-problem harvest rounds

- Frozen Qwen4: `48.5%` Pass@1 → `78.0%` Pass@8 (234 verified traces)
- After Round 1 (`star_sft_v1`): `75.8%` Pass@1 → `92.0%` Pass@8 (276 verified traces)
- After Round 2 (`star_sft_r2a`): `79.0%` Pass@1 → `94.7%` Pass@8 (284 verified traces; 794 cumulative)

## Limits and scope

- Gains are measured strictly on competition mathematics (`MATH-lighteval` disjoint holdout + OOD `MATH-500`) against frozen Qwen4-35B-A3B-NVFP4. Non-math domains (coding, agentic tool use, general chat) and matched Opus 5.5 parity were not evaluated because no authorized Opus 5.5 endpoint is available in this workspace.
- Trained LoRA weights are preserved in the workspace at `audit/qwen4-star-sft-r3b-rtx/lora_state.pt` (38.3M BF16 parameters, fuseable into `primitive-ai/Qwen4-35B-A3B-NVFP4` via `export_fused_checkpoint`).
