# Integrating CLRA Theory & Toolkit into White Circle Halo 1.3.0 (`whitecircle/halo`)

This guide maps the **6 Essential Theorems (`4.1–4.6`)** and [`toolkit/`](../toolkit/) directly onto the exact modules, configuration flags, and logged metrics of [`whitecircle/halo`](https://github.com/whitecircle/halo) (`competition` / `v1.3.0`), ready both for immediate CPU pre-flight calibration and for post-acceptance runs in the **Halo Competition (Dec 1–10)**.

---

## 1. Exact Mathematical Mapping to Halo 1.3.0 Source Files

| Theorem / Module | Exact Halo File & Knobs | Concrete Engineering Contribution |
|---|---|---|
| **Thm 4.4(a)** · [`halo_async_rl_bridge.py`](../toolkit/halo_async_rl_bridge.py) | [`halo/trainers/grpo/environmental/loss/importance_sampling.py`](https://github.com/whitecircle/halo/blob/main/halo/trainers/grpo/environmental/loss/importance_sampling.py) (`isr_geo_band_min`, `isr_geo_band_max`, `sampling/logratio_mean`) | Derives the core-truncated Freedman–Bernstein martingale band $\delta^*_{\mathrm{Fr}}(T)$ (Freedman, 1975) at $\alpha_{\mathrm{mask}}=0.05$ immune to arbitrary rare-token lag spikes (`0.00361` vs. `18.50929` global Azuma at $T=1024, |\Delta\ell_{\mathrm{rare}}|=6.0$, `5126.2x` tighter; when $\eta_{\max}=0$, $\min(\delta^*_{\mathrm{Fr}}, \delta^*_{\mathrm{Az}})$ tightens synced Azuma from `0.0162` to `0.00512` at $T=128$ whenever $\bar{\sigma}_{\mathrm{core}} < \epsilon_{\mathrm{tot}}$, reducing to $\delta^*_{\mathrm{Az}}$ at $\bar{\sigma}_{\mathrm{core}}=\epsilon_{\mathrm{tot}}$), valid on the predictable variance event $\mathcal{E}_{\mathrm{var}}$ under $T\eta_{\mathrm{rare}} < \alpha_{\mathrm{mask}}$, alongside uniform Azuma floors (`0.01325` synced at $T=128,\epsilon_{\mathrm{tot}}=0.05$; `0.02241` async at $\epsilon_{\mathrm{tot}}=0.08$, preventing `[0.99, 1.01]` collapse). |
| **Thm 4.4(b)** · `optimal_breaker_threshold` | `skip_update_masked_frac`, `sampling/is_masked_traj_frac`, `sampling/is_ess_frac` | Derives exact truncated-normal Mills ($z_\pm$) survivor advantage bias solving $\mathrm{MSE}_{\mathrm{step}}(M^*)=\mathrm{Bias}^2+\mathrm{Var}=\beta_0^2$ (nominal hold-sync error $\beta_0=0.35$) to yield exact continuous breaker $M^* = 0.3974 \in [0.30, 0.50]$, analytically grounding Halo's empirical breaker range (`0.3–0.5`). |
| **Thm 4.4(c)** · `audit_score_centering` | [`halo/trainers/grpo/objective/score_centering.py`](https://github.com/whitecircle/halo/blob/main/halo/trainers/grpo/objective/score_centering.py) (`score_centering_top_k`, `score_centering_weights`, `score_centering/tail_ratio_mean`) | Derives exact Top-$K$ tail residual ($\alpha_{\mathrm{sc}}$) & sharp saturation regime transition at $\rho_{\mathrm{tail}} = (1-M_q)/(1-M_p) = 1/c$ (`1/3` for `vllm_importance_sampling_clip_max=3.0`). |
| **Thm 4.4(d)** · `audit_k3_clamp_and_moe_replay` | [`halo/trainers/grpo/objective/logratio.py`](https://github.com/whitecircle/halo/blob/main/halo/trainers/grpo/objective/logratio.py) (`KL_LOGRATIO_CLAMP = 5.0`, `kl_clamp_frac`), [`routing_replay.py`](https://github.com/whitecircle/halo/blob/main/halo/trainers/grpo/environmental/routing_replay.py) | Establishes universal on-policy Markov alarm `kl_clamp_frac <= e^{-5} = 0.006738` and MoE routing-flip ESS decay (`0.2696` at $p_{\mathrm{flip}}=0.05, L=32, T=512$ without replay). |
| **Thm 4.3, 4.5 & 4.6** · [`multiskill_posttraining.py`](../toolkit/multiskill_posttraining.py) | Multi-reward GRPO normalization, LoRA/MoE adapter merge, KL-anchored checkpoints | Eliminates $w \to 0^+$ auxiliary hijacking (`DOP-GRPO`, **Thm 4.5**), cancels non-commuting + residual block drift (`HC-FMerge` & Sparse MoE harmonic reduction, **Thm 4.3**), and triggers hack-agnostic early stopping at $\mathbb{E}[R] = r_A$ + damped geometric anchoring ($\alpha_{\mathrm{anc}}^*$, **Thm 4.6(c–d)**): **exact** for prompt-wise KL-tilted Boltzmann families $\pi_\Lambda \propto P_0 \exp(\Lambda R)$ (with homogeneous $r_A=1-\eta_{\mathrm{FN}}$ on $\mathcal{A}$, or a safe lower bound $\Lambda_{\mathrm{stop}} < \Lambda^*$ under $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$, requiring $1/\beta \le \Lambda^*$ for step-1 feasibility), whereas neural proxy-only GRPO / policy-gradient runs remain heuristic diagnostics requiring held-out verification. |
| **Classical / Toolkit Helpers** · [`clra_calibrator.py`](../toolkit/clra_calibrator.py) | [`async-grpo/objective.md`](https://github.com/whitecircle/halo/blob/main/agent-docs/training-methods/async-grpo/objective.md) (`rollout_top_p: 1.0`, `balance_token_mass`, `advantage/net_token_mass`) | Quantifies Top-$p$ compounded support loss ($86.49\%$ at $T=1000, \varepsilon_{\mathcal{A}}=0.002$), INT4 Popoviciu quantization KL budget, unbiased ANOVA $\hat{\rho}$, and 95% Clopper–Pearson Soundness Barrier diagnostics supporting **Thm 4.2**. |
| **Thm 4.6 & Sec. 5** · [`fixed_anchor_kl.py`](../toolkit/fixed_anchor_kl.py) | [`halo/trainers/distillation/self_distillation.py`](https://github.com/whitecircle/halo/blob/main/halo/trainers/distillation/self_distillation.py) ($\mathcal{L}_{\mathrm{sft}} + \beta(k)\mathcal{L}_{\mathrm{OPD}} + \alpha\mathcal{L}_{\mathrm{ref}}$), `early_stop.py` | Pairs Halo's fixed reference anchor ($\alpha \mathcal{L}_{\mathrm{ref}}$, bounded by **Thm 4.6** contraction) and `GRPOEarlyStopCallback` with per-token vs. trajectory KL diagnostics (`0.060` nats/tok guard) & empirical CoT length-tax alerts. |
| **Thm 4.3** · [`tsvm_lora_merge.py`](../toolkit/tsvm_lora_merge.py) + [`extract_activation_rms.py`](../toolkit/extract_activation_rms.py) | [`halo/checkpoint/tools/adapter_merge.py`](https://github.com/whitecircle/halo/blob/main/halo/checkpoint/tools/adapter_merge.py), SafeTensors LoRA exports | Pre-merges multiple Halo-trained LoRA SafeTensors directories (`F-TSV-M` + `--target-rank r` Fisher-Eckart–Young compression) with zero inference latency before folding via `halo` checkpoint tools. |
| **Thm 4.2 + Gittins/Smith** · [`clra_engine.py`](../toolkit/clra_engine.py) | Halo Code-Contests / SWE vLLM rollout servers & eval loops | Wraps Halo-trained `Qwen3`/`Gemma4`/`gpt-oss` vLLM checkpoints at test time with **Thm 4.2** Soundness Barrier & Tricritical $a=1$ TTC guarantees, plus classical Gittins scheduling, Smith's Rule sandboxing, and 95% Clopper–Pearson calibration. |

---

## 2. Pre-Flight Calibration Right Now (Zero GPU Required)

Validate Halo metric logs or generate a Theorem-4.4-calibrated async-GRPO config locally on CPU:

```bash
python -m toolkit.halo_async_rl_bridge --demo
# Or ingest real Halo training JSONL logs:
python -m toolkit.halo_async_rl_bridge --logs ./halo_run_metrics.jsonl \
  --turn-tokens 512 --n-moe-layers 32 --yaml-out ./recommended_halo_grpo.yaml
```

---

## 3. Ready-to-Execute Plan Once White Circle Accepts Competition Access

Per [`whitecircle/halo` (`competition` branch)](https://github.com/whitecircle/halo/tree/competition):

1. **Setup Private & Public Competition Remotes:**
   ```bash
   curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
   bash setup.sh
   ```
   Wait for the `base_commit` hash written to `competition/submission.yaml` and commit it cleanly on branch `work`.
2. **Recommended Tracks to Target (`ft-hf` / `opt-hf`):**
   - **Post-Training Track (`ft-hf` on `Qwen3` or `opt-hf` async-RL / LoRA consolidation):**
     - Train specialized RLVR/self-distillation LoRA adapters inside Halo (`examples/grpo/...`) using calibrated `isr_geo_band_*`, `skip_update_masked_frac`, `score_centering_top_k`, `rollout_top_p: 1.0`, and `routing_replay: rollout` (exact YAML generated by `halo_async_rl_bridge.py`).
     - Extract per-channel activation RMS in 1 forward pass via `python -m toolkit.extract_activation_rms`, merge via Fisher-Whitened TSV-M zero-latency rank-$r$ (`--target-rank r`), and run Halo `adapter_merge.py`.
     - Benchmark the resulting Halo checkpoint both directly and behind `python -m toolkit.clra_engine --serve` + `python benchmarks/run_local_parity_bench.py --mode openai` on public `LiveCodeBench` / `MATH-500` subsets, logging full JSONL traces (`clra_calibrator.py`) to close the loop between Theorems 4.2–4.6 and real public GPU telemetry!
3. **Final Pre-Cutoff Compliance Checklist (before Dec 10, 11:59 PM CET):**
   - Pin exact `base_commit` (40 hex chars) and single reproducible `run.command` + `finetune.eval_command` (`--report_to=none`, 3 seeds) in `competition/submission.yaml`.
   - Mirror `competition/SUBMISSION.md` (`<= 1 page`) with zero numbers absent from `submission.yaml`.
   - Credit Halo and all external papers under `builds_on` in `submission.yaml`.
   - Publish the writeup on a public Hugging Face Space (or Lovable) and set `final_review: true` in the final pushed commit before cutoff.
