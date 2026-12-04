# On the Information Geometry of Self-Iterative Language Models

**Perplexity Paradoxes, Spectral Anchor Stability, and Conditions for Verifier-Amplified 32B Parity with Frontier Systems**

*Darwin Research Initiative — Independent Systems & Mathematical Alignment Lab*  
*November 29, 2026 · MSC 2020: `68T05, 62B10, 94A17, 68Q87, 65F55`*

[![Compiled Paper (PDF)](https://img.shields.io/badge/Paper-main.pdf%20(15%20Theorems%20%2B%203%20Props)-b31b1b.svg)](main.pdf)
[![Full Markdown](https://img.shields.io/badge/Reader-PAPER__FULL.md-0366d6.svg)](PAPER_FULL.md)
[![Guide Français](https://img.shields.io/badge/Guide-README__FR.md-2ea44f.svg)](README_FR.md)
[![Toolkit](https://img.shields.io/badge/Toolkit-CLRA--Local%20Stack%20(9%20Modules)-6f42c1.svg)](toolkit/)
[![Halo 1.3.0 Bridge](https://img.shields.io/badge/Halo%201.3.0-Async--GRPO%20Theory-111111.svg)](docs/HALO_INTEGRATION_GUIDE.md)
[![Paper II](https://img.shields.io/badge/Paper%20II-Wake--Sleep%20Bifurcation%20Laws-0e7490.svg)](sleep_self_improvement/README.md)
[![Paper III](https://img.shields.io/badge/Paper%20III-CONVERSE--CL%20Conversational%20Learning-b45309.svg)](conversational_continual_learning/README.md)
[![Paper IV](https://img.shields.io/badge/Paper%20IV-COSTAR--SI%20Compute--Optimal%20Laws-1d4ed8.svg)](compute_optimal_self_iteration/README.md)

> **Companion Breakthrough — Paper II ([`sleep_self_improvement/`](sleep_self_improvement/)):** Standalone COLT/ICML-grade monograph ([PDF](sleep_self_improvement/paper/main.pdf), verified code, 26 unit tests, 5 vector figures, & PyTorch Transformer/LoRA-MoE Colab notebook) proving the **Two-Regime Bifurcation Laws (Lambert-$W$ systematic wall vs. Youden-$J$ finite-sample threshold & Wake interference deadline)** left open by Google Research's *Language Models Need Sleep* (`arXiv:2606.03979`) and *Nested Learning* (`arXiv:2512.24695`).
>
> **New Companion Monograph — Paper III ([`conversational_continual_learning/`](conversational_continual_learning/)):** Standalone continual-dialogue monograph ([PDF](conversational_continual_learning/paper/main.pdf), 4 proved Theorems + Proposition 5, 34 unit tests, 5 vector figures, pure-NumPy Bilinear-LoRA `CONVERSE-CL` benchmark, & PyTorch/PEFT Colab GPU notebook) breaking the **Conversational Plasticity–Truth Wall** (echo-chamber bifurcation, anytime-valid Ville MDL truth gating, Fork-Gated CSD against clairvoyance collapse, and Markov topic-burst Fisher consolidation).
>
> **New Companion Monograph — Paper IV ([`compute_optimal_self_iteration/`](compute_optimal_self_iteration/)):** Standalone compute-and-coverage monograph ([PDF](compute_optimal_self_iteration/paper/main.pdf), 4 proved Theorems + Proposition 5, 42 unit tests, 5 vector figures, 48-task pure-NumPy `COSTAR-SI` LoRA benchmark saving `78.5%` lifecycle compute vs. a `10x` static model, & PyTorch/PEFT Colab GPU notebook) resolving the **Self-Iterative Compute–Coverage Singularity** (finite-group `pass@K` extinction & mixture-anchor immunity, zero-bias Stop-on-Signal natural log-odds gradients & Bang-per-FLOP potential $\Phi(p)$, noisy compositional bridge shrinkage, and two-phase lifecycle optimal stopping).

---

## Quick Links

- **Publication-Ready Paper (PDF):** [`main.pdf`](main.pdf) (`15` Proved Theorems · `3` Propositions · `9` Vector Figures · `51` Citations)
- **LaTeX Source & Verified Bibliography (`51` entries):** [`main.tex`](main.tex) · [`references.bib`](references.bib)
- **White Circle Halo 1.3.0 Integration & Competition Guide:** [`docs/HALO_INTEGRATION_GUIDE.md`](docs/HALO_INTEGRATION_GUIDE.md) · [`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py)
- **Full Readable Edition (Markdown + KaTeX):** [`PAPER_FULL.md`](PAPER_FULL.md)
- **Guide de synthèse en français :** [`README_FR.md`](README_FR.md)
- **Turnkey CLRA-Local Toolkit & Benchmark:** [`toolkit/`](toolkit/) · [`benchmarks/run_local_parity_bench.py`](benchmarks/run_local_parity_bench.py) · [`tests/test_toolkit.py`](tests/test_toolkit.py)
- **Symbolic / Markov / Monte Carlo Verification Suite (Non-LLM):** [`verify_theorems.py`](verify_theorems.py) · [`verified_tables.json`](verified_tables.json) · [`check_latex.py`](check_latex.py)
- **Real-LLM GPU Validation Harness (Theorems 4.11–4.18, unexecuted offline):** [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb)

---

## Scope & Epistemic Transparency

- **What is strictly proved & machine-verified (`verify_theorems.py`, Non-LLM):** All **18 formal results** (`15` core Theorems + `3` Propositions, `4.1–4.18`) with closed-form derivations, symbolic SymPy identities, exact Markov linear-system solves `(I - Q)h = r`, 32-point Gauss–Legendre checks, SLSQP vs. Cauchy–Schwarz optimality, PSD operator-Laplacian checks, and large-$N$ Monte Carlo cross-checks.
- **What is empirically measured on live weights:** Weight-training ablations, per-token KL early-stop boundaries (`0.06170` vs. `0.04459` nats/token, corresponding to `~296.2` implied trajectory nats at `4800` CoT tokens), CoT length compression (`5487.5 -> 4568`), TSV-M positive scale optima (`s = +0.5/+0.8` peaking at `85.0%` HardCode-20), and live multi-turn BFCL/PyDebug trajectories on **`Qwen3.5-9B`** (campaigns *Darwin-R4 / R4.1 / R4.2*) directly validate **Theorems 4.3–4.8**. **Theorem 4.9, Proposition 4.10, and Theorems 4.11–4.18** are proved and verified via symbolic/synthetic simulations rather than live transformer runs; [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb) provides a turnkey GPU validation harness (unexecuted offline).
- **What is an analytical blueprint:** All `CLRA-32B` vs. **Claude Fable 5.2** numbers are analytical calibration curves derived from Theorems 4.4, 4.8, 4.9, and 4.11–4.18, reporting both realistic correlated+nonzero-support predictions ($\rho=0.14, \zeta=0.10$, e.g., `83.54%` at `K=16` on FrontierSWE v2) and idealized i.i.d. upper bounds ($\zeta=0, \rho=0$, `97.59%`) alongside `whitecircle/halo` 1.3.0 async-GRPO training semantics.

---

## The 15 Proved Theorems & 3 Foundational Propositions

| Result | Topic | Key Exact Result |
|---|---|---|
| **Proposition 4.1** | Finite-Sample Gaussian Collapse | Exact closed-form $\mathbb{E}[D_{\mathrm{KL}}(P^* \| \hat{P}_t)]$ under unbiased resampling; geometric divergence at Wishart factor $\gamma_W^t = ((n-1)/(n-d-2))^t$. |
| **Proposition 4.2** | Discrete Replacement vs. Accumulation | Pure replacement collapses Gini–Simpson diversity at $(1-1/n)^t D_2^*$; real-anchor accumulation enforces uniform floor $(1-1/n_0)^2 D_2^*$ for all $t \ge 0$. |
| **Theorem 4.3** | The Perplexity Paradox | Logistic accuracy growth paired with falling verified perplexity ($\mathrm{PPL}_V \to A_0 \mathrm{PPL}_{V,0}$) and exponential divergence of generic cross-entropy. |
| **Theorem 4.4** | KL Speed Limit & Donsker–Varadhan Tax | Pythagorean KL optimality (Csiszár); hitting Fable 5.2 ($p_F=0.699$) at $K=1$ from $p_0=0.22$ requires a **trajectory** minimum $B_{\mathrm{traj}}^{\min} \ge 0.5215$ traj. nats ($\approx 0.00011$ nats/tok over $\bar{T}\approx 4{,}800$ tokens), while CoT compression pays a $0.1305$ traj. nat tax ($69.90\% \to 65.64\%$ at $0.5215$; $50.92\% \to 45.94\%$ at $0.20$) and practical SFT/RLVR fails to hit $K=1$ parity because $>99.8\%$ of Darwin's `~288–296.2` traj. nats dissipates into conditional nuisance drift. |
| **Theorem 4.5** | Noisy Verifiers, Hacks & Fixed-Anchor KL | Phase transition at $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$, exponential hack takeover when $q_H > 1-\eta_{\mathrm{FN}}$, and uniform ceiling $D_{\mathrm{KL},\mathrm{traj}}(P_t\|P_0) < 1/\lambda_{\mathrm{traj}}$ ($\lambda_{\mathrm{tok}}=\bar{T}\lambda_{\mathrm{traj}}$) via frozen anchor $P_0$ with affine contraction $\rho_{\mathrm{contr}}$ (reparametrized for Goodhart safety in Theorem 4.18(c)). |
| **Theorem 4.6** | Finite-Rollout Stochastic Survival | Non-asymptotic Binomial-selection supermartingale bound $P_{\mathrm{ext}} \le (w^{-n A_0}-w^{-n})/(1-w^{-n})$ extending Kimura's diffusion limit; $n_{\min}$ diverges as $(1-\eta_{\mathrm{FP}}-\eta_{\mathrm{FN}})^{-1}$ near the phase boundary. |
| **Theorem 4.7** | Spectral TSV-M & Optimal Scale $s^*$ | Löwdin polar orthogonalization eliminates cross-interference ($17.05 \to 1.41\times 10^{-13}$), equalizes domain spectral energy ($50/50$), and predicts interior quadratic-KL optimal merge scale $s^* \in (0,1)$. |
| **Theorem 4.8** | 32B Parity, Soundness Barrier & Horizon | Exact $P_{\mathrm{solve}}(K)$, sharp Soundness Barrier $\eta_{\mathrm{FP}}^{\mathrm{crit}}$, **$63.1\times$ exact-step-oracle upper bound** ($\eta_{\mathrm{FP}}=\eta_{\mathrm{FN}}=0$ per step) at $H=20$, zero-support ceiling $1-\zeta(P_L)$, and FrontierSWE v2 $K=16$ parity under correlated+nonzero-support rollout (`83.54%` at $\rho=0.14, \zeta=0.10$) vs. idealized i.i.d. upper bound (`97.59%`). |
| **Theorem 4.9** | Correlated Pass@$K$ & Correlated Cascades | Exchangeable de Finetti Beta–Bernoulli latent-difficulty correlation ($\rho \equiv \rho_{\mathrm{ICC}}$) derives emergent $K^{-a}$ power laws, exact unique Pass@1/Pass@$K$ inversion crossover ($K_{\mathrm{cross}}=10$) for narrow RLVR, and distribution-free Fréchet–Hoeffding immunity for deterministic+neural cascades. |
| **Proposition 4.10** | CoT Obfuscation Selection | Direct CoT-monitor penalties ($-\gamma M$) amplify obfuscated vs. visible hacks by $\exp(\gamma/\lambda)$ (slightly raising single-step $P_\gamma^*(\mathcal{A})$ via partition shrinkage, while leaving multi-round / $q_H > 1-\eta_{\mathrm{FN}}$ takeover unmitigated when coupled with Theorem 4.5(b)). |
| **Theorem 4.11** | Practical Softmax Quantization & Entropy--Covariance | Exact Popoviciu quantization **trajectory** KL bound ($T\epsilon_q^2/2 \implies 0.2048$ traj. nats, or `0.0002` nats/tok, for calibrated INT4 at $T=1024$—reflecting active-support/top-$k$ INT4 error alongside worst-case $\ell_\infty$ over $\mathcal{V}$), compounded Top-$p$ support loss ($86.49\%$ at $T=1000, \varepsilon_{\mathcal{A}}=0.002$) motivating `Min-p`, and exact token entropy--covariance integral linking `DAPO`/`Clip-Cov` & Fixed-Anchor KL to $\rho$. |
| **Theorem 4.12** | Finite-Sample ANOVA $\hat{\rho}$ & GO/NO-GO Certificates | Exact unbiased U-statistic / ANOVA correlation estimator eliminating the $(1-\rho)/K$ small-$K$ upward bias ($0.5594 \to 0.1189$ at $K=2$), plus exact $(1-\alpha_{\mathrm{sig}})$ ($95\%$) Clopper--Pearson Soundness Barrier GO/NO-GO gate ($N_0^{\mathrm{zero}}=38$--$57$ audited invalid traces). |
| **Theorem 4.13** | Tricritical TTC Phase ($a=1$), Gittins Scheduler & Smith's Rule | Exact closed-form $\mathbb{E}[\tau(K)]$, tricritical transition at $\rho_{\mathrm{crit}}=p/(1+p)$ ($C_\infty=4.25$–$10.33$ for $a>1$; $2.6316\times$ Pareto speedup for $a_1=0.62$), globally optimal Gittins index $I_i(k)=h_i(k)/c_i$ (**$2.34\times$** TTC compute savings on $M=1{,}200$ tasks), Smith's $r_j/c_j$ cascade order (**$5.4\times$**), & speculative $c_1/c_2 < p_1$. |
| **Theorem 4.14** | Riemannian Fisher-Whitened TSV-M & Rank Compression | Proves condition-number breakdown $\frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ (`99.40%` KL leak on Euclidean $45^\circ$ bi-orthogonal adapters), exact second-order KL additivity via K-FAC whitening, closed-form Cauchy--Schwarz branch scales under utility weights $u_m$ and budget $B_{\mathrm{KL}}$ ($+50.85\%$ utility gain), & **zero-latency** Fisher-Eckart--Young rank-$r$ compression (**$1000\times$** lower KL on outlier-aligned updates at $\kappa_X=4000$, **$2.68\times$** on dense isotropic merges). |
| **Theorem 4.15** | Asynchronous Multi-Turn RL Stability (Halo 1.3.0) | Derives Azuma--Hoeffding minimum safe geometric IS bands $\delta^*(T)$ at false-masking level $\alpha_{\mathrm{mask}}=0.05$ under pointwise prefix-conditional logit bounds $\epsilon_{\mathrm{tot}} := \epsilon_{\mathrm{num}} + \epsilon_{\mathrm{lag}}$ (`0.01325` at $T=128,\epsilon_{\mathrm{tot}}=0.05$, rising to `0.02241` with async policy lag $\epsilon_{\mathrm{lag}}=0.03,\epsilon_{\mathrm{tot}}=0.08$) & negative `logratio_mean` floors, truncated-normal ($z_\pm$) selection-bias MSE optimum solving $\mathrm{Bias}^2+\mathrm{Var}=\beta_0^2$ ($\beta_0=0.35$) to yield exact continuous breaker **`M* = 0.3974`** (grounded inside Halo's `0.30--0.50` range), Top-$K$ score-centering ($\alpha_{\mathrm{sc}}$) saturation at $\rho_{\mathrm{tail}} = 1/c$, clamped-$k_3$ Markov certificate (`<= exp(-5) = 0.006738`), and MoE routing-flip ESS decay (`0.2696` without `routing_replay`). |
| **Theorem 4.16** | Multi-Reward GRPO Hijack, Cross-Ratio Refusal & `DOP-GRPO` | Proves standard group-std GRPO suffers a discontinuous $O(1)$ gradient-hijack jump as $w_{\mathrm{aux}} \to 0^+$ ($q_{\mathrm{hom}} = 67.24\%$ at $p_V=0.10, G=8, \rho=0.30$), establishes exact cross-ratio invariance $\mathrm{OR}(\pi_\lambda) \equiv \mathrm{OR}(P_0)$ & refusal threshold $\lambda_V^{\mathrm{crit}}(\lambda_S)$, and eliminates hijacking via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$). |
| **Theorem 4.17** | Heterogeneous Fisher Merge (`HC-FMerge`), MoE & Closed-Loop Drift | Derives exact rank-$r$ `HC-FMerge`, $M$-task PSD operator Laplacian $\mathbf{L}_{\mathbf{S}}$ with Anderson--Duffin parallel-sum blocks $S_i:S_{-i}$, Sparse MoE harmonic interference reduction $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, sharp $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$ discrete Duhamel KL bound, and sequential closed-loop residual drift cancellation (`0.2199` vs `0.2880` open-loop vs `0.4764` naive KL across 6 $\tanh$ layers). |
| **Theorem 4.18** | Exact Goodhart Peak Law & Damped Geometric Anchor | Under intra-class reward homogeneity ($R(y)\equiv r_S$ on $\mathcal{A},\mathcal{H},\mathcal{B}_0$), proves unimodal Goodhart peak $\Lambda^*$ and closed-form ceiling $A_{\max} = \frac{p_0}{p_0 + e^{H_2(\theta)} h_0^\theta q_0^{1-\theta}}$ (`0.9659`), **hack-agnostic** stopping condition $\mathbb{E}_{\pi_\Lambda}[R]=r_A$ (exact for binary verifiers $r_A=1-\eta_{\mathrm{FN}}$, or a safe conservative lower bound $\Lambda_{\mathrm{stop}} < \Lambda^*$ under continuous intra-class variance) where $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0)=\log(A_{\max}/p_0)$ (`1.8624` nats), and monotone non-collapsing convergence via damped geometric anchor mixing $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1 - (\beta \Lambda^*)^{-1}$ (`0.7680` — a Goodhart-safe reparametrization of Theorem 4.5(c)'s affine contraction $\rho_{\mathrm{contr}}$). |

---

## Visual Overview

### Multi-Skill Anchored RLVR: DOP-GRPO, HC-FMerge & Goodhart Peak Law (Theorems 4.16–4.18)
![Multi-Skill Anchored RLVR: DOP-GRPO Hijacking, MoE HC-FMerge, and Goodhart Peak Law](figures/fig9_multiskill_posttraining_theorems.png)

### Async Multi-Turn RL Stability: Halo 1.3.0 Geo-Bands, Breaker $M^*$, & Top-$K$ Centering (Theorem 4.15)
![Halo 1.3.0 Asynchronous Multi-Turn RL Stability: Geometric IS Band, Breaker M*, and Score Centering](figures/fig8_halo_async_rl_theory.png)

### Breakthrough Optimization Laws: Gittins TTC & Fisher-Whitened TSV-M (Theorems 4.13 & 4.14)
![Tricritical TTC Phase Transition, Multi-Task Gittins Allocation, and Fisher-Eckart-Young Compression](figures/fig7_gittins_ttc_and_fisher_tsvm.png)

### Practical Quantization Bounds & Finite-Sample Calibration (Theorems 4.11 & 4.12)
![Practical Deployment Theory: Quantization KL, Unbiased ANOVA Rho, and Sample Complexity](figures/fig6_practical_calibration_and_quantization.png)

### Deep Information-Stochastic Laws (Theorems 4.4, 4.6, 4.9)
![KL Speed Limit, Finite-Rollout Extinction, and Pass@K Crossover](figures/fig5_kl_duality_extinction_and_crossover.png)

### Model Collapse vs.\ The Perplexity Paradox (Propositions 4.1–4.2 & Theorem 4.3)
![Model Collapse and the Perplexity Paradox](figures/fig1_collapse_and_perplexity_paradox.png)

### Local 32B vs.\ Claude Fable 5.2 Parity & Horizon Separation (Theorem 4.8)
![Local 32B Parity vs Claude Fable 5.2](figures/fig4_32b_vs_fable52_equivalence.png)

---

## Plug-and-Play Engineering Toolkit (`toolkit/`)

Everything you need to apply these theorems immediately to LoRA fine-tuning, PEFT merging, and local test-time compute—with zero GPU required to run the demos/tests and clean PyTorch/HF `.safetensors` compatibility:

### 1. One-Command Quickstart (Runs All 9 Modules & Engine End-to-End)
```bash
pip install -r requirements.txt
python toolkit/quickstart_demo.py
python -m unittest discover -s tests -v
```

### 2. Norm-Equalized & Fisher-Whitened TSV-M with Zero-Latency Rank-$r$ Compression ([`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py))
Eliminates cross-adapter interference via fast $O((d_{\mathrm{out}}+d_{\mathrm{in}}) r^2)$ QR-SVD + Löwdin polar factors, supports **Riemannian Fisher-Whitened merging** (`merge_lora_fisher_tsvm`) + closed-form Cauchy–Schwarz KL scales + **zero-latency Fisher-Eckart–Young rank-$r$ compression** (`--target-rank r`, cutting functional KL distortion up to **$1000\times$** under activation outliers vs. naive Euclidean SVD):
```bash
# Standard Euclidean Polar TSV-M:
python -m toolkit.tsvm_lora_merge \
  --adapters ./adapters/code_lora ./adapters/agent_lora \
  --output ./adapters/merged_tsvm_s065 \
  --scale 0.65 --equalize-norm

# Zero-Latency Fisher-Whitened Rank-r Consolidation (Theorem 4.14):
python -m toolkit.tsvm_lora_merge \
  --adapters ./adapters/code_lora ./adapters/agent_lora \
  --output ./adapters/merged_ftsvm_r16 \
  --activation-rms-json ./act_rms.json --target-rank 16 --kl-budget 0.06 --gains 2.4 1.2
```
Or in Python:
```python
from toolkit.tsvm_lora_merge import merge_lora_fisher_tsvm, merge_peft_adapters

Bm, Am, frep = merge_lora_fisher_tsvm(
    [(B1, A1), (B2, A2)],
    activation_rms=act_rms,
    branch_gains=[2.4, 1.2],
    kl_budget=0.06,
    target_rank=r,  # zero extra inference latency vs single adapter!
)
```

### 3. Fixed-Anchor KL Guardrail & CoT Length-Tax Monitor ([`toolkit/fixed_anchor_kl.py`](toolkit/fixed_anchor_kl.py))
Tracks token-level divergence against the **frozen anchor $W_0$** (Schulman $k_3$ nonnegative estimator + asymmetric `<think>`/`answer` weights + `|D_KL| <= 0.06` early-stop + Donsker–Varadhan CoT length-tax alert). Includes `FixedAnchorKLLoss` as a drop-in PyTorch `nn.Module`:
```python
from toolkit.fixed_anchor_kl import FixedAnchorKLConfig, FixedAnchorKLMonitor, estimate_cot_length_kl_tax

monitor = FixedAnchorKLMonitor(FixedAnchorKLConfig(lam=0.08, max_abs_tok_kl=0.06, w_think=0.35))
tax_nats = estimate_cot_length_kl_tax(mu_policy=4568.0, mu_anchor=5487.5, sigma_anchor=1800.0)
# Inside evaluation/training step: metrics = monitor.step_np(step, pol_logits, w0_logits, targets, think_mask, mean_cot_tokens=...)
```

### 4. Cascaded Local Test-Time Verifier ([`toolkit/cascaded_verifier.py`](toolkit/cascaded_verifier.py))
Pairs a **Tier-1 Deterministic AST + Isolated Subprocess Sandbox** with a **Tier-2 PRM Scorer** (`Qwen2.5-Math-PRM-7B`, `GenPRM-7B`, or `ThinkPRM`) and `OpenAICompatibleGenerator` (`vLLM`/`SGLang`/`Ollama` serving `Qwen3-32B` / `DeepSeek-R1-Distill-Qwen-32B`) for both Best-of-$K$ and $H$-step beam search—plus automatic Soundness Barrier and Fréchet–Hoeffding diagnostics:
```python
from toolkit.cascaded_verifier import (
    CascadedTestTimeEngine, DeterministicCodeSandbox, NeuralPRMVerifier, OpenAICompatibleGenerator
)

gen = OpenAICompatibleGenerator("http://localhost:8000/v1", model="Qwen3-32B")
engine = CascadedTestTimeEngine(DeterministicCodeSandbox(timeout_s=2.0), NeuralPRMVerifier())
candidates = gen(prompt, k=8)
result = engine.solve_best_of_k(prompt, candidates, unit_test_harness="assert solve([1,2]) == 3")
```

### 5. Pre-Flight Rollout Audit & 95% Clopper–Pearson GO/NO-GO Calibrator ([`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py))
Ingests raw JSONL evaluation logs (`vLLM`, `LiveCodeBench`, `SWE-bench`, `BFCL`) to estimate unbiased ANOVA intra-class correlation $\hat{\rho}$, diagnose Pass@1/Pass@$K$ crossover ($K_{\mathrm{cross}}$) with `DAPO`/`Clip-Cov` advice, audit INT4 quantization KL & Top-$p$ support loss, and run the $95\%$ Clopper–Pearson Soundness Barrier GO/NO-GO gate:
```bash
python -m toolkit.clra_calibrator --demo
python -m toolkit.clra_calibrator --rollouts base_eval.jsonl --rlvr-rollouts rlvr_eval.jsonl --target-pf 0.699 --quant-eps 0.020
```

### 6. Optimal Gittins Test-Time Compute Scheduler & Smith's Rule Cascade Optimizer ([`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py))
Implements the globally optimal multi-prompt Gittins allocation index $I_i(k_i) = h_i(k_i)/c_i$ (`2.34x` TTC compute reduction vs. Fixed Best-of-$K$), Smith's $r_j/c_j$ cascade ordering (`5.4x` faster than neural-first verification), and the $c_1/c_2 < p_1$ speculative draft-then-escalate check:
```bash
python -m toolkit.adaptive_ttc_scheduler --demo
```
```python
from toolkit.adaptive_ttc_scheduler import GittinsTTCScheduler, TaskPrior, optimal_cascade_order

priors = [
    TaskPrior.from_p_rho("task_fast", p=0.65, rho=0.22, zeta=0.05, cost=0.5),
    TaskPrior.from_p_rho("task_hard", p=0.20, rho=0.45, zeta=0.40, cost=2.5),
]
sched = GittinsTTCScheduler(priors)
summary = sched.run_batch(my_vllm_eval_fn, total_budget=100.0)
cascade = optimal_cascade_order(verifier_stages)
```

### 7. Diagonal K-FAC Activation RMS Collector ([`toolkit/extract_activation_rms.py`](toolkit/extract_activation_rms.py))
Captures per-channel input activation RMS $\sqrt{\mathbb{E}[x_j^2]}$ in a single forward pass (zero backpropagation) via PyTorch forward pre-hooks on `Linear` LoRA target modules, exporting `act_rms.json` directly into `tsvm_lora_merge --activation-rms-json` (plus pure-NumPy streaming `RunningRMSAccumulator` and CPU `--demo`):
```bash
# 1. CPU end-to-end demo (streams heavy-tailed kappa_X ~ 4805 -> zero-latency Fisher TSV-M rank-r merge):
python -m toolkit.extract_activation_rms --demo

# 2. Extract from any Hugging Face model on ~64 calibration prompts (1 forward pass):
python -m toolkit.extract_activation_rms \
  --model Qwen/Qwen3-32B --prompts ./calib_prompts.jsonl --output ./act_rms.json
```

### 8. Turnkey CLRA-Local Engine, AST/BM25 Virtualizer & OpenAI Proxy ([`toolkit/clra_engine.py`](toolkit/clra_engine.py))
Connects [`OpenAICompatibleGenerator`](toolkit/cascaded_verifier.py) (`Ollama`, `vLLM`, `SGLang`) with:
- **AST + BM25 Repository Virtualizer** (`ASTRepoVirtualizer`, Section 6.4, strictly bounded at $\le 16\mathrm{k}$ tokens),
- **Per-Task Speculative `8B -> 32B` Gate** ($c_1/c_2 < p_1(i)$, Theorem 4.13c),
- **Smith's Rule Short-Circuit Verification Cascade** (`AST_Syntax_Safety -> UnitTests_Subprocess -> Neural_PRM`),
- **Multi-Task Gittins Index Scheduler** + automatic JSONL rollout logging (`clra_calibrator`-ready), and
- **Local OpenAI-compatible HTTP proxy** (`/v1/chat/completions`, `/v1/models`, `/health`):
```bash
# Self-contained CPU end-to-end demo (AST repo slicer + 8B->32B + Smith + Gittins + JSONL):
python -m toolkit.clra_engine --demo

# Serve any IDE / coding agent over OpenAI API backed by Ollama/vLLM/SGLang + repo indexing:
python -m toolkit.clra_engine --serve --port 8080 \
  --upstream http://localhost:11434/v1 --model qwen3:32b --draft-model qwen3:8b \
  --repo-dir . --log-jsonl ./rollouts.jsonl
```

### 9. Reproducible 1-Command Parity Benchmark ([`benchmarks/run_local_parity_bench.py`](benchmarks/run_local_parity_bench.py))
Compares **Fixed Best-of-$K$**, **Naive Early-Stop**, and **CLRA-Local** at strictly matched compute budget inside the real `DeterministicCodeSandbox` subprocess verifier:
```bash
# 1. Reproducible CPU sandbox simulation (`24` stratified Python tasks, matched budget `240.0`):
python benchmarks/run_local_parity_bench.py --mode mock --md-out bench_report.md --json-out bench_report.json

# 2. Live local LLM endpoint parity run (Ollama / vLLM / SGLang):
python benchmarks/run_local_parity_bench.py --mode openai \
  --base-url http://localhost:11434/v1 --model qwen3:32b --draft-model qwen3:8b
```

Verified CPU sandbox simulation (`--mode mock`, 24 stratified Python tasks with real subprocess verification at matched compute budget `240.0`, `seed=2026` — not a live GPU inference run):

| Strategy | Solved | Accuracy | Total Cost | Cost / Solved | Rollouts | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed Best-of-2 (Main only) | `12/24` | `50.0%` | `240.0` | `20.00` | `48` | `10.81s` |
| Naive Early-Stop (Main only) | `13/24` | `54.2%` | `238.0` | `18.31` | `43` | `10.52s` |
| **CLRA-Local (Gittins + Smith + `8B->32B`)** | **`17/24`** | **`70.8%`** | **`237.0`** | **`13.94`** | `54` | `12.42s` |

*(Observed mock-suite audit: `n_fp=0/37`, baseline ANOVA `rho_unbiased=0.3808`; `32/32` unit tests pass cleanly on CPU via `python -m unittest discover -s tests -v`.)*

### 10. Halo 1.3.0 Async-GRPO Stability Bridge ([`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py) · [Integration Guide](docs/HALO_INTEGRATION_GUIDE.md))
Ingests Halo `sampling/*`, `kl_clamp_frac`, `routing/replay_flip_rate`, `score_centering/*`, and `advantage/net_token_mass` logs (or runs CPU `--demo`) to output exact Theorem 4.15 stability thresholds and a calibrated Halo YAML block (`isr_geo_band_min/max`, `skip_update_masked_frac`, `score_centering_top_k`, `routing_replay`, `balance_token_mass`):
```bash
python -m toolkit.halo_async_rl_bridge --demo
python -m toolkit.halo_async_rl_bridge --logs ./halo_metrics.jsonl --turn-tokens 512 --yaml-out ./calibrated_halo.yaml
```

### 11. Multi-Skill Anchored RLVR & Consolidation Primitives ([`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py))
Implements `compute_dop_grpo_advantages` (Theorem 4.16a/c), `cross_ratio_refusal_audit` (Theorem 4.16b), `anderson_duffin_parallel_sum`, `operator_covariance_laplacian`, `hc_fmerge_lora`, `moe_routing_hc_fmerge`, and `closed_loop_sequential_hc_fmerge` (Theorem 4.17), plus `goodhart_peak_analysis`, `damped_anchor_schedule`, and `GoodhartPeakMonitor` (Theorem 4.18):
```bash
python -m toolkit.multiskill_posttraining --demo
```

---

## Reproducing Paper Proofs & PDF

```bash
# 1. Verify all 18 formal results (15 theorems + 3 propositions) symbolically & numerically and regenerate figures/ + verified_tables.json
python -u verify_theorems.py

# 2. Check LaTeX/BibTeX structural integrity
python -u check_latex.py

# 3. Compile main.tex -> main.pdf
tectonic main.tex
```

---

## Citation

```bibtex
@article{darwin2026informationgeometry,
  title   = {On the Information Geometry of Self-Iterative Language Models: Perplexity Paradoxes, Spectral Anchor Stability, and Conditions for Verifier-Amplified 32B Parity with Frontier Systems},
  author  = {{Darwin Research Initiative}},
  year    = {2026},
  month   = {November},
  note    = {Independent Systems \& Mathematical Alignment Lab}
}
```
