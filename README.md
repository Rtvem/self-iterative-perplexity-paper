# On the Information Geometry of Self-Iterative Language Models

> **Correction, December 31, 2026.** The Qwen4 self-training gains published in earlier versions (for example 100/200 to 172/200) were scored by a grader that rejected correct answers followed by a closing `$`. On the 7,200 stored training rollouts, the effect of answer format is well established: the repaired rule gives 84.4% for the frozen model (48.5% before), then 88.4% and 88.2% after one and two rounds, on different questions. The evaluation texts behind 100/200 to 172/200 were not kept, so the true size of that gap is undetermined; if responses cut at the token cap remain failures, the archived lengths leave a gain of at least 9/200. Details: [log 23](logbook/qwen4-token-replay/23-correction-notation-et-vote.md).

**Perplexity Paradoxes, Spectral Anchor Stability, and Conditions for Verifier-Amplified 32B Parity with Frontier Systems**

*Darwin Research Initiative — Independent Systems & Mathematical Alignment Lab*  
*Revised December 31, 2026 · MSC 2020: `68T05, 62B10, 94A17, 68Q87, 65F55`*

**[Six research articles: PDFs, sources and build instructions](papers/README.md)**

New: [TurnLoRA: A Two-Dimensional Code for Reversible Memory in Frozen Language Models](papers/06-turnlora/main.pdf) · [Python package and local chat](turnlora/README.md) · [CPU evaluations](audit/turnlora/). This independent extension distinguishes known-string reproduction from open conversational recall.

### Five original companion studies

Start with [dynamics](papers/01-dynamics/main.pdf), [verification](papers/02-verification/main.pdf), [adapter merging](papers/03-merging/main.pdf), [asynchronous GRPO](papers/04-stability/main.pdf) or [shortest-correct training](papers/05-star/main.pdf). The [monograph](main.pdf) retains the original six core analyses. Appendices C and D add the verifier minimax and deadline-selection results. These are overlapping research drafts, not independent evaluations or peer-reviewed publications.

[![Compiled Paper (PDF)](https://img.shields.io/badge/Paper-main.pdf%20(6%20Essential%20Theorems)-b31b1b.svg)](main.pdf)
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

- **Monograph (research draft):** [`main.pdf`](main.pdf) (six core theorems plus the new proofs in Appendices C and D)
- **LaTeX sources:** [`main.tex`](main.tex) · [`references.bib`](references.bib) · [Shared proof files and build guide](papers/README.md)
- **White Circle Halo 1.3.0 Integration & Competition Guide:** [`docs/HALO_INTEGRATION_GUIDE.md`](docs/HALO_INTEGRATION_GUIDE.md) · [`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py)
- **Full Readable Edition (Markdown + KaTeX):** [`PAPER_FULL.md`](PAPER_FULL.md)
- **Guide de synthèse en français :** [`README_FR.md`](README_FR.md)
- **Turnkey CLRA-Local Toolkit & Benchmark:** [`toolkit/`](toolkit/) · [`benchmarks/run_local_parity_bench.py`](benchmarks/run_local_parity_bench.py) · [`tests/test_toolkit.py`](tests/test_toolkit.py)
- **Symbolic / Markov / Monte Carlo Verification Suite (Non-LLM):** [`verify_theorems.py`](verify_theorems.py) · [`verified_tables.json`](verified_tables.json) · [`check_latex.py`](check_latex.py)
- **Real-LLM GPU Validation & Gradient RLVR Harnesses:** [`benchmarks/run_qwen4_nvfp4_live_validation.py`](benchmarks/run_qwen4_nvfp4_live_validation.py) (executed live on RTX PRO 6000) · [`benchmarks/train_qwen4_gradient_rlvr.py`](benchmarks/train_qwen4_gradient_rlvr.py) (`AdamW` QLoRA `DOP-GRPO` vs. Vanilla GRPO, CPU smoke-tested locally; awaiting >=32 GB CUDA for live 35B weights) · [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb)

---

## Scope & Epistemic Transparency

- **Mathematical scope:** `verify_theorems.py` checks selected identities and examples from Theorems 4.1–4.6. The new appendices have [separate verification scripts](papers/README.md). These checks do not constitute formal proof or establish transfer to neural training.
- **What is empirically measured on live weights (`Qwen3.5-9B` Darwin-R4/R4.1/R4.2 & `Qwen4-35B-A3B-NVFP4` RTX PRO 6000):**
  - *`Qwen3.5-9B` weight-training ablations (`decontam_hits = 0`):* Fixed-anchor per-token KL guardrails (`0.06170 > 0.060` nats/token triggering early stop at `180/361` with `~296.2` implied trajectory nats at `4800` tokens vs. `0.04459` at `286/286` on-policy and `0.02370` at `252/252` agent), CoT length compression (`5487.5 -> 4568.0` tok, `0.1305` nats DV tax vs. `5110.5` tok, `0.0219` nats on-policy), TSV-M positive scale optima (`s = +0.5/+0.8` peaking at `85.0%` HardCode-20, `20.0%` BFCL-30, `25.0%` SWE-4), and live multi-turn rollouts (`bfcl_eval = 58/240 (24.2%)`, `pydebug_mt = 137/140 (97.9%)`).
  - *`Qwen4-35B-A3B-NVFP4` live RTX PRO 6000 Blackwell validation (`800` completions / `822,900` tokens across `50` AIME 2024 + MATH-500 prompts + `46` token-aligned off-policy trajectories):* Directly validates **Thm 4.2** (Beta–Bernoulli vs. i.i.d. MAE: `0.0122` vs. `0.1625` in-sample `13.4x`, `0.0104` vs. `0.2008` on `K<=4 -> {8,16}` extrapolation `19.3x`, `0.0591` vs. `0.1856` on 5-fold held-out prompt CV `3.14x`, `rho=0.6592`; separate matched-budget `200`-rollout adaptive early-stop `35/50 (70%) -> 41/50 (82%)`), **Thm 4.4** (`4.02%` decode-vs.-prefill spikes up to `7.898` nats, `1.525x` seq-std inflation, Halo `[0.99, 1.01]` masking `76.1%`, saturated Top-$K$ score centering `rho_tail = 1.20–1.26 > 1/3`), **Thm 4.5** (`q_hom = 0.50`, Vanilla GRPO jump `0.22657` vs. `0.226571` theory, `DOP-GRPO = 1.8e-7`), **Thm 4.6** (`mean_logprob` `-3.61 pp` Goodhart drop on $B\in[0,150]$; pooled $\mathbb{E}[R]=r_A$ late at $B=47$), **Paper IV Thm 2** (unfiltered SoS `-11.04%` vs. Bang-per-FLOP filtered **`+46.49%`** token savings), and **Paper III Thm 2** (`0/28` Ville null false accepts). In addition, `darwin_code_evo/` ran live 4-island dynamic multi-LoRA evolutionary training (`16` concurrent `r=4` `q_proj`/`v_proj` adapters incl. Paper I Thm 4.3 `F-TSV-M`, real Linux `unshare -n setpriv` immutable-oracle sandbox): closed-loop Paper I–IV damping cut KL by `-40.5%` (`0.0274 nats/tok`), eliminated Run 1's held-out collapse (`82.81%–87.50%` `SKILL+LoRA`, Gen 3 `85.94%` tied with `85.94%` base with `6/8` vs `5/8` full solves; `93.75%` peak `SKILL`-only `LoRA=0`), and unlocked `31/57` oracle-valid trap tests (`6` kills) + `1` live Panoptic purge while `VilleMDLGate` (`E=0.592 < 20`) did not cross the promotion threshold. Direct FrontierSWE parity and live GPU gradient-trained **Thm 4.5** / multi-layer **Thm 4.3** (`HC-FMerge` $L=64$) remain open empirical targets (a 2-arm PyTorch `AdamW` QLoRA gradient RLVR script is ready in `benchmarks/train_qwen4_gradient_rlvr.py`, verified on CPU smoke-test locally).
- **What is an analytical blueprint:** All `CLRA-32B` frontier-parity projections are exact analytical & Monte Carlo calibrated curves derived from **Theorem 4.2** using current late-2026 frontier baselines across Anthropic (`Claude 5.x`), OpenAI (`GPT-6`), and Google (`Gemini 4`) (`49.1%`, `69.9%`, `74.2%`) solely as a **parameterized frontier calibration reference tuple** ($p_F \in \{0.491, 0.699, 0.742\}$) whose external metrics do not enter any proof of Theorems 4.1–4.6 (every parity law accepts arbitrary public $p_F \in (0,1)$, and latest public leaderboard figures should be verified prior to camera-ready archival), reporting both realistic correlated+nonzero-support rollout predictions ($\rho=0.14, \zeta=0.10$: `84.17%` FrontierCode at $K=16$ with $K_{\mathrm{corr}}^*=3$, `83.54%` FrontierSWE v2 at $K=16$ with $K_{\mathrm{corr}}^*=6$, `87.50%` HLE w/ Tools at $K=16$ with $K_{\mathrm{corr}}^*=5$) and idealized i.i.d. upper bounds ($\zeta=0, \rho=0$: `97.59%`–`99.25%`).

## Monograph Scope & Closed-Loop Architecture

Paper I is structured as a **unified systems-and-theory technical monograph** covering the four sequential coupled stages of `CLRA-32B`:
1. **Perplexity & Goodhart-Bounded Iteration (Theorems 4.1, 4.6):** Governs verified vs. generic perplexity divergence, hack-agnostic Goodhart stopping ($\mathbb{E}_{\pi_\Lambda}[R]=r_A$, holding without intra-class homogeneity on $\mathcal{H}\cup\mathcal{B}_0$), and damped geometric anchoring ($\alpha_{\mathrm{anc}}^*$).
2. **Async Multi-Turn Rollout & Multi-Reward RLVR Substrate (Theorems 4.4–4.5):** Calibrates Halo 1.3.0 asynchronous rollout stability ($\delta^*_{\mathrm{Fr}}(T)$, $M^*$, Top-$K$ score centering, $k_3$ clamping, MoE routing replay), supplying the clean rollout substrate feeding `DOP-GRPO` orthogonal multi-reward updates and Goodhart-controlled weight steps.
3. **Zero-Latency Multi-Skill Consolidation (Theorem 4.3):** Merges domain/MoE adapters into a single rank-$r$ update via K-FAC Fisher whitening, `HC-FMerge`, and exact closed-loop Hilbert-projection layerwise drift cancellation ($8.95\times 10^{12}\times$ tighter than Duhamel at $L=64$).
4. **Correlated Test-Time Verification (Theorem 4.2):** Amplifies consolidated weights behind Fréchet–Hoeffding deterministic+neural verifier cascades and tricritical ($a=1$) Gittins compute allocation.

Each stage factors naturally into a standalone conference-sized track, while the monograph highlights their cross-stage couplings (e.g., async rollout correlation $\rho$ feeding Goodhart pressure and TTC saturation, and multi-skill consolidation updating $p_L$ and $a$ across cycles).

---

## The 6 Essential Theorems (`Theorems 4.1–4.6`)

| Result | Topic | Key Exact Result |
|---|---|---|
| **Theorem 4.1** | *The Perplexity Paradox in Verified Self-Iteration* | Under Boltzmann verified iteration ($\beta > 0$), exact logistic growth $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + t/\beta$ (`0.25 -> 0.999864` at $t=20,\beta=2$) pairs simultaneously with falling verified perplexity ($\mathrm{PPL}_V/\mathrm{PPL}_{V,0} \to A_0 = 0.250034$) and exponential divergence of generic cross-entropy on any $q_V < 1$ (`37.108343x` at $q_V=0.5$; `max_abs_err = 4.956e-13`). |
| **Theorem 4.2** | *Correlated Pass@$K$ Power Laws, Soundness Barrier, Tricritical TTC Phase ($a=1$) & Cascade Immunity* | Beta–Bernoulli latent correlation $\rho$ yields $K^{-a}$ ($a=p(1-\rho)/\rho$), unique Pass@1/Pass@$K$ crossover ($K_{\mathrm{cross}}=10$, $j^*=1.927$ between $a_0=1.6133$ and $a_1=0.62$), sharp **Soundness Barrier** $\eta_{\mathrm{FP}}^{\mathrm{crit}}=(1-\eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}$ (`10.32%` base / `20.59%` Opt I on FrontierSWE v2), homogeneous 2-PRM breakdown above $\rho_{\mathrm{FP}}^{\max}=0.5612$, distribution-free Fréchet–Hoeffding immunity for deterministic+neural cascades (`0.03 < 0.1008`), and exact closed-form stopped compute $\mathbb{E}[\tau(K)]$ with tricritical transition at $a=1$ ($C_\infty=10.3261$ base, $4.2453$ anchor RLVR, $2.6316\times$ steeper stopped Pareto exponent `1.6316`). |
| **Theorem 4.3** | *Riemannian Fisher-Whitened & Heterogeneous-Covariance Consolidation (`HC-FMerge`, MoE, Compression & Closed-Loop Hilbert-Projection Stability)* | Proves `99.4018%` KL leakage on Euclidean $45^\circ$ bi-orthogonal adapters, eliminates functional KL cross-interference via K-FAC whitening (`-1.396e-13`), boosts Cauchy–Schwarz budgeted utility `+50.85%`, achieves zero-latency rank-$r$ compression (`1000.0x` lower outlier KL at $\kappa_X=4000$, `2.68x` dense), characterizes $M$-task interference via PSD operator Laplacian $\mathbf{L}_{\mathbf{S}}$ with Anderson–Duffin parallel sums $S_i:S_{-i}$, proves Sparse MoE harmonic reduction $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, sharp $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$ / $\frac{1}{4}\|W_{\mathrm{lm}}G_Y^{-1/2}\|_2^2$ logit-KL bounds (`0.24444 <= 0.25`), and exact closed-loop Hilbert-projection recursion $B_\ell^{\mathrm{CL}}$ (`83.02x` tighter than Duhamel at $L=6$: `5.886` vs `488.63`, KL `0.219894 < 0.288008 < 0.47643`; `8.953036e12x` tighter at $L=64$: `15.0812` vs `1.350224e14`, $E_{64}(\mathrm{CL})=2.66241$; deadbeat linear $\rho_\ell^{\mathrm{CL}}=2.31\times 10^{-15}$). |
| **Theorem 4.4** | *Asynchronous Multi-Turn RL Stability (Halo 1.3.0)* | Derives **core-truncated Freedman–Bernstein martingale bands** $\delta^*_{\mathrm{Fr}}(T)$ (Freedman, 1975) immune to unbounded rare-token lag spikes (`0.00361` vs `18.50929` global Azuma at $T=1024, |\Delta\ell_{\mathrm{rare}}|=6.0$, `5126.2x` tighter; tightening $\eta_{\max}=0$ synced Azuma from `0.0162` to `0.00512` at $T=128$, alongside uniform Azuma floors `0.01325`/`0.02241`), truncated-normal Mills ($z_\pm$) selection-bias MSE breaker **`M* = 0.3974`** inside Halo's `0.30–0.50` range ($\beta_0=0.35$), Top-$K$ score-centering saturation at $\rho_{\mathrm{tail}}=1/c$, universal clamped-$k_3$ Markov certificate (`0.004621 <= exp(-5) = 0.006738`), and MoE routing-flip ESS decay (`0.2696` without replay). |
| **Theorem 4.5** | *Multi-Reward GRPO Discontinuous Gradient Hijacking, Cross-Ratio Refusal Collapse & `DOP-GRPO`* | Proves standard group-std GRPO exhibits a discontinuous $O(1)$ gradient-hijack jump (`0.46618` at $w=10^{-6}$) as $w_{\mathrm{aux}} \to 0^+$ across homogeneous groups $q_{\mathrm{hom}}$ (`43.05%` i.i.d. / `67.24%` correlated at $p_V=0.10,G=8,\rho=0.30$), proves exact $2\times 2$ cross-ratio invariance $\mathrm{OR}(\pi_\lambda)\equiv 0.857143$ & refusal threshold $\lambda_V^{\mathrm{crit}}(\lambda_S)$ (`0.044541` at $\lambda_S=3$), and eliminates hijacking via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle=\|\tilde{A}_V\|_2^2$). |
| **Theorem 4.6** | *Verifier Phase Transition, Exact Goodhart Peak Law, Hack-Agnostic Stopping & Damped Geometric Anchor* | Unifies the $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$ phase transition and exponential hack takeover ($H_0=10^{-4}\to 0.99157$) with the closed-form Goodhart turnaround $\Lambda^*=8.620842$, information ceiling $A_{\max}=0.965914$ at $D_{\mathrm{KL}}(\pi_{\Lambda^*}\|P_0)=1.862439$ nats, **hack-agnostic** stopping rule $\mathbb{E}_{\pi_\Lambda}[R]=r_A$ (exact for binary verifiers $r_A=1-\eta_{\mathrm{FN}}$, conservative lower bound under intra-class variance), and exact equivalence between damped geometric anchoring $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1-(\beta\Lambda^*)^{-1}$ (`0.768004`) and fixed-anchor KL regularization (`0.019025 <= 0.50`; `acc_opt_k200=0.965914` vs `acc_raw_k50=0.00339`). |

### Excluded Prior, Textbook & Redundant Results (`12` Items)

To keep the main theorem count strictly focused on original results, 12 known, textbook, or redundant items are excluded from `Theorems 4.1–4.6` and documented in Section 2 (`tab:excluded_known`) of `main.tex` and [`PAPER_FULL.md`](PAPER_FULL.md):

| # | Excluded Item | Literature Attribution / Disposition |
|---:|---|---|
| 1 | Finite-Sample Wishart Gaussian Collapse | Shumailov et al. (2024); Bertrand et al. (2024) |
| 2 | Replacement Extinction vs. Real-Anchor Accumulation | Gerstgrasser et al. (2024) |
| 3 | Csiszár I-Projection & Donsker–Varadhan Length Tax | Textbook / Csiszár (1975); live Darwin KL & CoT tax telemetry retained in Sec. 5 |
| 4 | Duplicate Fixed- vs. Damped-Anchor Recurrence | Deduplicated & merged into **Theorem 4.6** |
| 5 | Classical Kimura Fixation / Binomial-Selection Ruin | Classical diffusion / supermartingale bound |
| 6 | Euclidean Polar Task Singular Vector Merging (TSV-M) | Gargiulo et al. (2024); subsumed by **Theorem 4.3**, Darwin `s=+0.5/+0.8` sweep retained in Sec. 5 |
| 7 | i.i.d. Pass@$K$ (`1-(1-p)^K`) & Trivial Zero-Support Ceiling (`1-zeta`) | Brown et al. (2024); Soundness Barrier & correlated laws kept in **Theorem 4.2** |
| 8 | Idealized Step-vs-Outcome Exact-Oracle Horizon Separation | Lightman et al. (2023); `63.1x` numerical context retained in Sec. 6 |
| 9 | CoT Obfuscation Selection under Monitor Penalty | Baker et al. (2025); Lanham et al. (2023); Chen et al. (2025) |
| 10 | Popoviciu Logit Quantization, Top-$p$/Min-$p$ & Entropy–Covariance | Textbook / Nguyen et al. (2025); helper diagnostics retained in `toolkit/clra_calibrator.py` |
| 11 | Clopper–Pearson Soundness Gate & Unbiased ANOVA ICC(1) | Classical statistics; helper diagnostics retained in `toolkit/clra_calibrator.py` |
| 12 | Gittins Multi-Prompt Index & Smith's `r_j/c_j` Cascade Rule | Classical scheduling; Tricritical `a=1` kept in **Theorem 4.2**, helpers in `toolkit/adaptive_ttc_scheduler.py` |

---

## Visual Overview

### Figure 1 — The Perplexity Paradox & Darwin-R4 / R4.1 Empirical Telemetry (Theorem 4.1 & Sec. 5)
![Perplexity Paradox and Darwin-R4/R4.1 Telemetry](figures/fig1_perplexity_paradox_and_darwin.png)

### Figure 2 — Correlated Pass@$K$, Soundness Barrier, 32B Parity & Tricritical TTC Phase $a=1$ (Theorem 4.2)
![Correlated Soundness Barrier and Tricritical TTC Phase](figures/fig2_correlated_soundness_and_tricritical_ttc.png)

### Figure 3 — Fisher-Whitened `HC-FMerge`, Sparse MoE Harmonic Reduction & 64-Layer Closed-Loop Stability (Theorem 4.3)
![Fisher HC-FMerge, MoE Reduction and 64-Layer Closed-Loop Stability](figures/fig3_fisher_hc_fmerge_and_compression.png)

### Figure 4 — Asynchronous Multi-Turn RL Stability Calibrated to Halo 1.3.0 (Theorem 4.4)
![Halo 1.3.0 Asynchronous Multi-Turn RL Stability](figures/fig4_halo_async_rl_stability.png)

### Figure 5 — Multi-Reward `DOP-GRPO` Hijacking, Verifier Phase Transition & Exact Goodhart Peak Law (Theorems 4.5–4.6)
![DOP-GRPO Hijacking, Verifier Phase Transition and Goodhart Peak](figures/fig5_dop_grpo_and_goodhart_peak.png)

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
Eliminates cross-adapter interference via fast $O((d_{\mathrm{out}}+d_{\mathrm{in}}) r^2)$ QR-SVD + Löwdin polar factors, supports **Riemannian Fisher-Whitened merging** (`merge_lora_fisher_tsvm`, **Theorem 4.3**) + closed-form Cauchy–Schwarz KL scales + **zero-latency Fisher-Eckart–Young rank-$r$ compression** (`--target-rank r`, cutting functional KL distortion up to **$1000\times$** under activation outliers vs. naive Euclidean SVD):
```bash
# Standard Euclidean Polar TSV-M:
python -m toolkit.tsvm_lora_merge \
  --adapters ./adapters/code_lora ./adapters/agent_lora \
  --output ./adapters/merged_tsvm_s065 \
  --scale 0.65 --equalize-norm

# Zero-Latency Fisher-Whitened Rank-r Consolidation (Theorem 4.3):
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
Tracks token-level divergence against the **frozen anchor $W_0$** (**Theorem 4.6** & Section 5: Schulman $k_3$ nonnegative estimator + asymmetric `<think>`/`answer` weights + `|D_KL| <= 0.06` early-stop + Donsker–Varadhan CoT length-tax alert). Includes `FixedAnchorKLLoss` as a drop-in PyTorch `nn.Module`:
```python
from toolkit.fixed_anchor_kl import FixedAnchorKLConfig, FixedAnchorKLMonitor, estimate_cot_length_kl_tax

monitor = FixedAnchorKLMonitor(FixedAnchorKLConfig(lam=0.08, max_abs_tok_kl=0.06, w_think=0.35))
tax_nats = estimate_cot_length_kl_tax(mu_policy=4568.0, mu_anchor=5487.5, sigma_anchor=1800.0)
# Inside evaluation/training step: metrics = monitor.step_np(step, pol_logits, w0_logits, targets, think_mask, mean_cot_tokens=...)
```

### 4. Cascaded Local Test-Time Verifier ([`toolkit/cascaded_verifier.py`](toolkit/cascaded_verifier.py))
Pairs a **Tier-1 Deterministic AST + Isolated Subprocess Sandbox** with a **Tier-2 PRM Scorer** (`Qwen2.5-Math-PRM-7B`, `GenPRM-7B`, or `ThinkPRM`) and `OpenAICompatibleGenerator` (`vLLM`/`SGLang`/`Ollama` serving `Qwen3-32B` / `DeepSeek-R1-Distill-Qwen-32B`) for both Best-of-$K$ and $H$-step beam search—plus automatic Soundness Barrier and Fréchet–Hoeffding diagnostics (**Theorem 4.2**):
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
Ingests raw JSONL evaluation logs (`vLLM`, `LiveCodeBench`, `SWE-bench`, `BFCL`) to run Paper I calibration utilities combining **Theorem 4.2** (`Pass@1/Pass@K` crossover diagnosis $K_{\mathrm{cross}}$ and Soundness Barrier thresholds) with classical statistical helpers (unbiased ANOVA intra-class correlation $\hat{\rho}$, $95\%$ Clopper–Pearson GO/NO-GO gate, Popoviciu INT4 quantization KL audit, Top-$p$/Min-$p$ support loss, and Donsker–Varadhan CoT length tax):
```bash
python -m toolkit.clra_calibrator --demo
python -m toolkit.clra_calibrator --rollouts base_eval.jsonl --rlvr-rollouts rlvr_eval.jsonl --target-pf 0.699 --quant-eps 0.020
```

### 6. Optimal Gittins Test-Time Compute Scheduler & Smith's Rule Cascade Optimizer ([`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py))
Combines **Theorem 4.2**'s Tricritical $a=1$ Beta–Bernoulli TTC stopping dynamics with classical Gittins multi-prompt allocation $I_i(k_i) = h_i(k_i)/c_i$ (`2.34x` TTC compute reduction vs. Fixed Best-of-$K$), Smith's $r_j/c_j$ cascade ordering (`5.4x` faster than neural-first verification), and the $c_1/c_2 < p_1$ speculative draft-then-escalate rule:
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
Captures per-channel input activation RMS $\sqrt{\mathbb{E}[x_j^2]}$ in a single forward pass (zero backpropagation) via PyTorch forward pre-hooks on `Linear` LoRA target modules, exporting `act_rms.json` directly into `tsvm_lora_merge --activation-rms-json` (**Theorem 4.3**, plus pure-NumPy streaming `RunningRMSAccumulator` and CPU `--demo`):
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
- **Per-Task Speculative `8B -> 32B` Gate** ($c_1/c_2 < p_1(i)$ Pareto escalation rule),
- **Smith's Rule Short-Circuit Verification Cascade** (`AST_Syntax_Safety -> UnitTests_Subprocess -> Neural_PRM`),
- **Multi-Task Gittins Index Scheduler + Tricritical TTC (`Theorem 4.2`)** + automatic JSONL rollout logging (`clra_calibrator`-ready), and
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
Ingests Halo `sampling/*`, `kl_clamp_frac`, `routing/replay_flip_rate`, `score_centering/*`, and `advantage/net_token_mass` logs (or runs CPU `--demo`) to output exact **Theorem 4.4** stability thresholds and a calibrated Halo YAML block (`isr_geo_band_min/max`, `skip_update_masked_frac`, `score_centering_top_k`, `routing_replay`, `balance_token_mass`):
```bash
python -m toolkit.halo_async_rl_bridge --demo
python -m toolkit.halo_async_rl_bridge --logs ./halo_metrics.jsonl --turn-tokens 512 --yaml-out ./calibrated_halo.yaml
```

### 11. Multi-Skill Anchored RLVR, Backprop QLoRA Trainer & Consolidation Primitives ([`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py) · [`benchmarks/train_qwen4_gradient_rlvr.py`](benchmarks/train_qwen4_gradient_rlvr.py))
Implements `compute_dop_grpo_advantages` and `cross_ratio_refusal_audit` (**Theorem 4.5**), `anderson_duffin_parallel_sum`, `operator_covariance_laplacian`, `hc_fmerge_lora`, `moe_routing_hc_fmerge`, and `closed_loop_sequential_hc_fmerge` (**Theorem 4.3**), plus `goodhart_peak_analysis`, `damped_anchor_schedule`, and `GoodhartPeakMonitor` (**Theorem 4.6**):
```bash
python -m toolkit.multiskill_posttraining --demo

# 2-arm gradient-backprop QLoRA RLVR ablation (CPU smoke-test locally; live on RTX PRO 6000 96 GB):
python benchmarks/train_qwen4_gradient_rlvr.py --mode smoke-cpu
# python benchmarks/train_qwen4_gradient_rlvr.py --mode live --model Qwen/Qwen4-35B-A3B --load-in-4bit
```

---

## Reproducing Paper Proofs & PDF

```bash
# 1. Verify all 6 essential theorems (4.1-4.6) symbolically & numerically and regenerate 5 figures/ + verified_tables.json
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
  month   = {December},
  note    = {Independent Systems \& Mathematical Alignment Lab}
}
```
