# On the Information Geometry of Self-Iterative Language Models: Perplexity Paradoxes, Spectral Anchor Stability, and Conditions for Verifier-Amplified 32B Parity with Frontier Systems

**Darwin Research Initiative** — *Independent Systems & Mathematical Alignment Lab*  
**Date:** December 4, 2026  
**MSC 2020:** 68T05, 62B10, 94A17, 68Q87, 65F55  
**LaTeX Source (Princeton / JMLR Publication-Ready):** [`main.tex`](main.tex) · [`references.bib`](references.bib)

---

## Abstract

Self-iterative training of large language models (LLMs) exhibits a striking mathematical dichotomy. Under unverified self-consumption—where synthetic samples repeatedly replace human ground-truth corpora—iterated estimation induces variance contraction, tail extinction, breakages in neural scaling laws, and monotonic divergence of test perplexity. Yet under verified self-improvement, constitutional revision, and outcome- or process-driven reinforcement learning, models steadily improve reasoning accuracy while *also* exhibiting steep rises in unconstrained perplexity on open-ended linguistic distributions. This paper unifies these phenomena within an information-geometric framework and derives constructive architectural guarantees enabling compact local models ($32\mathrm{B}$ parameters) to match frontier systems such as Claude Fable 5.2 on verifiable reasoning, coding, and software-engineering tasks.

After explicitly separating 12 prior-literature, textbook, and redundant results into Section 2, we establish **six genuinely original essential theorems** (**Theorems 4.1–4.6**, `0` Propositions in [`main.tex`](main.tex)), each backed by complete self-contained proofs, programmatic symbolic/linear-algebraic/Monte Carlo verification in [`verify_theorems.py`](verify_theorems.py) / [`verified_tables.json`](verified_tables.json), and runnable implementations in [`toolkit/`](toolkit/):

1. **Theorem 4.1 (*The Perplexity Paradox in Verified Self-Iteration*):** Exact logistic growth of verified accuracy (`0.25 -> 0.999864` at $t=20,\beta=2$) accompanied simultaneously by monotonic contraction of verifier-conditioned perplexity ($\mathrm{PPL}_V/\mathrm{PPL}_{V,0} \to A_0 = 0.250034$) and exponential divergence of generic cross-entropy on any evaluation distribution with $q_V < 1$ (`37.108343x` at $q_V=0.5$; `max_abs_err = 4.956e-13`).
2. **Theorem 4.2 (*Correlated Pass@$K$ Power Laws, Soundness Barrier, Tricritical TTC Phase ($a=1$), and Distribution-Free Cascade Immunity*):** Exchangeable de Finetti Beta–Bernoulli latent-difficulty correlation ($\rho$) derives emergent $K^{-a}$ power laws ($a=p(1-\rho)/\rho$), proves a unique Pass@1/Pass@$K$ crossover ($K_{\mathrm{cross}}=10, j^*=1.927$ between $a_0=1.6133$ and $a_1=0.62$), establishes the sharp finite-sample **Soundness Barrier** $\eta_{\mathrm{FP}}^{\mathrm{crit}} = (1-\eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}$ (`10.32%` base / `20.59%` Opt I on FrontierSWE v2), proves homogeneous 2-PRM breakdown above $\rho_{\mathrm{FP}}^{\max} = 0.5612$, guarantees distribution-free Fréchet–Hoeffding cascade immunity for deterministic+neural verification (`0.03 < 0.1008`), and derives exact closed-form stopped compute $\mathbb{E}[\tau(K)]$ (`max_closed_form_err = 1.48e-13`) with a tricritical transition at $a=1$ ($C_\infty=10.3261$ base, $4.2453$ anchor RLVR, $2.6316\times$ steeper stopped Pareto exponent `1.6316`).
3. **Theorem 4.3 (*Riemannian Fisher-Whitened & Heterogeneous-Covariance Multi-Task Consolidation: `HC-FMerge`, MoE Harmonic Reduction, Zero-Latency Compression & Closed-Loop Drift*):** Proves exact $\frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ (`99.4018%`) KL leakage on Euclidean $45^\circ$ bi-orthogonal adapters, eliminates functional KL cross-interference via K-FAC whitening (`-1.396e-13`), boosts Cauchy–Schwarz budgeted utility (`+50.85%`), achieves zero-latency rank-$r$ compression via Fisher-Eckart–Young (`1000.0x` lower outlier KL at $\kappa_X=4000$, `2.68x` dense), characterizes $M$-task interference via the PSD operator Laplacian $\mathbf{L}_{\mathbf{S}}$ with Anderson–Duffin parallel-sum diagonals $S_i:S_{-i}$, proves Sparse MoE harmonic interference reduction $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, establishes the sharp $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$ discrete Duhamel KL bound (`0.24444 <= 0.25`), and cancels nonlinear residual drift across 6 $\tanh$ layers (`0.219894 < 0.288007 < 0.47643` KL) inside [`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py) and [`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py).
4. **Theorem 4.4 (*Asynchronous Multi-Turn RL Stability Calibrated to Halo 1.3.0*):** Derives Azuma–Hoeffding minimum non-collapsing geometric IS bands $\delta^*(T)$ at false-masking level $\alpha_{\mathrm{mask}}=0.05$ under pointwise prefix-conditional logit bounds $\epsilon_{\mathrm{tot}} := \epsilon_{\mathrm{num}} + \epsilon_{\mathrm{lag}}$ (`0.01325` synced at $T=128,\epsilon_{\mathrm{tot}}=0.05$; `0.02241` async at $\epsilon_{\mathrm{lag}}=0.03,\epsilon_{\mathrm{tot}}=0.08$) and negative `logratio_mean` floors, solves the truncated-normal Mills ($z_\pm$) selection-bias MSE law $\mathrm{Bias}^2+\mathrm{Var}=\beta_0^2$ ($\beta_0=0.35$) to yield exact continuous breaker **`M* = 0.3974`** inside Halo's `0.30–0.50` range, proves Top-$K$ score-centering saturation at $\rho_{\mathrm{tail}} = 1/c$, derives the universal clamped-$k_3$ Markov certificate (`0.004621 <= exp(-5) = 0.006738`), and quantifies MoE routing-flip ESS decay (`0.2696` without `routing_replay`) in [`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py).
5. **Theorem 4.5 (*Multi-Reward GRPO Discontinuous Gradient Hijacking, Cross-Ratio Refusal Collapse & `DOP-GRPO`*):** Proves standard group-std GRPO exhibits a discontinuous $O(1)$ auxiliary gradient jump (`0.46618` at $w_{\mathrm{aux}}=10^{-6}$) as $w_{\mathrm{aux}} \to 0^+$ across homogeneous group fraction $q_{\mathrm{hom}}$ (`43.05%` i.i.d. / `67.24%` correlated at $p_V=0.10, G=8, \rho=0.30$), establishes the invariant $2\times 2$ cross-ratio $\mathrm{OR}(\pi_\lambda)\equiv 0.857143$ and refusal threshold $\lambda_V^{\mathrm{crit}}(\lambda_S)$ (`0.044541` at $\lambda_S=3$), and eliminates hijacking via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$).
6. **Theorem 4.6 (*Verifier Phase Transition, Exact Goodhart Peak Law, Hack-Agnostic Early Stopping & Damped Geometric Anchor*):** Unifies the sharp phase transition at $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$ and exponential hack takeover ($H_0=10^{-4} \to 0.99157$) with the closed-form Goodhart turnaround $\Lambda^*=8.620842$ and ceiling $A_{\max}=\frac{p_0}{p_0 + e^{H_2(\theta)} h_0^\theta q_0^{1-\theta}} = 0.965914$ at $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0)=\log(A_{\max}/p_0) = 1.862439$ nats, establishes the **hack-agnostic** stopping condition $\mathbb{E}_{\pi_\Lambda}[R]=r_A$ (exact for calibrated binary verifiers $r_A=1-\eta_{\mathrm{FN}}$, or a strictly conservative lower bound under intra-class variance $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$), and proves exact algebraic equivalence between fixed-anchor KL regularization (`0.019025 <= 0.50`) and damped geometric anchor mixing $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1-(\beta\Lambda^*)^{-1} = 0.768004$ (`acc_opt_k200 = 0.965914` vs. `acc_raw_k50 = 0.00339`), implemented in [`toolkit/fixed_anchor_kl.py`](toolkit/fixed_anchor_kl.py) and [`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py).

*(Epistemic transparency: Audited `Qwen3.5-9B` Darwin-R4/R4.1/R4.2 weight-training ablations directly test key mechanisms of Theorem 4.1, Theorem 4.3's positive scale sweet spot, Theorem 4.6's fixed-anchor KL guard, and empirical CoT length compression; all 6 theorems are mathematically proved and synthetically verified via `verify_theorems.py` (Non-LLM), with an unexecuted GPU validation harness in [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb); `CLRA-32B` benchmarks are analytical & Monte Carlo predictions calibrated to Claude Fable 5.2 specs, reporting both realistic correlated+nonzero-support rates and idealized i.i.d. upper bounds.)*

---

## 1. Introduction

Frontier AI capability has entered a regime driven by *self-iteration*: models generate candidate solutions, rationales, constitutional critiques, and agentic repository patches that update subsequent weights or inference search trees (Bai et al., 2022; Zelikman et al., 2022; Singh et al., 2023; OpenAI, 2024; DeepSeek-AI, 2025; Zhao et al., 2025). Yet this paradigm confronts two apparent paradoxes:
- **Collapse vs. Divergence:** Unverified recursive replacement triggers *model collapse*—stripping tail support and diverging perplexity (Shumailov et al., 2024; Dohmatob et al., 2024a, 2024b)—whereas verified self-iteration improves solve rates while *still* driving open-domain reference perplexity upward.
- **Scale vs. Local Parity:** Frontier models such as **Claude Fable 5.2** (November 9, 2026: **69.9%** FrontierSWE v2, **49.1%** FrontierCode 2.0, **74.2%** HLE with tools, **65** Intelligence Index, `1M`-token context, `128k` output, `\$8/\$40` per million tokens) outstrip raw single-pass `32B` weights.

Can a compact local $32\mathrm{B}$ workstation model avoid collapse, control perplexity, and rigorously close this verifiable capability gap? Below we establish the six essential mathematical laws governing self-iterative training, multi-skill consolidation, asynchronous RL stability, and correlated test-time scaling, and translate them into four deployable local $32\mathrm{B}$ blueprints.

---

## 2. Prior Literature & Excluded Classical / Redundant Results (`12` Items)

To ensure our main theorem count (`Theorems 4.1–4.6`) reflects strictly original contributions, 12 prior-literature, textbook, or redundant items are explicitly excluded from the theorem count (`tab:excluded_known` in `main.tex`), while preserving empirical telemetry and toolkit helpers where relevant:

| # | Excluded Result | Literature Attribution / Disposition |
|---:|---|---|
| 1 | Finite-Sample Wishart Gaussian Collapse under Replacement ($\gamma_W = \frac{n-1}{n-d-2}$) | Shumailov et al. (2024); Bertrand et al. (2024); Dohmatob et al. (2024a, 2024b) |
| 2 | Discrete Replacement Extinction vs. Real-Anchor Accumulation | Gerstgrasser et al. (2024) |
| 3 | Textbook Csiszár I-Projection & Donsker–Varadhan Length Tax | Csiszár (1975); live Darwin KL (`296.2` traj. nats) & CoT tax (`0.1305` nats) retained in Sec. 5 |
| 4 | Duplicate Fixed-Anchor vs. Damped-Anchor Recurrence | Deduplicated & unified algebraically inside **Theorem 4.6** |
| 5 | Classical Kimura Diffusion Fixation / Binomial-Selection Ruin | Classical stochastic population genetics / supermartingale bound |
| 6 | Published Euclidean Polar TSV-M & Optimal Scale $s^*$ | Gargiulo et al. (2024); subsumed by Riemannian K-FAC **Theorem 4.3**, Darwin `s=+0.5/+0.8` sweep retained in Sec. 5 |
| 7 | i.i.d. Pass@$K$ (`1-(1-p)^K`) & Trivial Zero-Support Ceiling (`1-\zeta`) | Brown et al. (2024); Snell et al. (2024); Soundness Barrier & correlated laws kept in **Theorem 4.2** |
| 8 | Idealized Step-vs-Outcome Exact-Oracle Horizon Separation | Lightman et al. (2023); `63.1x` numerical context retained in Sec. 6 |
| 9 | CoT Obfuscation Selection under Monitor Penalty ($\exp(\gamma/\lambda)$) | Baker et al. (2025); Lanham et al. (2023); Chen et al. (2025) |
| 10 | Popoviciu Logit Quantization, Top-$p$/Min-$p$ & Entropy–Covariance | Textbook Popoviciu/Pinsker; Nguyen et al. (2025); helper diagnostics retained in [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py) |
| 11 | Classical 95% Clopper–Pearson Gate & Unbiased ANOVA ICC(1) | Classical statistics; helper diagnostics retained in [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py) |
| 12 | Classical Gittins Multi-Prompt Index & Smith's `r_j/c_j` Cascade Rule | Classical bandit/scheduling theory; Tricritical `a=1` kept in **Theorem 4.2**, helpers in [`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py) |

---

## 3. Formal Setting

Let $V : \mathcal{X} \times \mathcal{Y} \to \{0,1\}$ denote an exact oracle partitioning trajectories $\mathcal{Y} = \mathcal{A}(x) \sqcup \mathcal{B}(x)$ with task accuracy $A(P\mid x) := P(\mathcal{A}(x)\mid x)$. For reference distribution $Q(\cdot \mid x)$:

$$H(Q, P \mid x) = -\sum_{y \in \mathcal{Y}} Q(y \mid x)\log P(y \mid x) = H(Q \mid x) + D_{\mathrm{KL}}(Q(\cdot \mid x) \,\|\, P(\cdot \mid x)),$$

$$\mathrm{PPL}(Q; P) = \exp\!\Big(\mathbb{E}_{x \sim \mu}[H(Q, P \mid x)]\Big), \qquad \mathrm{PPL}_V(P) := \mathrm{PPL}(P^*_V; P),$$

where $P^*_V(y\mid x) = \frac{P^*(y\mid x)\mathbf{1}\{V(x,y)=1\}}{A(P^*\mid x)}$ is the verifier-conditioned ground-truth distribution. An imperfect binary verifier $\widehat{V}(x,y)\in\{0,1\}$ has false-negative rate $\eta_{\mathrm{FN}} = \mathbb{P}(\widehat{V}=0 \mid y\in\mathcal{A})$ and false-positive rate $\eta_{\mathrm{FP}} = \mathbb{P}(\widehat{V}=1 \mid y\in\mathcal{B}_0)$, plus hackable subset $\mathcal{H}(x)\subset\mathcal{B}(x)$ passing $\widehat{V}=1$ with rate $q_H$.

---

## 4. The 6 Essential Theorems (`Theorems 4.1–4.6`)

### Theorem 4.1 — The Perplexity Paradox in Verified Self-Iteration

Fix $x$, noiseless verifier $V\in\{0,1\}$, and initial accuracy $A_0 \in (0,1)$. Under Boltzmann verified self-iteration $P_t(y\mid x) \propto P_{t-1}(y\mid x)\exp(V(x,y)/\beta)$ ($\beta > 0$):
1. **Exact Logistic Accuracy:** $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + t/\beta$ (for $A_0=0.25, \beta=2.0, t=20$: $A_{20} = 0.999864$).
2. **Exact Cross-Entropy Shift:** For any evaluation distribution $Q(\cdot\mid x)$ with verified mass $q_V = Q(\mathcal{A}(x)\mid x)$,

$$\Delta H_t(Q) = H(Q, P_t \mid x) - H(Q, P_0 \mid x) = \log\!\left(1 - A_0 + A_0 e^{t/\beta}\right) - \frac{t}{\beta}q_V.$$

3. **Dual Perplexity Regime:** On verified traces ($q_V = 1$), $\Delta H_t \downarrow \log A_0 < 0$ so $\mathrm{PPL}_V(P_t)/\mathrm{PPL}_V(P_0) \to A_0$ decreases strictly (`0.250034` at $t=20$). On any generic reference distribution with $q_V < 1$, $\mathrm{PPL}(P^*; P_t) / \mathrm{PPL}(P^*; P_0) \sim A_0 \exp\!\big(\frac{t(1-q_V)}{\beta}\big) \to +\infty$ exponentially (`37.108343x` at $t=20$ for $q_V=0.5$; `max_abs_err = 4.956e-13`).

**Proof Sketch.** Multiplying $P_0(y\mid x)$ by $e^{t V(x,y)/\beta}$ leaves relative weights inside $\mathcal{A}(x)$ and $\mathcal{B}(x)$ invariant while scaling $\mathcal{A}(x)$ by $e^{t/\beta}$. The partition function is $Z_t(x) = (1-A_0) + A_0 e^{t/\beta}$, giving $\mathrm{logit}(A_t) = \log\frac{A_0 e^{t/\beta}}{1-A_0} = \mathrm{logit}(A_0)+t/\beta$ and $-\log(P_t/P_0) = \log Z_t - \frac{t}{\beta}V(x,y)$; taking $\mathbb{E}_{Q}$ yields $\Delta H_t(Q)$ directly.

![Perplexity Paradox and Darwin-R4/R4.1 Telemetry](figures/fig1_perplexity_paradox_and_darwin.png)

---

### Theorem 4.2 — Correlated Pass@$K$ Power Laws, Soundness Barrier, Tricritical TTC Phase ($a=1$), and Distribution-Free Cascade Immunity

Let local $32\mathrm{B}$ model $P_L$ compete against frontier target $p_F$ under verifier $(\eta_{\mathrm{FP}}, \eta_{\mathrm{FN}})$ ($\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}} < 1$), and model correlated prompt rollouts via an exchangeable de Finetti Beta–Bernoulli latent success rate $\theta \sim \mathrm{Beta}(a,b)$ with $a = p(1-\rho)/\rho$, $b = (1-p)(1-\rho)/\rho$ ($\rho \equiv \rho_{\mathrm{ICC}} \in (0,1)$):
- **(a) Sharp Soundness Barrier:** Under independent sampling with first-accepted selection ($\widehat{V}=1$, fallback $y_1$), $P_{\mathrm{solve}}(K; p_L, \eta_{\mathrm{FP}}, \eta_{\mathrm{FN}}) = (1-(1-s)^K)\frac{a_{\mathrm{ch}}}{s} + (1-s)^K\frac{p_L\eta_{\mathrm{FN}}}{1-s}$ ($a_{\mathrm{ch}}=p_L(1-\eta_{\mathrm{FN}}),\, b_{\mathrm{ch}}=(1-p_L)\eta_{\mathrm{FP}},\, s=a_{\mathrm{ch}}+b_{\mathrm{ch}}$). Parity $\sup_{K\ge 1} P_{\mathrm{solve}}(K) > p_F$ holds **if and only if**

$$\eta_{\mathrm{FP}} < \eta_{\mathrm{FP}}^{\mathrm{crit}}(p_L, p_F, \eta_{\mathrm{FN}}) := (1 - \eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}.$$

- **(b) Correlated Pass@$K$ Power Law & Unique Crossover:** Conditional survival obeys $u_K := \mathbb{P}(\text{first } K \text{ fail}) = \frac{B(a, b+K)}{B(a,b)} \sim \frac{\Gamma(a+b)}{\Gamma(b)} K^{-a}$ (`asy_ratio = 0.99763` at $K=4096$). Whenever RLVR raises Pass@1 ($p_1 > p_0$) by concentrating correlation ($\rho_1 > \rho_0$ such that $a_1 < a_0$), the failure ratio $u_K^{(1)}/u_K^{(0)}$ is log-unimodal with unique turn $j^* = \frac{a_1 b_0 - a_0 b_1}{a_0 - a_1}$ (`1.927`), creating a **strictly unique crossover** $K_{\mathrm{cross}}$ (`10` between Base $a_0=1.6133$ and Sharpened RLVR $a_1=0.62$, while Fixed-Anchor RLVR with $a_2=2.2114$ dominates across all $K$: `0.9994` vs `0.9933` vs `0.9556` at $K=128$).
- **(c) Homogeneous PRM Breakdown vs. Fréchet–Hoeffding Cascade Immunity:** For two homogeneous neural PRMs with marginal false-positive rates $\eta_{\mathrm{FP},1}=\eta_{\mathrm{FP},2}=0.15$ and correlation $\rho_{\mathrm{FP}}$, conjunction breaks the FrontierSWE v2 Soundness Barrier whenever $\rho_{\mathrm{FP}} > \rho_{\mathrm{FP}}^{\max} = 0.5612$ (independent $\eta_{\mathrm{FN}}$; `0.6115` at $\rho_{\mathrm{FN}}=0.5$). Conversely, a heterogeneous cascade pairing a deterministic sandbox ($\eta_{\mathrm{FP},1}=0.03, \eta_{\mathrm{FN},1}=0.05$) with a neural PRM ($\eta_{\mathrm{FP},2}=0.15, \eta_{\mathrm{FN},2}=0.12$) satisfies the distribution-free Fréchet–Hoeffding upper bound $\eta_{\mathrm{FP}}^{\mathrm{cas}} \le \min(\eta_{\mathrm{FP},1}, \eta_{\mathrm{FP},2}) = 0.03 < 0.1008 = \eta_{\mathrm{FP}}^{\mathrm{crit}}(1-\eta_{\mathrm{FN},1}-\eta_{\mathrm{FN},2})$ regardless of error correlation.
- **(d) Tricritical TTC Phase Transition ($a=1$):** Under stop-on-first-success up to cap $K$ with zero-support deficit $\zeta$, expected rollouts $\mathbb{E}[\tau(K)] = K\zeta + (1-\zeta)\sum_{k=0}^{K-1} u_k$ admit the exact closed form (`max_closed_form_err = 1.48e-13`):

$$\sum_{k=0}^{K-1} u_k = \begin{cases} \dfrac{(a+b+K-1)u_K - (a+b-1)}{1-a}, & a \neq 1,\\[6pt] b\big(\psi(b+K) - \psi(b)\big), & a = 1, \end{cases}$$

separating finite asymptotic TTC cost $C_\infty = \frac{a+b-1}{a-1}$ for $a > 1 \iff \rho < \frac{p}{1+p}$ (`10.3261` Base 32B, `4.2453` Anchor RLVR), logarithmic growth $b\log K$ at the tricritical boundary $a=1$, and power-law divergence $K^{1-a}$ for $a < 1$ (where early stopping steepens the failure-vs-compute Pareto exponent from $a$ to $\frac{a}{1-a}$: `0.62 -> 1.6316`, a **`2.6316x`** gain).

**Proof Sketch.** Part (a) computes the exact geometric-first-acceptance probability and sets the $K\to\infty$ limit $\frac{a_{\mathrm{ch}}}{s} > p_F$. Part (b) expands $u_K = \prod_{j=0}^{K-1}\frac{b+j}{a+b+j}$, applies Stirling/Gamma asymptotics, and verifies monotonicity of $\frac{b_1+j}{a_1+b_1+j} / \frac{b_0+j}{a_0+b_0+j}$ around $j^*$. Part (c) applies Fréchet–Hoeffding bounds $P(A\cap B) \le \min(P(A),P(B))$ and $P(A\cup B)\le P(A)+P(B)$. Part (d) telescopes $(a+b+k)u_{k+1} - (a+b+k-1)u_k = (1-a)u_k$ directly (and $u_k = \frac{b}{b+k}$ at $a=1$).

![Correlated Soundness Barrier and Tricritical TTC Phase](figures/fig2_correlated_soundness_and_tricritical_ttc.png)

---

### Theorem 4.3 — Riemannian Fisher-Whitened & Heterogeneous-Covariance Multi-Task Consolidation (`HC-FMerge`, MoE Harmonic Reduction, Zero-Latency Compression & Closed-Loop Drift)

Consider task LoRA updates $\Delta W_m$ ($m=1,\dots,M$) on linear layer $y = W x$ with positive-definite output Fisher metric $G_Y \succ 0$ and input/task covariances $\Sigma_X \succ 0$ (or heterogeneous $S_m := \omega_m \Sigma_{X,m} \succ 0$):
- **(a) Riemannian Fisher-Whitened TSV-M & Breakdown of Euclidean Bi-Orthogonality:** Computing polar (Löwdin) factors in whitened space $\widehat{\Delta W}_m := G_Y^{1/2}\Delta W_m \Sigma_X^{1/2}$ restores exact functional KL orthogonality (`cross = -1.396e-13`, Pythagorean error `4.55e-13`). Conversely, under anisotropic spectra $\Sigma_X=\mathrm{diag}(\kappa_X,1), G_Y=\mathrm{diag}(\kappa_Y,1)$, canonical $45^\circ$-rotated Euclidean bi-orthogonal adapters ($\Delta W_1^\top \Delta W_2 = \Delta W_1 \Delta W_2^\top = 0$) suffer functional KL cross-correlation $\rho_{\mathrm{KL}} = \frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ (`99.4018%` at $\kappa_X=1000, \kappa_Y=500$).
- **(b) KL-Optimal Branch Scales & Zero-Latency Fisher-Eckart–Young Rank-$r$ Compression:** Under fixed second-order KL budget $B_{\mathrm{KL}}$, Cauchy–Schwarz budgeted scales raise multi-task utility `+50.85%` (`1.4879` vs `0.9863`). Compressing merged adapters back to deployment rank $r$ via top-$r$ SVD of $\widehat{\Delta W}_{\mathrm{F\text{-}TSV}}$ adds **zero inference latency** vs. a single adapter and uniquely minimizes second-order KL distortion (`1000.0x` lower outlier KL at $\kappa_X=4000$; `2.68x` lower on dense isotropic merges at $\kappa_X=10^4$).
- **(c) `HC-FMerge`, PSD Operator Laplacian & Anderson–Duffin Parallel Sums:** Minimizing $\sum_{m=1}^M \mathrm{tr}(G_Y(\Delta W - \Delta W_m) S_m (\Delta W - \Delta W_m)^\top)$ yields exact optimal merged matrix $\Delta W^* = (\sum_m \Delta W_m S_m)(\sum_m S_m)^{-1}$ (and rank-$r$ Fisher-Eckart–Young projection) with irreducible interference $\mathcal{L}_{\mathrm{irred}} = \mathrm{tr}(G_Y \mathbf{\Delta W}\mathbf{L}_{\mathbf{S}}\mathbf{\Delta W}^\top)$ governed by the PSD Schur-complement operator Laplacian $\mathbf{L}_{\mathbf{S}} \succeq 0$ whose diagonal blocks equal Anderson–Duffin parallel sums $S_i : S_{-i} = (S_i^{-1} + (S_{\mathrm{tot}}-S_i)^{-1})^{-1}$ (`op_laplacian_err = 0.0`, `m2_anderson_duffin_err = 7.11e-15`).
- **(d) Sparse MoE Harmonic Routing Overlap & Closed-Loop Duhamel Drift Cancellation:** When two tasks activate MoE expert $e$ with routing marginals $\pi_{1,e}, \pi_{2,e}$, expert-wise `HC-FMerge` shrinks total interference relative to naive averaging by the exact harmonic overlap ratio $H(\pi_1,\pi_2) := 2\sum_e \frac{\pi_{1,e}\pi_{2,e}}{\pi_{1,e}+\pi_{2,e}} \le \mathrm{BC}(\pi_1,\pi_2) = \sum_e \sqrt{\pi_{1,e}\pi_{2,e}} \le 1$ (`max_moe_ratio_err = 4.44e-16`). Across an $L$-layer residual network with LM head $W_{\mathrm{lm}}$, softmax token KL obeys the sharp quadratic Fisher spectral bound $D_{\mathrm{KL}}(P_{\mathrm{merged}}\|P_m) \le \frac{1}{4}\|W_{\mathrm{lm}}\|_2^2 \|e_{L,m}\|_{L^2}^2$ (`max_softmax_kl_ratio = 0.24444 <= 0.25`) alongside the discrete Duhamel state-error bound, and sequential closed-loop `HC-FMerge` evaluated on drifted post-merge hidden covariates cancels downstream nonlinear drift across 6 $\tanh$ residual blocks (`0.219894` closed-loop KL vs. `0.288007` open-loop vs. `0.47643` naive averaging; final state error $e_L$: `3.16779 < 3.64678 < 4.85314`).

**Proof Sketch.** Part (a) uses the cyclic trace inner product $\langle A, B\rangle_{\mathcal{F}} = \mathrm{tr}(A^\top G_Y B \Sigma_X) = \langle G_Y^{1/2}A\Sigma_X^{1/2}, G_Y^{1/2}B\Sigma_X^{1/2}\rangle_{\mathrm{F}}$. Part (b) applies Cauchy–Schwarz and Eckart–Young–Mirsky in whitened Frobenius norm. Part (c) completes the weighted matrix square in $\mathcal{L}_{\mathrm{MT}}(\Delta W)$ and reduces the Schur complement of $S_{\mathrm{tot}} = \sum_m S_m$ to Anderson–Duffin parallel sums. Part (d) applies AM–GM per expert ($\frac{2ab}{a+b}\le\sqrt{ab}$), integrates $D_{\mathrm{KL}}(P_z\|P_{z'}) = \int_0^1 s\,\psi''(s)\,ds$ via the uniform categorical covariance spectral norm bound $\lambda_{\max}(\mathrm{diag}(p)-pp^\top) \le \frac{1}{2}$ ($\int_0^1 \frac{s}{2}\,ds = \frac{1}{4}$), and propagates discrete Duhamel perturbations layer by layer.

![Fisher HC-FMerge, MoE Reduction and Rank-r Compression](figures/fig3_fisher_hc_fmerge_and_compression.png)

---

### Theorem 4.4 — Asynchronous Multi-Turn RL Stability (Halo 1.3.0)

Let $\mu$ (rollout behavior policy) and $\pi$ (learner policy) over turns of length $T$ satisfy prefix-conditional logit mismatch $\|\ell_\pi(\cdot\mid h_t) - \ell_\mu(\cdot\mid h_t)\|_\infty \le \epsilon_{\mathrm{tot}} := \epsilon_{\mathrm{num}} + \epsilon_{\mathrm{lag}}$:
- **(a) Safe Geometric IS Band & Negative `logratio_mean` Floor:** The expected per-token log-ratio obeys $\mathbb{E}_\mu[\bar{r}_T] = -\frac{1}{T}\sum_{t=1}^T D_{\mathrm{KL}}(\mu_t \| \pi_t) \ge -\frac{1}{2}\epsilon_{\mathrm{tot}}^2$, and Azuma–Hoeffding guarantees false-masking probability $\mathbb{P}(|\bar{r}_T| > \delta^*(T)) \le \alpha_{\mathrm{mask}}$ at

$$\delta^*(T) = \frac{1}{2}\epsilon_{\mathrm{tot}}^2 + \epsilon_{\mathrm{tot}}\sqrt{\frac{2\log(2/\alpha_{\mathrm{mask}})}{T}}$$

yielding $\delta^*(128)=0.01325$ synced ($\epsilon_{\mathrm{tot}}=0.05$, empirical exceed `0.0`, mean `-0.000324`) and $\delta^*(128)=0.02241$ async ($\epsilon_{\mathrm{tot}}=0.08$, empirical exceed `0.0`, mean `-0.000525`), explaining why tight `[0.99, 1.01]` bands collapse.
- **(b) Truncated-Normal Mills ($z_\pm$) Selection-Bias Breaker `M*`:** When masking discards trajectories outside $\bar{r}_T \in [-\delta_b, \delta_b]$ under correlation $\gamma_b$ with advantage $A$, the surviving fraction $S = 1-M = \Phi(a_+) - \Phi(a_-)$ induces exact Mills selection bias $\mathrm{Bias}_{\mathrm{surv}} = \gamma_b \frac{\phi(a_-)-\phi(a_+)}{S}$ (`mc = 0.50799`, `exact = 0.51027`) and Rényi-2 ESS contraction (`mc = 0.6695`, `exact = 0.67032`). Balancing $\mathrm{MSE}_{\mathrm{step}}(M^*) = \mathrm{Bias}^2 + \mathrm{Var}/S = \beta_0^2$ against hold-sync error $\beta_0=0.35$ yields the exact continuous optimal circuit breaker **`M* = 0.3974`** ($\mu_D^*=0.021058$), analytically grounding Halo's `0.30–0.50` range.
- **(c) Top-$K$ Score-Centering Saturation:** Retaining Top-$K$ head probabilities $\sum_{y\in\mathcal{T}_K}\pi(y) = M_p$, $\sum_{y\in\mathcal{T}_K}\mu(y) = M_q$ satisfies exact gradient residual identity (`id_err = 7.11e-16`, `plain_tis_drift = 0.01529`, `zero_tail_drift = 3.23e-16`) with sharp saturation transition at tail ratio $\rho_{\mathrm{tail}} := \frac{1-M_q}{1-M_p} = \frac{1}{c}$ (`1/3` for `clip_max=3.0`).
- **(d) Clamped-$k_3$ Markov Certificate & MoE Routing-Flip ESS:** Under `KL_LOGRATIO_CLAMP = 5.0`, Markov's inequality bounds clamp rate $\mathbb{P}(r_t \ge 5) \le e^{-5} = 0.006738$ (`observed max = 0.004621`), while un-replayed MoE expert routing flips ($p_{\mathrm{flip}}=0.05, L=32, T=512$) contract importance-sampling ESS to `0.2696`.

**Proof Sketch.** Part (a) uses the martingale difference $Z_t = \log\frac{\pi_t(y_t)}{\mu_t(y_t)} + D_{\mathrm{KL}}(\mu_t\|\pi_t)$ bounded via $\ell_\infty$ logit stability $|Z_t| \le 2\epsilon_{\mathrm{tot}}$ and applies Azuma–Hoeffding. Part (b) integrates $A \mid \bar{r}_T \in [-\delta_b,\delta_b]$ for bivariate normal $(\bar{r}_T, A)$. Part (c) decomposes $\sum_y \pi(y)\nabla\log\pi(y) = 0$ over $\mathcal{T}_K$ vs. tail. Part (d) applies Markov to $e^{\log(\pi/\mu)} = \pi/\mu$ ($\mathbb{E}_\mu[\pi/\mu]=1$) and computes the multinomial/geometric ESS across $L$ layers.

![Halo 1.3.0 Asynchronous Multi-Turn RL Stability](figures/fig4_halo_async_rl_stability.png)

---

### Theorem 4.5 — Multi-Reward GRPO Discontinuous Gradient Hijacking, Cross-Ratio Refusal Collapse, and `DOP-GRPO`

Consider GRPO over groups of size $G$ combining primary binary verifier reward $V \in \{0,1\}$ and auxiliary reward $S$ via $R = V + w_{\mathrm{aux}} S$:
- **(a) Discontinuous $O(1)$ Gradient Hijacking:** On homogeneous-verifier groups ($V_1=\dots=V_G$, occurring with probability $q_{\mathrm{hom}} = p_V^G + (1-p_V)^G$ i.i.d. or Beta–Bernoulli $\frac{B(a+G,b)+B(a,b+G)}{B(a,b)}$: `43.05%` i.i.d. and `67.24%` at $\rho=0.30, p_V=0.10, G=8$), standard group normalization $\frac{R_i - \bar{R}}{\mathrm{std}(R)}$ cancels $w_{\mathrm{aux}}$ identically whenever $w_{\mathrm{aux}} > 0$, producing an exact $O(1)$ discontinuous jump as $w_{\mathrm{aux}} \to 0^+$ (`emp_jump = 0.46618` vs `theory = 0.46618` at $p_V=0.08$, `q_hom = 0.51322`).
- **(b) Exact $2\times 2$ Cross-Ratio Refusal Collapse:** Under Boltzmann tilting $\pi_\lambda(y) \propto P_0(y)\exp((\lambda_V V + \lambda_S S)/\beta)$ on binary $(V,S)\in\{0,1\}^2$, the odds cross-ratio $\mathrm{OR}(\pi_\lambda) := \frac{\pi_{11}\pi_{00}}{\pi_{10}\pi_{01}} \equiv \mathrm{OR}(P_0)$ is strictly invariant (`0.857143`, `max_err = 6.66e-16`), and the Jacobian $\partial \mathbb{E}_{\pi_\lambda}[R]/\partial\lambda = \frac{1}{\beta}\mathrm{Cov}_{\pi_\lambda}(R)$ (`max_err = 7.69e-11`) forces correctness regression below base whenever $\lambda_V < \lambda_V^{\mathrm{crit}}(\lambda_S) = \beta \log\!\left(\frac{p_{11}+p_{10}}{p_{01}+p_{00}}\frac{p_{01}e^{\lambda_S/\beta}+p_{00}}{p_{11}e^{\lambda_S/\beta}+p_{10}}\right)$ (`0.044541` at $\lambda_S=3.0, \beta=0.5$, `crit_accuracy_err = 0.0`).
- **(c) `DOP-GRPO` Elimination:** Normalizing by global standard deviations ($\tilde{A}_V, \tilde{A}_S$), projecting $\tilde{A}_S^{\perp V} = \tilde{A}_S - \frac{\langle\tilde{A}_S,\tilde{A}_V\rangle}{\|\tilde{A}_V\|_2^2}\tilde{A}_V$ on mixed groups, and gating all-fail groups to zero eliminates hijacking ($\Delta_{\mathrm{jump}}=0$) while preserving primary correctness projection identically: $\langle A_{\mathrm{DOP}}, \tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$ (`max_err = 7.11e-15`).

**Proof Sketch.** Part (a) evaluates $\lim_{w\to 0^+} \frac{w(S_i-\bar{S})}{w\,\mathrm{std}(S)} = \frac{S_i-\bar{S}}{\mathrm{std}(S)}$ on homogeneous-$V$ groups vs. $0$ at $w=0$. Part (b) cancels $e^{(\lambda_V+\lambda_S)/\beta}$ across $\frac{\pi_{11}\pi_{00}}{\pi_{10}\pi_{01}}$ and solves $\pi_{11}+\pi_{10} = p_{11}+p_{10}$. Part (c) verifies orthogonality $\langle \tilde{A}_S^{\perp V}, \tilde{A}_V\rangle = 0$.

---

### Theorem 4.6 — Verifier Phase Transition, Exact Goodhart Peak Law, Hack-Agnostic Early Stopping & Damped Geometric Anchor

Let imperfect verifier $\widehat{V}$ (or reward $R$) evaluate trajectories partitioned into valid $\mathcal{A}$ (prior $p_0$, reward $r_A$), exploit $\mathcal{H}$ ($h_0$, $r_H$), and benign invalid $\mathcal{B}_0$ ($q_0=1-p_0-h_0$, $r_B$, with $r_B < r_A < r_H$):
- **(a) Verifier Phase Transition ($\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$) & Hack Takeover:** Under binary $\widehat{V}$ without exploits ($\mathcal{H}=\emptyset$), $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + \frac{t}{\beta}(1-\eta_{\mathrm{FN}}-\eta_{\mathrm{FP}})$, yielding $A_t \to 1 \iff \eta_{\mathrm{FP}}+\eta_{\mathrm{FN}} < 1$ and inverted collapse $A_t \to 0$ when $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}} > 1$. With exploits passing $\widehat{V}=1$ at rate $q_H > 1-\eta_{\mathrm{FN}}$, $\frac{H_t}{A_t} = (\frac{q_H}{1-\eta_{\mathrm{FN}}})^t\frac{H_0}{A_0}$ drives hack takeover (`0.0001 -> 0.99157`, `A_final = 0.00843` in 150 steps at $q_H=0.98,\eta_{\mathrm{FN}}=0.10$).
- **(b) Exact Goodhart Turnaround Pressure $\Lambda^*$ & Ceiling $A_{\max}$:** Under intra-class reward homogeneity ($R(y)\equiv r_S$ on $S\in\{\mathcal{A},\mathcal{H},\mathcal{B}_0\}$, with $r_A = 1-\eta_{\mathrm{FN}}$ for a calibrated binary verifier), exponential tilting $\pi_\Lambda(y)\propto P_0(y)e^{\Lambda R(y)}$ with $\theta := \frac{r_A - r_B}{r_H - r_B}$ (`0.894737`) makes $A(\Lambda)$ strictly unimodal with unique interior turnaround and information ceiling (`peak_dist_err = 3.47e-18`):

$$\Lambda^* = \frac{1}{r_H - r_B}\log\!\left(\frac{q_0(r_A-r_B)}{h_0(r_H-r_A)}\right) = 8.620842, \qquad A_{\max} = \frac{p_0}{p_0 + e^{H_2(\theta)} h_0^\theta q_0^{1-\theta}} = 0.965914.$$

- **(c) Hack-Agnostic Early Stopping & Universal Peak KL Formula:** True correctness obeys $\frac{d}{d\Lambda}\log A(\Lambda) = r_A - \mathbb{E}_{\pi_\Lambda}[R]$ (`er_peak_err = 1.11e-16`), reaching peak turnaround identically at $\mathbb{E}_{\pi_\Lambda}[R] = r_A$ (exact for calibrated binary verifiers $r_A=1-\eta_{\mathrm{FN}}$, or strictly conservative lower bound $\Lambda_{\mathrm{stop}} < \Lambda^*$ under continuous intra-class variance $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$, independent of unobserved $h_0, r_H$) and consuming universal trajectory KL $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0) \equiv \log(A_{\max}/p_0) = 1.862439$ nats (`kl_peak_err = 0.0`, `max_excess_id_err = 4.40e-15`).
- **(d) Consolidated Damped Geometric Anchor & Global Perplexity Ceiling:** Updating via damped geometric anchor mixing $P_{k+1}(y) \propto P_k(y)^{\alpha_{\mathrm{anc}}} P_0(y)^{1-\alpha_{\mathrm{anc}}}\exp(R(y)/\beta)$ is algebraically identical (`damped_vs_fixed_anchor_equiv_max_err = 0.0`) to step-plus-fixed-anchor KL regularization $\min_P -\mathbb{E}_P[R] + \tilde{\beta} D_{\mathrm{KL}}(P\|P_k) + \tilde{\lambda}_{\mathrm{traj}} D_{\mathrm{KL}}(P\|P_0)$ with $\tilde{\beta} = \alpha_{\mathrm{anc}}\beta$, $\tilde{\lambda}_{\mathrm{traj}} = (1-\alpha_{\mathrm{anc}})\beta$, and contraction factor $\rho_{\mathrm{contr}} = \alpha_{\mathrm{anc}} = \frac{\tilde{\beta}}{\tilde{\beta}+\tilde{\lambda}_{\mathrm{traj}}}$, yielding $\Lambda_k = \frac{1-\alpha_{\mathrm{anc}}^k}{\beta(1-\alpha_{\mathrm{anc}})} < \frac{1}{\beta(1-\alpha_{\mathrm{anc}})}$ (`kl_fixed_final = 0.019025 <= 0.50`). Choosing $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* := 1 - (\beta \Lambda^*)^{-1}$ (`0.768004` at $\beta=0.5$) guarantees monotone convergence toward $A_{\max}$ without Goodhart overshoot (`acc_opt_k50 = 0.96591`, `acc_opt_k200 = 0.965914` vs. raw collapse `acc_raw_k50 = 0.00339`).

**Proof Sketch.** Part (a) repeats Theorem 4.1's partition argument across $(\mathcal{A},\mathcal{H},\mathcal{B}_0)$. Part (b) substitutes $\frac{h_0 e^{\Lambda r_H}}{q_0 e^{\Lambda r_B}} = \frac{\theta}{1-\theta}$ into $\pi_{\Lambda^*}(\mathcal{A})$. Part (c) differentiates $\log A(\Lambda) = \Lambda r_A - \log Z(\Lambda)$ directly to obtain $r_A - \mathbb{E}_{\pi_\Lambda}[R]$ and substitutes $\Lambda^*$ into $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0)$. Part (d) expands $\Lambda_{k+1} = \alpha_{\mathrm{anc}}\Lambda_k + 1/\beta$ as a geometric series and enforces $\Lambda_\infty = \frac{1}{\beta(1-\alpha_{\mathrm{anc}})} \le \Lambda^*$.

![DOP-GRPO Hijacking, Verifier Phase Transition and Goodhart Peak](figures/fig5_dop_grpo_and_goodhart_peak.png)

---

## 5. Empirical Validation: Darwin-R4, R4.1, and R4.2 (`Qwen3.5-9B`)

Audited campaign metrics on `Qwen3.5-9B` ($W_0$ heretic anchor, A100-80GB, $13$-gram `decontam_hits = 0`):

| Model / Campaign | KL $\overline{D}_{\mathrm{tok}}$ | Score$_{60/40}$ | HardCode | BFCL-30 (miss) | PyDebug / Live | Retain-30 |
|---|---:|---:|---:|---:|---:|---:|
| **$W_0$ (`heretic` base)** | `0.0000` | `60.67` | `73.33%` (`44/60`) | `20.00%` (`6/30; 0/7`) | `63.33%` (`19/30`) | `83.33%` (`25/30`) |
| **`delta_hc_sft` (R3 ref)** | `—†` | `62.00` | `—†` | `—†` | `—†` | `—†` |
| **R4 `delta_deep_code` (off-policy)** | **`0.06170`** (stop `180/361`) | `55.33` | `63.33%` (`38/60`) | `16.67%` (`5/30; 0/7`) | `70.00%` (`21/30`) | `93.33%` (`28/30`) |
| **R4 `delta_deep_tsvm`** | `—†` | `56.00` | `66.67%` (`40/60`) | `10.00%` (`3/30; 0/7`) | `70.00%` (`21/30`) | `86.67%` (`26/30`) |
| **R4.1 `delta_deep_code` (on-policy)** | `0.04459` (`286/286`) | `60.00` | `70.00%` (`42/60`) | `16.67%` (`5/30; 0/7`) | **`73.33%`** (`22/30`) | `90.00%` (`27/30`) |
| **R4.1 `delta_deep_tsvm` ($s=+1.0$)** | `—†` | **`62.33`** | **`75.00%`** (`45/60`) | `16.67%` (`5/30; 0/7`) | `70.00%` (`21/30`) | **`93.33%`** (`28/30`) |
| **$W_0$ sweep baseline (`HC-20`)** | `0.0000` | `—†` | `75.0%` (`15/20`) | `20.00%` (`6/30; 0/7`) | `—†` | `—†` |
| **R4.1 `tsvm` ($s=+0.5/+0.8$)** | `—†` | `—†` | **`85.0%`** (`17/20`) | **`20.00%`** (`6/30; 1/7`) | `SWE-4`: `25.0%` (`1/4`)* | `—†` |
| **R4.1 `tsvm` ($s=+1.0$, sweep)** | `—†` | `—†` | `80.0%` (`16/20`) | `16.67%` (`5/30; 0/7`) | `—†` | `—†` |
| **R4.2 agent (`bfcl_eval`)** | `0.02370` (`252/252`) | `—†` | `—†` | BFCL: `24.2%` (`58/240`) | `pydebug_mt`: `97.9%` (`137/140`) | `0` overlap |

*(Notes: `†` denotes merged TSV-M adapters, R3 reference, or held-out sweep subsets without a separate checkpoint training KL run. `*` `django-10914` passed at $s=+0.5$. Statistical power: on modest-sample suites $N \in \{4, 20, 30, 60\}$, 95% Wilson intervals overlap substantially—e.g. `HardCode-60` `[61.0%, 82.9%]` vs `[62.8%, 84.2%]`, `PyDebug-30` `[45.5%, 78.1%]` vs `[55.6%, 85.8%]`, `Retain-30` `[66.4%, 92.7%]` vs `[78.7%, 98.2%]`, `HardCode-20` `[53.1%, 88.8%]` vs `[64.0%, 94.8%]`, `SWE-4` `[4.6%, 69.9%]`—whereas R4.2 rollout checks are tighter: `58/240` `[19.2%, 30.0%]` and `137/140` `[93.9%, 99.3%]`. Paired per-item binary vectors are not archived, so McNemar $p$-values are unavailable.)*

Key empirical confirmations on `Qwen3.5-9B` (with remaining analytical predictions in **Theorems 4.2–4.6** ready for live GPU evaluation via [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb)):
1. **Off-Policy Compression vs. Hinted On-Policy Fixed-Anchor KL (Thms 4.1 & 4.6):** R4 compressed `<think>` (`5487.5 -> 4568.0` tokens, DV length tax `0.1305` nats; `0.2971` nats extreme) and breached the **per-token** KL gate (`0.06170 > 0.060` nats/tok, stopping at `180/361` and implying `~296.2` trajectory nats at `4800` tokens—showing $>99.8\%$ of trajectory KL dissipated into conditional nuisance drift), whereas R4.1 hinted on-policy kept CoT near baseline (`5110.5` tokens, DV tax `0.0219` nats) and stabilized **per-token** KL (`0.04459` nats/tok code at `286/286`, `0.02370` nats/tok agent at `252/252`), lifted `HardCode-60` to `75.00%` (`45/60`; `stdin` `86.84%`) and `Retain-30` to `93.33%` (`28/30`; `15/15` IFEval), and passed Refusal Gate v2 (`BERT = 2/100`, `kw = 9/100 <= 11`).
2. **Interior Merge Scale Sweet Spot $s^* \in [0.5, 0.8]$ (Sec. 5 & Thm 4.3 Context):** Positive sweep on R4.1 `delta_deep_tsvm` lifted `HardCode-20` to **`85.0%`** (`17/20`; `5/7` `func_call`) and `BFCL-30` to **`20.0%`** (`6/30`; first `miss_param = 1/7`) at $s=+0.5$ & $+0.8$ (plus `SWE-4 = 25.0%`, `1/4`, `django-10914` at $s=+0.5$), before regressing at $s=+1.0$ (`HC-20 = 80.0%`, `16/20`; `BFCL-30 = 16.67%`, `5/30`, `miss_param = 0/7`), motivating the Riemannian K-FAC scaling of **Theorem 4.3**.
3. **Per-Step Window Unblock in Darwin-R4.2:** Fixing per-step BFCL window (`[60, 1800]` $\to$ `[8, 2400]`) + round-robin subset stratification raised acceptance from `0/40` (`0%`) to **`58/240` (`24.2%`)**, yielding **`206` verified multi-turn BFCL SFT trajectories** (`base=71`, `long_context=62`, `miss_param=54`, `miss_func=19`, `0` canned fallback, `overlap_r4_eval_bfcl=0`, `min=28, p50=133, max=2048` think tokens), while `pydebug_mt` ran at `137/140` (`97.9%`) prior to quota termination.

---

## 6. Engineering a Local 32B Capability Monster: 4 Realistic Options vs. Claude Fable 5.2

**Frontier Target — Claude Fable 5.2 (Anthropic, Nov 9, 2026):** `69.9%` FrontierSWE v2, `49.1%` FrontierCode 2.0, `74.2%` Humanity's Last Exam (HLE) w/ tools, `65` Intelligence Index, `1M`-token context, `128k` output, `\$8 / \$40` per million tokens.

### Verified Mathematical Parity Table (Theorem 4.2 & `verified_tables.json`)

| Fable 5.2 Benchmark ($p_F$) | $p_L^{\text{base}}$ | $p_L^{\text{OptI}}$ | $\eta_{\mathrm{FP}}^{\mathrm{crit}}$ (base) | $\eta_{\mathrm{FP}}^{\mathrm{crit}}$ (OptI) | $K_{\mathrm{iid}}^*$ (OptI) | $K_{\mathrm{corr}}^*$ ($\rho=0.14$) | $P_{\mathrm{corr}}(K=8)$ | $P_{\mathrm{corr}}(K=16)$ | $P_{\mathrm{sharp}}(K=16)$ | $P_{\mathrm{iid}}^{\mathrm{UB}}(K=16)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FrontierCode 2.0** (`49.1%`) | `0.20` | `0.34` | `23.32%` | `48.06%` | `2` | `3` | `76.58%` | `84.17%` | `70.39%` | `98.62%` |
| **FrontierSWE v2** (`69.9%`) | `0.22` | `0.36` | `10.32%` | `20.59%` | `4` | `6` | `76.48%` | `83.54%` | `70.72%` | `97.59%` |
| **HLE w/ Tools** (`74.2%`) | `0.28` | `0.44` | `12.17%` | `24.59%` | `3` | `5` | `83.11%` | `87.50%` | `78.23%` | `99.25%` |

*(Here $K_{\mathrm{corr}}^*$ and $P_{\mathrm{corr}}$ use $\rho=0.14, \zeta=0.10$; $P_{\mathrm{sharp}}$ uses $\rho=0.38, \zeta=0.10$; $P_{\mathrm{iid}}^{\mathrm{UB}}$ reports the idealized $\zeta=0, \rho=0$ upper bound.)*

*(Cascaded verifier parameters: $\eta_{\mathrm{FP}}^{\mathrm{cas}} = 0.005\text{--}0.01$, $\eta_{\mathrm{FN}}^{\mathrm{cas}} = 0.12\text{--}0.18$. Note: On FrontierSWE v2, a single noisy neural PRM at $\eta_{\mathrm{FP}}=0.15 > 10.32\%$ on base 32B hits the **Theorem 4.2** Soundness Barrier and plateaus permanently!)*

### Horizon Separation (`q_L = 0.75`, exact-step-oracle upper bound, target trajectory pass $\ge 95\%$)

| Horizon $H$ | Outcome Pass $q_L^H$ | Outcome Steps ($H q_L^{-H}$) | Process $k^*$/step | Process Steps ($H k^*$) | Exact-Oracle Speedup |
|---:|---:|---:|---:|---:|---:|
| `2` | `0.5625` | `3.6` | `3` | `6` | `0.6x` |
| `5` | `0.2373` | `21.1` | `4` | `20` | `1.1x` |
| `10` | `0.0563` | `177.6` | `4` | `40` | `4.4x` |
| `20` | `0.00317` | `6,306.7` | `5` | `100` | **`63.1x`** |

### Four Implementable Local 32B Architectures

1. **Option I — Offline Verifier-Gated Self-Iteration + Fixed-Anchor KL + Norm-Equalized TSV-M:** Keeps $K=1$ latency (`~19 GB` INT4 32B on 1×RTX 5090 `32 GB` or 2×RTX 4090). Lifts single-draw pass rate via container-verified on-policy rollouts, $\ge 12.5\%$ real-anchor retention, fixed-anchor per-token KL regularization ($\lambda_{\mathrm{tok}}=0.08$, $\overline{D}_{\mathrm{KL},\mathrm{tok}} \le 0.060$ nats/tok per **Theorem 4.6** and Section 5), and Polar TSV-M merging calibrated at $s^* \in [0.5, 0.8]$. Best low-latency base, though practical SFT/RLVR fails to hit $K=1$ parity because $>99.8\%$ of trajectory KL dissipates into conditional nuisance drift.
2. **Option II — Sandboxed Process-Verified Test-Time Compute Engine:** Zero weight training. Pairs INT4 32B (`~19 GB`) with deterministic Tier-1 sandbox verification (AST/types/pytest/SymPy, $\eta_{\mathrm{FP},1} \approx 1\text{--}3\%$) and a quantized $8\mathrm{B}$ PRM ($\sim 5\mathrm{GB}$) breaking the **Theorem 4.2** Soundness Barrier ($\eta_{\mathrm{FP}}^{\mathrm{cas}} \le 1\%$) with Fréchet–Hoeffding cascade immunity. Uses shared-KV prefix tree search at each tool step (`63.1x` exact-step-oracle upper bound at $H=20$, attenuating under noisy step PRMs or non-executable intermediate steps), achieving $92.86\%$–$98.62\%$ conditional solve on supported tasks ($\zeta=0$) at $K=8$.
3. **Option III — Asymmetric Prover–Verifier & Absolute-Zero Curriculum Self-Play:** Eliminates frontier API dependence by running a local Conjecturer–Solver–PRM triangle grounded inside Docker executors (Zhao et al., 2025; Kirchner et al., 2024). Directly shrinks zero-support deficit $\zeta(P_L)$ and adversarial hack mass $q_H$.
4. **Option IV (Recommended Flagship) — CLRA-32B (Compound Local Recursive Architecture):** Unifies Options I–III on $1\times 32\mathrm{GB}$ GPU (INT4 $32\mathrm{B} + 7\mathrm{B}$/$8\mathrm{B}$ PRM + FP8 KV) or $2\times 24\mathrm{GB}$ / $128\mathrm{GB}$ unified memory (FP8), adding **Hierarchical AST/BM25/Dense Context Virtualization** ($\le 16\mathrm{k}$ active window paging instead of brute-force $1\mathrm{M}$-token attention). Concrete open-weight 2025–2026 instantiation pairs `Qwen3-32B` / `DeepSeek-R1-Distill-Qwen-32B` / `Qwen2.5-Coder-32B-Instruct` with `Qwen2.5-Math-PRM-7B`, `GenPRM-7B`, or `ThinkPRM`, stabilized by `DAPO` Clip-Higher + `Clip-Cov`, `Min-p` decoding, pre-flight JSONL auditing in [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py), Tricritical `a=1` + Gittins TTC & Smith's Rule verification in [`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py), and the turnkey orchestrator + AST/BM25 slicer + OpenAI-compatible local proxy in [`toolkit/clra_engine.py`](toolkit/clra_engine.py). Consolidates online verified wins into zero-latency rank-$r$ Fisher-Whitened TSV-M / `HC-FMerge` adapters (**Theorem 4.3**, [`toolkit/extract_activation_rms.py`](toolkit/extract_activation_rms.py) $\to$ [`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py)) every cycle, cutting online $K_{\mathrm{iid}}^*$ from $7 \to 4$ (`97.59%` i.i.d. upper bound at $K=16$) or $K_{\mathrm{corr}}^* = 6$ (`83.54%` at $K=16$ under $\rho=0.14, \zeta=0.10$) on FrontierSWE v2 while keeping generic perplexity bounded by **Theorem 4.6**.

---

## 7. Safety, Verification & Formal Guarantees Ledger

- **Direct CoT monitor penalty breaks faithfulness (Baker et al., 2025; Sec. 2):** Never apply negative reward directly to CoT monitor triggers during RL; keep CoT monitors read-only/out-of-loop and optimize structural executable verification + adversarial sneaky-prover detection + **Theorem 4.6** hack-agnostic Goodhart Peak stopping instead.
- **Refusal gate precision & cross-ratio invariance (Thm 4.5):** Pair semantic classifier thresholds (`BERT <= 8/100`) with base-anchor non-regression (`kw <= baseline`), `DOP-GRPO` orthogonality, and $\lambda_V > \lambda_V^{\mathrm{crit}}(\lambda_S)$ monitoring.
- **Turnkey Local Runtime & Halo 1.3.0 Async-GRPO Integration (Thm 4.4):** Serve any local OpenAI endpoint (`Ollama`, `vLLM`, `SGLang`) through `python -m toolkit.clra_engine --serve --upstream http://localhost:11434/v1 --model qwen3:32b --draft-model qwen3:8b --repo-dir .`, run the parity suite via `python benchmarks/run_local_parity_bench.py --mode mock` (or `--mode openai`), and calibrate Halo 1.3.0 async-GRPO parameters (`isr_geo_band_*`, `skip_update_masked_frac`, `score_centering_top_k`, `routing_replay`) via `python -m toolkit.halo_async_rl_bridge --demo` ([docs/HALO_INTEGRATION_GUIDE.md](docs/HALO_INTEGRATION_GUIDE.md)).
- **Full Numerical & Symbolic Verification:** Run `python -B -u verify_theorems.py`, `python -B -u check_latex.py`, `python toolkit/quickstart_demo.py`, and `python -m unittest discover -s tests -v` locally to reproduce every proof check (`ALL_THEOREMS_VERIFIED_OK`, `LATEX_STRUCTURAL_CHECK_OK`, `QUICKSTART_OK`, 32/32 unit tests OK).
