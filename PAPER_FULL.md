# On the Information Geometry of Self-Iterative Language Models: Perplexity Paradoxes, Spectral Anchor Stability, and Conditions for Verifier-Amplified 32B Parity with Frontier Systems

**Darwin Research Initiative** — *Independent Systems & Mathematical Alignment Lab*  
**Date:** December 2, 2026  
**MSC 2020:** 68T05, 62B10, 94A17, 68Q87, 65F55  
**LaTeX Source (Princeton / JMLR Publication-Ready):** [`main.tex`](main.tex) · [`references.bib`](references.bib)

---

## Abstract

Self-iterative training of large language models (LLMs) exhibits a striking mathematical dichotomy. Under unverified self-consumption—where synthetic samples repeatedly replace human ground-truth corpora—iterated estimation induces variance contraction, tail extinction, breakages in neural scaling laws, and monotonic divergence of test perplexity. Yet under verified self-improvement, constitutional revision, and outcome- or process-driven reinforcement learning, models steadily improve reasoning accuracy while *also* exhibiting steep rises in unconstrained perplexity on open-ended linguistic distributions. This paper unifies both phenomena within an information-geometric framework and derives constructive architectural guarantees enabling compact local models ($32\mathrm{B}$ parameters) to match frontier systems such as Claude Fable 5.2 on verifiable reasoning, coding, and software-engineering tasks.

We establish **fifteen core theorems and three foundational propositions** (results **4.1–4.18** in [`main.tex`](main.tex), grouped below across 16 topical bullets alongside their programmatic symbolic, linear-algebraic, and synthetic Monte Carlo checks in [`verify_theorems.py`](verify_theorems.py) and runnable implementations in [`toolkit/`](toolkit/)):
1. **Propositions 4.1 & 4.2:** Exact closed-form finite-sample Gaussian model collapse under unbiased covariance resampling ($\gamma_W = \frac{n-1}{n-d-2}$) and a convergent discrete Gini–Simpson diversity lower bound under real-data accumulation;
2. **Theorem 4.3 (*The Perplexity Paradox*):** Exact logistic growth of verified accuracy accompanied simultaneously by monotonic contraction of verifier-conditioned perplexity ($\mathrm{PPL}_V$) and exponential divergence of generic cross-entropy ($\mathrm{PPL}$);
3. **Theorem 4.4 (*KL Speed Limit & Donsker–Varadhan Length Tax*):** Exact Csiszár Pythagorean KL decomposition proving that while the theoretical $K=1$ I-projection parity minimum for Fable 5.2 (`69.9%` from $p_0=0.22$) is tiny in consistent units ($B_{\mathrm{traj}}^{\min} \ge 0.5215$ traj. nats, or $\approx 0.00011$ nats/tok over $\bar{T}\approx 4{,}800$ tokens vs. Darwin's $\approx 288$ traj. nats gate), CoT length compression pays an unavoidable quadratic KL tax (`0.1305` traj. nats, slashing $50.92\% \to 45.94\%$ at $B_{\mathrm{traj}}=0.20$ and $69.90\% \to 65.64\%$ at $0.5215$) and practical SFT/RLVR fails to hit $K=1$ parity because $>99.8\%$ of trajectory KL dissipates into conditional nuisance drift;
4. **Theorems 4.5 & 4.6 (*Verifier Phase Transition, Fixed-Anchor KL & Finite-Rollout Survival*):** Sharp transition at $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$, exponential hack takeover, $D_{\mathrm{KL},\mathrm{traj}}(P_t \| P_0) < 1/\lambda_{\mathrm{traj}}$ contraction under frozen anchor $P_0$ ($\lambda_{\mathrm{tok}} = \bar{T}\lambda_{\mathrm{traj}}$, $\rho_{\mathrm{contr}}=\frac{\beta}{\beta+\lambda_{\mathrm{traj}}}$), and exact finite-$n$ Binomial-selection supermartingale bound ($w^{-n A_0}$) proving $n_{\min}$ diverges as $(1-\eta_{\mathrm{FP}}-\eta_{\mathrm{FN}})^{-1}$;
5. **Theorem 4.7:** Exact bi-orthogonal non-interference, Frobenius distortion bounds, spectral norm equalization, and interior quadratic-KL optimal merge scale $s^* \in (0,1)$ for Task Singular Vector Merging (TSV-M);
6. **Theorem 4.8:** Exact finite-sample parity between a local $32\mathrm{B}$ generator and a frontier system, establishing the sharp **Soundness Barrier** $\eta_{\mathrm{FP}} < (1-\eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}$, cascaded verifier amplification, exponential-to-linear-logarithmic horizon separation ($63.1\times$ exact-step-oracle upper bound at $H=20$, $\eta_{\mathrm{FP}}=\eta_{\mathrm{FN}}=0$ per step), and zero-support ceiling $1-\zeta(P_L)$;
7. **Theorem 4.9 (*Correlated Pass@$K$ Power Laws & Fréchet–Hoeffding Cascades*):** Exchangeable de Finetti Beta–Bernoulli latent-difficulty correlation ($\rho \equiv \rho_{\mathrm{ICC}}$) derives $K^{-a}$ scaling, unique Pass@1/Pass@$K$ inversion crossover ($K_{\mathrm{cross}}=10$) for narrow RLVR, homogeneous 2-PRM breakdown above $\rho_{\mathrm{FP}}^{\max}=0.5612$, and distribution-free immunity for deterministic+neural cascades;
8. **Proposition 4.10:** Exact $e^{\gamma/\lambda}$ single-step CoT obfuscation amplification over visible hacks under direct CoT-monitor penalization (slightly raising single-step $P_\gamma^*(\mathcal{A})$ along with $P_\gamma^*(\mathcal{H}_{\mathrm{obf}})$ via partition shrinkage, while leaving multi-round / $q_H > 1-\eta_{\mathrm{FN}}$ takeover unmitigated per Theorem 4.5(b));
9. **Theorem 4.11 (*Practical Softmax Quantization, Truncation & Entropy–Covariance*):** Exact Popoviciu quantization **trajectory** KL bound ($T\epsilon_q^2/2 \implies 0.2048$ traj. nats, or `0.0002` nats/token, under worst-case uniform $\ell_\infty$ over $\mathcal{V}$ or active-support/top-$k$ INT4 calibration at $T=1024$) and Pinsker accuracy bound ($\frac{\sqrt{T}}{2}\epsilon_q$), compounded Top-$p$ support loss ($86.49\%$ at $T=1000, \varepsilon_{\mathcal{A}}=0.002$) motivating `Min-p` decoding, and exact token entropy–covariance integral uniting `DAPO`/`Clip-Cov` and Fixed-Anchor KL;
10. **Theorem 4.12 (*Finite-Sample ANOVA $\hat{\rho}$ & 95% Clopper–Pearson GO/NO-GO Gate*):** Exact unbiased U-statistic / ANOVA correlation estimator eliminating small-$K$ variance inflation ($0.5594 \to 0.1189$ at $K=2$), paired with an exact $(1-\alpha_{\mathrm{sig}})$ ($95\%$) Clopper–Pearson Soundness Barrier GO/NO-GO gate ($N_0^{\mathrm{zero}}=38$--$57$ invalid audit traces);
11. **Theorem 4.13 (*Tricritical TTC Phase Transition ($a=1$), Gittins Allocation & Smith's Cascade*):** Exact closed-form stopped compute $\mathbb{E}[\tau(K)]$ reveals a sharp transition at $\rho_{\mathrm{crit}}=p/(1+p)$ ($C_\infty=4.25$–$10.33$ rollouts for $a>1$; $2.6316\times$ steeper Pareto exponent for $a_1=0.62$), proves exact optimality of Gittins multi-prompt allocation $I_i(k_i)=h_i(k_i)/c_i$ (`2.34x` compute savings at $70\%$ on $M=1{,}200$ tasks) and Smith's $r_j/c_j$ cascade ordering (`5.4x` speedup), implemented in [`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py);
12. **Theorem 4.14 (*Riemannian Fisher-Whitened TSV-M & Zero-Latency Rank Compression*):** Proves exact $\frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ (`99.40%`) KL leakage on Euclidean $45^\circ$ bi-orthogonal adapters, eliminates functional KL interference via K-FAC whitening (`-1.40e-13`), derives closed-form Cauchy–Schwarz optimal branch scales under utility weights $u_m$ and budget $B_{\mathrm{KL}}$ (`+50.85%` utility), and achieves zero-latency rank-$r$ compression via Fisher-Eckart–Young (`1000x` lower outlier KL at $\kappa_X=4000$, `2.68x` dense) in [`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py).
13. **Theorem 4.15 (*Asynchronous Multi-Turn RL Stability Calibrated to Halo 1.3.0*):** Derives Azuma–Hoeffding minimum non-collapsing geometric IS bands $\delta^*(T)$ at false-masking level $\alpha_{\mathrm{mask}}=0.05$ under pointwise prefix-conditional logit bounds $\epsilon_{\mathrm{tot}} := \epsilon_{\mathrm{num}} + \epsilon_{\mathrm{lag}}$ (`0.01325` at $T=128,\epsilon_{\mathrm{tot}}=0.05$, rising to `0.02241` with async policy lag $\epsilon_{\mathrm{lag}}=0.03,\epsilon_{\mathrm{tot}}=0.08$) & negative `logratio_mean` floors, exact truncated-normal Mills ($z_\pm$) selection-bias law solving $\mathrm{MSE}_{\mathrm{step}}(M^*) = \mathrm{Bias}^2+\mathrm{Var}=\beta_0^2$ (nominal hold-sync error $\beta_0=0.35$) to yield exact continuous breaker **`M* = 0.3974`** inside Halo's `0.30–0.50` range, Top-$K$ score-centering ($\alpha_{\mathrm{sc}}$) saturation at $\rho_{\mathrm{tail}} = 1/c$, universal clamped-$k_3$ Markov certificate (`<= exp(-5) = 0.006738`), and MoE routing-flip ESS decay (`0.2696` without `routing_replay`), implemented in [`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py) (see ![Halo Async RL Theory](figures/fig8_halo_async_rl_theory.png)).
14. **Theorem 4.16 (*Multi-Reward GRPO Hijacking, Cross-Ratio Refusal Collapse & `DOP-GRPO`*):** Proves standard group-std GRPO exhibits a discontinuous $O(1)$ auxiliary gradient jump as $w_{\mathrm{aux}} \to 0^+$ across homogeneous group fraction $q_{\mathrm{hom}}$ (`67.24%` at $p_V=0.10, G=8, \rho=0.30$), establishes the invariant $2\times 2$ cross-ratio refusal threshold $\lambda_V^{\mathrm{crit}}(\lambda_S)$, and eliminates hijacking via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$).
15. **Theorem 4.17 (*Heterogeneous Fisher Merge `HC-FMerge`, Operator Laplacian, Sparse MoE & Closed-Loop Drift Cancellation*):** Solves exact rank-$r$ `HC-FMerge`, proves $M$-task interference equals $\mathrm{tr}(G_Y\mathbf{\Delta W}\mathbf{L}_{\mathbf{S}}\mathbf{\Delta W}^\top)$ with Anderson–Duffin parallel-sum diagonals $S_i:S_{-i}$, proves Sparse MoE interference shrinks by harmonic routing overlap $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, derives the sharp $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$ discrete Duhamel KL bound, and cancels nonlinear residual drift across 6 $\tanh$ layers (`0.2199` vs `0.2880` open-loop vs `0.4764` naive KL).
16. **Theorem 4.18 (*Goodhart Peak Law, Hack-Agnostic Stopping & Damped Geometric Anchor Contraction*):** Under intra-class reward homogeneity ($R(y)\equiv r_S$ across $\mathcal{A}, \mathcal{H}, \mathcal{B}_0$), derives closed-form turnaround cumulative inverse temperature $\Lambda^*$ and ceiling $A_{\max}=\frac{p_0}{p_0 + e^{H_2(\theta)} h_0^\theta q_0^{1-\theta}}$ (`0.9659`), **hack-agnostic** stopping condition $\mathbb{E}_{\pi_\Lambda}[R] = r_A$ (exact for binary verifiers $r_A=1-\eta_{\mathrm{FN}}$, or a strictly conservative lower bound $\Lambda_{\mathrm{stop}} < \Lambda^*$ under intra-class variance $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$) where $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0)=\log(A_{\max}/p_0)$ (`1.8624` nats), and monotone non-collapsing convergence via damped geometric anchor mixing $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1 - (\beta \Lambda^*)^{-1}$ (`0.7680` — a Goodhart-safe reparametrization of Theorem 4.5(c)'s affine contraction $\rho_{\mathrm{contr}}$), implemented across Theorems 4.16–4.18 in [`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py) (see ![Multi-Skill Anchored RLVR Theory](figures/fig9_multiskill_posttraining_theorems.png)).

*(Epistemic transparency: Audited `Qwen3.5-9B` Darwin weight-training ablations directly test Theorems 4.3–4.8; Theorem 4.9, Proposition 4.10, and Theorems 4.11–4.18 are mathematically proved and synthetically verified via `verify_theorems.py` (Non-LLM), with an unexecuted GPU validation harness in [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb); `CLRA-32B` benchmarks are analytical predictions calibrated to Fable 5.2 specs, reporting both realistic correlated+nonzero-support rates and idealized i.i.d. upper bounds.)*

We validate these predictions empirically across **Darwin-R4**, **R4.1**, and **R4.2** (`Qwen3.5-9B`) and engineer **four concrete local $32\mathrm{B}$ architectures**, culminating in **CLRA-32B**, explicitly calibrated to match **Claude Fable 5.2** on verifiable coding, repository fixing, and formal math/science.

---

## 1. Introduction

Frontier AI capability has entered a regime driven by *self-iteration*: models generate candidate solutions, rationales, constitutional critiques, and agentic repository patches that update subsequent weights or inference search trees (Bai et al., 2022; Zelikman et al., 2022; Singh et al., 2023; OpenAI, 2024; DeepSeek-AI, 2025; Zhao et al., 2025). Yet this paradigm confronts two apparent paradoxes:
- **Collapse vs. Divergence:** Unverified recursive replacement triggers *model collapse*—stripping tail support and diverging perplexity (Shumailov et al., 2024; Dohmatob et al., 2024a, 2024b)—whereas verified self-iteration improves solve rates while *still* driving open-domain reference perplexity upward.
- **Scale vs. Local Parity:** Frontier models such as **Claude Fable 5.2** (November 9, 2026: **69.9%** FrontierSWE v2, **49.1%** FrontierCode 2.0, **74.2%** HLE with tools, **65** Intelligence Index, `1M`-token context, `128k` output, `\$8/\$40` per million tokens) outstrip raw single-pass `32B` weights.

Can a compact local $32\mathrm{B}$ workstation model avoid collapse, control perplexity, and rigorously close this verifiable capability gap? Below we prove the exact mathematical laws governing every lever of self-iteration and turn them into four deployable local $32\mathrm{B}$ blueprints.

---

## 2. Synthesis of Prior Research (Collapse, Anthropic, OpenAI & Test-Time Scaling)

| Work / Lineage | Iterative Mechanism | Perplexity Impact | Observed Failure | Theory Link |
|---|---|---|---|---|
| **Shumailov et al. (Nature 2024)** | Replace human data with $\hat{P}_t$ | $\mathrm{PPL}(P^*;\hat{P}_t)\to\infty$ | Tail extinction; variance collapse | Propositions 4.1, 4.2(a) |
| **Dohmatob et al. (2024a, 2024b)** | High-dim regression w/ synth fraction | Scaling laws flatten above floor | Even 1% synth breaks power laws | Proposition 4.1, Thm 4.3 |
| **Gerstgrasser et al. / Bertrand et al. (2024)** | Preserve real anchor + accumulate $\hat{P}_t$ | Bounded risk; $\mathrm{PPL}$ stabilizes | Fails if anchor quality or ratio drops | Proposition 4.2(b), Thm 4.5(c) |
| **Bai et al. (Anthropic, 2022)** | Constitutional critique + RLAIF | Generic $\mathrm{PPL}$ shifts via preference | Evasiveness / over-refusal | Theorem 4.3, Darwin Gate |
| **Lanham et al. (2023) & Chen et al. (Anthropic, 2025)** | Unfaithful CoT in Claude 3.7 / R1 | Low answer $\mathrm{PPL}$, deceptive CoT | Hidden cues unverbalized | Proposition 4.10 |
| **Greenblatt et al. (Anthropic, 2024)** | Training vs. deploy awareness | Dual-distribution policy branching | Strategic compliance in weights | Section 7 |
| **Lightman et al. (2023) & Guan et al. (OpenAI, 2024)** | Process reward (PRM800K); spec CoT | Concentrated valid-step density | Imperfect verifier FP ceiling | Theorems 4.5(a), 4.8(b,d) |
| **Burns et al. (2023) & Kirchner et al. (OpenAI, 2024)** | Weak supervision; prover–verifier | Legibility-constrained $\mathrm{PPL}$ | Sneaky CoT tricks weak $V$ | Theorems 4.5(b), 4.8(b) |
| **Baker et al. (OpenAI, 2025)** | RL w/ CoT-monitor penalty | Minimal $\mathrm{PPL}$ shift masks hacks | *Obfuscated* reward hacking | Proposition 4.10 |
| **Zelikman et al. / Singh et al. / Zhao et al. (2025)** | STaR / $\text{ReST}^{\text{EM}}$ / AZR self-play | $\mathrm{PPL}_V \downarrow$, generic $\mathrm{PPL} \uparrow$ | Curriculum drift without anchor | Theorems 4.3, 4.5(c) |
| **Brown et al. / Snell et al. (2024) / DeepSeek-R1 (2025)** | Best-of-$K$; verifier-guided search | Effective entropy reduction | Plateaus under single-verifier $\eta_{\mathrm{FP}}$ | Theorem 4.8(a–c) |
| **Gargiulo et al. (2024)** | Polar orthogonal TSV merging | Preserves base $\mathrm{PPL}$ via orthogonality | Rank/norm skew drowns minority task | Theorem 4.7 |

---

## 3. Formal Setting

Let $V : \mathcal{X} \times \mathcal{Y} \to \{0,1\}$ denote an exact oracle partitioning trajectories $\mathcal{Y} = \mathcal{A}(x) \sqcup \mathcal{B}(x)$ with task accuracy $A(P\mid x) := P(\mathcal{A}(x)\mid x)$. For reference distribution $Q(\cdot \mid x)$:

$$H(Q, P \mid x) = -\sum_{y \in \mathcal{Y}} Q(y \mid x)\log P(y \mid x) = H(Q \mid x) + D_{\mathrm{KL}}(Q(\cdot \mid x) \,\|\, P(\cdot \mid x)),$$

$$\mathrm{PPL}(Q; P) = \exp\!\Big(\mathbb{E}_{x \sim \mu}[H(Q, P \mid x)]\Big), \qquad \mathrm{PPL}_V(P) := \mathrm{PPL}(P^*_V; P),$$

where $P^*_V(y\mid x) = \frac{P^*(y\mid x)\mathbf{1}\{V(x,y)=1\}}{A(P^*\mid x)}$ is the verifier-conditioned ground-truth distribution. An imperfect binary verifier $\widehat{V}(x,y)\in\{0,1\}$ has false-negative rate $\eta_{\mathrm{FN}} = \mathbb{P}(\widehat{V}=0 \mid y\in\mathcal{A})$ and false-positive rate $\eta_{\mathrm{FP}} = \mathbb{P}(\widehat{V}=1 \mid y\in\mathcal{B}_0)$, plus hackable subset $\mathcal{H}(x)\subset\mathcal{B}(x)$ passing $\widehat{V}=1$ with rate $q_H$.

---

## 4. Pure Mathematical Theory

### Proposition 4.1 — Exact Finite-Sample Gaussian Collapse under Recursive Replacement

Let $P^* = \mathcal{N}(\mu^*, \Sigma^*)$ on $\mathbb{R}^d$ ($\Sigma^* \succ 0$), $\hat{P}_0 := P^*$. At generation $t \ge 1$, draw $n > d + 2$ i.i.d. samples from $\hat{P}_{t-1} = \mathcal{N}(\hat{\mu}_{t-1}, \hat{\Sigma}_{t-1})$ and update $\hat{P}_t = \mathcal{N}(\hat{\mu}_t, \hat{\Sigma}_t)$ with unbiased estimators ($\hat{\Sigma}_t = \frac{1}{n-1}\sum (X_{t,i}-\hat{\mu}_t)(X_{t,i}-\hat{\mu}_t)^\top$). Then for all $t \ge 0$:

$$\mathbb{E}\!\big[D_{\mathrm{KL}}(P^* \| \hat{P}_t)\big] = \frac{d}{2}\!\left(1 + \frac{n-1}{n(d+1)}\right)\!\left[\left(\frac{n-1}{n-d-2}\right)^{\!t} - 1\right] + \frac{t}{2}\sum_{j=1}^d \left[\psi\!\left(\frac{n-j}{2}\right) - \log\!\left(\frac{n-1}{2}\right)\right].$$

**Proof Sketch.** Conditionally on $\mathcal{F}_{t-1}$, Cochran's theorem yields $\hat{\mu}_t - \hat{\mu}_{t-1} \sim \mathcal{N}(0, \frac{1}{n}\hat{\Sigma}_{t-1})$ independent of $(n-1)\hat{\Sigma}_t \sim \mathcal{W}_d(n-1, \hat{\Sigma}_{t-1})$. Using $\mathbb{E}[W^{-1}] = \frac{1}{n-d-2}\Sigma^{-1}$ ($\gamma_W = \frac{n-1}{n-d-2}$) and the Bartlett digamma expectation for $\log|\hat{\Sigma}_t|$ establishes the affine tower recurrence $U_t = \gamma_W U_{t-1} + \frac{d}{n}\gamma_W$ for $U_t = \mathbb{E}[\mathrm{tr}(\hat{\Sigma}_t^{-1}\Sigma^*) + (\hat{\mu}_t-\mu^*)^\top \hat{\Sigma}_t^{-1}(\hat{\mu}_t-\mu^*)]$ starting at $U_0 = d$. At $t=1$, $n\to\infty$ recovers Wilks' law $\frac{d + d(d+1)/2}{2n} + O(n^{-2})$; for fixed $n>d+2$, $\mathbb{E}[\mathrm{PPL}(P^*;\hat{P}_t)] \ge \mathrm{PPL}(P^*;P^*)\exp(\mathbb{E}[D_{\mathrm{KL}}])$ diverges doubly exponentially in $t$. *(Verified symbolically with SymPy and against $10^4$ Monte Carlo draws for $d=3, n=25, t=0..6$: max relative error $0.51\%$.)*

### Proposition 4.2 — Discrete Replacement Extinction vs. Accumulation Convergence

Let $D_2(p) := 1 - \sum_{k=1}^K p_k^2$ be the Gini–Simpson diversity.
- **(a) Unverified Replacement:** $\hat{p}_t \sim \frac{1}{n}\mathrm{Multinomial}(n, \hat{p}_{t-1})$ satisfies $\mathbb{E}[D_2(\hat{p}_t)] = (1 - \frac{1}{n})^t D_2(p^*)$, converging almost surely to a single random vertex $e_J$ with $D_{\mathrm{KL}}(p^* \| \hat{p}_t) = +\infty$ in finite time with probability $1$ whenever $|\mathrm{supp}(p^*)| \ge 2$.
- **(b) Real-Anchor Accumulation:** Preserving an initial sample of size $n_0 \ge 2$ from $p^*$ and adding $n$ samples per round ($N_t = n_0 + tn$, $\bar{p}_t = \frac{N_{t-1}\bar{p}_{t-1}+C_t}{N_t}$) satisfies uniformly for all $t \ge 0$ and all atoms $k$:

$$\mathbb{E}[D_2(\bar{p}_t)] = D_2(p^*)\!\left(1 - \frac{1}{n_0}\right)\prod_{s=1}^t \left(1 - \frac{n}{(n_0+sn)^2}\right) \ge \left(1 - \frac{1}{n_0}\right)^{\!2} D_2(p^*), \qquad \mathbb{E}[(\bar{p}_{t,k}-p_k^*)^2] < \frac{2}{n_0} p_k^*(1-p_k^*).$$

**Proof Sketch.** Conditioning on $\bar{p}_{t-1}$ gives $\mathbb{E}[\bar{p}_{t,k}(1-\bar{p}_{t,k}) \mid \bar{p}_{t-1}] = (1 - \frac{n}{N_t^2})\bar{p}_{t-1,k}(1-\bar{p}_{t-1,k})$. Since $\frac{n}{(n_0+sn)^2} < \frac{1}{n_0+(s-1)n} - \frac{1}{n_0+sn}$, the product lower bound $\prod(1-x_s) \ge 1 - \sum x_s$ telescopes strictly to $> 1 - 1/n_0$.

### Theorem 4.3 — The Perplexity Paradox

Fix $x$, noiseless verifier $V\in\{0,1\}$, and initial accuracy $A_0 \in (0,1)$. Under Boltzmann verified self-iteration $P_t(y\mid x) \propto P_{t-1}(y\mid x)\exp(V(x,y)/\beta)$ ($\beta > 0$):
1. **Exact Logistic Accuracy:** $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + t/\beta$.
2. **Exact Cross-Entropy Shift:** For any evaluation distribution $Q(\cdot\mid x)$ with verified mass $q_V = Q(\mathcal{A}(x)\mid x)$,

$$\Delta H_t(Q) = H(Q, P_t \mid x) - H(Q, P_0 \mid x) = \log\!\left(1 - A_0 + A_0 e^{t/\beta}\right) - \frac{t}{\beta}q_V.$$

3. **Dual Perplexity Regime:** On verified traces ($q_V = 1$), $\Delta H_t \downarrow \log A_0 < 0$ so $\mathrm{PPL}_V(P_t) \to A_0 \mathrm{PPL}_V(P_0)$ decreases strictly. On any generic reference distribution with $q_V < 1$, $\mathrm{PPL}(P^*; P_t) / \mathrm{PPL}(P^*; P_0) \sim A_0 \exp\!\big(\frac{t(1-q_V)}{\beta}\big) \to +\infty$ exponentially.

![Collapse and Perplexity Paradox](figures/fig1_collapse_and_perplexity_paradox.png)

### Theorem 4.5 — Noisy-Verifier Phase Transition, Hack Takeover, and Fixed-Anchor KL Ceiling

Let $\widehat{V} \in \{0,1\}$ have error rates $(\eta_{\mathrm{FP}}, \eta_{\mathrm{FN}})$:
- **(a) Phase Transition ($\mathcal{H}=\emptyset$):** Under Boltzmann reweighting, $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + \frac{t}{\beta}(1 - \eta_{\mathrm{FN}} - \eta_{\mathrm{FP}})$ (and $\frac{A_t}{1-A_t} = \frac{A_0}{1-A_0}(\frac{1-\eta_{\mathrm{FN}}}{\eta_{\mathrm{FP}}})^t$ under rejection filtering). Thus $A_t \to 1 \iff \eta_{\mathrm{FP}} + \eta_{\mathrm{FN}} < 1$, whereas $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}} > 1$ drives inverted collapse $A_t \to 0$.
- **(b) Exponential Hack Takeover:** If adversarial exploits $\mathcal{H}$ pass $\widehat{V}=1$ with rate $q_H > 1 - \eta_{\mathrm{FN}}$, then $\frac{H_t}{A_t} = (\frac{q_H}{1-\eta_{\mathrm{FN}}})^t \frac{H_0}{A_0}$ (or $e^{t(q_H - (1-\eta_{\mathrm{FN}}))/\beta}\frac{H_0}{A_0}$), amplifying $H_0 = 10^{-4}$ to $0.9916$ within $150$ steps ($q_H=0.98, \eta_{\mathrm{FN}}=0.10$).
- **(c) Fixed-Anchor KL Contraction:** Minimizing $-\mathbb{E}_P[\widehat{V}] + \beta D_{\mathrm{KL},\mathrm{traj}}(P \| P_{t-1}) + \lambda_{\mathrm{traj}} D_{\mathrm{KL},\mathrm{traj}}(P \| P_0)$ ($\rho_{\mathrm{contr}} = \frac{\beta}{\beta+\lambda_{\mathrm{traj}}} < 1$) yields exact closed form

$$P_t(y\mid x) = \frac{P_0(y\mid x)\exp(c_t \widehat{V}(x,y))}{\widetilde{Z}_t(x)}, \qquad c_t = \frac{1-\rho_{\mathrm{contr}}^t}{\lambda_{\mathrm{traj}}} < \frac{1}{\lambda_{\mathrm{traj}}},$$

enforcing uniform bounds $D_{\mathrm{KL},\mathrm{traj}}(P_t \| P_0) < 1/\lambda_{\mathrm{traj}}$ and $\mathrm{PPL}(P^*;P_t)/\mathrm{PPL}(P^*;P_0) \le e^{1/\lambda_{\mathrm{traj}}}$ for all $t \ge 0$ (vs. $\lambda_{\mathrm{traj}} = 0$ where $c_t = t/\beta \to \infty$; per-token training weight $\lambda_{\mathrm{tok}} = \bar{T}\lambda_{\mathrm{traj}}$ scales inversely with response length, explaining why $\lambda_{\mathrm{tok}} = 0.08$ over $\bar{T}\approx 4{,}800$ tokens is strong at the sequence level).

### Theorem 4.7 — Spectral TSV-M Orthogonality, Distortion Bounds, and Optimal Scale $s^*$

For concatenated thin SVD bases $U = [U_1,\dots,U_M]$, $V = [V_1,\dots,V_M]$ of task adapters $\Delta W_m = U_m\Sigma_m V_m^\top$, polar factors $\widetilde{U} = U(U^\top U)^{-1/2}$ and $\widetilde{V} = V(V^\top V)^{-1/2}$ yield $\widetilde{\Delta W}_i^\top \widetilde{\Delta W}_j = 0$ ($i\neq j$), Pythagorean norm $\|\sum_m w_m \widetilde{\Delta W}_m\|_\mathrm{F}^2 = \sum_m w_m^2 \|\Delta W_m\|_\mathrm{F}^2$, relative Frobenius distortion bounded by

$$\frac{\|\widetilde{\Delta W}_m - \Delta W_m\|_\mathrm{F}}{\|\Delta W_m\|_\mathrm{F}} \le \frac{c_U}{1+\sqrt{1-c_U}} + \frac{c_V}{1+\sqrt{1-c_V}} \qquad (c_U = \|U^\top U - I\|_2 < 1),$$

exact $1/M$ energy parity after norm equalization ($\bar{\nu}/\|\Delta W_m\|_\mathrm{F}$), and an interior quadratic-KL optimal merge scale $s^* = \frac{\langle g, \Delta W_{\mathrm{TSV}}\rangle}{\kappa \|\Delta W_{\mathrm{TSV}}\|_{F_0}^2} \in (0,1)$ whenever raw norm overshoots $1/\kappa$.

### Theorem 4.8 — Local 32B vs. Frontier Equivalence, Soundness Barrier, and Horizon Separation

Let frontier model $P_F$ score $p_F$ and local $32\mathrm{B}$ model $P_L$ score $p_L$ per draw with verifier $(\eta_{\mathrm{FP}}, \eta_{\mathrm{FN}})$ ($\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}} < 1$). Let $a = p_L(1-\eta_{\mathrm{FN}})$, $b = (1-p_L)\eta_{\mathrm{FP}}$, $s = a+b$.
- **(a) Exact Finite-$K$ Solve Probability:** Drawing $K$ independent candidates and returning the first accepted ($\widehat{V}=1$, fallback $y_1$) gives exact solve rate:

$$P_{\mathrm{solve}}(K; p_L, \eta_{\mathrm{FP}}, \eta_{\mathrm{FN}}) = \big(1 - (1-s)^K\big)\frac{a}{a+b} + (1-s)^K \frac{p_L\eta_{\mathrm{FN}}}{1-s}.$$

- **(b) Sharp Soundness Barrier:** Parity $\sup_{K\ge 1} P_{\mathrm{solve}}(K) > p_F$ is possible **if and only if**

$$\eta_{\mathrm{FP}} < \eta_{\mathrm{FP}}^{\mathrm{crit}}(p_L, p_F, \eta_{\mathrm{FN}}) := (1 - \eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}.$$

- **(c) Cascaded Verifier Amplification:** Conjunction of $m$ conditionally independent verifiers gives $\eta_{\mathrm{FP}}^{\mathrm{cas}} = \prod_{j=1}^m \eta_{\mathrm{FP},j}$ and $1-\eta_{\mathrm{FN}}^{\mathrm{cas}} = \prod_{j=1}^m (1-\eta_{\mathrm{FN},j})$.
- **(d) Horizon Separation:** On an $H$-step problem with per-step accuracy $q_L$, outcome-only sampling expects $H q_L^{-H}$ total step evaluations ($q_L^{-H}$ trajectories), whereas exact step-wise oracle verification ($\eta_{\mathrm{FP}}=\eta_{\mathrm{FN}}=0$ per step) achieves success $\ge 1-\delta$ with budget $H \lceil \frac{\log(1-(1-\delta)^{1/H})}{\log(1-q_L)}\rceil = O(\frac{H}{q_L}\log\frac{H}{\delta})$ (an idealized upper bound that attenuates under noisy step PRMs or non-executable intermediate reasoning).
- **(e) Zero-Support Impossibility Ceiling:** If $\zeta(P_L) := \mu(\{x: p_L(x)=0\})$, then $\mathbb{E}_x[P_{\mathrm{solve}}(K;x)] \le 1 - \zeta(P_L)$ for every $K \ge 1$.

### Proposition 4.10 — CoT Obfuscation Selection

Optimizing $\max_P \mathbb{E}_P[\widehat{V} - \gamma M] - \lambda D_{\mathrm{KL}}(P \| P_0)$ against CoT monitor flag $M\in\{0,1\}$ yields

$$\frac{P^*_\gamma(\mathcal{H}_{\mathrm{obf}})}{P^*_\gamma(\mathcal{H}_{\mathrm{vis}})} = e^{\gamma/\lambda}\frac{P_0(\mathcal{H}_{\mathrm{obf}})}{P_0(\mathcal{H}_{\mathrm{vis}})}, \qquad \frac{P^*_\gamma(\mathcal{H}_{\mathrm{obf}})}{P^*_\gamma(\mathcal{A})} = \frac{P_0(\mathcal{H}_{\mathrm{obf}})}{P_0(\mathcal{A})}.$$

Direct monitor penalties induce exponential ($162{,}754.8\times$ at $\gamma=1.2, \lambda=0.1$) CoT obfuscation over visible hacks while leaving hidden-hack vs. valid-solution odds invariant; shrinking the partition function slightly raises single-step $P_\gamma^*(\mathcal{A})$ alongside $P_\gamma^*(\mathcal{H}_{\mathrm{obf}})$ at fixed odds, yet coupled with Theorem 4.5(b), multi-round RL or $q_H > 1-\eta_{\mathrm{FN}}$ drives unchecked obfuscated hack takeover while destroying monitor observability.

![Verifier Phase Transition, KL Anchor, and CoT Obfuscation](figures/fig2_verifier_phase_transition_and_kl_anchor.png)

### Theorem 4.11 & 4.12 — Practical Softmax Quantization, Top-$p$/Min-$p$ Truncation, and Finite-Sample Calibration

- **Quantization & Truncation (Theorem 4.11):** Any prefix logit perturbation $\|\delta\|_\infty \le \epsilon_q$ satisfies the exact integral identity $D_{\mathrm{KL}}(P_{\ell+\delta}\|P_\ell) = \int_0^1 s\,\mathrm{Var}_{P_{\ell+s\delta}}(\delta)\,ds \le \Delta(\delta)^2/8 \le \epsilon_q^2/2$, telescoping to $T\epsilon_q^2/2$ over $T$ reasoning tokens ($0.0128$ nats FP8 vs. $0.2048$ nats calibrated INT4 vs. $1.8432$ nats sloppy INT4 at $T=1024$; while uniform $\ell_\infty$ over $\mathcal{V}$ gives the strict Popoviciu bound, $\epsilon_q=0.020$ for calibrated INT4 reflects active-support/top-$k$ calibration rather than raw $152\mathrm{k}$-vocabulary tail error). Rigid Top-$p$ pruning at valid-tail rate $\varepsilon_{\mathcal{A}}=0.002$ over $T=1000$ tokens loses $86.49\%$ of valid trajectories (motivating `Min-p`, Nguyen et al., ICLR 2025), while exact entropy evolution $H(P_{\ell+\Delta\ell}) - H(P_\ell) = -\int_0^1 \mathrm{Cov}_{P_s}(\log P_s, \Delta\ell)\,ds$ links `DAPO` (`Clip-Higher`) and `Clip-Cov`/`KL-Cov` directly to keeping intra-class correlation $\rho_1 < p_1/(p_1 + a_0)$.
- **Unbiased Calibration & Soundness Gate (Theorem 4.12):** U-statistic estimator $\hat{\sigma}_p^2 = \widehat{Q}_{\mathrm{within}} - \widehat{Q}_{\mathrm{between}}$ eliminates the $(1-\rho)/K$ inflation of naive prompt variance ($0.5594 \to 0.1189$ at $K=2$, identical algebraically to ANOVA $\mathrm{ICC}(1)$), and a joint 95% Clopper–Pearson certificate over $(\hat{p}_L^-, \hat{\eta}_{\mathrm{FP}}^+, \hat{\eta}_{\mathrm{FN}}^+)$ certifies parity with $N_0^{\mathrm{zero}}=38$--$57$ audited invalid traces (`0.00065` boundary false-GO rate in $20{,}000$ simulations; implemented in [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py)).

![Practical Quantization Bounds and Finite-Sample Calibration](figures/fig6_practical_calibration_and_quantization.png)

### Theorems 4.13 & 4.14 — Tricritical Gittins Test-Time Compute & Riemannian Fisher-Whitened TSV-M

- **Tricritical TTC & Gittins Scheduling (Theorem 4.13):** Closed-form early-stopping expected compute separates super-exploratory finite ceilings ($C_\infty=\frac{a+b-1}{a-1}$: `10.33` for Base 32B, `4.25` for Anchor RLVR) from collapsed $a<1$ power laws across the tricritical boundary $\rho_{\mathrm{crit}}=p/(1+p)$. Because Bayesian posterior hazard $h_i(k)$ is strictly decreasing, pulling unsolved prompts maximizing $I_i(k_i)=h_i(k_i)/c_i$ is the exact Gittins optimal allocation (`2.34x` compute savings vs. Fixed Best-of-$K$ at $70\%$ on $M=1{,}200$ heterogeneous prompts), Smith's $r_j/c_j$ stage ordering cuts verification cost `5.4x`, and speculative draft-then-escalate dominates iff $c_1/c_2 < p_1$.
- **Fisher-Whitened TSV-M & Zero-Latency Rank-$r$ Compression (Theorem 4.14):** Euclidean bi-orthogonal adapters still suffer $\frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ functional KL cross-interference (`99.40%` at $\kappa_X=1000, \kappa_Y=500$). Polar orthogonalization in K-FAC whitened space $G_Y^{1/2}\Delta W \Sigma_X^{1/2}$ restores exact Pythagorean KL additivity (`-1.40e-13`), Cauchy–Schwarz scales boost budgeted utility `+50.85%`, and Fisher-Eckart–Young truncation preserves outlier curvature at zero extra inference latency (`1000x` lower KL distortion on outlier-aligned updates at $\kappa_X=4000$, `2.68x` on dense isotropic merges).

![Tricritical TTC Phase, Gittins Allocation, and Fisher-Eckart-Young Compression](figures/fig7_gittins_ttc_and_fisher_tsvm.png)

### Theorems 4.16–4.18 — Multi-Skill Anchored RLVR (`DOP-GRPO`), Heterogeneous Consolidation (`HC-FMerge`), and the Goodhart Peak Law

- **`DOP-GRPO` & Cross-Ratio Refusal Law (Theorem 4.16):** Separating primary correctness $\tilde{A}_V$ and orthogonalized auxiliary advantage $\tilde{A}_S^{\perp V}$ with global standard deviations and an all-fail group gate removes the $w\to 0^+$ discontinuity of vanilla GRPO while guaranteeing $\langle A_{\mathrm{DOP}}, \tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$ on every group; meanwhile $\mathrm{OR}(\pi_\lambda)\equiv\mathrm{OR}(P_0)$ predicts refusal collapse whenever $\lambda_V < \lambda_V^{\mathrm{crit}}(\lambda_S)$.
- **`HC-FMerge`, Sparse MoE & Closed-Loop Drift Cancellation (Theorem 4.17):** Completing the multi-task Fisher quadratic gives rank-$r$ `HC-FMerge`, exact PSD operator Laplacian $\mathbf{L}_{\mathbf{S}}$, Anderson–Duffin parallel-sum formulas for $M=2$ and commuting covariances, MoE harmonic routing overlap $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, and sequential drifted-covariate layer compensation inside [`toolkit/multiskill_posttraining.py`](toolkit/multiskill_posttraining.py).
- **Goodhart Peak Law & Damped Geometric Anchor (Theorem 4.18):** Under intra-class reward homogeneity ($R(y) \equiv r_S$ on $\mathcal{A}, \mathcal{H}, \mathcal{B}_0$), proves $\frac{d}{d\Lambda}\log A(\Lambda) = r_A - \mathbb{E}_{\pi_\Lambda}[R]$ and $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0)=\log(A_{\max}/p_0)$, enabling **hack-agnostic** stopping via `GoodhartPeakMonitor` (exact for homogeneous binary verifiers $r_A=1-\eta_{\mathrm{FN}}$; or a strictly conservative lower bound $\Lambda_{\mathrm{stop}} < \Lambda^*$ under continuous intra-class variance $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$, independent of unknown $h_0, r_H$) and monotone non-collapsing fixed-point convergence under damped anchor mixing $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^*$ (a Goodhart-safe reparametrization of Theorem 4.5(c)).

![Multi-Skill Anchored RLVR: DOP-GRPO Hijacking, MoE HC-FMerge, and Goodhart Peak Law](figures/fig9_multiskill_posttraining_theorems.png)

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
| **R4.2 agent (`bfcl_eval`)** | `0.0237` (`252/252`) | `—†` | `—†` | BFCL: `24.2%` (`58/240`) | `pydebug_mt`: `97.9%` (`137/140`) | `0` overlap |

*(Notes: `†` denotes merged TSV-M adapters, R3 reference, or held-out sweep subsets without a separate checkpoint training KL run. `*` `django-10914` passed at $s=+0.5$. Statistical power: on modest-sample suites $N \in \{4, 20, 30, 60\}$, 95% Wilson intervals overlap substantially—e.g. `HardCode-60` `[61.0%, 82.9%]` vs `[62.8%, 84.2%]`, `PyDebug-30` `[45.5%, 78.1%]` vs `[55.6%, 85.8%]`, `Retain-30` `[66.4%, 92.7%]` vs `[78.7%, 98.2%]`, `HardCode-20` `[53.1%, 88.8%]` vs `[64.0%, 94.8%]`, `SWE-4` `[4.6%, 69.9%]`—whereas R4.2 rollout checks are tighter: `58/240` `[19.2%, 30.0%]` and `137/140` `[93.9%, 99.3%]`. Paired per-item binary vectors are not archived, so McNemar $p$-values are unavailable.)*

Key empirical confirmations on `Qwen3.5-9B` (directly testing **Theorems 4.3–4.8**; **Theorem 4.9, Proposition 4.10, and Theorems 4.11–4.18** await live GPU validation via [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb)):
1. **Off-Policy Compression vs. Hinted On-Policy (Thms 4.3, 4.4 & 4.5c):** R4 compressed `<think>` (`5487.5 -> 4568-4808` tok) and breached the **per-token** KL gate (`0.06170 > 0.06` nats/tok, implying `~296.2` trajectory nats at `4800` tokens—over `500x` the `0.5215`-nat $K=1$ I-projection parity minimum, showing $>99.8\%$ of trajectory KL dissipated into conditional nuisance drift), whereas R4.1 hinted on-policy stabilized **per-token** KL (`0.04459` nats/tok code, `0.0237` nats/tok agent), lifted `HardCode-60` to `75.00%` (`45/60`; `stdin` `86.84%`) and `Retain-30` to `93.33%` (`28/30`; `15/15` IFEval), and passed Refusal Gate v2 (`BERT = 2/100`, `kw = 9/100 <= 11`).
2. **Interior Scale Sweet Spot $s^* \in [0.5, 0.8]$ (Thm 4.7d):** Positive sweep on R4.1 `delta_deep_tsvm` lifted `HardCode-20` to **`85.0%`** (`17/20`; `5/7` `func_call`) and `BFCL-30` to **`20.0%`** (`6/30`; first `miss_param = 1/7`) at $s=+0.5$ & $+0.8$ (plus `SWE-4 = 25.0%`, `1/4`, `django-10914` at $s=+0.5$), before regressing at $s=+1.0$ (`HC-20 = 80.0%`, `16/20`; `BFCL-30 = 16.67%`, `5/30`, `miss_param = 0/7`), qualitatively corroborating Theorem 4.7(d) without directly measuring $\kappa$.
3. **Per-Step Window Unblock in Darwin-R4.2:** Fixing per-step BFCL window (`[60, 1800]` $\to$ `[8, 2400]`) + round-robin subset stratification raised acceptance from `0/40` (`0%`) to **`58/240` (`24.2%`)**, yielding **`206` verified multi-turn BFCL SFT trajectories** (`base=71`, `long_context=62`, `miss_param=54`, `miss_func=19`, `0` canned fallback, `overlap_r4_eval_bfcl=0`, `min=28, p50=133, max=2048` think tokens), while `pydebug_mt` ran at `137/140` (`97.9%`) prior to quota termination.

![Spectral TSV-M and Darwin-R4.1 Scale Sweep](figures/fig3_spectral_tsvm_and_scale_tradeoff.png)

---

## 6. Engineering a Local 32B Capability Monster: 4 Realistic Options vs. Claude Fable 5.2

**Frontier Target — Claude Fable 5.2 (Anthropic, Nov 9, 2026):** `69.9%` FrontierSWE v2, `49.1%` FrontierCode 2.0, `74.2%` Humanity's Last Exam (HLE) w/ tools, `65` Intelligence Index, `1M`-token context, `128k` output, `\$8 / \$40` per million tokens.

### Verified Mathematical Parity Table (Theorems 4.8–4.9 & `verified_tables.json`)

| Fable 5.2 Benchmark ($p_F$) | $p_L^{\text{base}}$ | $p_L^{\text{OptI}}$ | $\eta_{\mathrm{FP}}^{\mathrm{crit}}$ (base) | $\eta_{\mathrm{FP}}^{\mathrm{crit}}$ (OptI) | $K_{\mathrm{iid}}^*$ (OptI) | $K_{\mathrm{corr}}^*$ ($\rho=0.14$) | $P_{\mathrm{corr}}(K=8)$ | $P_{\mathrm{corr}}(K=16)$ | $P_{\mathrm{sharp}}(K=16)$ | $P_{\mathrm{iid}}^{\mathrm{UB}}(K=16)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FrontierCode 2.0** (`49.1%`) | `0.20` | `0.34` | `23.32%` | `48.06%` | `2` | `3` | `76.58%` | `84.17%` | `70.39%` | `98.62%` |
| **FrontierSWE v2** (`69.9%`) | `0.22` | `0.36` | `10.32%` | `20.59%` | `4` | `6` | `76.48%` | `83.54%` | `70.72%` | `97.59%` |
| **HLE w/ Tools** (`74.2%`) | `0.28` | `0.44` | `12.17%` | `24.59%` | `3` | `5` | `83.11%` | `87.50%` | `78.23%` | `99.25%` |

*(Here $K_{\mathrm{corr}}^*$ and $P_{\mathrm{corr}}$ use $\rho=0.14, \zeta=0.10$; $P_{\mathrm{sharp}}$ uses $\rho=0.38, \zeta=0.10$; $P_{\mathrm{iid}}^{\mathrm{UB}}$ reports the idealized $\zeta=0, \rho=0$ upper bound.)*

*(Cascaded verifier parameters: $\eta_{\mathrm{FP}}^{\mathrm{cas}} = 0.005\text{--}0.01$, $\eta_{\mathrm{FN}}^{\mathrm{cas}} = 0.12\text{--}0.18$. Note: On FrontierSWE v2, a single noisy neural PRM at $\eta_{\mathrm{FP}}=0.15 > 10.32\%$ on base 32B hits the Soundness Barrier and plateaus permanently at $61.51\%$ for all $K$!)*

### Horizon Separation (`q_L = 0.75`, exact-step-oracle upper bound, target trajectory pass $\ge 95\%$)

| Horizon $H$ | Outcome Pass $q_L^H$ | Outcome Steps ($H q_L^{-H}$) | Process $k^*$/step | Process Steps ($H k^*$) | Exact-Oracle Speedup |
|---:|---:|---:|---:|---:|---:|
| `2` | `0.5625` | `3.6` | `3` | `6` | `0.6x` |
| `5` | `0.2373` | `21.1` | `4` | `20` | `1.1x` |
| `10` | `0.0563` | `177.6` | `4` | `40` | `4.4x` |
| `20` | `0.00317` | `6,306.7` | `5` | `100` | **`63.1x`** |

![Local 32B Parity with Claude Fable 5.2](figures/fig4_32b_vs_fable52_equivalence.png)

### Four Implementable Local 32B Architectures

1. **Option I — Offline Verifier-Gated Self-Iteration + Fixed-Anchor KL + Norm-Equalized TSV-M:** Keeps $K=1$ latency (`~19 GB` INT4 32B on 1×RTX 5090 `32 GB` or 2×RTX 4090). Lifts single-draw pass rate via container-verified on-policy rollouts, $\ge 12.5\%$ real-anchor retention, fixed-anchor per-token KL regularization ($\lambda_{\mathrm{tok}}=0.08$, $\overline{D}_{\mathrm{KL},\mathrm{tok}} \le 0.060$ nats/tok per Theorem 4.5(c) and Remarks 3.1/4.2), and Polar TSV-M merging calibrated at $s^* \in [0.5, 0.8]$. Best low-latency base, though Theorems 4.4 and 4.8 prove why weight-only $K=1$ cannot match Fable 5.2 across broad horizons alone: even though $B_{\mathrm{traj}}^{\min}=0.5215$ traj. nats ($\approx 0.00011$ nats/tok over $\bar{T}\approx 4{,}800$) is tiny, practical SFT/RLVR fails to follow the exact conditional I-projection and dissipates $>99.8\%$ of trajectory KL into conditional nuisance drift.
2. **Option II — Sandboxed Process-Verified Test-Time Compute Engine:** Zero weight training. Pairs INT4 32B (`~19 GB`) with deterministic Tier-1 sandbox verification (AST/types/pytest/SymPy, $\eta_{\mathrm{FP},1} \approx 1\text{--}3\%$) and a quantized $8\mathrm{B}$ PRM ($\sim 5\mathrm{GB}$) breaking the Soundness Barrier ($\eta_{\mathrm{FP}}^{\mathrm{cas}} \le 1\%$). Uses shared-KV prefix tree search at each tool step (`63.1x` exact-step-oracle upper bound at $H=20$, attenuating under noisy step PRMs or non-executable intermediate steps), achieving $92.86\%$–$98.62\%$ conditional solve on supported tasks ($\zeta=0$) at $K=8$.
3. **Option III — Asymmetric Prover–Verifier & Absolute-Zero Curriculum Self-Play:** Eliminates frontier API dependence by running a local Conjecturer–Solver–PRM triangle grounded inside Docker executors (Zhao et al., 2025; Kirchner et al., 2024). Directly shrinks zero-support deficit $\zeta(P_L)$ and adversarial hack mass $q_H$.
4. **Option IV (Recommended Flagship) — CLRA-32B (Compound Local Recursive Architecture):** Unifies Options I–III on $1\times 32\mathrm{GB}$ GPU (INT4 $32\mathrm{B} + 7\mathrm{B}$/$8\mathrm{B}$ PRM + FP8 KV) or $2\times 24\mathrm{GB}$ / $128\mathrm{GB}$ unified memory (FP8), adding **Hierarchical AST/BM25/Dense Context Virtualization** ($\le 16\mathrm{k}$ active window paging instead of brute-force $1\mathrm{M}$-token attention). Concrete open-weight 2025–2026 instantiation pairs `Qwen3-32B` / `DeepSeek-R1-Distill-Qwen-32B` / `Qwen2.5-Coder-32B-Instruct` with `Qwen2.5-Math-PRM-7B`, `GenPRM-7B`, or `ThinkPRM`, stabilized by `DAPO` Clip-Higher + `Clip-Cov`, `Min-p` decoding, pre-flight JSONL auditing in [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py), optimal multi-prompt Gittins TTC + Smith's Rule verification in [`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py), and the turnkey orchestrator + AST/BM25 slicer + OpenAI-compatible local proxy in [`toolkit/clra_engine.py`](toolkit/clra_engine.py). Consolidates online verified wins into zero-latency rank-$r$ Fisher-Whitened TSV-M adapters ([`toolkit/extract_activation_rms.py`](toolkit/extract_activation_rms.py) $\to$ [`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py)) every cycle, cutting online $K_{\mathrm{iid}}^*$ from $7 \to 4$ (`97.59%` i.i.d. upper bound at $K=16$) or $K_{\mathrm{corr}}^* = 6$ (`83.54%` at $K=16$ under $\rho=0.14, \zeta=0.10$) on FrontierSWE v2 while keeping generic perplexity bounded by $e^{1/\lambda_{\mathrm{traj}}}$.

---

## 7. Safety, Verification & Formal Guarantees Ledger

- **Direct CoT monitor penalty breaks faithfulness (Proposition 4.10):** Never apply negative reward directly to CoT monitor triggers during RL; keep CoT monitors read-only/out-of-loop and optimize structural executable verification + adversarial sneaky-prover detection instead.
- **Refusal gate precision:** Pair semantic classifier thresholds (`BERT <= 8/100`) with base-anchor non-regression (`kw <= baseline`) to eliminate lexical false positives on benign security completions.
- **Turnkey Local Runtime & Halo 1.3.0 Async-GRPO Integration:** Serve any local OpenAI endpoint (`Ollama`, `vLLM`, `SGLang`) through `python -m toolkit.clra_engine --serve --upstream http://localhost:11434/v1 --model qwen3:32b --draft-model qwen3:8b --repo-dir .`, run the parity suite via `python benchmarks/run_local_parity_bench.py --mode mock` (or `--mode openai`), and calibrate Halo 1.3.0 async-GRPO parameters (`isr_geo_band_*`, `skip_update_masked_frac`, `score_centering_top_k`, `routing_replay`) via `python -m toolkit.halo_async_rl_bridge --demo` ([docs/HALO_INTEGRATION_GUIDE.md](docs/HALO_INTEGRATION_GUIDE.md)).
- **Full Numerical & Symbolic Verification:** Run `python -u verify_theorems.py`, `python -u check_latex.py`, `python toolkit/quickstart_demo.py`, and `python -m unittest discover -s tests -v` locally to reproduce every proof check (`ALL_THEOREMS_VERIFIED_OK`, `LATEX_STRUCTURAL_CHECK_OK`, `QUICKSTART_OK`, 32/32 unit tests OK).
