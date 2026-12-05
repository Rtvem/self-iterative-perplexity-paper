# Paper IV: The Compute-Optimal Self-Iteration Laws

**Stop-on-Signal Sampling, Mixture-Anchored RL, Compositional Bridges, and Lifecycle Optimal Stopping**

> **À lire (Résumé rapide en français) :** Ce sous-projet présente l'article théorique et algorithmique résolvant la **singularité calcul–couverture de l'auto-itération** (*Self-Iterative Compute-Coverage Singularity*) : **comment concevoir un modèle compact auto-itératif capable de découvrir des capacités compositionnelles à long horizon sans détruire sa couverture `pass@K` sur les tâches frontières, sans biais d'arrêt optionnel, et à coût total cycle-de-vie strictement inférieur à un modèle statique $10\times$ plus grand ?** Nous prouvons quatre théorèmes exacts (extinction de support en échantillonnage fini, inversion de `pass@K` et immunité par ancrage en mélange ; échantillonnage *Stop-on-Signal* sans biais d'arrêt optionnel, indice *Bang-per-FLOP* et potentiel exact $\Phi(p)$ ; ponts compositionnels à taille optimale $k^*$ et rétrécissement sous vérification bruitée ; loi d'arrêt optimal cycle-de-vie en deux phases et seuil de rentabilité face aux grands modèles statiques) ainsi que le contrôleur unifié **COSTAR-SI** (Proposition 5).

---

## Quick Links

- **Publication-Ready Monograph (PDF):** [`paper/main.pdf`](paper/main.pdf) (`4` Proved Theorems · `1` Proposition (`COSTAR-SI`) · `5` Vector Figures · `26` Citations)
- **LaTeX Paper & Structural Validator:** [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib) · [`paper/check_latex.py`](paper/check_latex.py)
- **Core Theory & `COSTAR-SI` Engine (Pure NumPy/SciPy):** [`src/compute_optimal_theory.py`](src/compute_optimal_theory.py) · [`src/costar_si_engine.py`](src/costar_si_engine.py)
- **Symbolic/Numerical Verification, Audited JSON & Vector Figures:** [`experiments/verify_and_run_all.py`](experiments/verify_and_run_all.py) · [`experiments/verified_results.json`](experiments/verified_results.json) · [`figures/`](figures/)
- **Unit & Finite-Difference Gradient Test Suite:** [`tests/test_compute_optimal_self_iteration.py`](tests/test_compute_optimal_self_iteration.py)
- **Real-LLM Validation Protocol (Unexecuted Colab T4/L4 GPU Notebook):** [`notebooks/colab_costar_si_real_llm.ipynb`](notebooks/colab_costar_si_real_llm.ipynb)

---

## Scope Separation: Explicitly Excluded Phenomena

To isolate the **Self-Iterative Compute-Coverage Singularity** cleanly, Paper IV explicitly excludes already-established phenomena covered in Papers I–III and empirical RLVR literature:

- **Model Collapse under Recursive Resampling (Excluded):** Pure generative resampling collapse ($D_{\mathrm{KL}}$ divergence and Gini–Simpson decay vs. real-data accumulation; Shumailov et al., 2024; Gerstgrasser et al., 2024; Paper I Table 2 `tab:excluded_known` Items 1–2) is outside our scope, as we analyze verifier-grounded RL and self-iteration.
- **The Perplexity Paradox (Excluded):** Divergence between generic cross-entropy and verified-task perplexity (Paper I Theorem 4.1) is already settled and not re-derived here.
- **Wake–Sleep & Two-Regime Horizon Bifurcation (Excluded):** Lambert-$W$ systematic drift walls, Youden-$J$ finite-sample MLE starvation, and Wake interference deadlines (Behrouz et al., 2026; Paper II Theorems 1–3) govern memory consolidation schedules rather than single-task rollout/coverage economics.
- **Conversational Sycophancy & Dialogue Plasticity–Truth Wall (Excluded):** Echo-chamber bifurcation, anytime-valid Ville MDL truth gating, `FG-CSD` deliberation masking, and Markov topic-burst forgetting from fallible human dialogue (Shenfeld et al., 2026; Paper III Theorems 1–4) are excluded.
- **Purely Empirical RLVR Heuristics (Excluded):** Empirical reports of `pass@K` narrowing or entropy collapse (Yue et al., 2025; DAPO; Dr. GRPO; Cui et al., 2025) motivate our analysis, but Paper IV replaces heuristic tuning with exact closed-form laws governing extinction, optional stopping, compositional bridge granularity, and lifecycle optimal stopping.

---

## The Solved Bottleneck: Self-Iterative Compute-Coverage Singularity (Theorems 1–4 & Proposition 5)

1. **Theorem 1 — Finite-Rollout Support Extinction, `pass@K` Inversion & Mixture-Anchor Immunity:**
   - **1(a) Finite-Group Extinction Thresholds ($p_{\mathrm{ext}}$):** Under group size $G$ and strictly positive dead-round decay-to-plasticity ratio $r = \gamma/\eta > 0$ (requiring $\gamma > 0$ from KL/weight decay, dead-round mode-sharpening drift, or shared-weight interference; isolated vanilla GRPO with $\gamma = 0$ has $p_{\mathrm{ext}} = 0$), Expert Iteration vanishes below $p_{\mathrm{ext}}^{\mathrm{EI}} = 1 - (1 + r)^{-1/G}$, whereas zero-signal-group GRPO (which receives zero gradient on both all-$0$ and all-$G$ batches) suffers a strictly higher lower extinction root $p_{\mathrm{ext}}^{\mathrm{GRPO}} > p_{\mathrm{ext}}^{\mathrm{EI}}$ solving $(1+r)(1-p)^G + (1+d_1 r)p^G = 1$.
   - **1(b) `pass@K` Inversion Crossover ($K_{\mathrm{inv}}$):** For a two-point population ($q_{\mathrm{hard}}$ at $p_{\mathrm{lo}}$, $1 - q_{\mathrm{hard}}$ at $p_{\mathrm{hi}}$), unanchored RLVR with $\gamma > 0$ improves `pass@1` on easy tasks while extinguishing hard tasks, creating an exact crossover $K_{\mathrm{inv}}$ solving $(1 - q_{\mathrm{hard}})(1 - p_{\mathrm{hi}})^K = q_{\mathrm{hard}}(1 - (1 - p_{\mathrm{lo}})^K)$ beyond which post-RL `pass@K` falls strictly below the base model.
   - **1(c) Mixture-Anchor Immunity:** Mixing the trainable policy with the frozen base policy $\pi_t = (1 - \varepsilon)\tilde{\pi}_\theta + \varepsilon \pi_0$ guarantees $\mathrm{KL}(\pi_0 \parallel \pi_t) \le \ln(1/\varepsilon)$ and floors success probability at $\varepsilon\,p_0$, eliminating finite-rollout `pass@K` inversion.

2. **Theorem 2 — Stop-on-Signal (`SoS`) Sampling, Zero Optional-Stopping Bias & Bang-per-FLOP Potential:**
   - **2(a) Expected Rollout Cost:** Sampling sequentially up to $G_{\max}$ and halting on the first contrastive positive+negative pair $(R=1, R=0)$ yields exact expected rollouts $\mathbb{E}[\tau_\infty] = \frac{1 - p + p^2}{p(1 - p)}$ (and exact truncated $\mathbb{E}[\tau_{G_{\max}}]$).
   - **2(b) Zero Optional-Stopping Bias vs. Stopped-RLOO Distortion:** Conditioned on observing a contrastive pair, the natural log-odds gradient $g_{\mathrm{pair}} = \bar{s}_+ - \bar{s}_-$ is **strictly unbiased** ($\mathbb{E}[g_{\mathrm{pair}} \mid \mathcal{E}_{\mathrm{pair}}] = \nabla_\theta \operatorname{logit} p$) despite optional stopping, whereas stopped-RLOO incurs multiplicative distortion $b_{\mathrm{RLOO}}(p) = \mathbb{E}[1/\tau_\infty] > p(1-p)$. Moreover, exact contrastive variance satisfies
     $$\mathrm{Var}(g_{\mathrm{pair}} \mid \mathcal{E}_{\mathrm{pair}}) = \sigma_+^2 (1-p)(1-\ln(1-p)) + \sigma_-^2 p(1-\ln p) \le \sigma_+^2 + \sigma_-^2 \quad \forall p \in (0, 1).$$
   - **2(c) Bang-per-FLOP Index & Cumulative Compute Potential:** Per-FLOP expected logit gain $I(p) = \frac{\eta_{\mathrm{eff}}}{c}\frac{p^2(1-p)^2}{1-p+p^2}$ peaks strictly at $p = 1/2$ and integrates inversely into the exact cumulative compute potential
     $$\Phi(p) = \frac{c}{\eta_{\mathrm{eff}}}\left(\frac{1}{1-p} - \frac{1}{p} + \ln\frac{p}{1-p}\right), \qquad \Phi'(p) = \frac{c}{\eta_{\mathrm{eff}}}\frac{1 - p + p^2}{p^2(1-p)^2}.$$

3. **Theorem 3 — Compositional Bridge Scaling & Noisy Verification Shrinkage:**
   - **3(a) Sound Bridge Optimum:** Decomposing an $L$-step chain (single-step success $q_0$, bridge-check overhead ratio $r = c_{\mathrm{chk}}/c_{\mathrm{tok}}$) into $k$-step locally verifiable bridges collapses exponential discovery compute $\Omega(L\,q_0^{-L})$ to $O(L)$ at unique log-convex optimum
     $$k^*(0) = \frac{-r + \sqrt{r^2 + 4r / (-\ln q_0)}}{2}.$$
   - **3(b) Noisy Bridge Shrinkage & Polynomial Threshold:** Under per-bridge false-positive / error leakage $\varepsilon_{\mathrm{br}} > 0$, exact Wald expected discovery compute is $C_{\mathrm{bridge}}(L, k, \varepsilon_{\mathrm{br}}) = L\,c_{\mathrm{tok}}(1 + r/k)q_0^{-k}(1 + \varepsilon_{\mathrm{br}}(q_0^{-k} - 1))^{L/k - 1} + c_{\mathrm{e2e}}(1 + \varepsilon_{\mathrm{br}}(q_0^{-k} - 1))^{L/k}$, which preserves polynomial scaling iff $\varepsilon_{\mathrm{br}} \le \varepsilon_{\mathrm{thresh}} = \frac{e^{k/L} - 1}{q_0^{-k} - 1}$. Optimal chunk size shrinks strictly leftward ($k^*(\varepsilon_{\mathrm{br}}) < k^*(0)$) whenever $\partial_k C_{\mathrm{bridge}}(L, k, \varepsilon_{\mathrm{br}}) > 0$ on $[k^*(0), L]$ (holding for sufficiently large $L$ with $\psi'(k^*(0)) \ge 0$ and non-extreme $\varepsilon_{\mathrm{br}}$, e.g., $k^*(0.05)=0.8449 < 1.0372$ at $L=12, q_0=0.45, r=5, c_{\mathrm{e2e}}=10$), whereas small-$L$, $c_{\mathrm{e2e}}=0$ regimes can shift right (e.g., $L=2, c_{\mathrm{e2e}}=0, r=5, q_0=0.45$: $k^*$ shifts $1.0372 \to 1.0813$ at $\varepsilon_{\mathrm{br}}=0.05$ and $1.9119$ at $0.35$, flipping discrete $k=1 \to 2$).

4. **Theorem 4 — Lifecycle Compute-Optimal Stopping Law & Small-Iterative Break-Even:**
   - **4(a) Two-Phase Lifecycle Stopping Law:** Under the smooth continuous-$K_{\mathrm{cap}}$ envelope, minimizing $C_{\mathrm{life}}(p; Q) = \kappa_{\mathrm{tr}}(\widetilde{\Phi}(p) - \widetilde{\Phi}(p_0)) + Q\,c_{\mathrm{inf}}(1-\varepsilon_{\mathrm{fail}})/p$ over $Q$ production queries yields a sharp transition at $Q_{\mathrm{crit}} = \frac{\kappa_{\mathrm{tr}}}{c_{\mathrm{inf}}(1-\varepsilon_{\mathrm{fail}})}\frac{1-p_0+p_0^2}{(1-p_0)^2}$:
     - **Phase I ($Q \le Q_{\mathrm{crit}}$):** Optimal target is $p^*(Q) = p_0$ (zero training compute is lifecycle-optimal).
     - **Phase II ($Q > Q_{\mathrm{crit}}$):** $p^*(Q) = \min\!\big(p_{\max}, 1 - \frac{2}{1 + \sqrt{4\Lambda - 3}}\big)$, scaling as $1 - p^*(Q) \sim \Lambda^{-1/2} \propto Q^{-1/2}$.
   - **4(b) Small-Iterative vs. Large-Static Break-Even:** Under the smooth envelope, a compact self-iterative model (unit inference cost $c_S$, ceiling $p_{\max,S}$) beats a large static frontier model ($c_L = R\,c_S$, static accuracy $p_L$) in total lifecycle compute if and only if $R\,p_{\max,S} > p_L$ and query volume exceeds the exact break-even $Q_{\mathrm{beat}}$.
   - **Discrete $K_{\mathrm{cap}}$ Caveat:** Actual Best-of-$K_{\mathrm{cap}}$ inference uses discrete integer $K_{\mathrm{cap}} = \max(1, \lceil \ln\varepsilon_{\mathrm{fail}} / \ln(1-p) \rceil)$, which saturates flat at $1.0$ call/query for $p \ge 1 - \varepsilon_{\mathrm{fail}}$ and jumps at $1 - \varepsilon_{\mathrm{fail}}^{1/m}$. This can reverse both smooth stopping (e.g., $\varepsilon_{\mathrm{fail}}=0.05, Q=100\text{k}$: smooth $p^*=0.9651$ vs.\ discrete $0.9500$) and the smooth break-even criterion $R\,p_{\max,S} > p_L$ in either direction on plateaus/jumps.

5. **Proposition 5 — `COSTAR-SI` Controller (`src/costar_si_engine.py`):**
   - Unifies Theorem 1(c) mixture anchoring ($\varepsilon = 0.10$), Theorem 2 `Stop-on-Signal` sampling with unbiased contrastive log-odds gradients and Bang-per-FLOP task selection, Theorem 3 $k$-step local verifiable bridges, and Theorem 4 lifecycle optimal stopping over a multi-step `CompositionalLoRAPolicy`.

---

## Epistemic Scope

| Layer | Scope & Artifacts | Execution Status |
| :--- | :--- | :--- |
| **Closed-Form Theory** | Theorems 1–4 proved analytically and checked with exact SymPy zero-residual identities ([`src/compute_optimal_theory.py`](src/compute_optimal_theory.py), [`experiments/verify_and_run_all.py`](experiments/verify_and_run_all.py)) | Proved in closed form & SymPy-verified |
| **Pure-NumPy `COSTAR-SI` & MC Suite** | `CompositionalLoRAPolicy` central-FD gradient checks, Monte Carlo extinction/stopping audits, and 48-task lifecycle benchmark across 5 strategies ([`src/costar_si_engine.py`](src/costar_si_engine.py), [`tests/test_compute_optimal_self_iteration.py`](tests/test_compute_optimal_self_iteration.py)) | Pure NumPy/SciPy executable suite |
| **Real-LLM GPU Protocol** | PyTorch/PEFT `MixtureAnchorWrapper`, `StopOnSignalSampler`, `unbiased_contrastive_log_odds_loss`, `BangPerFlopScheduler`, and executable Python/math `CompositionalBridgeDataset` on `Qwen/Qwen2.5-1.5B-Instruct` / `Qwen/Qwen3-1.7B` ([`notebooks/colab_costar_si_real_llm.ipynb`](notebooks/colab_costar_si_real_llm.ipynb)) | **Unexecuted locally** (Colab T4/L4 GPU protocol) |

---

## Audited Lifecycle Benchmark Structure

Running `verify_and_run_all.py` writes full symbolic, Monte Carlo, gradient-check, and lifecycle benchmark results to [`experiments/verified_results.json`](experiments/verified_results.json) and renders the five 300-DPI vector figures in [`figures/`](figures/):

- **Evaluated Strategies (48-task suite: Easy $L=1$, Hard Boundary $L=1$, Compositional $L=6$; $Q = 50{,}000$ production queries at $95\%$ target reliability):**
  1. `static_small_1x`: Frozen $1\times$ base policy (zero self-iteration training compute).
  2. `static_large_10x`: Frozen $10\times$ frontier static baseline ($c_L = 10\,c_S$, $p_L = 0.72$).
  3. `naive_uniform_grpo`: Fixed group $G=8$, uniform task sampling, unanchored ($\varepsilon=0$), monolithic $L=6$ reward — exhibits `pass@32` boundary inversion (`0.3152 < 0.5800` base) and wasted dead-group FLOPs.
  4. `monolithic_sos`: Mixture-anchored `Stop-on-Signal` ($G_{\max}=48$) + Bang-per-FLOP curriculum without compositional bridge decomposition ($L=6$ monolithic).
  5. `costar_si` (**Ours**): Full Proposition 5 controller combining mixture anchoring ($\varepsilon=0.10$), `Stop-on-Signal` unbiased contrastive updates, Bang-per-FLOP prioritization, $k=2$ local verifiable bridges, and Theorem 4 optimal stopping.

| Strategy | Easy `pass@1` | Hard `pass@1` | Hard `pass@32` | Comp ($L=6$) `pass@1` | Overall `pass@1` | Train Compute | Total Lifecycle ($Q=50\text{k}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `static_small_1x` | `0.4547` | `0.0269` | `0.5800` | `0.0054` | `0.1623` | `0` | `3,578,670` |
| `static_large_10x` | `0.7200` | `0.7200` | `1.0000` | `0.7200` | `0.7200` | `0` | `679,200` |
| `naive_uniform_grpo` | `1.0000` | `0.3085` | `0.3152` *(inv.)* | `0.2469` | `0.5184` | `53,248` | `4,631,865` |
| `monolithic_sos` | `0.6628` | `0.9027` | `1.0000` | `0.0020` | `0.5225` | `222,938` | `3,335,013` |
| **`costar_si` (Ours)** | **`0.8784`** | **`0.9027`** | **`1.0000`** | **`0.6041`** | **`0.7950`** | **`51,802`** | **`146,180`** (**`-78.5%`** vs 10x) |

- **Exact Audits (`verified_results.json`):** Central-FD policy gradient check passes cleanly (anchored tensor $L_2$ rel. error `1.45e-10`, scalar max rel. error `4.68e-08`; unanchored L2 `1.18e-10`), `boundary_retention_ratio = 1.724`, empirical mixture anchor max KL `2.1683 <= ln(10) = 2.3026`, `78.5%` lifecycle compute savings vs. `static_large_10x`, and `96.8%` savings vs. `naive_uniform_grpo` under exact discrete Best-of-$K_{\mathrm{cap}}$ inference accounting.

---

## Quickstart Commands (from Repository Root)

```bash
python compute_optimal_self_iteration/experiments/verify_and_run_all.py
python -m unittest discover -s compute_optimal_self_iteration/tests -v
python compute_optimal_self_iteration/paper/check_latex.py
```
