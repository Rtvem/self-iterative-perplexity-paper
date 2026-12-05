# Paper II: The Two-Regime Horizon Wall for Continual Self-Improvement & Wake–Sleep Consolidation

**Companion Research Breakthrough to Google Research's *Language Models Need Sleep* (`arXiv:2606.03979`) & *Nested Learning* (`arXiv:2512.24695`)**

> **À lire (Résumé rapide en français) :** Ce sous-projet contient un article mathématique et expérimental autonome qui résout le verrou ouvert par *Language Models Need Sleep* (Google Research, 2026) : **quand l'auto-amélioration continue converge-t-elle vers des horizons longs $L \to \infty$ vs. quand bascule-t-elle dans l'effondrement par bruit fini ou oubli ?** Nous prouvons une **dichotomie exacte en deux régimes** (mur de Lambert-$W$ sous bruit systématique vs. seuil critique gouverné par l'**indice de Youden $J = \alpha - \beta_{\mathrm{FP}}$** et collapse prouvé $\Omega$ par sous-martingale en échantillonnage fini), l'horizon exact de réveil avant *Sleep* ($L_{\mathrm{wake}}^{\max}$), la loi de capacité Bessel–Jensen, la séparation minimax $\Omega(c^L)$ vs. $\widetilde{O}(d_{\mathrm{eff}} L^2)$, et la divergence stricte entre Filtered MLE (`STaR`/`ReST^EM`) et GRPO.

---

## Quick Links

- **Compiled Research Paper (PDF):** [`paper/main.pdf`](paper/main.pdf) (`3` Theorems · `1` Proposition · `5` Vector Figures · `22` Citations)
- **LaTeX Source & Validator:** [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib) · [`paper/check_latex.py`](paper/check_latex.py)
- **Core Theory, Two-Regime Controller & Real Parametric Models:** [`src/lambertw_theory.py`](src/lambertw_theory.py) · [`src/lw_asc_controller.py`](src/lw_asc_controller.py) · [`src/compositional_models.py`](src/compositional_models.py)
- **Verification Suite, Empirical JSON & Publication Figures:** [`experiments/verify_and_run_all.py`](experiments/verify_and_run_all.py) · [`experiments/verified_results.json`](experiments/verified_results.json) · [`figures/`](figures/)
- **Unit & Finite-Difference Gradient Tests (`26` tests):** [`tests/test_sleep_bifurcation.py`](tests/test_sleep_bifurcation.py)
- **Non-Convex Transformer + Bilinear LoRA-MoE Testbed (Google Colab / PyTorch):** [`notebooks/colab_pytorch_sleep_bifurcation.ipynb`](notebooks/colab_pytorch_sleep_bifurcation.ipynb)

---

## Core Mathematical & Empirical Results

1. **Two-Regime Bifurcation Law (Theorem 1):**
   - **Regime A (Systematic Drift / Capacity / Anchor Floor $\epsilon_{\mathrm{sys}}$):** Non-asymptotic saddle-node horizon wall governed by the principal Lambert-$W$ branch:
     $$L \cdot \epsilon_{\mathrm{sys}} \;\le\; c_L(w) \;<\; W_0\!\left(\frac{w - 1}{e}\right), \qquad w := \frac{\alpha}{\beta_{\mathrm{FP}}} > 1,$$
     paired with exact clean-prefix autoregressive bound $2 W_0((w-1)/e)$, cascading instability for $L \ge 2w$, and forward-KL anchor lock-in ceiling $\delta_{\mathrm{ref}} - \delta^* < \frac{1-\lambda}{\lambda}\frac{W_0}{L}$.
   - **Regime B (Finite-Sample Filtered-MLE Starvation & Youden-$J$ Paradox):** Under a class-only binary verifier channel $\Pr(\widehat{V}=1 \mid \tau) = \beta_{\mathrm{FP}} + J\mathbf{1}\{C(\tau)\}$ ($\widehat{V}\perp \tau \mid C$), independent/homogeneous module contexts, and $N$ rollouts per round over $d_{\mathrm{eff}}$-dimensional exponential-family modules, acceptance probability $p_{\mathrm{acc}}(\delta) = \beta_{\mathrm{FP}}(1 + (w-1)(1-\delta)^L)$ **cancels $(1+(w-1)(1-\delta)^L)$ identically**, yielding exact conditional Jeffreys drift whose rollout threshold scales with **Youden's $J = \alpha - \beta_{\mathrm{FP}}$**:
     $$N_{\mathrm{crit}}^{\mathrm{exact}} \;\sim\; \frac{e\,d_{\mathrm{eff}}\,L}{2\,J} \qquad (L \to \infty).$$
     For any $N < N_{\mathrm{crit}}^{\mathrm{exact}}$, Optional Stopping + Azuma–Hoeffding establish almost-sure finite-time $\Omega$-collapse, while thresholding continuous verifier scores produces a **U-shaped optimum at $\tau^* = \mu/2$** (confirmed empirically: pushing $w \to 49.7\times$ causes $100\%$ collapse at $N=180$, while $\tau^*=1.0$ achieves $0\%$ collapse). On continuous $d$-dimensional isotropic Newton–IRLS log-linear policies, this causes a direct large-$w$ collapse reversal at tight budgets ($N=105$).
2. **Interference Wake Horizon & Associative Capacity Scaling (Theorem 2):**
   - Pairwise Wake interference $\mathbf{R}(\rho)$ limits continual learning before Sleep orthogonalization to the exact finite-$L$ saddle-node deadline $\frac{1}{2}\rho\gamma_0 L(L-1) \le c_L(w)$, bounded above asymptotically ($L\to\infty$, $c_L \uparrow W_0$) by
     $$L_{\mathrm{wake}}^{\max}(w,\rho,\gamma_0) := \max\!\left\{L \ge 1 : \frac{1}{2}\rho\gamma_0 L(L-1) \le c_L(w)\right\} \;\le\; \frac{1}{2} + \sqrt{\frac{2\,W_0((w-1)/e)}{\rho\gamma_0} + \frac{1}{4}}$$
     (note that using $W_0$ at small $L$ is non-conservative: at $L=2, w=4, \gamma_f=\rho\gamma_0=0.55$, $c_2=0.4300 < W_0=0.6035$ already collapses above $0.50$ within 5 steps).
   - Linear associative memories with $K$ rank-$r$, spectral-norm-$B$ experts obey an optimizer-independent Bessel–Jensen floor $\epsilon_{\mathrm{cap}} = (1 + \exp(B\sqrt{Kr/L}))^{-1}$, forcing $Kr = \Omega((L/B^2)\ln^2(L/\ln w))$ growth.
3. **Minimax Oracle Separation & Block Checkpoints (Theorem 3):**
   - Monolithic terminal-reward learners $\mathcal{O}_{\mathrm{mono}}$ require $\Omega((1-\delta_0)^{-L}/D_{\mathrm{SKL}}(\alpha,\beta_{\mathrm{FP}}))$ rollouts (Le Cam / Bretagnolle–Huber), while curriculum Sleep learners $\mathcal{O}_{\mathrm{curr}}$ achieve $\widetilde{O}(d_{\mathrm{eff}} L^2 / (J \eta_{\mathrm{target}}))$ via uniform $(1 - \frac{1}{2L})^{L-1} > e^{-1/2}$ prefix survival. Block checkpoints of length $b \le \lfloor W_0 / \epsilon_{\mathrm{sys}} \rfloor$ restore stability up to $L=60+$ under irreducible noise.
4. **Filtered MLE (`ReST^EM`) vs. GRPO Separation & `LW-ASC` Controller (Proposition 4):**
   - GRPO's zero-gradient group dead zone $p_{\mathrm{dead}} = p_{\mathrm{acc}}^G + (1-p_{\mathrm{acc}})^G$ trades uniform MLE collapse (`0.498`) for KL-anchor stall near $\delta_{\mathrm{ref}}$. Combining both regimes yields the closed-loop `LW-ASC` controller.

---

## Epistemic Scope & Reproducibility

- **Proved in Closed Form:** All theorems hold rigorously for $K$-module exponential-family models with interference $\mathbf{R}(\rho)$, isotropic $d$-dimensional log-linear policies, and rank-bounded linear associative memories.
- **Open Theory Tested Empirically:** Extension to non-convex multi-layer Transformer weights with bilinear LoRA-MoE ($W_0 + B_k A_k$) and learned sparse routing is provided as an executable testbed in [`notebooks/colab_pytorch_sleep_bifurcation.ipynb`](notebooks/colab_pytorch_sleep_bifurcation.ipynb).

### Run Locally (from repository root)

```bash
python sleep_self_improvement/experiments/verify_and_run_all.py
python -m unittest discover -s sleep_self_improvement/tests -v
python sleep_self_improvement/paper/check_latex.py
```
