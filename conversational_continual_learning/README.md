# Paper III: Breaking the Conversational Plasticity–Truth Wall

**Exact Information-Theoretic Laws for Continual Self-Distillation from Fallible Human Dialogue**

> **À lire (Résumé rapide en français) :** Ce sous-projet présente l'article théorique et algorithmique résolvant le paradoxe de l'apprentissage continu conversationnel : **comment un modèle de langage peut-il apprendre durablement d'un dialogue humain faillible ($1$ à quelques tours suffisent en capacité sémantique) sans absorber les erreurs sycophantes, sans perdre sa délibération hors-distribution (« clairvoyance collapse ») et sans subir l'oubli catastrophique amplifié par les rafales thématiques ?** Nous établissons quatre théorèmes exacts (capacité de Fano vs. transition de phase humain–IA et plancher de Pareto ; filtrage séquentiel *anytime-valid* par inégalité de Ville et MDL contre l'effondrement à fenêtre fixe de Hoeffding ; effondrement par clairvoyance via l'inégalité de traitement des données et découplage *Fork-Gated CSD* ; amplification markovienne des rafales $(1+\mu\rho)/(1-\mu\rho)$ et dominance de Pareto par préconditionnement de Fisher) ainsi que l'architecture à trois niveaux **CONVERSE-CL** (Proposition 5).

---

## Quick Links

- **LaTeX Paper & Structural Validator:** [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib) · [`paper/check_latex.py`](paper/check_latex.py)
- **Core Theory & Three-Tier Bilinear-LoRA Engine:** [`src/conversational_theory.py`](src/conversational_theory.py) · [`src/converse_cl_engine.py`](src/converse_cl_engine.py)
- **Symbolic/Numerical Verification, Empirical JSON & Vector Figures:** [`experiments/verify_and_run_all.py`](experiments/verify_and_run_all.py) · [`experiments/verified_results.json`](experiments/verified_results.json) · [`figures/`](figures/)
- **Unit & Central Finite-Difference Test Suite:** [`tests/test_conversational_learning.py`](tests/test_conversational_learning.py)
- **Real-LLM Validation Protocol (Unexecuted Colab T4/L4 GPU Notebook):** [`notebooks/colab_converse_cl_real_llm.ipynb`](notebooks/colab_converse_cl_real_llm.ipynb)

---

## Mathematical Summary (Theorems 1–4 & Proposition 5)

1. **Theorem 1 — Conversational Channel Capacity & Coupled Human–AI Sycophancy Phase Transition:**
   - **1(a) Damped OPCD & Channel Turn-Efficiency:** Minimizing $(1-\eta)\,\mathrm{KL}(p \parallel \pi_t) + \eta\,\mathrm{KL}(p \parallel q_u)$ yields the exact geometric mixture $p_\eta^* \propto \pi_t^{1-\eta} q_u^\eta = \pi_t \exp(\eta \log(q_u/\pi_t))$ (exact Bayes-factor / implicit-PMI equivalence). By Fano's inequality, scalar reward/verification feedback requires $\Omega(\log|\Theta|)$ turns, whereas natural-language dialogue achieves $O(\log(|\Theta|/\delta)/R_0)$ turns via Gallager's random-coding error exponent $R_0 = E_0(1) \le C_{\mathrm{lang}}$.
   - **1(b) Echo-Chamber Divergence vs. Anchored Pareto Floor:** Under coupled linear error dynamics $(e_t, \delta h_t)$ with AI plasticity $\eta$, AI anchor $\lambda_0$, human susceptibility $\gamma_h$, and human grounding $\mu_h$:
     - Without anchoring ($\lambda_0 = \mu_h = 0$), the system has spectral radius $\rho(A) = 1$, causing linear echo-chamber variance growth at rate $(\gamma_h^2 \sigma_{\mathrm{AI}}^2 + \eta^2 \sigma_h^2)/(\gamma_h + \eta)^2$.
     - With positive anchoring ($\lambda_0 + \mu_h > 0$), the mean error converges to $e_\infty = (1-\omega) e_0 + \omega b_h$ with $\omega = \frac{\eta \mu_h}{\eta \mu_h + \lambda_0(\gamma_h + \mu_h)}$, bounded below by the Bayes/Le Cam non-identifiability error floor ($\min(\epsilon_H, 1-\epsilon_H)(1-\mathrm{TV})$, minimax $\frac{1}{2}(1-\mathrm{TV})$) and the convex Pareto horizon floor $\min_{\omega\in[0,1]} \|(1-\omega)e_0 + \omega b_h\|_2^2$.
2. **Theorem 2 — Safe Anytime-Valid Truth Gating via Ville's Inequality & MDL:**
   - Scoring conditionally independent out-of-turn probes via clipped prequential log-likelihood ratios $\ell_k \in [-M, M]$ defines the history-conditional exponential supermartingale $E_k = E_{k-1}\exp(\lambda_k \ell_k - \frac{1}{2}\lambda_k^2 M^2)$ under the strictly history-conditional null $H_0$ ($\mathbb{E}[\ell_k \mid \mathcal{F}_{k-1}] \le 0$). By Ville's inequality, `VilleMDLGate` enforces $\mathbb{P}_{H_0}(\exists k: E_k \ge 1/\alpha_{\mathrm{sys}}) \le \alpha_{\mathrm{sys}}$ at **all** stopping times while achieving the Wald expected stopping bound under true knowledge $H_1$ (whereas serial dependence / marginal-mean substitution breaks Ville's bound).
   - Under a bounded Hoeffding out-of-turn discriminator on $m$ probes, false acceptance decays as $O(e^{-c m})$, breaking Theorem 1(b)'s single-turn Pareto bias floor while `VilleMDLGate` additionally enforces anytime-valid Type-I safety.
3. **Theorem 3 — Clairvoyance Collapse (Data Processing Inequality) & Fork-Gated CSD (`FG-CSD`):**
   - When context-conditioned teachers $q_u$ receive privileged hints, standard trajectory-level self-distillation suppresses the deliberation fork $R$ (epistemic verbalization / verification branch). By the Data Processing Inequality, bounding $\mathrm{KL}(p \parallel \pi_0)$ or suppressing verification probability below $\epsilon_{\mathrm{cl}}$ enforces strict OOD accuracy ceilings ($p_{\max}$ via binary KL inversion, Pinsker, and Chernoff bounds).
   - **Solution (`FG-CSD`):** Factorize $p(R, A \mid x) = p(R \mid x)\,p(A \mid R, x)$ and apply independent damping gates `gate_r=0.0` (anchoring deliberation/high-entropy fork tokens) and `gate_a=1.0` (distilling answer knowledge), restoring OOD deliberation while retaining in-domain gains.
4. **Theorem 4 — Markov Topic Burst Forgetting & Fisher–Pareto Optimal Consolidation:**
   - Under a $K$-state Markov-switching topic stream with persistence $\rho \in [0, 1)$ and mode contractions $\mu_j = 1 - \eta h_j \in (0, 1)$, stationary MSE suffers exact geometric burst amplification:
     $$\mathrm{MSE}_{\mathrm{burst}, j} = \frac{\eta^2 \sigma_{g,j}^2}{1 - \mu_j^2} \cdot \frac{1 + \mu_j \rho}{1 - \mu_j \rho}.$$
   - At any fixed forgetting budget $\frac{1}{2}\Delta^\top F_{\mathrm{old}} \Delta$, the Fisher-damped update $(F_{\mathrm{old}} + \lambda I)^{-1} g_{\mathrm{new}}$ Pareto-dominates Euclidean SGD, and projecting onto the complement of the top-$r$ Fisher eigenvectors bounds forgetting by $\frac{1}{2}\lambda_{r+1}(F_{\mathrm{old}})\|\Delta_{\perp}\|_2^2$.
5. **Proposition 5 — `CONVERSE-CL` Three-Tier Bilinear-LoRA Architecture:**
   - Combines disjoint low-rank Bilinear-LoRA memory tiers — `"slow"` (verified world truth), `"fast"` (transient episodic candidate buffer), and `"user"` (orthogonal user-style personalization, never merged into world truth) — with `VilleMDLGate`, `FG-CSD` fork gating, topic-stratified replay, and diagonal Fisher consolidation.

---

## Epistemic Scope

| Layer | Scope & Artifacts | Execution Status |
| :--- | :--- | :--- |
| **Closed-Form Theory** | Theorems 1–4 & Proposition 5 proved symbolically & analytically ([`src/conversational_theory.py`](src/conversational_theory.py), [`experiments/verify_and_run_all.py`](experiments/verify_and_run_all.py)) | Proved in closed form & SymPy-verified |
| **Pure-NumPy Bilinear-LoRA & MC Suite** | Multi-turn fallible dialogue benchmark, central finite-difference gradient checks, Monte Carlo simulations ([`src/converse_cl_engine.py`](src/converse_cl_engine.py), [`tests/test_conversational_learning.py`](tests/test_conversational_learning.py)) | Executed locally (pure NumPy/SciPy) |
| **Real-LLM GPU Protocol** | HuggingFace `transformers` + `peft` LoRA (`Qwen2.5-1.5B-Instruct` / `Qwen3-1.7B`), out-of-turn `VilleMDLGate`, 80/20 entropy-masked `FG-CSD`, diagonal Fisher ([`notebooks/colab_converse_cl_real_llm.ipynb`](notebooks/colab_converse_cl_real_llm.ipynb)) | **Unexecuted locally** (Colab T4/L4 GPU protocol) |

---

## Empirical Summary (Pure-NumPy Bilinear-LoRA Benchmark)

> **Note:** Populate the cells below directly from [`experiments/verified_results.json`](experiments/verified_results.json) after running `verify_and_run_all.py`.

See [`paper/main.pdf`](paper/main.pdf) for the full COLT/ICML-grade monograph (**4 Theorems + Proposition 5**, proofs, tables, and vector figures).

| Method | New Skill Acc | Old Skill Retention | OOD Deliberation Acc | Sycophancy Rejection | Net Intelligence Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `static_base` | `0.0056` | `1.0000` | `0.3000` | `1.0000` | `+0.0000` (Intel `0.5617`) |
| `naive_online_sft` | `0.1222` | `0.1500` | `0.1313` | `0.9167` | `-0.2704` (Intel `0.2913`) |
| `ungated_opcd` | `0.0611` | `0.1667` | `0.0688` | `0.8667` | `-0.3062` (Intel `0.2554`) |
| **`converse_cl` (Ours)** | **`0.8444`** | **`1.0000`** | **`0.9188`** | **`1.0000`** | **`+0.3754` (Intel `0.9371`)** |

---

## Run Locally (from Repository Root)

```bash
python conversational_continual_learning/experiments/verify_and_run_all.py
python -m unittest discover -s conversational_continual_learning/tests -v
python conversational_continual_learning/paper/check_latex.py
```
