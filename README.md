# On the Information Geometry of Self-Iterative Language Models

**Perplexity Paradoxes, Spectral Anchor Stability, and Verifier-Amplified 32B Parity with Frontier Systems**

*Darwin Research Initiative — Independent Systems & Mathematical Alignment Lab*  
*November 29, 2026 · MSC 2020: `68T05, 62B10, 94A17, 68Q87, 65F55`*

[![Compiled Paper (PDF)](https://img.shields.io/badge/Paper-main.pdf%20(23%20pages)-b31b1b.svg)](main.pdf)
[![Full Markdown](https://img.shields.io/badge/Reader-PAPER__FULL.md-0366d6.svg)](PAPER_FULL.md)
[![Guide Français](https://img.shields.io/badge/Guide-README__FR.md-2ea44f.svg)](README_FR.md)

---

## Quick Links

- **Publication-Ready PDF (23 pages):** [`main.pdf`](main.pdf)
- **LaTeX Source & Bibliography:** [`main.tex`](main.tex) · [`references.bib`](references.bib)
- **Full Readable Edition (Markdown + KaTeX):** [`PAPER_FULL.md`](PAPER_FULL.md)
- **Guide de synthèse en français :** [`README_FR.md`](README_FR.md)
- **Symbolic & Monte Carlo Verification Suite:** [`verify_theorems.py`](verify_theorems.py) · [`verified_tables.json`](verified_tables.json) · [`check_latex.py`](check_latex.py)

---

## Abstract & Core Theorems

This paper unifies two seemingly contradictory self-iteration regimes—unverified *model collapse* versus verified reasoning gains accompanied by rising unconstrained perplexity—within a single information-geometric framework, and derives constructive architectural requirements for a local **32B** model (`CLRA-32B`) to match frontier systems such as **Claude Fable 5.2** on verifiable reasoning, coding, and software engineering tasks.

All **seven theorems** (plus **Corollary 4.4**) include self-contained proofs in [`main.tex`](main.tex) and programmatic symbolic (`SymPy`) + Monte Carlo (`NumPy`/`SciPy`) checks in [`verify_theorems.py`](verify_theorems.py):

| Theorem | Topic | Key Exact Result |
|---|---|---|
| **Theorem 4.1** | Finite-Sample Gaussian Collapse | Exact closed-form $\mathbb{E}[D_{\mathrm{KL}}(P^* \| \hat{P}_t)]$ under unbiased resampling; geometric divergence at rate $((n-1)/(n-d-2))^t$. |
| **Theorem 4.2** | Discrete Replacement vs.\ Accumulation | Pure replacement collapses Gini–Simpson diversity at $(1-1/n)^t D_2^*$; real-anchor accumulation enforces uniform floor $(1-1/n_0)^2 D_2^*$ for all $t \ge 0$. |
| **Theorem 4.3** & **Cor. 4.4** | The Perplexity Paradox & CoT Compression | Logistic task accuracy growth paired simultaneously with lower verified perplexity ($\mathrm{PPL}_V \to A_0 \mathrm{PPL}_{V,0}$) and exponential divergence of generic cross-entropy; off-policy short CoT truncation. |
| **Theorem 4.5** | Noisy Verifiers, Hacks & Fixed-Anchor KL | Sharp phase transition at $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$, exponential hack takeover when $q_H > 1-\eta_{\mathrm{FN}}$, and global perplexity ceiling $D_{\mathrm{KL}}(P_t\|P_0) < 1/\lambda$ only under a frozen anchor $P_0$. |
| **Theorem 4.6** | Spectral TSV-M & Optimal Scale $s^*$ | Polar orthogonalization eliminates cross-task interference, equalizes domain spectral energy ($1/M$), and predicts an interior quadratic-KL optimal merge scale $s^* \in (0,1)$. |
| **Theorem 4.7** | 32B vs.\ Frontier Parity & Soundness Barrier | Finite-$K$ parity probability $P_{\mathrm{solve}}(K)$, sharp Soundness Barrier $\eta_{\mathrm{FP}}^{\mathrm{crit}}$, cascaded deterministic+neural amplification, $O(H/q_L \log H)$ vs.\ $q_L^{-H}$ horizon separation ($63.1\times$ at $H=20$), and zero-support bound $1-\zeta(P_L)$. |
| **Theorem 4.8** | CoT Obfuscation Selection | Penalizing a prose CoT monitor ($-\gamma M$) amplifies obfuscated over visible hacks by $\exp(\gamma/\lambda)$ while leaving obfuscated-hack-to-valid odds strictly invariant. |

---

## Visual Overview

### Model Collapse vs.\ The Perplexity Paradox (Theorems 4.1–4.3)
![Model Collapse and the Perplexity Paradox](figures/fig1_collapse_and_perplexity_paradox.png)

### Local 32B vs.\ Claude Fable 5.2 Parity & Horizon Separation (Theorem 4.7)
![Local 32B Parity vs Claude Fable 5.2](figures/fig4_32b_vs_fable52_equivalence.png)

---

## Reproducibility

```bash
# 1. Symbolically & numerically verify all theorems and regenerate figures/ + verified_tables.json
python -u verify_theorems.py

# 2. Run structural LaTeX / BibTeX integrity checks
python -u check_latex.py

# 3. Compile main.tex -> main.pdf (Tectonic or standard LaTeX toolchain)
tectonic main.tex
# or: pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Requirements for [`verify_theorems.py`](verify_theorems.py): Python 3.10+ with `numpy`, `scipy`, `sympy`, and `matplotlib`.

---

## Citation

```bibtex
@article{darwin2026informationgeometry,
  title   = {On the Information Geometry of Self-Iterative Language Models: Perplexity Paradoxes, Spectral Anchor Stability, and Verifier-Amplified 32B Parity with Frontier Systems},
  author  = {{Darwin Research Initiative}},
  year    = {2026},
  month   = {November},
  note    = {Independent Systems \& Mathematical Alignment Lab}
}
```
