# On the Information Geometry of Self-Iterative Language Models

**Perplexity Paradoxes, Spectral Anchor Stability, and Verifier-Amplified 32B Parity with Frontier Systems**

*Darwin Research Initiative — Independent Systems & Mathematical Alignment Lab*  
*November 29, 2026 · MSC 2020: `68T05, 62B10, 94A17, 68Q87, 65F55`*

[![Compiled Paper (PDF)](https://img.shields.io/badge/Paper-main.pdf%20(12%20Theorems)-b31b1b.svg)](main.pdf)
[![Full Markdown](https://img.shields.io/badge/Reader-PAPER__FULL.md-0366d6.svg)](PAPER_FULL.md)
[![Guide Français](https://img.shields.io/badge/Guide-README__FR.md-2ea44f.svg)](README_FR.md)
[![Toolkit](https://img.shields.io/badge/Toolkit-CLRA--32B%20Primitives-6f42c1.svg)](toolkit/)

---

## Quick Links

- **Publication-Ready Paper (PDF):** [`main.pdf`](main.pdf)
- **LaTeX Source & Verified Bibliography (`40` entries):** [`main.tex`](main.tex) · [`references.bib`](references.bib)
- **Full Readable Edition (Markdown + KaTeX):** [`PAPER_FULL.md`](PAPER_FULL.md)
- **Guide de synthèse en français :** [`README_FR.md`](README_FR.md)
- **Plug-and-Play Engineering Toolkit:** [`toolkit/`](toolkit/) · [`tests/test_toolkit.py`](tests/test_toolkit.py)
- **Symbolic / Markov / Monte Carlo Verification Suite:** [`verify_theorems.py`](verify_theorems.py) · [`verified_tables.json`](verified_tables.json) · [`check_latex.py`](check_latex.py)

---

## Scope & Epistemic Transparency

- **What is strictly proved & machine-verified (`verify_theorems.py`):** All **12 mathematical theorems** (`Theorems 4.1–4.12`) with closed-form derivations, symbolic SymPy identities, exact Markov linear-system solves `(I - Q)h = r`, 32-point Gauss–Legendre checks, and large-$N$ Monte Carlo cross-checks.
- **What is empirically measured:** Weight-training ablations, KL early-stop boundaries (`0.06170` vs `0.04459`), CoT length compression (`5487.5 -> 4568`), TSV-M positive scale optima (`s = +0.5/+0.8` peaking at `85.0%` HardCode-20), and live multi-turn BFCL/PyDebug trajectories are audited directly on **`Qwen3.5-9B`** (campaigns *Darwin-R4 / R4.1 / R4.2*).
- **What is an analytical blueprint:** All `CLRA-32B` vs.\ **Claude Fable 5.2** numbers are exact mathematical calibration curves derived from Theorems 4.4, 4.8, 4.9, 4.11, and 4.12 under published Fable 5.2 benchmark rates and verified open-weight `32B` + `7B` stacks (`Qwen3-32B`, `DeepSeek-R1-Distill-Qwen-32B`, `Qwen2.5-Math-PRM-7B`, `GenPRM-7B`, `ThinkPRM`)—ready for hardware deployment and pre-flight JSONL auditing.

---

## The 12 Proved & Verified Theorems

| Theorem | Topic | Key Exact Result |
|---|---|---|
| **Theorem 4.1** | Finite-Sample Gaussian Collapse | Exact closed-form $\mathbb{E}[D_{\mathrm{KL}}(P^* \| \hat{P}_t)]$ under unbiased resampling; geometric divergence at rate $((n-1)/(n-d-2))^t$. |
| **Theorem 4.2** | Discrete Replacement vs.\ Accumulation | Pure replacement collapses Gini–Simpson diversity at $(1-1/n)^t D_2^*$; real-anchor accumulation enforces uniform floor $(1-1/n_0)^2 D_2^*$ for all $t \ge 0$. |
| **Theorem 4.3** | The Perplexity Paradox | Logistic accuracy growth paired with falling verified perplexity ($\mathrm{PPL}_V \to A_0 \mathrm{PPL}_{V,0}$) and exponential divergence of generic cross-entropy. |
| **Theorem 4.4** | KL Speed Limit & Donsker–Varadhan Tax | Pythagorean KL optimality (Csiszár); hitting Fable 5.2 ($p_F=0.699$) at $K=1$ from $p_0=0.22$ requires $B \ge 0.5215$ nats, while Darwin $B=0.06$ caps Pass@1 at $37.30\%$ ($30.63\%$ under R4 CoT length compression tax $0.1305$ nats/solve). |
| **Theorem 4.5** | Noisy Verifiers, Hacks & Fixed-Anchor KL | Phase transition at $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$, exponential hack takeover when $q_H > 1-\eta_{\mathrm{FN}}$, and uniform ceiling $D_{\mathrm{KL}}(P_t\|P_0) < 1/\lambda$ via frozen anchor $P_0$. |
| **Theorem 4.6** | Finite-Rollout Stochastic Survival | Non-asymptotic Binomial-selection supermartingale bound $P_{\mathrm{ext}} \le (w^{-n A_0}-w^{-n})/(1-w^{-n})$ extending Kimura's diffusion limit; $n_{\min}$ diverges as $(1-\eta_{\mathrm{FP}}-\eta_{\mathrm{FN}})^{-1}$ near the phase boundary. |
| **Theorem 4.7** | Spectral TSV-M & Optimal Scale $s^*$ | Löwdin polar orthogonalization eliminates cross-interference ($17.05 \to 1.41\times 10^{-13}$), equalizes domain spectral energy ($50/50$), and predicts interior quadratic-KL optimal merge scale $s^* \in (0,1)$. |
| **Theorem 4.8** | 32B Parity, Soundness Barrier & Horizon | Exact $P_{\mathrm{solve}}(K)$, sharp Soundness Barrier $\eta_{\mathrm{FP}}^{\mathrm{crit}}$, $63.1\times$ rollout reduction via process-level search at $H=20$, and zero-support ceiling $1-\zeta(P_L)$. |
| **Theorem 4.9** | Correlated Pass@$K$ & Correlated Cascades | Beta–Bernoulli model derives emergent $K^{-a}$ power laws, exact unique Pass@1/Pass@$K$ inversion crossover ($K_{\mathrm{cross}}=10$) for narrow RLVR, and distribution-free Fréchet–Hoeffding immunity for deterministic+neural cascades. |
| **Theorem 4.10** | CoT Obfuscation Selection | Direct CoT-monitor penalties ($-\gamma M$) amplify obfuscated vs.\ visible hacks by $\exp(\gamma/\lambda)$ while leaving hidden-hack-to-valid odds invariant. |
| **Theorem 4.11** | Practical Softmax Quantization & Entropy--Covariance | Exact Popoviciu quantization KL trajectory bound ($T\epsilon_q^2/2 \implies 0.2048$ nats calibrated INT4 at $T=1024$), compounded Top-$p$ support loss ($86.49\%$ at $T=1000, \varepsilon_{\mathcal{A}}=0.002$) motivating `Min-p`, and exact token entropy--covariance integral linking `DAPO`/`Clip-Cov` & Fixed-Anchor KL to $\rho$. |
| **Theorem 4.12** | Finite-Sample ANOVA $\hat{\rho}$ & GO/NO-GO Certificates | Exact unbiased U-statistic / ANOVA correlation estimator eliminating the $(1-\rho)/K$ small-$K$ upward bias ($0.5594 \to 0.1189$ at $K=2$), plus exact $95\%$ Clopper--Pearson Soundness Barrier GO/NO-GO gate ($N_0^{\mathrm{zero}}=38$--$57$ audited invalid traces). |

---

## Visual Overview

### Practical Quantization Bounds & Finite-Sample Calibration (Theorems 4.11 & 4.12)
![Practical Deployment Theory: Quantization KL, Unbiased ANOVA Rho, and Sample Complexity](figures/fig6_practical_calibration_and_quantization.png)

### Deep Information-Stochastic Laws (Theorems 4.4, 4.6, 4.9)
![KL Speed Limit, Finite-Rollout Extinction, and Pass@K Crossover](figures/fig5_kl_duality_extinction_and_crossover.png)

### Model Collapse vs.\ The Perplexity Paradox (Theorems 4.1–4.3)
![Model Collapse and the Perplexity Paradox](figures/fig1_collapse_and_perplexity_paradox.png)

### Local 32B vs.\ Claude Fable 5.2 Parity & Horizon Separation (Theorem 4.8)
![Local 32B Parity vs Claude Fable 5.2](figures/fig4_32b_vs_fable52_equivalence.png)

---

## Plug-and-Play Engineering Toolkit (`toolkit/`)

Everything you need to apply these theorems immediately to LoRA fine-tuning, PEFT merging, and local test-time compute—with zero GPU required to run the demos/tests and clean PyTorch/HF `.safetensors` compatibility:

### 1. One-Command Quickstart (Runs All 3 Modules End-to-End)
```bash
pip install -r requirements.txt
python toolkit/quickstart_demo.py
python -m unittest discover -s tests -v
```

### 2. Norm-Equalized Polar TSV-M for PEFT LoRA `.safetensors` ([`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py))
Eliminates cross-adapter interference via fast $O((d_{\mathrm{out}}+d_{\mathrm{in}}) r^2)$ QR-SVD + Löwdin polar factors without materializing dense matrices, equalizes Frobenius energy skew (e.g., 90/10 $\to$ 50/50), and outputs a valid HF PEFT folder:
```bash
python -m toolkit.tsvm_lora_merge \
  --adapters ./adapters/code_lora ./adapters/agent_lora \
  --output ./adapters/merged_tsvm_s065 \
  --scale 0.65 --equalize-norm
```
Or in Python:
```python
from toolkit.tsvm_lora_merge import merge_peft_adapters

report = merge_peft_adapters(
    ["./adapters/code_lora", "./adapters/agent_lora"],
    "./adapters/merged_tsvm",
    equalize_norm=True,
    scale=0.65,  # target interior quadratic-KL s* (Theorem 4.7(d))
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

---

## Reproducing Paper Proofs & PDF

```bash
# 1. Verify all 12 theorems symbolically & numerically and regenerate figures/ + verified_tables.json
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
  title   = {On the Information Geometry of Self-Iterative Language Models: Perplexity Paradoxes, Spectral Anchor Stability, and Verifier-Amplified 32B Parity with Frontier Systems},
  author  = {{Darwin Research Initiative}},
  year    = {2026},
  month   = {November},
  note    = {Independent Systems \& Mathematical Alignment Lab}
}
```
