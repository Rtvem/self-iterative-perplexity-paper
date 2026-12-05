#!/usr/bin/env python3
"""Plug-and-play Practical Deployment Calibrator for CLRA-32B (Theorem 4.2(a-b) & tab:excluded_known #5, #10, #11).

Ingests real JSONL rollout evaluation logs (from vLLM, SGLang, Ollama, LiveCodeBench, SWE-bench,
or BFCL) or runs a self-contained CPU demo to compute:
  1. Unbiased U-statistic / ANOVA intra-class correlation (rho) and power-law exponent (a),
     eliminating the (1 - rho)/K small-K upward bias of naive prompt variance (tab:excluded_known #11 / ex-Thm 4.12a).
  2. Exact Pass@1 vs. Pass@K crossover diagnosis comparing Base vs. RLVR checkpoints (Theorem 4.2(b)),
     flagging mode sharpening with concrete DAPO / Clip-Cov / Fixed-Anchor recommendations.
  3. Distribution-free finite-sample Clopper-Pearson 95% Soundness Barrier GO/NO-GO gate
     and required invalid audit sample complexity N0 (Theorem 4.2(a) & tab:excluded_known #11).
  4. Autoregressive logit-perturbation / INT4 quantization KL budget & Top-p/Min-p truncation
     support-loss audit (tab:excluded_known #10 / ex-Thm 4.11a-b), plus Donsker-Varadhan CoT length tax.

Zero GPU, zero PyTorch, and zero network calls required (pure NumPy + Python stdlib; optional SciPy).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fixed_anchor_kl import estimate_cot_length_kl_tax

try:
    from scipy.stats import beta as _scipy_beta  # type: ignore
except ImportError:  # pragma: no cover - covered via fallback test
    _scipy_beta = None


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _binom_cdf_pure(k: int, n: int, p: float) -> float:
    """Exact log-space Binomial CDF sum_{i=0}^k C(n,i) p^i (1-p)^(n-i) without SciPy."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    lp = math.log(p)
    lq = math.log1p(-p)
    terms = [_log_comb(n, i) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def clopper_pearson_ci(
    k: int,
    n: int,
    alpha_one_sided: float = 0.05 / 3.0,
) -> Tuple[float, float]:
    """Exact finite-sample one-sided Clopper-Pearson (lower, upper) bounds at confidence 1 - alpha_one_sided."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"Expected 0 <= k <= n, got k={k}, n={n}")

    if _scipy_beta is not None:
        low = 0.0 if k == 0 else float(_scipy_beta.ppf(alpha_one_sided, k, n - k + 1))
        high = 1.0 if k == n else float(_scipy_beta.ppf(1.0 - alpha_one_sided, k + 1, n - k))
        return (low, high)

    # Pure-Python bisection on Binomial survival / CDF (monotone in p)
    if k == 0:
        low = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            # P(Bin(n, mid) >= k) = 1 - P(Bin(n, mid) <= k - 1)
            sf = 1.0 - _binom_cdf_pure(k - 1, n, mid)
            if sf < alpha_one_sided:
                lo = mid
            else:
                hi = mid
        low = lo

    if k == n:
        high = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = _binom_cdf_pure(k, n, mid)
            if cdf > alpha_one_sided:
                lo = mid
            else:
                hi = mid
        high = hi

    return (low, high)


def beta_bernoulli_pass_k(k: int, p: float, rho: float) -> float:
    """Exact Pass@K under Beta-Bernoulli correlation (Theorem 4.2(b))."""
    if k <= 0:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if rho <= 1e-12:
        return 1.0 - (1.0 - p) ** k
    if rho >= 1.0 - 1e-12:
        return p
    a = p * (1.0 - rho) / rho
    b = (1.0 - p) * (1.0 - rho) / rho
    log_fail = (
        math.lgamma(a + b)
        + math.lgamma(b + k)
        - math.lgamma(b)
        - math.lgamma(a + b + k)
    )
    return float(1.0 - math.exp(log_fail))


def _unbiased_rho_point(outcomes_2d: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Compute (p_hat, sigma_p2_u, vtot_u, rho_u, rho_naive) on a balanced M x K binary array."""
    M, K = outcomes_2d.shape
    y = outcomes_2d.astype(np.float64)
    S = np.sum(y, axis=1)
    y_bar = S / K
    p_hat = float(np.mean(y_bar))

    q_within = float(np.mean(S * (S - 1.0) / (K * (K - 1.0))))
    sum_y = float(np.sum(y_bar))
    q_between = float((sum_y * sum_y - float(np.sum(y_bar * y_bar))) / (M * (M - 1.0)))

    sigma_p2 = q_within - q_between
    v_tot = p_hat - q_between
    if v_tot <= 1e-12:
        rho_u = 0.0
        rho_naive = 0.0
    else:
        rho_u = float(np.clip(sigma_p2 / v_tot, 0.0, 1.0))
        var_naive = float(np.var(y_bar, ddof=1))
        rho_naive = float(np.clip(var_naive / v_tot, 0.0, 1.0))
    return p_hat, sigma_p2, v_tot, rho_u, rho_naive


def estimate_unbiased_rho(
    outcomes_2d: np.ndarray,
    n_bootstrap: int = 400,
    seed: int = 0,
    ks_preview: Sequence[int] = (1, 4, 8, 16, 32, 64),
) -> Dict[str, Any]:
    """Unbiased U-statistic / ANOVA estimator of p_L, rho, and power-law a (tab:excluded_known #11 / ex-Thm 4.12a)."""
    arr = np.asarray(outcomes_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix (M prompts x K rollouts), got shape {arr.shape}")
    M, K = arr.shape
    if M < 2 or K < 2:
        raise ValueError(f"Need M >= 2 prompts and K >= 2 rollouts per prompt, got M={M}, K={K}")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("outcomes_2d must contain only binary 0/1 values")

    p_hat, sigma_p2, v_tot, rho_u, rho_naive = _unbiased_rho_point(arr)

    if p_hat <= 0.0 or p_hat >= 1.0 or rho_u <= 1e-12:
        a_hat = math.inf
        b_hat = math.inf
    else:
        a_hat = float(p_hat * (1.0 - rho_u) / rho_u)
        b_hat = float((1.0 - p_hat) * (1.0 - rho_u) / rho_u)

    # Also compute equivalent ANOVA ICC(1) cross-check
    y_bar = np.mean(arr, axis=1)
    msb = float(K / (M - 1.0) * np.sum((y_bar - p_hat) ** 2))
    msw = float(np.sum((arr - y_bar[:, None]) ** 2) / (M * (K - 1.0)))
    denom_anova = msb + (K - 1.0) * msw
    rho_anova = 0.0 if denom_anova <= 1e-12 else float(np.clip((msb - msw) / denom_anova, 0.0, 1.0))

    # Prompt-cluster bootstrap 95% CI
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        p_boots = np.empty(n_bootstrap, dtype=np.float64)
        rho_boots = np.empty(n_bootstrap, dtype=np.float64)
        a_boots: List[float] = []
        for b_idx in range(n_bootstrap):
            idx = rng.integers(0, M, size=M)
            sub = arr[idx]
            pb, _, _, rb, _ = _unbiased_rho_point(sub)
            p_boots[b_idx] = pb
            rho_boots[b_idx] = rb
            if 0.0 < pb < 1.0 and rb > 1e-6:
                a_boots.append(pb * (1.0 - rb) / rb)

        p_ci = [float(np.quantile(p_boots, 0.025)), float(np.quantile(p_boots, 0.975))]
        rho_ci = [float(np.quantile(rho_boots, 0.025)), float(np.quantile(rho_boots, 0.975))]
        a_ci = (
            [float(np.quantile(a_boots, 0.025)), float(np.quantile(a_boots, 0.975))]
            if len(a_boots) >= 20
            else [a_hat, a_hat]
        )
    else:
        p_ci = [p_hat, p_hat]
        rho_ci = [rho_u, rho_u]
        a_ci = [a_hat, a_hat]

    pass_k_curve = {f"pass@{int(k)}": round(beta_bernoulli_pass_k(int(k), p_hat, rho_u), 4) for k in ks_preview}

    return {
        "M_prompts": M,
        "K_rollouts": K,
        "p_hat": round(p_hat, 6),
        "p_ci95": [round(p_ci[0], 4), round(p_ci[1], 4)],
        "sigma_p2_unbiased": round(sigma_p2, 6),
        "v_tot_unbiased": round(v_tot, 6),
        "rho_unbiased": round(rho_u, 6),
        "rho_anova_check": round(rho_anova, 6),
        "rho_naive_biased": round(rho_naive, 6),
        "rho_ci95": [round(rho_ci[0], 4), round(rho_ci[1], 4)],
        "a_power_law": round(a_hat, 4) if math.isfinite(a_hat) else math.inf,
        "b_beta": round(b_hat, 4) if math.isfinite(b_hat) else math.inf,
        "a_ci95": [round(a_ci[0], 4), round(a_ci[1], 4)] if all(math.isfinite(x) for x in a_ci) else [a_hat, a_hat],
        "pass_k_curve": pass_k_curve,
    }


def certify_soundness_barrier(
    n_p_pass: int,
    n_p_total: int,
    n_fp: int,
    n_invalid: int,
    n_fn: int,
    n_valid: int,
    p_F: float = 0.699,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Exact finite-sample 95% Soundness Barrier GO/NO-GO deployment gate (Theorem 4.2(a) & tab:excluded_known #11)."""
    if not (0.0 < p_F < 1.0):
        raise ValueError(f"p_F must lie in (0, 1), got {p_F}")
    alpha_one = alpha / 3.0

    pL_pt = n_p_pass / max(1, n_p_total)
    fp_pt = n_fp / max(1, n_invalid)
    fn_pt = n_fn / max(1, n_valid)

    pL_lcb, _ = clopper_pearson_ci(n_p_pass, n_p_total, alpha_one_sided=alpha_one)
    _, fp_ucb = clopper_pearson_ci(n_fp, n_invalid, alpha_one_sided=alpha_one)
    _, fn_ucb = clopper_pearson_ci(n_fn, n_valid, alpha_one_sided=alpha_one)

    def _crit(p_l: float, eta_fn: float) -> float:
        if p_l <= 0.0:
            return 0.0
        if p_l >= 1.0:
            return 1.0
        return (1.0 - eta_fn) * (p_l / (1.0 - p_l)) * ((1.0 - p_F) / p_F)

    crit_pt = _crit(pL_pt, fn_pt)
    crit_lcb = _crit(pL_lcb, fn_ucb)
    passes_go = bool(fp_ucb < crit_lcb and pL_lcb > 0.0)

    def _ceiling(p_l: float, eta_fp: float, eta_fn: float) -> float:
        num = p_l * (1.0 - eta_fn)
        den = num + (1.0 - p_l) * eta_fp
        return 0.0 if den <= 0.0 else min(1.0, num / den)

    ceil_pt = _ceiling(pL_pt, fp_pt, fn_pt)
    ceil_lcb = _ceiling(pL_lcb, fp_ucb, fn_ucb)

    def _k_star(p_l: float, eta_fp: float, eta_fn: float) -> Optional[int]:
        if _ceiling(p_l, eta_fp, eta_fn) <= p_F + 1e-12:
            return None
        accept_prob = p_l * (1.0 - eta_fn) + (1.0 - p_l) * eta_fp
        k = 1
        while k <= 2048:
            ps = _ceiling(p_l, eta_fp, eta_fn) * (1.0 - (1.0 - accept_prob) ** k)
            if ps >= p_F:
                return k
            k += 1
        return None

    # Exact minimum zero-FP audit size N0_zero and Hoeffding bound
    n0_zero_min = (
        math.ceil(math.log(3.0 / alpha) / (-math.log(1.0 - min(crit_lcb, 0.999999))))
        if crit_lcb > 0.0
        else None
    )
    margin = crit_lcb - fp_pt
    n0_hoeff = math.ceil(math.log(3.0 / alpha) / (2.0 * margin * margin)) if margin > 0.0 else None

    # tab:excluded_known #5 (ex-Thm 4.6) minimum rollout floor n_min for extinction probability <= 5%
    n_min_floor: Optional[int] = None
    if fp_pt + fn_pt < 1.0 - 1e-9 and pL_pt > 0.0 and fp_pt > 0.0:
        w = (1.0 - fn_pt) / fp_pt
        if w > 1.0 + 1e-12:
            n_min_floor = max(1, math.ceil(math.log(1.0 / 0.05) / (pL_pt * math.log(w))))
    elif fp_pt == 0.0 and fn_pt < 1.0 and pL_pt > 0.0:
        n_min_floor = 1

    return {
        "decision": "GO" if passes_go else "NO_GO",
        "alpha_joint": alpha,
        "target_pF": p_F,
        "point": {
            "p_L": round(pL_pt, 4),
            "eta_fp": round(fp_pt, 4),
            "eta_fn": round(fn_pt, 4),
            "eta_fp_crit": round(crit_pt, 4),
            "asymptotic_ceiling": round(ceil_pt, 4),
            "K_star": _k_star(pL_pt, fp_pt, fn_pt),
            "n_min_survival": n_min_floor,
        },
        "certified_bounds": {
            "p_L_lcb": round(pL_lcb, 4),
            "eta_fp_ucb": round(fp_ucb, 4),
            "eta_fn_ucb": round(fn_ucb, 4),
            "eta_fp_crit_lcb": round(crit_lcb, 4),
            "certified_ceiling": round(ceil_lcb, 4),
            "K_star_certified": _k_star(pL_lcb, fp_ucb, fn_ucb),
        },
        "sample_requirements": {
            "n0_audited_invalid": n_invalid,
            "n0_zero_fp_min": n0_zero_min,
            "n0_hoeffding_at_observed_fp": n0_hoeff,
        },
    }


def audit_quantization_and_truncation(
    eps_q: float,
    cot_tokens: int,
    top_p_tail_eps: float = 0.05,
    valid_tail_eps: float = 0.002,
) -> Dict[str, Any]:
    """Autoregressive quantization KL & Top-p truncation support-loss audit (tab:excluded_known #10 / ex-Thm 4.11a-b)."""
    if eps_q < 0.0:
        raise ValueError("eps_q must be nonnegative")
    if cot_tokens < 1:
        raise ValueError("cot_tokens must be >= 1")
    if not (0.0 <= top_p_tail_eps < 1.0 and 0.0 <= valid_tail_eps < 1.0):
        raise ValueError("Tail truncation masses must lie in [0, 1)")

    step_kl_ub = 0.5 * (eps_q ** 2)
    traj_kl_ub = cot_tokens * step_kl_ub
    pinsker_drift_ub = 0.5 * math.sqrt(cot_tokens) * eps_q

    top_p_step_kl = -math.log1p(-top_p_tail_eps)
    compounded_support_loss = 1.0 - (1.0 - valid_tail_eps) ** cot_tokens

    return {
        "eps_q_linf": round(eps_q, 6),
        "cot_tokens_T": int(cot_tokens),
        "step_kl_popoviciu_ub_nats_per_tok": round(step_kl_ub, 6),
        "step_kl_popoviciu_ub_nats": round(step_kl_ub, 6),
        "trajectory_kl_ub_nats": round(traj_kl_ub, 4),
        "pinsker_pass1_drift_ub": round(pinsker_drift_ub, 4),
        "top_p_step_reverse_kl_nats": round(top_p_step_kl, 5),
        "compounded_valid_support_loss_zeta_eff": round(compounded_support_loss, 4),
        "exceeds_10pp_pinsker_traj_budget": bool(traj_kl_ub > 0.02),
        "exceeds_parity_traj_kl_05215": bool(traj_kl_ub > 0.5215),
        "exceeds_per_token_kl_gate_006": bool(step_kl_ub > 0.06),
        "recommend_min_p_decoding": bool(compounded_support_loss > 0.10),
    }


def predict_pass_k_crossover(
    base_stats: Dict[str, Any],
    rlvr_stats: Dict[str, Any],
    max_k: int = 256,
) -> Dict[str, Any]:
    """Diagnose unique Pass@1 / Pass@K inversion crossover (Theorem 4.2(b))."""
    p0 = float(base_stats["p_hat"])
    rho0 = float(base_stats["rho_unbiased"])
    a0 = float(base_stats["a_power_law"])
    p1 = float(rlvr_stats["p_hat"])
    rho1 = float(rlvr_stats["rho_unbiased"])
    a1 = float(rlvr_stats["a_power_law"])

    # Determine crossover between whichever checkpoint has higher p_hat at K=1 vs tail exponent a
    # Specifically evaluate exact pass@K from K=1..max_k
    k_cross: Optional[int] = None
    j_star: Optional[float] = None
    pass0 = [beta_bernoulli_pass_k(k, p0, rho0) for k in range(1, max_k + 1)]
    pass1 = [beta_bernoulli_pass_k(k, p1, rho1) for k in range(1, max_k + 1)]

    if p1 > p0 and math.isfinite(a0) and math.isfinite(a1) and a1 < a0:
        regime = "SHARPENED_INVERSION_RISK"
        b0 = float(base_stats["b_beta"])
        b1 = float(rlvr_stats["b_beta"])
        j_star = round((a1 * b0 - a0 * b1) / (a0 - a1), 3)
        for idx, (v0, v1) in enumerate(zip(pass0, pass1), start=1):
            if v1 <= v0:
                k_cross = idx
                break
        recommendation = (
            "Diversity loss detected (a1 < a0): enable DAPO Clip-Higher + Dynamic Sampling "
            "or Clip-Cov / KL-Cov with Fixed-Anchor KL (lambda ~ 0.08) so rho_1 remains below "
            f"{round(p1 / (p1 + a0), 4)}."
        )
    elif p1 >= p0 and (not math.isfinite(a1) or (math.isfinite(a0) and a1 >= a0)):
        regime = "UNIFORM_DOMINANCE"
        recommendation = "Healthy exploration preserved (a1 >= a0): RLVR uniformly dominates Base across all K."
    elif p1 <= p0:
        regime = "RLVR_PASS1_REGRESSION"
        recommendation = "RLVR Pass@1 dropped below Base: check KL ceiling, CoT length tax, or on-policy data quality."
    else:
        regime = "EXACT_IID_OR_BORDERLINE"
        recommendation = "Near-zero intra-class correlation; collect >= 8 rollouts/prompt if higher precision needed."

    return {
        "regime": regime,
        "base_p": round(p0, 4),
        "base_rho": round(rho0, 4),
        "base_a": a0 if math.isfinite(a0) else math.inf,
        "rlvr_p": round(p1, 4),
        "rlvr_rho": round(rho1, 4),
        "rlvr_a": a1 if math.isfinite(a1) else math.inf,
        "rho_diversity_threshold": round(p1 / (p1 + a0), 4) if math.isfinite(a0) and (p1 + a0) > 0 else 1.0,
        "j_star": j_star,
        "K_cross": k_cross,
        "pass_k_comparison": {
            f"K={k}": {"base": round(pass0[k - 1], 4), "rlvr": round(pass1[k - 1], 4)}
            for k in (1, 4, 8, 16, 32, 64)
            if k <= max_k
        },
        "recommendation": recommendation,
    }


def load_rollouts_jsonl(path: str | Path) -> Dict[str, Any]:
    """Load rollout evaluation records from a JSONL file grouped by prompt_id.

    Expected keys per line:
      - prompt_id: str or int
      - passed: bool or 0/1 (true ground-truth oracle V)
      - verifier_passed (optional): bool or 0/1 (candidate verifier V_hat)
      - think_tokens (optional): int/float CoT reasoning length
      - logit_span (optional): float max(delta) - min(delta) or 2*eps_q
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Rollout log not found: {p}")

    by_prompt: Dict[str, List[int]] = {}
    think_lengths: List[float] = []
    spans: List[float] = []
    n_valid = 0
    n_invalid = 0
    n_fp = 0
    n_fn = 0
    has_verifier = False

    with p.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "prompt_id" not in rec or "passed" not in rec:
                raise ValueError(f"{p}:{lineno} missing required keys 'prompt_id' and 'passed'")
            pid = str(rec["prompt_id"])
            truth = 1 if bool(rec["passed"]) else 0
            by_prompt.setdefault(pid, []).append(truth)

            if "verifier_passed" in rec and rec["verifier_passed"] is not None:
                has_verifier = True
                v_hat = 1 if bool(rec["verifier_passed"]) else 0
                if truth == 0:
                    n_invalid += 1
                    if v_hat == 1:
                        n_fp += 1
                else:
                    n_valid += 1
                    if v_hat == 0:
                        n_fn += 1

            if "think_tokens" in rec and rec["think_tokens"] is not None:
                think_lengths.append(float(rec["think_tokens"]))
            if "logit_span" in rec and rec["logit_span"] is not None:
                spans.append(float(rec["logit_span"]))

    eligible = [vals for vals in by_prompt.values() if len(vals) >= 2]
    if len(eligible) < 2:
        raise ValueError(f"Need >= 2 prompts with >= 2 rollouts each in {p}, found {len(eligible)}")
    k_bal = min(len(vals) for vals in eligible)
    outcomes_2d = np.array([vals[:k_bal] for vals in eligible], dtype=np.float64)

    all_outcomes = [v for vals in by_prompt.values() for v in vals]
    return {
        "outcomes_2d": outcomes_2d,
        "n_p_pass": int(sum(all_outcomes)),
        "n_p_total": int(len(all_outcomes)),
        "has_verifier": has_verifier,
        "n_fp": n_fp,
        "n_invalid": n_invalid,
        "n_fn": n_fn,
        "n_valid": n_valid,
        "mean_think_tokens": float(np.mean(think_lengths)) if think_lengths else None,
        "max_half_span_eps_q": 0.5 * float(np.max(spans)) if spans else None,
    }


def calibrate_jsonl(
    rollouts_path: str | Path,
    rlvr_rollouts_path: Optional[str | Path] = None,
    target_pf: float = 0.699,
    quant_eps: Optional[float] = None,
    cot_tokens: int = 1024,
    anchor_cot_mean: Optional[float] = None,
    anchor_cot_std: float = 1800.0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run full CLRA empirical calibration on JSONL rollout evaluation logs."""
    base_data = load_rollouts_jsonl(rollouts_path)
    base_rho = estimate_unbiased_rho(base_data["outcomes_2d"])

    report: Dict[str, Any] = {
        "base_correlation": base_rho,
    }

    if base_data["has_verifier"]:
        report["soundness_gate"] = certify_soundness_barrier(
            n_p_pass=base_data["n_p_pass"],
            n_p_total=base_data["n_p_total"],
            n_fp=base_data["n_fp"],
            n_invalid=base_data["n_invalid"],
            n_fn=base_data["n_fn"],
            n_valid=base_data["n_valid"],
            p_F=target_pf,
            alpha=alpha,
        )

    eff_eps = (
        quant_eps
        if quant_eps is not None
        else (base_data["max_half_span_eps_q"] if base_data["max_half_span_eps_q"] is not None else 0.020)
    )
    eff_cot = (
        int(round(base_data["mean_think_tokens"]))
        if base_data["mean_think_tokens"] is not None
        else cot_tokens
    )
    report["quantization_and_truncation"] = audit_quantization_and_truncation(
        eps_q=eff_eps,
        cot_tokens=max(1, eff_cot),
    )

    if anchor_cot_mean is not None and base_data["mean_think_tokens"] is not None:
        report["cot_length_dv_tax_nats"] = round(
            estimate_cot_length_kl_tax(base_data["mean_think_tokens"], anchor_cot_mean, anchor_cot_std),
            4,
        )

    if rlvr_rollouts_path is not None:
        rlvr_data = load_rollouts_jsonl(rlvr_rollouts_path)
        rlvr_rho = estimate_unbiased_rho(rlvr_data["outcomes_2d"])
        report["rlvr_correlation"] = rlvr_rho
        report["crossover_diagnosis"] = predict_pass_k_crossover(base_rho, rlvr_rho)
        if rlvr_data["has_verifier"]:
            report["rlvr_soundness_gate"] = certify_soundness_barrier(
                n_p_pass=rlvr_data["n_p_pass"],
                n_p_total=rlvr_data["n_p_total"],
                n_fp=rlvr_data["n_fp"],
                n_invalid=rlvr_data["n_invalid"],
                n_fn=rlvr_data["n_fn"],
                n_valid=rlvr_data["n_valid"],
                p_F=target_pf,
                alpha=alpha,
            )

    return report


def run_demo() -> Dict[str, Any]:
    """Run a realistic CPU calibration demo (ANOVA rho, Crossover, GO/NO-GO Gate, Quant KL)."""
    rng = np.random.default_rng(2026)

    # 1. Simulate Base 32B (M=80 prompts, K=8 rollouts, true p=0.22, rho=0.12)
    a0 = 0.22 * (1.0 - 0.12) / 0.12
    b0 = 0.78 * (1.0 - 0.12) / 0.12
    Y_base = rng.binomial(1, rng.beta(a0, b0, size=(80, 1)), size=(80, 8))
    base_stats = estimate_unbiased_rho(Y_base, seed=1)

    # 2. Simulate mode-sharpened RLVR (M=80 prompts, K=8 rollouts, p=0.38, rho=0.38)
    a1 = 0.38 * (1.0 - 0.38) / 0.38
    b1 = 0.62 * (1.0 - 0.38) / 0.38
    Y_rlvr = rng.binomial(1, rng.beta(a1, b1, size=(80, 1)), size=(80, 8))
    rlvr_stats = estimate_unbiased_rho(Y_rlvr, seed=2)

    crossover = predict_pass_k_crossover(base_stats, rlvr_stats)

    # 3. Finite-sample Clopper-Pearson GO/NO-GO gate: Noisy PRM vs Deterministic+PRM Cascade
    noisy_gate = certify_soundness_barrier(
        n_p_pass=132, n_p_total=600, n_fp=70, n_invalid=468, n_fn=20, n_valid=132, p_F=0.699
    )
    cascade_gate = certify_soundness_barrier(
        n_p_pass=140, n_p_total=600, n_fp=4, n_invalid=460, n_fn=24, n_valid=140, p_F=0.699
    )

    # 4. Quantization & Top-p audit at INT4 (eps_q=0.020) over T=1024 CoT tokens
    quant_audit = audit_quantization_and_truncation(eps_q=0.020, cot_tokens=1024)

    print(
        f"[Calibrator] Base rho_unbiased={base_stats['rho_unbiased']:.3f} vs naive={base_stats['rho_naive_biased']:.3f} "
        f"(p={base_stats['p_hat']:.3f}, a0={base_stats['a_power_law']})"
    )
    print(
        f"[Crossover ] Regime={crossover['regime']} | RLVR rho={rlvr_stats['rho_unbiased']:.3f}, "
        f"a1={rlvr_stats['a_power_law']}, predicted K_cross={crossover['K_cross']}"
    )
    print(
        f"[Soundness ] Noisy PRM => {noisy_gate['decision']} (eta_fp_ucb={noisy_gate['certified_bounds']['eta_fp_ucb']:.3f} "
        f"> crit_lcb={noisy_gate['certified_bounds']['eta_fp_crit_lcb']:.3f}) | "
        f"Cascade => {cascade_gate['decision']} (K*_cert={cascade_gate['certified_bounds']['K_star_certified']}, "
        f"zero-FP N0>={cascade_gate['sample_requirements']['n0_zero_fp_min']})"
    )
    print(
        f"[Quant/TopP] INT4(eps=0.020, T=1024): traj_KL<={quant_audit['trajectory_kl_ub_nats']:.4f} nats, "
        f"Pinsker_drift<={quant_audit['pinsker_pass1_drift_ub']:.3f}, "
        f"Top-p support loss={quant_audit['compounded_valid_support_loss_zeta_eff']:.1%} "
        f"(min_p_recommended={quant_audit['recommend_min_p_decoding']})"
    )
    return {
        "base_stats": base_stats,
        "rlvr_stats": rlvr_stats,
        "crossover": crossover,
        "noisy_gate": noisy_gate,
        "cascade_gate": cascade_gate,
        "quant_audit": quant_audit,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Practical finite-sample calibrator for CLRA-32B (ANOVA rho, Crossover, GO/NO-GO Soundness Gate, Quant KL)."
    )
    parser.add_argument("--rollouts", type=str, help="Path to JSONL rollout evaluation log.")
    parser.add_argument("--rlvr-rollouts", type=str, default=None, help="Optional RLVR JSONL log to diagnose Pass@1/Pass@K crossover.")
    parser.add_argument("--target-pf", type=float, default=0.699, help="Frontier target p_F (default: 0.699 FrontierSWE v2).")
    parser.add_argument("--quant-eps", type=float, default=None, help="Per-step logit perturbation bound eps_q (default: 0.020 INT4).")
    parser.add_argument("--cot-tokens", type=int, default=1024, help="Assumed CoT tokens T when absent from JSONL.")
    parser.add_argument("--anchor-cot", type=float, default=None, help="Anchor mean CoT tokens for Donsker-Varadhan length-tax check.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Joint family-wise Soundness Gate error alpha (default: 0.05).")
    parser.add_argument("--json-out", type=str, default=None, help="Optional output path for structured JSON calibration report.")
    parser.add_argument("--demo", action="store_true", help="Run self-contained CPU calibration demo.")
    args = parser.parse_args(argv)

    if args.demo or not args.rollouts:
        res = run_demo()
    else:
        res = calibrate_jsonl(
            rollouts_path=args.rollouts,
            rlvr_rollouts_path=args.rlvr_rollouts,
            target_pf=args.target_pf,
            quant_eps=args.quant_eps,
            cot_tokens=args.cot_tokens,
            anchor_cot_mean=args.anchor_cot,
            alpha=args.alpha,
        )
        print(json.dumps(res, indent=2))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
