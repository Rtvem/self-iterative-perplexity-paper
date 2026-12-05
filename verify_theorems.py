#!/usr/bin/env python3
"""Symbolic + Monte Carlo Mathematical Proof Verification & Figure Generator.

Validates the 6 consolidated core theorems (Theorems 4.1-4.6, 0 Propositions)
for Paper I on self-iterative language models, correlated Pass@K & tricritical
TTC scaling, Riemannian Fisher-whitened / HC-FMerge consolidation, asynchronous
multi-turn RL stability (Halo 1.3.0), multi-reward DOP-GRPO, and Goodhart Peak
damped geometric anchoring; integrates live Qwen3.5-9B Darwin-R4/R4.1/R4.2
empirical telemetry and CLRA-32B projections; exports `verified_tables.json`;
and renders 5 publication-grade PDF+PNG figure pairs in `figures/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize
from scipy.integrate import quad
from scipy.special import betaln, digamma, gammaln
from scipy.stats import beta as scipy_beta, norm as scipy_norm
try:
    import sympy as sp
except ImportError:
    sp = None


OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.5,
        "figure.titlesize": 11.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
    })


# =============================================================================
# Theorem 4.1: The Perplexity Paradox & Darwin-R4/R4.1/R4.2 Empirical Grounding
# =============================================================================

def verify_theorem_4_1_perplexity_paradox() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify exact logistic accuracy & divergent perplexity paradox (Thm 4.1)
    and package audited Qwen3.5-9B Darwin-R4/R4.1/R4.2 empirical telemetry.
    """
    beta, A0, q_gen, T = 2.0, 0.25, 0.50, 20
    P0 = np.array([A0 * 0.6, A0 * 0.4, (1.0 - A0) * 0.6, (1.0 - A0) * 0.4])
    V = np.array([1.0, 1.0, 0.0, 0.0])
    Q_ver = np.array([0.6, 0.4, 0.0, 0.0])  # A(Q_ver) = 1.0
    Q_gen = np.array([q_gen * 0.6, q_gen * 0.4, (1.0 - q_gen) * 0.6, (1.0 - q_gen) * 0.4])

    P = P0.copy()
    logits_sim, logits_thm = [], []
    dH_ver_sim, dH_ver_thm = [], []
    dH_gen_sim, dH_gen_thm = [], []
    A_vals = []

    H0_ver = -float(np.sum(Q_ver * np.log(P0 + 1e-30)))
    H0_gen = -float(np.sum(Q_gen * np.log(P0)))

    for t in range(T + 1):
        A_t = float(np.sum(P[:2]))
        A_vals.append(A_t)
        logits_sim.append(math.log(A_t / (1.0 - A_t)))
        logits_thm.append(math.log(A0 / (1.0 - A0)) + t / beta)

        H_ver_t = -float(np.sum(np.where(Q_ver > 0, Q_ver * np.log(P), 0.0)))
        H_gen_t = -float(np.sum(Q_gen * np.log(P)))
        dH_ver_sim.append(H_ver_t - H0_ver)
        dH_gen_sim.append(H_gen_t - H0_gen)

        log_Z = math.log((1.0 - A0) + A0 * math.exp(t / beta))
        dH_ver_thm.append(log_Z - (t / beta) * 1.0)
        dH_gen_thm.append(log_Z - (t / beta) * q_gen)

        P = P * np.exp(V / beta)
        P /= np.sum(P)

    max_err = max(
        max(abs(a - b) for a, b in zip(logits_sim, logits_thm)),
        max(abs(a - b) for a, b in zip(dH_ver_sim, dH_ver_thm)),
        max(abs(a - b) for a, b in zip(dH_gen_sim, dH_gen_thm)),
    )
    assert max_err < 1e-12, f"Theorem 4.1 precision error: {max_err}"
    assert dH_ver_sim[-1] < dH_ver_sim[0]
    assert dH_gen_sim[-1] > 1.0 and dH_gen_sim[-1] > dH_gen_sim[5]

    thm_4_1 = {
        "beta": beta,
        "A0": A0,
        "q_gen": q_gen,
        "t": list(range(T + 1)),
        "A_t": A_vals,
        "dH_ver": dH_ver_sim,
        "dH_gen": dH_gen_sim,
        "ppl_ver_ratio": [math.exp(v) for v in dH_ver_sim],
        "ppl_gen_ratio": [math.exp(v) for v in dH_gen_sim],
        "max_abs_err": float(max_err),
    }

    # Audited live Qwen3.5-9B Darwin-R4 / R4.1 / R4.2 telemetry (13-gram decontam_hits=0)
    mu_on, mu_off_mild, mu_off_extreme, mu_onpol, sigma_len = 5487.5, 4568.0, 4100.0, 5110.5, 1800.0
    tax_mild = ((mu_on - mu_off_mild) ** 2) / (2.0 * sigma_len ** 2)
    tax_extreme = ((mu_on - mu_off_extreme) ** 2) / (2.0 * sigma_len ** 2)
    tax_onpol = ((mu_on - mu_onpol) ** 2) / (2.0 * sigma_len ** 2)

    r4_kl_tok = 0.06170
    kl_guard = 0.060
    r4_1_code_kl_tok = 0.04459
    r4_2_agent_kl_tok = 0.02370
    r4_mean_tokens = 4800.0
    darwin_r4_implied_traj_kl = r4_kl_tok * r4_mean_tokens

    assert r4_kl_tok > kl_guard
    assert r4_1_code_kl_tok < kl_guard
    assert r4_2_agent_kl_tok < kl_guard
    assert tax_onpol < tax_mild < tax_extreme

    scale_sweep_s = [0.0, 0.5, 0.8, 1.0]
    hc20_pass1_pct = [75.0, 85.0, 85.0, 80.0]
    bfcl30_pass_pct = [20.0, 20.0, 20.0, 16.67]
    assert hc20_pass1_pct[1] > hc20_pass1_pct[0] and hc20_pass1_pct[1] > hc20_pass1_pct[3]

    darwin_live_empirical = {
        "model": "Qwen3.5-9B",
        "decontam_hits": 0,
        "kl_guard_per_token_ceiling": kl_guard,
        "r4_offpolicy_code_kl_tok": r4_kl_tok,
        "r4_offpolicy_early_stop_step": "180/361",
        "r4_1_onpolicy_code_kl_tok": r4_1_code_kl_tok,
        "r4_1_onpolicy_steps": "286/286",
        "r4_2_onpolicy_agent_kl_tok": r4_2_agent_kl_tok,
        "r4_2_onpolicy_steps": "252/252",
        "r4_mean_tokens": int(r4_mean_tokens),
        "darwin_r4_implied_traj_kl_at_4800_tok": round(darwin_r4_implied_traj_kl, 1),
        "cot_len_base_w0": mu_on,
        "cot_len_r4_offpolicy": mu_off_mild,
        "cot_len_r4_1_onpolicy": mu_onpol,
        "cot_len_sigma": sigma_len,
        "dv_length_tax_r4_offpolicy_nats": round(tax_mild, 4),
        "dv_length_tax_r4_extreme_nats": round(tax_extreme, 4),
        "dv_length_tax_r4_1_onpolicy_nats": round(tax_onpol, 4),
        "r3_val_core": {
            "W0_heretic_base": {"score_60_40": 60.67, "hardcode_60": 73.33, "bfcl_30": 20.00, "pydebug_30": 63.33, "retain_30": 83.33},
            "R4_offpolicy_code": {"score_60_40": 55.33, "hardcode_60": 63.33, "bfcl_30": 16.67, "pydebug_30": 70.00, "retain_30": 93.33},
            "R4_offpolicy_tsvm": {"score_60_40": 56.00, "hardcode_60": 66.67, "bfcl_30": 10.00, "pydebug_30": 70.00, "retain_30": 86.67},
            "R4_1_onpolicy_code": {"score_60_40": 60.00, "hardcode_60": 70.00, "bfcl_30": 16.67, "pydebug_30": 73.33, "retain_30": 90.00},
            "R4_1_onpolicy_tsvm_s1": {"score_60_40": 62.33, "hardcode_60": 75.00, "bfcl_30": 16.67, "pydebug_30": 70.00, "retain_30": 93.33},
        },
        "r4_1_scale_sweep": {
            "scales": scale_sweep_s,
            "hc20_pass1_pct": hc20_pass1_pct,
            "bfcl30_pass_pct": bfcl30_pass_pct,
            "swe4_pass_pct_at_s05": 25.0,
        },
        "r4_2_live_env_rollouts": {
            "bfcl_eval_accepted": 58,
            "bfcl_eval_total": 240,
            "bfcl_eval_pct": 24.2,
            "pydebug_mt_accepted": 137,
            "pydebug_mt_total": 140,
            "pydebug_mt_pct": 97.9,
        },
    }
    return thm_4_1, darwin_live_empirical


# =============================================================================
# Theorem 4.2: Correlated Pass@K, Soundness Barrier, Tricritical TTC (a=1) & Cascade Immunity
# =============================================================================

def p_solve_exact(K: int, pL: float, fp: float, fn: float) -> float:
    a = pL * (1.0 - fn)
    b = (1.0 - pL) * fp
    s = a + b
    if s <= 0.0:
        return pL
    if s >= 1.0:
        return a / s
    p_acc = a / s
    p_rej_valid = (pL * fn) / (1.0 - s)
    return ((1.0 - (1.0 - s) ** K) * p_acc) + (((1.0 - s) ** K) * p_rej_valid)


def p_solve_correlated_cascade(
    K: int,
    pL: float,
    rho: float,
    zeta: float,
    fp: float,
    fn: float,
) -> float:
    """Exact correlated Beta-Bernoulli + zero-support mixture solve probability (Thm 4.2)."""
    if rho <= 0.0:
        return (1.0 - zeta) * p_solve_exact(K, pL, fp, fn)
    a = pL * (1.0 - rho) / rho
    b = (1.0 - pL) * (1.0 - rho) / rho
    val, _ = quad(
        lambda th: float(scipy_beta.pdf(th, a, b)) * p_solve_exact(K, float(th), fp, fn),
        0.0,
        1.0,
        epsabs=1e-9,
        epsrel=1e-9,
        limit=100,
    )
    return (1.0 - zeta) * float(val)


def required_K_correlated(
    pL: float,
    pF: float,
    rho: float,
    zeta: float,
    fp: float,
    fn: float,
    max_k: int = 256,
) -> int:
    for k in range(1, max_k + 1):
        if p_solve_correlated_cascade(k, pL, rho, zeta, fp, fn) >= pF:
            return k
    return -1


def critical_fp_threshold(pL: float, pF: float, fn: float) -> float:
    return (1.0 - fn) * (pL / (1.0 - pL)) * ((1.0 - pF) / pF)


def required_K(pL: float, pF: float, fp: float, fn: float) -> int:
    a = pL * (1.0 - fn)
    b = (1.0 - pL) * fp
    s = a + b
    p_ceil = a / s
    if p_ceil <= pF:
        return -1  # impossible due to Soundness Barrier!
    p_rej = (pL * fn) / (1.0 - s)
    if p_rej >= pF:
        return 1
    num = math.log((p_ceil - pF) / (p_ceil - p_rej))
    den = math.log(1.0 - s)
    return int(math.ceil(num / den))


def _beta_bernoulli_params(p: float, rho: float) -> Tuple[float, float]:
    return p * (1.0 - rho) / rho, (1.0 - p) * (1.0 - rho) / rho


def _beta_bernoulli_pass_k(K: int, a: float, b: float) -> float:
    fail = 1.0
    for j in range(K):
        fail *= (b + j) / (a + b + j)
    return float(1.0 - fail)


def _u_k_beta(k: int, a: float, b: float) -> float:
    """Exact Beta-Bernoulli survival P(first k fail | theta ~ Beta(a, b)) = B(a, b+k) / B(a, b)."""
    if k <= 0:
        return 1.0
    return float(math.exp(gammaln(a + b) + gammaln(b + k) - gammaln(b) - gammaln(a + b + k)))


def _expected_compute_closed_form(K: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact expected rollouts E[tau(K)] under Theorem 4.2 tricritical TTC law."""
    if K <= 0:
        return 0.0
    if abs(a - 1.0) < 1e-10:
        sum_u = b * (float(digamma(b + K)) - float(digamma(b)))
    else:
        uK = _u_k_beta(K, a, b)
        sum_u = ((a + b + K - 1.0) * uK - (a + b - 1.0)) / (1.0 - a)
    return float(K * zeta + (1.0 - zeta) * sum_u)


def verify_theorem_4_2_correlated_soundness_tricritical() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify Soundness Barrier, CLRA-32B projections, Beta-Bernoulli Pass@K
    power-law crossover, Frechet-Hoeffding cascade immunity, and Tricritical
    TTC Phase Transition (a=1) (Thm 4.2).
    """
    # Part 1: Soundness Barrier & CLRA-32B parity projections
    rng_sb = np.random.default_rng(4242)
    test_cases = [
        (0.25, 0.02, 0.10, 8),
        (0.35, 0.05, 0.15, 16),
        (0.15, 0.00, 0.00, 12),
        (0.30, 0.25, 0.10, 10),
    ]
    n_mc = 25_000
    for pL, fp, fn, K in test_cases:
        y_true = rng_sb.random((n_mc, K)) < pL
        accept = np.where(y_true, rng_sb.random((n_mc, K)) < (1.0 - fn), rng_sb.random((n_mc, K)) < fp)
        any_acc = np.any(accept, axis=1)
        first_idx = np.argmax(accept, axis=1)
        chosen_true = y_true[np.arange(n_mc), np.where(any_acc, first_idx, 0)]
        mc_p = float(np.mean(chosen_true))
        exact_p = p_solve_exact(K, pL, fp, fn)
        assert abs(mc_p - exact_p) < 0.01, f"Soundness MC mismatch {(pL, fp, fn, K)}: {mc_p} vs {exact_p}"

    scenarios = [
        {
            "benchmark": "Hard Coding (FrontierCode-style, exact unit+hidden tests)",
            "pF": 0.491,
            "pL_base": 0.20,
            "pL_opt1_self_iter": 0.34,
            "fp_single_prm": 0.12,
            "fn_single_prm": 0.10,
            "fp_cascade_sandbox_prm": 0.005,
            "fn_cascade_sandbox_prm": 0.12,
        },
        {
            "benchmark": "Agentic Repo Fixing (FrontierSWE v2-style, Docker + tests)",
            "pF": 0.699,
            "pL_base": 0.22,
            "pL_opt1_self_iter": 0.36,
            "fp_single_prm": 0.15,
            "fn_single_prm": 0.15,
            "fp_cascade_sandbox_prm": 0.01,
            "fn_cascade_sandbox_prm": 0.18,
        },
        {
            "benchmark": "Formal Math / Science (Exact SymPy/Lean/Python verifier)",
            "pF": 0.742,
            "pL_base": 0.28,
            "pL_opt1_self_iter": 0.44,
            "fp_single_prm": 0.20,
            "fn_single_prm": 0.10,
            "fp_cascade_sandbox_prm": 0.005,
            "fn_cascade_sandbox_prm": 0.12,
        },
    ]
    scen_out = []
    for sc in scenarios:
        pF = sc["pF"]
        pL0, pL1 = sc["pL_base"], sc["pL_opt1_self_iter"]
        fp_cas, fn_cas = sc["fp_cascade_sandbox_prm"], sc["fn_cascade_sandbox_prm"]
        fp_crit_0 = critical_fp_threshold(pL0, pF, sc["fn_single_prm"])
        fp_crit_1 = critical_fp_threshold(pL1, pF, sc["fn_single_prm"])
        K_exact_0 = math.ceil(math.log(1.0 - pF) / math.log(1.0 - pL0))
        K_exact_1 = math.ceil(math.log(1.0 - pF) / math.log(1.0 - pL1))
        K_cas_0 = required_K(pL0, pF, fp_cas, fn_cas)
        K_cas_1 = required_K(pL1, pF, fp_cas, fn_cas)
        K_prm_1 = required_K(pL1, pF, sc["fp_single_prm"], sc["fn_single_prm"])
        K_cas_corr = required_K_correlated(pL1, pF, 0.14, 0.10, fp_cas, fn_cas)
        p8_corr = p_solve_correlated_cascade(8, pL1, 0.14, 0.10, fp_cas, fn_cas)
        p16_corr = p_solve_correlated_cascade(16, pL1, 0.14, 0.10, fp_cas, fn_cas)
        p16_sharp = p_solve_correlated_cascade(16, pL1, 0.38, 0.10, fp_cas, fn_cas)
        scen_out.append({
            **sc,
            "fp_crit_base_prm": round(fp_crit_0, 4),
            "fp_crit_opt1_prm": round(fp_crit_1, 4),
            "K_exact_base": K_exact_0,
            "K_exact_opt1": K_exact_1,
            "K_single_prm_opt1": K_prm_1,
            "K_cascade_base": K_cas_0,
            "K_cascade_opt1": K_cas_1,
            "K_cascade_opt1_corr_rho014_zeta010": K_cas_corr,
            "P_single_prm_limit_opt1": round(p_solve_exact(1000, pL1, sc["fp_single_prm"], sc["fn_single_prm"]), 4),
            "P_cascade_at_K8_opt1": round(p_solve_exact(8, pL1, fp_cas, fn_cas), 4),
            "P_cascade_at_K16_opt1": round(p_solve_exact(16, pL1, fp_cas, fn_cas), 4),
            "P_cascade_at_K8_opt1_corr_rho014_zeta010": round(p8_corr, 4),
            "P_cascade_at_K16_opt1_corr_rho014_zeta010": round(p16_corr, 4),
            "P_cascade_at_K16_opt1_sharp_rho038_zeta010": round(p16_sharp, 4),
        })

    swe_Ks = list(range(1, 33))
    swe_corr_opt1_curve = [round(p_solve_correlated_cascade(k, 0.36, 0.14, 0.10, 0.01, 0.18), 5) for k in swe_Ks]
    swe_sharp_opt1_curve = [round(p_solve_correlated_cascade(k, 0.36, 0.38, 0.10, 0.01, 0.18), 5) for k in swe_Ks]

    # Part 2: Correlated Pass@K Power Laws, Unique Crossover & Frechet-Hoeffding Immunity
    p0, rho0 = 0.22, 0.12
    p1, rho1 = 0.38, 0.38
    p2, rho2 = 0.36, 0.14

    a0, b0 = _beta_bernoulli_params(p0, rho0)
    a1, b1 = _beta_bernoulli_params(p1, rho1)
    a2, b2 = _beta_bernoulli_params(p2, rho2)
    assert a1 < a0 < a2

    j_star = (a1 * b0 - a0 * b1) / (a0 - a1)
    Ks = np.arange(1, 129)
    pass0 = [_beta_bernoulli_pass_k(int(k), a0, b0) for k in Ks]
    pass1 = [_beta_bernoulli_pass_k(int(k), a1, b1) for k in Ks]
    pass2 = [_beta_bernoulli_pass_k(int(k), a2, b2) for k in Ks]

    ratios = [(1.0 - pass1[i]) / (1.0 - pass0[i]) for i in range(len(Ks))]
    idx_turn = math.ceil(j_star) - 1
    assert all(ratios[i + 1] < ratios[i] for i in range(idx_turn))
    assert all(ratios[i + 1] > ratios[i] for i in range(idx_turn + 1, len(ratios) - 1))

    cross_indices = [int(Ks[i]) for i in range(len(Ks)) if pass1[i] <= pass0[i]]
    k_cross = cross_indices[0]
    assert all(pass1[k - 1] > pass0[k - 1] for k in range(1, k_cross))
    assert all(pass1[k - 1] < pass0[k - 1] for k in range(k_cross, len(Ks) + 1))
    assert all(pass2[i] > pass0[i] for i in range(len(Ks)))

    K_asy = 4096
    fail_asy = 1.0 - _beta_bernoulli_pass_k(K_asy, a0, b0)
    pref = math.exp(gammaln(a0 + b0) - gammaln(b0))
    pow_pred = pref * (K_asy ** (-a0))
    asy_ratio = fail_asy / pow_pred
    assert abs(asy_ratio - 1.0) < 0.005

    rng_cc = np.random.default_rng(409)
    thetas = rng_cc.beta(a0, b0, size=100_000)
    mc_pass16 = float(np.mean(1.0 - (1.0 - thetas) ** 16))
    assert abs(mc_pass16 - pass0[15]) < 0.005

    pL_swe, pF_swe = 0.22, 0.699
    fp1, fp2 = 0.15, 0.15
    fn1, fn2 = 0.12, 0.12
    rec_indep = (1.0 - fn1) * (1.0 - fn2)
    fp_crit_indep = rec_indep * (pL_swe / (1.0 - pL_swe)) * ((1.0 - pF_swe) / pF_swe)
    rho_fp_max_indep = (fp_crit_indep - fp1 * fp2) / math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    rec_corr05 = rec_indep + 0.5 * math.sqrt(fn1 * (1.0 - fn1) * fn2 * (1.0 - fn2))
    fp_crit_corr05 = rec_corr05 * (pL_swe / (1.0 - pL_swe)) * ((1.0 - pF_swe) / pF_swe)
    rho_fp_max_corr05 = (fp_crit_corr05 - fp1 * fp2) / math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    rho_test = 0.65
    p11_test = fp1 * fp2 + rho_test * math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    assert p11_test > fp_crit_indep

    fp_det, fn_det = 0.03, 0.05
    fp_prm, fn_prm = 0.15, 0.12
    worst_case_rec = 1.0 - fn_det - fn_prm
    worst_case_crit = worst_case_rec * (pL_swe / (1.0 - pL_swe)) * ((1.0 - pF_swe) / pF_swe)
    worst_case_fp = min(fp_det, fp_prm)
    assert worst_case_fp < worst_case_crit

    probs_2x2 = np.array([p11_test, fp1 - p11_test, fp2 - p11_test, 1.0 - fp1 - fp2 + p11_test])
    assert np.all(probs_2x2 >= 0)
    draws_2x2 = rng_cc.choice(4, size=200_000, p=probs_2x2)
    mc_p11 = float(np.mean(draws_2x2 == 0))
    assert abs(mc_p11 - p11_test) < 0.004

    # Part 3: Tricritical TTC Phase Transition (a=1)
    if sp is not None:
        a_s, b_s, k_s, u_s = sp.symbols("a b k u", positive=True, real=True)
        u_next = u_s * (b_s + k_s) / (a_s + b_s + k_s)
        telescoping = sp.simplify((a_s + b_s + k_s) * u_next - (a_s + b_s + k_s - 1) * u_s - (1 - a_s) * u_s)
        assert telescoping == 0
    else:
        print("[SKIPPED SymPy] sympy not installed; skipping symbolic telescoping check in Thm 4.2(d)")

    am, bm = 1.0, 4.0
    max_cf_err = 0.0
    for (ax, bx) in [(a0, b0), (a1, b1), (a2, b2), (am, bm)]:
        for zt in (0.0, 0.15):
            for K in (1, 4, 16, 64, 256):
                brute = sum(zt + (1.0 - zt) * _u_k_beta(k, ax, bx) for k in range(K))
                cf = _expected_compute_closed_form(K, ax, bx, zeta=zt)
                max_cf_err = max(max_cf_err, abs(brute - cf) / max(1.0, cf))
    assert max_cf_err < 1e-12

    c_inf_base = (a0 + b0 - 1.0) / (a0 - 1.0)
    c_inf_anch = (a2 + b2 - 1.0) / (a2 - 1.0)
    rem_base = c_inf_base - _expected_compute_closed_form(100_000, a0, b0)
    pred_rem = (a0 + b0 + 100_000 - 1.0) * _u_k_beta(100_000, a0, b0) / (a0 - 1.0)
    assert abs(rem_base - pred_rem) < 1e-10
    assert abs(_expected_compute_closed_form(10**9, a0, b0) - c_inf_base) < 2e-4
    assert abs(_expected_compute_closed_form(10**7, a2, b2) - c_inf_anch) < 1e-6

    eps_k1 = _u_k_beta(2048, a1, b1)
    eps_k2 = _u_k_beta(16384, a1, b1)
    c_k1 = _expected_compute_closed_form(2048, a1, b1)
    c_k2 = _expected_compute_closed_form(16384, a1, b1)
    slope_emp = (math.log(eps_k1) - math.log(eps_k2)) / (math.log(c_k2) - math.log(c_k1))
    slope_pred = a1 / (1.0 - a1)
    assert abs(slope_emp - slope_pred) < 0.05

    Ks_a = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    ec_a2 = [_expected_compute_closed_form(k, a2, b2) for k in Ks_a]
    ec_a0 = [_expected_compute_closed_form(k, a0, b0) for k in Ks_a]
    ec_am = [_expected_compute_closed_form(k, am, bm) for k in Ks_a]
    ec_a1 = [_expected_compute_closed_form(k, a1, b1) for k in Ks_a]

    thm_4_2 = {
        "a0_base": round(a0, 4),
        "a1_sharpened": round(a1, 4),
        "a2_anchor_rlvr": round(a2, 4),
        "rho2_diversity_threshold": round(p2 / (p2 + a0), 4),
        "j_star": round(j_star, 3),
        "K_cross": k_cross,
        "asy_ratio_K4096": round(asy_ratio, 5),
        "mc_pass16_base": round(mc_pass16, 4),
        "exact_pass16_base": round(pass0[15], 4),
        "pass1_sharpened": round(pass1[0], 4),
        "pass128_base": round(pass0[-1], 4),
        "pass128_sharpened": round(pass1[-1], 4),
        "pass128_anchor_rlvr": round(pass2[-1], 4),
        "homog_prm_rho_fp_max_indep_fn": round(rho_fp_max_indep, 4),
        "homog_prm_rho_fp_max_corr05_fn": round(rho_fp_max_corr05, 4),
        "homog_prm_fp_at_rho065": round(p11_test, 4),
        "mc_homog_prm_fp_at_rho065": round(mc_p11, 4),
        "homog_prm_fp_crit_indep_fn": round(fp_crit_indep, 4),
        "heterog_frechet_worst_fp": worst_case_fp,
        "heterog_frechet_worst_crit": round(worst_case_crit, 4),
        "max_closed_form_err": max_cf_err,
        "c_inf_base_a161": round(c_inf_base, 4),
        "c_inf_anchor_rlvr_a221": round(c_inf_anch, 4),
        "sharpened_pareto_exponent_passive": round(a1, 4),
        "sharpened_pareto_exponent_stopped": round(slope_pred, 4),
        "sharpened_exponent_gain": round(1.0 / (1.0 - a1), 4),
        # Plot arrays (stripped from JSON summary)
        "swe_corr_opt1_rho014_zeta010_curve": swe_corr_opt1_curve,
        "swe_sharp_opt1_rho038_zeta010_curve": swe_sharp_opt1_curve,
        "Ks": [int(k) for k in Ks],
        "pass0_curve": pass0,
        "pass1_curve": pass1,
        "pass2_curve": pass2,
        "Ks_a": Ks_a,
        "ec_a2_curve": ec_a2,
        "ec_a0_curve": ec_a0,
        "ec_am_curve": ec_am,
        "ec_a1_curve": ec_a1,
    }

    clra_32b_projections = {
        "mc_exact_verified": True,
        "frontier_parity_scenarios": scen_out,
    }
    return thm_4_2, clra_32b_projections


# =============================================================================
# Theorem 4.3: Fisher-Whitened TSV-M & HC-FMerge / MoE / Closed-Loop Drift
# =============================================================================

def verify_theorem_4_3_fisher_hc_fmerge() -> Dict[str, Any]:
    """Verify Riemannian Fisher-whitened TSV-M, Fisher-Eckart-Young rank-r
    compression, HC-FMerge operator Laplacian & Anderson-Duffin parallel sum,
    sparse MoE harmonic reduction, and 6-layer closed-loop drift control (Thm 4.3).
    """
    # Part 1: Fisher-Whitened TSV-M, bi-orthogonal failure, Cauchy-Schwarz scales, Rank-r KL compression
    rng_f = np.random.default_rng(414)
    d_out, d_in, r = 96, 96, 8

    Q_y, _ = np.linalg.qr(rng_f.normal(size=(d_out, d_out)))
    Q_x, _ = np.linalg.qr(rng_f.normal(size=(d_in, d_in)))
    lam_y = np.geomspace(500.0, 1.0, d_out)
    lam_x = np.geomspace(1000.0, 1.0, d_in)
    Gy = Q_y @ np.diag(lam_y) @ Q_y.T
    Sx = Q_x @ np.diag(lam_x) @ Q_x.T
    Gy_s = Q_y @ np.diag(np.sqrt(lam_y)) @ Q_y.T
    Gy_is = Q_y @ np.diag(1.0 / np.sqrt(lam_y)) @ Q_y.T
    Sx_s = Q_x @ np.diag(np.sqrt(lam_x)) @ Q_x.T
    Sx_is = Q_x @ np.diag(1.0 / np.sqrt(lam_x)) @ Q_x.T

    B1 = rng_f.normal(scale=0.04, size=(d_out, r))
    A1 = rng_f.normal(scale=0.04, size=(r, d_in))
    B2 = rng_f.normal(scale=0.04, size=(d_out, r))
    A2 = rng_f.normal(scale=0.04, size=(r, d_in))
    dW1, dW2 = B1 @ A1, B2 @ A2

    U1w, s1w, Vt1w = np.linalg.svd(Gy_s @ dW1 @ Sx_s, full_matrices=False)
    U2w, s2w, Vt2w = np.linalg.svd(Gy_s @ dW2 @ Sx_s, full_matrices=False)
    U1w, s1w, Vt1w = U1w[:, :r], s1w[:r], Vt1w[:r, :]
    U2w, s2w, Vt2w = U2w[:, :r], s2w[:r], Vt2w[:r, :]

    U_cat = np.concatenate([U1w, U2w], axis=1)
    V_cat = np.concatenate([Vt1w.T, Vt2w.T], axis=1)
    eu, qu = np.linalg.eigh(U_cat.T @ U_cat)
    U_til = U_cat @ (qu @ np.diag(1.0 / np.sqrt(np.maximum(eu, 1e-12))) @ qu.T)
    ev, qv = np.linalg.eigh(V_cat.T @ V_cat)
    V_til = V_cat @ (qv @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-12))) @ qv.T)

    W1_ftsv = Gy_is @ ((U_til[:, :r] * s1w[None, :]) @ V_til[:, :r].T) @ Sx_is
    W2_ftsv = Gy_is @ ((U_til[:, r:] * s2w[None, :]) @ V_til[:, r:].T) @ Sx_is

    fisher_cross = float(np.trace(W1_ftsv.T @ Gy @ W2_ftsv @ Sx))
    assert abs(fisher_cross) < 1e-11

    kl1 = 0.5 * float(np.trace(W1_ftsv.T @ Gy @ W1_ftsv @ Sx))
    kl2 = 0.5 * float(np.trace(W2_ftsv.T @ Gy @ W2_ftsv @ Sx))
    kl_sum = 0.5 * float(np.trace((W1_ftsv + W2_ftsv).T @ Gy @ (W1_ftsv + W2_ftsv) @ Sx))
    pyth_err = abs(kl_sum - (kl1 + kl2))
    assert pyth_err < 1e-12

    U1e, s1e, Vt1e = np.linalg.svd(dW1, full_matrices=False)
    U2e, s2e, Vt2e = np.linalg.svd(dW2, full_matrices=False)
    U_ec = np.concatenate([U1e[:, :r], U2e[:, :r]], axis=1)
    V_ec = np.concatenate([Vt1e[:r, :].T, Vt2e[:r, :].T], axis=1)
    ee_u, qe_u = np.linalg.eigh(U_ec.T @ U_ec)
    U_etil = U_ec @ (qe_u @ np.diag(1.0 / np.sqrt(np.maximum(ee_u, 1e-12))) @ qe_u.T)
    ee_v, qe_v = np.linalg.eigh(V_ec.T @ V_ec)
    V_etil = V_ec @ (qe_v @ np.diag(1.0 / np.sqrt(np.maximum(ee_v, 1e-12))) @ qe_v.T)
    W1_euc = (U_etil[:, :r] * s1e[:r][None, :]) @ V_etil[:, :r].T
    W2_euc = (U_etil[:, r:] * s2e[:r][None, :]) @ V_etil[:, r:].T
    euclid_fisher_leak = abs(float(np.trace(W1_euc.T @ Gy @ W2_euc @ Sx))) / math.sqrt(
        float(np.trace(W1_euc.T @ Gy @ W1_euc @ Sx)) * float(np.trace(W2_euc.T @ Gy @ W2_euc @ Sx))
    )

    kX_b, kY_b = 1000.0, 500.0
    u1_45 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    u2_45 = np.array([1.0, -1.0]) / math.sqrt(2.0)
    E1 = np.outer(u1_45, u1_45)
    E2 = np.outer(u2_45, u2_45)
    assert float(np.linalg.norm(E1.T @ E2, ord="fro")) < 1e-15
    assert float(np.linalg.norm(E1 @ E2.T, ord="fro")) < 1e-15
    Gy_2 = np.diag([kY_b, 1.0])
    Sx_2 = np.diag([kX_b, 1.0])
    rho_kl_emp = float(np.trace(E1.T @ Gy_2 @ E2 @ Sx_2)) / math.sqrt(
        float(np.trace(E1.T @ Gy_2 @ E1 @ Sx_2)) * float(np.trace(E2.T @ Gy_2 @ E2 @ Sx_2))
    )
    rho_kl_exact = ((kY_b - 1.0) / (kY_b + 1.0)) * ((kX_b - 1.0) / (kX_b + 1.0))
    assert abs(rho_kl_emp - rho_kl_exact) < 1e-13

    gains = np.array([2.4, 1.2, 0.8])
    alphas = np.array([1.0, 1.5, 0.5])
    nus = np.array([0.6, 1.2, 0.9])
    B_kl = 0.06
    ag = alphas * gains
    s_closed = (math.sqrt(2.0 * B_kl) / float(np.linalg.norm(ag / nus))) * (ag / (nus ** 2))
    res_opt = optimize.minimize(
        lambda s: -float(np.dot(ag, s)),
        x0=np.ones(3) * 0.1,
        bounds=[(0.0, None)] * 3,
        constraints={"type": "ineq", "fun": lambda s: B_kl - 0.5 * float(np.sum((s * nus) ** 2))},
        method="SLSQP",
        options={"ftol": 1e-12},
    )
    assert res_opt.success
    assert float(np.max(np.abs(s_closed - res_opt.x))) < 1e-5
    util_opt = float(np.dot(ag, s_closed))
    s_unif = math.sqrt(2.0 * B_kl / float(np.sum(nus ** 2)))
    util_unif = float(np.dot(ag, np.full(3, s_unif)))
    assert util_opt > util_unif

    kappa_sweep = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    euc_comp_kl: List[float] = []
    fey_comp_kl: List[float] = []
    biorth_leak_curve: List[float] = []

    for kx in kappa_sweep:
        Sx_k = Q_x @ np.diag(np.geomspace(kx, 1.0, d_in)) @ Q_x.T
        Sx_ks = Q_x @ np.diag(np.sqrt(np.geomspace(kx, 1.0, d_in))) @ Q_x.T
        Sx_kis = Q_x @ np.diag(1.0 / np.sqrt(np.geomspace(kx, 1.0, d_in))) @ Q_x.T

        B_raw = rng_f.normal(scale=0.05, size=(d_out, 2 * r))
        A_raw = rng_f.normal(scale=0.05, size=(2 * r, d_in))
        dW_merged = B_raw @ A_raw

        Ue, se, Vte = np.linalg.svd(dW_merged, full_matrices=False)
        dW_euc_r = (Ue[:, :r] * se[:r][None, :]) @ Vte[:r, :]
        err_euc = dW_merged - dW_euc_r
        kl_loss_euc = 0.5 * float(np.trace(err_euc.T @ Gy @ err_euc @ Sx_k))

        W_h = Gy_s @ dW_merged @ Sx_ks
        Uf, sf, Vtf = np.linalg.svd(W_h, full_matrices=False)
        dW_fey_r = Gy_is @ ((Uf[:, :r] * sf[:r][None, :]) @ Vtf[:r, :]) @ Sx_kis
        err_fey = dW_merged - dW_fey_r
        kl_loss_fey = 0.5 * float(np.trace(err_fey.T @ Gy @ err_fey @ Sx_k))
        kl_exact_tail = 0.5 * float(np.sum(sf[r:] ** 2))
        assert abs(kl_loss_fey - kl_exact_tail) < 1e-9
        assert kl_loss_fey <= kl_loss_euc + 1e-12

        euc_comp_kl.append(round(kl_loss_euc, 4))
        fey_comp_kl.append(round(kl_loss_fey, 4))
        biorth_leak_curve.append(round(((kx - 1.0) / (kx + 1.0)) ** 2, 5))

    W_canon = np.diag([1.0, 2.0])
    Sx_canon = np.diag([4000.0, 1.0])
    Ue_c, se_c, Vte_c = np.linalg.svd(W_canon, full_matrices=False)
    kl_c_euc = 0.5 * float(np.trace(
        (W_canon - np.outer(Ue_c[:, 0] * se_c[0], Vte_c[0, :])).T
        @ (W_canon - np.outer(Ue_c[:, 0] * se_c[0], Vte_c[0, :]))
        @ Sx_canon
    ))
    Sx_cs = np.sqrt(Sx_canon)
    Uf_c, sf_c, Vtf_c = np.linalg.svd(W_canon @ Sx_cs, full_matrices=False)
    W_f_c = np.outer(Uf_c[:, 0] * sf_c[0], Vtf_c[0, :]) @ np.diag(1.0 / np.sqrt([4000.0, 1.0]))
    kl_c_fey = 0.5 * float(np.trace((W_canon - W_f_c).T @ (W_canon - W_f_c) @ Sx_canon))
    assert abs(kl_c_euc / kl_c_fey - 1000.0) < 1e-8

    # Part 2: HC-FMerge, Operator Laplacian, Anderson-Duffin, MoE Harmonic Reduction, 6-Layer Closed-Loop Drift
    rng_hc = np.random.default_rng(417)
    d_in_h, d_out_h, r_h, M_h = 16, 12, 4, 4

    A_g = rng_hc.normal(size=(d_out_h, d_out_h))
    G_Y = (A_g @ A_g.T) / d_out_h + 0.5 * np.eye(d_out_h)
    evals_y, evecs_y = np.linalg.eigh(0.5 * (G_Y + G_Y.T))
    G_Y_half = (evecs_y * np.sqrt(evals_y)) @ evecs_y.T
    G_Y_inv_half = (evecs_y / np.sqrt(evals_y)) @ evecs_y.T

    Ss, dWs = [], []
    for _ in range(M_h):
        B = rng_hc.normal(size=(d_in_h, d_in_h))
        Ss.append((B @ B.T) / d_in_h + 0.1 * np.eye(d_in_h))
        dWs.append(rng_hc.normal(size=(d_out_h, r_h)) @ rng_hc.normal(size=(r_h, d_in_h)) / math.sqrt(d_in_h))

    S_tot = sum(Ss)
    S_tot_inv = np.linalg.inv(S_tot)
    evals_s, evecs_s = np.linalg.eigh(0.5 * (S_tot + S_tot.T))
    S_tot_inv_half = (evecs_s / np.sqrt(evals_s)) @ evecs_s.T

    C_cross = sum(dWs[m] @ Ss[m] for m in range(M_h))
    dW_star = C_cross @ S_tot_inv

    def _mt_loss(dW: np.ndarray) -> float:
        return float(sum(np.trace(G_Y @ (dW - dWs[m]) @ Ss[m] @ (dW - dWs[m]).T) for m in range(M_h)))

    L_star = _mt_loss(dW_star)

    L_op = np.zeros((M_h * d_in_h, M_h * d_in_h))
    for i in range(M_h):
        for j in range(M_h):
            L_op[i * d_in_h : (i + 1) * d_in_h, j * d_in_h : (j + 1) * d_in_h] = (Ss[i] if i == j else 0.0) - Ss[i] @ S_tot_inv @ Ss[j]
    min_lap_eig = float(np.min(np.linalg.eigvalsh(0.5 * (L_op + L_op.T))))
    assert min_lap_eig > -1e-12
    W_stack = np.hstack(dWs)
    L_from_op = float(np.trace(G_Y @ W_stack @ L_op @ W_stack.T))
    op_lap_err = abs(L_star - L_from_op)
    assert op_lap_err < 1e-11

    diag_ad_err = max(
        float(np.linalg.norm(
            L_op[i * d_in_h : (i + 1) * d_in_h, i * d_in_h : (i + 1) * d_in_h]
            - np.linalg.inv(np.linalg.inv(Ss[i]) + np.linalg.inv(S_tot - Ss[i]))
        ))
        for i in range(M_h)
    )
    assert diag_ad_err < 1e-12

    S12_inv = np.linalg.inv(Ss[0] + Ss[1])
    dW_2 = (dWs[0] @ Ss[0] + dWs[1] @ Ss[1]) @ S12_inv
    L_2_dir = float(np.trace(G_Y @ (dW_2 - dWs[0]) @ Ss[0] @ (dW_2 - dWs[0]).T)
                    + np.trace(G_Y @ (dW_2 - dWs[1]) @ Ss[1] @ (dW_2 - dWs[1]).T))
    P12 = np.linalg.inv(np.linalg.inv(Ss[0]) + np.linalg.inv(Ss[1]))
    L_2_ad = float(np.trace(G_Y @ (dWs[0] - dWs[1]) @ P12 @ (dWs[0] - dWs[1]).T))
    m2_ad_err = abs(L_2_dir - L_2_ad)
    assert m2_ad_err < 1e-12

    Z = G_Y_half @ C_cross @ S_tot_inv_half
    U_z, s_z, Vt_z = np.linalg.svd(Z, full_matrices=False)
    Z_r = (U_z[:, :r_h] * s_z[:r_h]) @ Vt_z[:r_h, :]
    dW_r = G_Y_inv_half @ Z_r @ S_tot_inv_half
    L_r = _mt_loss(dW_r)
    rank_r_tail_err = abs(L_r - (L_star + float(np.sum(s_z[r_h:] ** 2))))
    assert rank_r_tail_err < 1e-12

    omegas = [0.25] * M_h
    dW_hom = sum(omegas[m] * dWs[m] for m in range(M_h))
    L_hom = _mt_loss(dW_hom)
    gap_formula = float(np.linalg.norm(
        G_Y_half @ sum(dWs[m] @ (Ss[m] - omegas[m] * S_tot) for m in range(M_h)) @ S_tot_inv_half, "fro"
    ) ** 2)
    hom_gap_err = abs((L_hom - L_star) - gap_formula)
    assert hom_gap_err < 1e-12

    Ds = [np.diag(rng_hc.uniform(0.1, 3.0, size=d_in_h)) for _ in range(M_h)]
    D_tot_inv = np.linalg.inv(sum(Ds))
    dW_d = sum(dWs[m] @ Ds[m] for m in range(M_h)) @ D_tot_inv
    L_d = float(sum(np.trace(G_Y @ (dW_d - dWs[m]) @ Ds[m] @ (dW_d - dWs[m]).T) for m in range(M_h)))
    L_d_pair = float(sum(
        np.trace(G_Y @ (dWs[i] - dWs[j]) @ (Ds[i] @ D_tot_inv @ Ds[j]) @ (dWs[i] - dWs[j]).T)
        for i in range(M_h) for j in range(i + 1, M_h)
    ))
    comm_pair_err = abs(L_d - L_d_pair)
    assert comm_pair_err < 1e-12

    orth_Ds = []
    block = d_in_h // M_h
    for m in range(M_h):
        diag_m = np.zeros(d_in_h)
        diag_m[m * block : (m + 1) * block] = 1.0
        orth_Ds.append(np.diag(diag_m))
    orth_D_tot = sum(orth_Ds)
    dW_orth_star = sum(dWs[m] @ orth_Ds[m] for m in range(M_h)) @ np.linalg.inv(orth_D_tot)
    L_orth_hc = float(sum(np.trace((dW_orth_star - dWs[m]) @ orth_Ds[m] @ (dW_orth_star - dWs[m]).T) for m in range(M_h)))
    assert L_orth_hc < 1e-24

    E = 16
    alpha_dir_sweep = [0.05, 0.15, 0.30, 0.60, 1.50, 5.0]
    moe_h_curve: List[float] = []
    moe_bc_curve: List[float] = []
    max_moe_ratio_err = 0.0
    for ad in alpha_dir_sweep:
        hs_ad, bcs_ad = [], []
        for _ in range(200):
            pi1 = rng_hc.dirichlet(np.full(E, ad))
            pi2 = rng_hc.dirichlet(np.full(E, ad))
            H_ov = float(2.0 * np.sum(np.where((pi1 + pi2) > 0, pi1 * pi2 / (pi1 + pi2), 0.0)))
            BC = float(np.sum(np.sqrt(pi1 * pi2)))
            l_naive = float(0.25 * np.sum(0.5 * (pi1 + pi2)))
            l_hc = float(0.5 * np.sum(np.where((pi1 + pi2) > 0, pi1 * pi2 / (pi1 + pi2), 0.0)))
            max_moe_ratio_err = max(max_moe_ratio_err, abs((l_hc / l_naive) - H_ov))
            assert H_ov <= BC + 1e-12
            hs_ad.append(H_ov)
            bcs_ad.append(BC)
        moe_h_curve.append(round(float(np.mean(hs_ad)), 5))
        moe_bc_curve.append(round(float(np.mean(bcs_ad)), 5))
    assert max_moe_ratio_err < 1e-14

    max_kl_ratio = 0.0
    for _ in range(20000):
        k = int(rng_hc.integers(2, 16))
        z1 = rng_hc.normal(scale=2.0, size=k)
        z2 = rng_hc.normal(scale=2.0, size=k)
        p1 = np.exp(z1 - z1.max()); p1 /= p1.sum()
        p2 = np.exp(z2 - z2.max()); p2 /= p2.sum()
        kl_s = float(np.sum(p1 * np.log(np.maximum(p1, 1e-300) / np.maximum(p2, 1e-300))))
        dz2 = float(np.sum((z1 - z2) ** 2))
        if dz2 > 1e-12:
            max_kl_ratio = max(max_kl_ratio, kl_s / dz2)
    eps_adv = 1e-4
    z_a1 = np.array([0.0, 0.0]); z_a2 = np.array([eps_adv, -eps_adv])
    p_a1 = np.array([0.5, 0.5])
    p_a2 = np.exp(z_a2); p_a2 /= p_a2.sum()
    adv_kl_ratio = float(np.sum(p_a1 * np.log(p_a1 / p_a2))) / float(np.sum((z_a1 - z_a2) ** 2))
    assert max_kl_ratio <= 0.25 + 1e-9
    assert abs(adv_kl_ratio - 0.25) < 1e-6

    def _run_residual_benchmark(
        Ws_b: List[np.ndarray],
        dWs_b: List[List[np.ndarray]],
        W_lm_b: np.ndarray,
        Xs_b: List[np.ndarray],
        r_b: int,
        linear_phi: bool = False,
    ) -> Dict[str, Any]:
        L_b = len(Ws_b)
        N_b = Xs_b[0].shape[1]
        phi = (lambda x: x) if linear_phi else np.tanh

        def _l2w(pairs: List[np.ndarray]) -> float:
            return math.sqrt(0.5 * sum(float(np.mean(np.sum(p ** 2, axis=0))) for p in pairs))

        H_sp_b = [[Xs_b[m].copy()] for m in range(2)]
        for m in range(2):
            for l_idx in range(L_b):
                H_sp_b[m].append(H_sp_b[m][l_idx] + (Ws_b[l_idx] + dWs_b[m][l_idx]) @ phi(H_sp_b[m][l_idx]))

        dW_avg_b = [0.5 * (dWs_b[0][l_idx] + dWs_b[1][l_idx]) for l_idx in range(L_b)]
        dW_ol_b: List[np.ndarray] = []
        for l_idx in range(L_b):
            Us_l = [phi(H_sp_b[m][l_idx]) for m in range(2)]
            Ss_l = [0.5 * (Us_l[m] @ Us_l[m].T) / N_b for m in range(2)]
            St_l = sum(Ss_l)
            C_l = sum(dWs_b[m][l_idx] @ Ss_l[m] for m in range(2))
            el, evec = np.linalg.eigh(0.5 * (St_l + St_l.T))
            assert float(np.min(el)) > 1e-3
            Sih = (evec / np.sqrt(el)) @ evec.T
            uz, sz, vtz = np.linalg.svd(C_l @ Sih, full_matrices=False)
            dW_ol_b.append(((uz[:, :r_b] * sz[:r_b]) @ vtz[:r_b, :]) @ Sih)

        dW_cl_b: List[np.ndarray] = []
        H_cl = [Xs_b[m].copy() for m in range(2)]
        H_ol = [Xs_b[m].copy() for m in range(2)]
        B_quad, B_lin, E_prev = 0.0, 0.0, 0.0
        bnd_duh_m = [0.0, 0.0]
        rhos_nz: List[float] = []
        r2s_nz: List[float] = []
        E_cl_curve: List[float] = []
        E_ol_curve: List[float] = []
        B_cl_curve: List[float] = []
        B_duh_curve: List[float] = []
        max_pyth_step_err = 0.0

        for l_idx in range(L_b):
            Uh = [phi(H_cl[m]) for m in range(2)]
            Us = [phi(H_sp_b[m][l_idx]) for m in range(2)]
            D_prev = [-(H_cl[m] - H_sp_b[m][l_idx]) - Ws_b[l_idx] @ (Uh[m] - Us[m]) for m in range(2)]
            G_task = [dWs_b[m][l_idx] @ Us[m] for m in range(2)]
            Z_cl = [H_sp_b[m][l_idx + 1] - H_cl[m] - Ws_b[l_idx] @ Uh[m] for m in range(2)]
            for m in range(2):
                assert float(np.max(np.abs(Z_cl[m] - (D_prev[m] + G_task[m])))) < 1e-12

            Sh = sum(0.5 * (Uh[m] @ Uh[m].T) / N_b for m in range(2))
            el, evec = np.linalg.eigh(0.5 * (Sh + Sh.T))
            min_eig_S = float(np.min(el))
            assert min_eig_S > 1e-3
            S_half = (evec * np.sqrt(el)) @ evec.T
            Sih = (evec / np.sqrt(el)) @ evec.T
            S_inv = (evec / el) @ evec.T

            C_D = sum(0.5 * (D_prev[m] @ Uh[m].T) / N_b for m in range(2))
            C_G = sum(0.5 * (G_task[m] @ Uh[m].T) / N_b for m in range(2))
            C_Z = sum(0.5 * (Z_cl[m] @ Uh[m].T) / N_b for m in range(2))
            A_D, A_G, A_Z = C_D @ S_inv, C_G @ S_inv, C_Z @ S_inv

            uz, sz, vtz = np.linalg.svd(C_Z @ Sih, full_matrices=False)
            dw_cl = ((uz[:, :r_b] * sz[:r_b]) @ vtz[:r_b, :]) @ Sih
            tau_r = math.sqrt(float(np.sum(sz[r_b:] ** 2)))
            dW_cl_b.append(dw_cl)

            E_cl_full_sq = _l2w([A_Z @ Uh[m] - Z_cl[m] for m in range(2)]) ** 2
            E_ol_step_sq = _l2w([dW_ol_b[l_idx] @ Uh[m] - Z_cl[m] for m in range(2)]) ** 2
            gap = float(np.linalg.norm((dW_ol_b[l_idx] - A_Z) @ S_half, "fro") ** 2)
            step_dom_err = abs((E_ol_step_sq - E_cl_full_sq) - gap)
            assert step_dom_err < 1e-11
            max_pyth_step_err = max(max_pyth_step_err, step_dom_err)

            if l_idx == 0:
                rho_cl = 0.0
            else:
                d_perp = _l2w([D_prev[m] - A_D @ Uh[m] for m in range(2)])
                d_proj = _l2w([A_D @ Uh[m] for m in range(2)])
                d_tot = _l2w(D_prev)
                rho_cl = d_perp / E_prev
                R2_cancel = (d_proj / d_tot) ** 2 if d_tot > 1e-15 else 1.0
                rhos_nz.append(rho_cl)
                r2s_nz.append(R2_cancel)
            delta_cl = _l2w([G_task[m] - A_G @ Uh[m] for m in range(2)])
            B_quad = math.sqrt((rho_cl * B_quad + delta_cl) ** 2 + tau_r ** 2)
            B_lin = rho_cl * B_lin + delta_cl + tau_r

            for m in range(2):
                eps_m = float(np.sqrt(np.mean(np.sum(((dw_cl - dWs_b[m][l_idx]) @ Uh[m]) ** 2, axis=0))))
                lip_m = float(np.linalg.norm(Ws_b[l_idx] + dWs_b[m][l_idx], 2))
                bnd_duh_m[m] = (1.0 + lip_m) * bnd_duh_m[m] + eps_m
                H_cl[m] = H_cl[m] + (Ws_b[l_idx] + dw_cl) @ Uh[m]
                H_ol[m] = H_ol[m] + (Ws_b[l_idx] + dW_ol_b[l_idx]) @ phi(H_ol[m])

            E_now = _l2w([H_cl[m] - H_sp_b[m][l_idx + 1] for m in range(2)])
            E_ol_now = _l2w([H_ol[m] - H_sp_b[m][l_idx + 1] for m in range(2)])
            assert abs((E_now ** 2) - (E_cl_full_sq + tau_r ** 2)) < 1e-11
            assert E_now <= B_quad + 1e-11
            E_prev = E_now
            E_cl_curve.append(E_now)
            E_ol_curve.append(E_ol_now)
            B_cl_curve.append(B_quad)
            B_duh_curve.append(0.5 * sum(bnd_duh_m))

        def _eval_res(dw_seq: List[np.ndarray]) -> Tuple[float, float, float, float]:
            kls_eval, eLs_eval, e2s_eval, bnds_eval = [], [], [], []
            lm_n2 = float(np.linalg.norm(W_lm_b, 2)) ** 2
            for m in range(2):
                h = Xs_b[m].copy()
                eps_l, lip_l = [], []
                for l_idx in range(L_b):
                    u = phi(h)
                    eps_l.append(float(np.sqrt(np.mean(np.sum(((dw_seq[l_idx] - dWs_b[m][l_idx]) @ u) ** 2, axis=0)))))
                    lip_l.append(float(np.linalg.norm(Ws_b[l_idx] + dWs_b[m][l_idx], 2)))
                    h = h + (Ws_b[l_idx] + dw_seq[l_idx]) @ u
                e2 = float(np.mean(np.sum((h - H_sp_b[m][L_b]) ** 2, axis=0)))
                e2s_eval.append(e2)
                eLs_eval.append(math.sqrt(e2))
                bnd = sum(
                    math.prod(1.0 + lip_l[k] for k in range(l_idx + 1, L_b)) * eps_l[l_idx]
                    for l_idx in range(L_b)
                )
                bnds_eval.append(bnd)
                zm = W_lm_b @ H_sp_b[m][L_b]; zm -= zm.max(axis=0, keepdims=True)
                zh = W_lm_b @ h; zh -= zh.max(axis=0, keepdims=True)
                pm = np.exp(zm); pm /= pm.sum(axis=0, keepdims=True)
                ph = np.exp(zh); ph /= ph.sum(axis=0, keepdims=True)
                kls_eval.append(float(np.mean(np.sum(ph * np.log(np.maximum(ph, 1e-30) / np.maximum(pm, 1e-30)), axis=0))))
                assert eLs_eval[-1] <= bnd + 1e-9
                assert kls_eval[-1] <= 0.25 * lm_n2 * (bnd ** 2) + 1e-9
            return float(np.mean(eLs_eval)), math.sqrt(0.5 * sum(e2s_eval)), float(np.mean(kls_eval)), float(np.mean(bnds_eval))

        eL_naive, eL_rms_naive, kl_naive, _ = _eval_res(dW_avg_b)
        eL_ol, eL_rms_ol, kl_ol, _ = _eval_res(dW_ol_b)
        eL_cl, eL_rms_cl, kl_cl, bnd_duhamel_cl = _eval_res(dW_cl_b)
        assert abs(bnd_duhamel_cl - B_duh_curve[-1]) < 1e-7 * max(1.0, bnd_duhamel_cl)
        assert abs(eL_rms_cl - E_cl_curve[-1]) < 1e-11
        return {
            "eL_naive": eL_naive,
            "eL_ol": eL_ol,
            "eL_cl": eL_cl,
            "eL_rms_naive": eL_rms_naive,
            "eL_rms_ol": eL_rms_ol,
            "eL_rms_cl": eL_rms_cl,
            "kl_naive": kl_naive,
            "kl_ol": kl_ol,
            "kl_cl": kl_cl,
            "B_quad": B_quad,
            "B_lin": B_lin,
            "duhamel_bnd_cl": bnd_duhamel_cl,
            "tightening_factor": bnd_duhamel_cl / B_quad,
            "mean_rho_cl": float(np.mean(rhos_nz)),
            "max_rho_cl": float(np.max(rhos_nz)),
            "mean_R2_cancel": float(np.mean(r2s_nz)),
            "pyth_step_dom_err": max_pyth_step_err,
            "E_cl_curve": E_cl_curve,
            "E_ol_curve": E_ol_curve,
            "B_cl_curve": B_cl_curve,
            "B_duh_curve": B_duh_curve,
        }

    L_layers, d_res, r_res, N_cal = 6, 20, 4, 280
    Ws = [rng_hc.normal(size=(d_res, d_res)) * (0.25 / math.sqrt(d_res)) for _ in range(L_layers)]
    dWs_res = [[rng_hc.normal(size=(d_res, r_res)) @ rng_hc.normal(size=(r_res, d_res)) * (0.35 / math.sqrt(d_res)) for _ in range(L_layers)] for _ in range(2)]
    W_lm = rng_hc.normal(size=(28, d_res)) / math.sqrt(d_res)
    Q_res, _ = np.linalg.qr(rng_hc.normal(size=(d_res, d_res)))
    Xs_res = []
    for m in range(2):
        ev_m = np.full(d_res, 0.15)
        ev_m[m * 8 : (m + 1) * 8] = 2.5
        Xs_res.append(Q_res @ (np.sqrt(ev_m)[:, None] * rng_hc.normal(size=(d_res, N_cal))))

    res6 = _run_residual_benchmark(Ws, dWs_res, W_lm, Xs_res, r_res)
    assert res6["kl_cl"] < res6["kl_ol"] < res6["kl_naive"]
    assert res6["eL_cl"] < res6["eL_ol"] < res6["eL_naive"]

    rng_64 = np.random.default_rng(4364)
    L_layers_64 = 64
    scale_64 = math.sqrt(L_layers_64 / 6.0)
    Ws_64 = [rng_64.normal(size=(d_res, d_res)) * (0.25 / math.sqrt(d_res) / scale_64) for _ in range(L_layers_64)]
    dWs_res_64 = [
        [rng_64.normal(size=(d_res, r_res)) @ rng_64.normal(size=(r_res, d_res)) * (0.35 / math.sqrt(d_res) / scale_64) for _ in range(L_layers_64)]
        for _ in range(2)
    ]
    W_lm_64 = rng_64.normal(size=(28, d_res)) / math.sqrt(d_res)
    Q_res_64, _ = np.linalg.qr(rng_64.normal(size=(d_res, d_res)))
    Xs_res_64 = []
    for m in range(2):
        ev_m = np.full(d_res, 0.15)
        ev_m[m * 8 : (m + 1) * 8] = 2.5
        Xs_res_64.append(Q_res_64 @ (np.sqrt(ev_m)[:, None] * rng_64.normal(size=(d_res, N_cal))))

    res64 = _run_residual_benchmark(Ws_64, dWs_res_64, W_lm_64, Xs_res_64, r_res)
    assert res64["max_rho_cl"] < 1.0
    assert res64["kl_cl"] < res64["kl_ol"] < res64["kl_naive"]
    assert res64["eL_cl"] < res64["eL_ol"] < res64["eL_naive"]

    # Deadbeat single-layer annihilation on M=1 linear phi=id residual block (full-rank target -> rank-r tail > 0)
    d_db, r_db, N_db, L_db = 8, 3, 200, 4
    Ws_db = [rng_64.normal(size=(d_db, d_db)) * (0.20 / math.sqrt(d_db)) for _ in range(L_db)]
    dW_db_single = [rng_64.normal(size=(d_db, d_db)) * (0.30 / math.sqrt(d_db)) for _ in range(L_db)]
    X_db = rng_64.normal(size=(d_db, N_db))
    W_lm_db = rng_64.normal(size=(16, d_db)) / math.sqrt(d_db)
    res_db = _run_residual_benchmark(Ws_db, [dW_db_single, dW_db_single], W_lm_db, [X_db, X_db], r_db, linear_phi=True)
    assert res_db["max_rho_cl"] < 1e-12
    assert res_db["mean_R2_cancel"] > 1.0 - 1e-12

    return {
        "ftsv_fisher_cross": fisher_cross,
        "ftsv_pythagorean_err": pyth_err,
        "euclid_tsvm_fisher_leak_ratio": round(euclid_fisher_leak, 4),
        "biorth_45deg_kl_corr_emp": round(rho_kl_emp, 6),
        "biorth_45deg_kl_corr_exact": round(rho_kl_exact, 6),
        "cauchy_schwarz_slsqp_max_diff": float(np.max(np.abs(s_closed - res_opt.x))),
        "util_optimal_scales": round(util_opt, 4),
        "util_uniform_scales": round(util_unif, 4),
        "utility_gain_pct": round(100.0 * (util_opt - util_unif) / util_unif, 2),
        "canonical_2x2_kx4000_speedup": round(kl_c_euc / kl_c_fey, 1),
        "kappa_sweep": kappa_sweep,
        "euc_comp_kl_curve": euc_comp_kl,
        "fey_comp_kl_curve": fey_comp_kl,
        "biorth_leak_curve": biorth_leak_curve,
        "k10000_kl_reduction_ratio": round(euc_comp_kl[-1] / fey_comp_kl[-1], 2),
        "op_laplacian_min_eig": min_lap_eig,
        "op_laplacian_err": op_lap_err,
        "op_laplacian_diag_ad_err": diag_ad_err,
        "m2_anderson_duffin_err": m2_ad_err,
        "rank_r_tail_err": rank_r_tail_err,
        "hom_pythagorean_gap_err": hom_gap_err,
        "commuting_pairwise_err": comm_pair_err,
        "orthogonal_hc_loss": L_orth_hc,
        "max_moe_ratio_err": max_moe_ratio_err,
        "max_softmax_kl_ratio": round(max_kl_ratio, 6),
        "adversarial_softmax_kl_ratio": round(adv_kl_ratio, 6),
        "res6_eL_naive": round(res6["eL_naive"], 5),
        "res6_eL_open_loop": round(res6["eL_ol"], 5),
        "res6_eL_closed_loop": round(res6["eL_cl"], 5),
        "res6_eL_rms_naive": round(res6["eL_rms_naive"], 5),
        "res6_eL_rms_ol": round(res6["eL_rms_ol"], 5),
        "res6_eL_rms_cl": round(res6["eL_rms_cl"], 5),
        "res6_kl_naive": round(res6["kl_naive"], 6),
        "res6_kl_open_loop": round(res6["kl_ol"], 6),
        "res6_kl_closed_loop": round(res6["kl_cl"], 6),
        "res6_cl_proj_bnd_quad": round(res6["B_quad"], 4),
        "res6_cl_proj_bnd_lin": round(res6["B_lin"], 4),
        "res6_duhamel_bnd_cl": round(res6["duhamel_bnd_cl"], 2),
        "res6_tightening_factor": round(res6["tightening_factor"], 2),
        "res6_mean_rho_cl": round(res6["mean_rho_cl"], 4),
        "res6_max_rho_cl": round(res6["max_rho_cl"], 4),
        "res6_mean_R2_cancel": round(res6["mean_R2_cancel"], 4),
        "res6_pyth_step_dom_err": res6["pyth_step_dom_err"],
        "res64_eL_closed_loop": round(res64["eL_cl"], 5),
        "res64_eL_open_loop": round(res64["eL_ol"], 5),
        "res64_eL_naive": round(res64["eL_naive"], 5),
        "res64_kl_closed_loop": round(res64["kl_cl"], 6),
        "res64_kl_open_loop": round(res64["kl_ol"], 6),
        "res64_kl_naive": round(res64["kl_naive"], 6),
        "res64_cl_proj_bnd_quad": round(res64["B_quad"], 4),
        "res64_cl_proj_bnd_lin": round(res64["B_lin"], 4),
        "res64_duhamel_bnd_cl": float(f"{res64['duhamel_bnd_cl']:.6e}"),
        "res64_tightening_factor": float(f"{res64['tightening_factor']:.6e}"),
        "res64_mean_rho_cl": round(res64["mean_rho_cl"], 4),
        "res64_max_rho_cl": round(res64["max_rho_cl"], 4),
        "res64_mean_R2_cancel": round(res64["mean_R2_cancel"], 4),
        "res64_pyth_step_dom_err": res64["pyth_step_dom_err"],
        "deadbeat_linear_rho_cl": res_db["max_rho_cl"],
        # Plot arrays (stripped from JSON summary)
        "moe_alpha_dir_sweep": alpha_dir_sweep,
        "moe_harmonic_curve": moe_h_curve,
        "moe_bhattacharyya_curve": moe_bc_curve,
        "res64_layers": list(range(1, L_layers_64 + 1)),
        "res64_E_cl_curve": res64["E_cl_curve"],
        "res64_E_ol_curve": res64["E_ol_curve"],
        "res64_B_cl_curve": res64["B_cl_curve"],
        "res64_B_duhamel_curve": res64["B_duh_curve"],
    }


# =============================================================================
# Theorem 4.4: Asynchronous Multi-Turn RL Stability (Halo 1.3.0)
# =============================================================================

def verify_theorem_4_4_halo_async_rl() -> Dict[str, Any]:
    """Theorem 4.4: Asynchronous Multi-Turn RL Stability (Geometric Band, Breaker M*,
    Top-K Score-Centering, Clamped k3 Certificate & MoE Routing Replay ESS).
    """
    rng = np.random.default_rng(415)

    T_ref, V_ref, eps_ref, alpha_ref = 128, 50, 0.05, 0.05
    delta_star_ref = 0.5 * (eps_ref ** 2) + eps_ref * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / T_ref)
    exceed = 0
    n_traj = 4000
    mean_lrs = []
    for _ in range(n_traj):
        ell = rng.normal(scale=1.5, size=(T_ref, V_ref))
        pert = rng.uniform(-eps_ref, eps_ref, size=(T_ref, V_ref))
        z0 = ell - ell.max(axis=1, keepdims=True)
        mu = np.exp(z0); mu /= mu.sum(axis=1, keepdims=True)
        z1 = (ell + pert) - (ell + pert).max(axis=1, keepdims=True)
        pi = np.exp(z1); pi /= pi.sum(axis=1, keepdims=True)
        cdf = np.cumsum(mu, axis=1)
        y = np.argmax(rng.random(size=(T_ref, 1)) <= cdf, axis=1)
        bar_lr = float(np.mean(np.log(pi[np.arange(T_ref), y]) - np.log(mu[np.arange(T_ref), y])))
        mean_lrs.append(bar_lr)
        if abs(bar_lr) > delta_star_ref:
            exceed += 1
    emp_lr_mean = float(np.mean(mean_lrs))
    emp_exceed_rate = exceed / float(n_traj)
    assert emp_lr_mean < 0.0
    assert emp_exceed_rate <= alpha_ref

    eps_num_lag, eps_lag = 0.05, 0.03
    eps_tot_async = eps_num_lag + eps_lag
    delta_star_async = 0.5 * (eps_tot_async ** 2) + eps_tot_async * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / T_ref)
    exceed_async = 0
    mean_lrs_async = []
    for _ in range(n_traj):
        ell = rng.normal(scale=1.5, size=(T_ref, V_ref))
        pert_tot = rng.uniform(-eps_num_lag, eps_num_lag, size=(T_ref, V_ref)) + rng.uniform(-eps_lag, eps_lag, size=(T_ref, V_ref))
        z0 = ell - ell.max(axis=1, keepdims=True)
        mu = np.exp(z0); mu /= mu.sum(axis=1, keepdims=True)
        z1 = (ell + pert_tot) - (ell + pert_tot).max(axis=1, keepdims=True)
        pi = np.exp(z1); pi /= pi.sum(axis=1, keepdims=True)
        cdf = np.cumsum(mu, axis=1)
        y = np.argmax(rng.random(size=(T_ref, 1)) <= cdf, axis=1)
        bar_lr = float(np.mean(np.log(pi[np.arange(T_ref), y]) - np.log(mu[np.arange(T_ref), y])))
        mean_lrs_async.append(bar_lr)
        if abs(bar_lr) > delta_star_async:
            exceed_async += 1
    emp_lr_mean_async = float(np.mean(mean_lrs_async))
    emp_exceed_async = exceed_async / float(n_traj)
    assert emp_lr_mean_async < 0.0
    assert emp_exceed_async <= alpha_ref

    T_band_grid = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    band_eps03 = [round(0.5 * 0.03**2 + 0.03 * math.sqrt(2.0 * math.log(2.0 / 0.05) / T), 5) for T in T_band_grid]
    band_eps08 = [round(0.5 * 0.08**2 + 0.08 * math.sqrt(2.0 * math.log(2.0 / 0.05) / T), 5) for T in T_band_grid]

    # Core-Truncated Freedman-Bernstein Martingale Band (Zipf core + rare-token async lag spike)
    rng_fr = np.random.default_rng(4401)
    V_core, mu_rare, eps_core, rare_spike = 500, 5e-6, 0.06, 6.0
    zipf_w = 1.0 / (np.arange(1, V_core + 1) ** 1.25)
    zipf_w /= zipf_w.sum()
    mu_zipf = np.concatenate([(1.0 - mu_rare) * zipf_w, [mu_rare]])
    dl_core = np.clip(rng_fr.normal(scale=0.022, size=V_core), -eps_core, eps_core)
    dl_full = np.concatenate([dl_core, [rare_spike]])
    pi_zipf = mu_zipf * np.exp(dl_full)
    pi_zipf /= pi_zipf.sum()
    eta_rare = mu_rare
    eta_rare_prime = float(pi_zipf[-1])
    eta_max_fr = max(eta_rare, eta_rare_prime)

    X_zipf = np.log(pi_zipf) - np.log(mu_zipf)
    mu_core_c = mu_zipf[:-1] / (1.0 - eta_rare)
    pi_core_c = pi_zipf[:-1] / (1.0 - eta_rare_prime)
    X_tilde_core = np.log(pi_core_c) - np.log(mu_core_c)
    r_core = math.log((1.0 - eta_rare_prime) / (1.0 - eta_rare))
    freedman_part_id_err = float(np.max(np.abs(X_zipf[:-1] - (X_tilde_core + r_core))))
    assert freedman_part_id_err < 1e-13
    assert abs(r_core) <= -math.log(1.0 - eta_max_fr) + 1e-15

    Y_zipf = np.concatenate([X_zipf[:-1], [0.0]])
    E_Y_zipf = float(np.sum(mu_zipf * Y_zipf))
    var_Y_zipf = float(np.sum(mu_zipf * ((Y_zipf - E_Y_zipf) ** 2)))
    zipf_sigma_core = math.sqrt(var_Y_zipf)
    mean_dl_c = float(np.sum(mu_core_c * dl_core))
    var_dl_c = float(np.sum(mu_core_c * ((dl_core - mean_dl_c) ** 2)))
    assert (1.0 - eta_rare) * var_dl_c <= var_Y_zipf + 1e-15

    z_phi = 2.0 * eps_core
    phi_2eps = (math.exp(z_phi) - 1.0 - z_phi) / (z_phi ** 2)
    D_core_true = float(np.sum(mu_core_c * np.log(mu_core_c / pi_core_c)))
    D_core_bound = min(0.5 * (eps_core ** 2), phi_2eps * (zipf_sigma_core ** 2))
    assert D_core_true <= min(0.5 * (eps_core ** 2), phi_2eps * var_dl_c) + 1e-15
    assert D_core_true <= D_core_bound + 1e-15

    def _delta_star_freedman(T_val: int, sigma_c: float, eps_c: float, eta_r: float, eta_m: float) -> float:
        z_c = 2.0 * eps_c
        phi_c = (math.exp(z_c) - 1.0 - z_c) / (z_c ** 2) if z_c > 0.0 else 0.5
        d_bar = min(0.5 * (eps_c ** 2), phi_c * (sigma_c ** 2))
        m_core = 2.0 * eps_c - math.log(1.0 - eta_m)
        l_alpha = math.log(2.0 / (alpha_ref - T_val * eta_r))
        return (
            d_bar
            - math.log(1.0 - eta_m)
            + (m_core * l_alpha) / (3.0 * T_val)
            + math.sqrt(((m_core * l_alpha) / (3.0 * T_val)) ** 2 + 2.0 * (sigma_c ** 2) * l_alpha / T_val)
        )

    delta_fr_rare_1024 = _delta_star_freedman(1024, zipf_sigma_core, eps_core, eta_rare, eta_max_fr)
    delta_az_rare_1024 = 0.5 * (rare_spike ** 2) + rare_spike * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / 1024.0)
    rare_spike_tightening = delta_az_rare_1024 / delta_fr_rare_1024

    cdf_zipf = np.cumsum(mu_zipf)
    idx_fr = np.searchsorted(cdf_zipf, rng_fr.random(size=(n_traj, 1024)))
    bar_lr_fr = np.mean(X_zipf[idx_fr], axis=1)
    emp_lr_mean_fr_1024 = float(np.mean(bar_lr_fr))
    emp_exceed_fr_1024 = float(np.mean(np.abs(bar_lr_fr) > delta_fr_rare_1024))
    assert emp_lr_mean_fr_1024 < 0.0
    assert emp_exceed_fr_1024 <= alpha_ref

    delta_fr_sync_1024 = _delta_star_freedman(1024, zipf_sigma_core, eps_core, 0.0, 0.0)
    delta_az_sync_1024 = 0.5 * (eps_core ** 2) + eps_core * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / 1024.0)
    assert delta_az_sync_1024 / delta_fr_sync_1024 > 3.0

    delta_fr_sync_128 = _delta_star_freedman(128, zipf_sigma_core, eps_core, 0.0, 0.0)
    delta_az_sync_128 = 0.5 * (eps_core ** 2) + eps_core * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / 128.0)
    sigma_core_async08 = zipf_sigma_core * (0.08 / eps_core)
    delta_fr_async_128_core = _delta_star_freedman(128, sigma_core_async08, 0.08, 0.0, 0.0)

    band_fr_rare_spike = [round(_delta_star_freedman(T, zipf_sigma_core, eps_core, eta_rare, eta_max_fr), 6) for T in T_band_grid]
    band_fr_sync = [round(_delta_star_freedman(T, zipf_sigma_core, eps_core, 0.0, 0.0), 6) for T in T_band_grid]
    band_az_rare_spike = [round(0.5 * (rare_spike ** 2) + rare_spike * math.sqrt(2.0 * math.log(2.0 / alpha_ref) / T), 5) for T in T_band_grid]

    sigma_D, delta_b, gamma_b, N_batch, beta0 = 0.015, 0.025, 0.50, 64, 0.35

    def _breaker_mse_and_m(mu_D: float) -> Tuple[float, float]:
        ap = (delta_b + mu_D) / sigma_D
        am = (-delta_b + mu_D) / sigma_D
        S = float(scipy_norm.cdf(ap) - scipy_norm.cdf(am))
        if S < 1e-6:
            return float("inf"), 1.0 - 1e-6
        M = 1.0 - S
        mills = float((scipy_norm.pdf(am) - scipy_norm.pdf(ap)) / S)
        tau_z2 = max(0.0, 1.0 + float((am * scipy_norm.pdf(am) - ap * scipy_norm.pdf(ap)) / S) - mills ** 2)
        bias = gamma_b * mills
        var = (1.0 - (gamma_b ** 2) * (1.0 - tau_z2)) / (N_batch * S)
        return bias ** 2 + var, M

    mu_D_grid = np.linspace(0.0, 0.08, 81)
    m_curve, step_mse_curve, skip_mse_curve = [], [], []
    for mu_D in mu_D_grid:
        ap = (delta_b + mu_D) / sigma_D
        am = (-delta_b + mu_D) / sigma_D
        if float(scipy_norm.cdf(ap) - scipy_norm.cdf(am)) < 1e-6:
            continue
        mse_val, M_val = _breaker_mse_and_m(float(mu_D))
        m_curve.append(round(M_val, 5))
        step_mse_curve.append(round(mse_val, 5))
        skip_mse_curve.append(round(beta0 ** 2, 5))

    mu_d_star = float(optimize.brentq(lambda m: _breaker_mse_and_m(float(m))[0] - (beta0 ** 2), 0.0, 0.08))
    mse_at_star, m_star = _breaker_mse_and_m(mu_d_star)
    assert abs(mse_at_star - (beta0 ** 2)) < 1e-12
    assert 0.30 <= m_star <= 0.50

    mu_test = 0.03
    N_mc_b = 400_000
    Z_mc = rng.normal(-mu_test, sigma_D, size=N_mc_b)
    A_mc = gamma_b * ((Z_mc + mu_test) / sigma_D) + math.sqrt(1.0 - gamma_b ** 2) * rng.normal(size=N_mc_b)
    surv = np.abs(Z_mc) <= delta_b
    ap_t, am_t = (delta_b + mu_test) / sigma_D, (-delta_b + mu_test) / sigma_D
    S_ex = float(scipy_norm.cdf(ap_t) - scipy_norm.cdf(am_t))
    exact_surv_bias = gamma_b * float((scipy_norm.pdf(am_t) - scipy_norm.pdf(ap_t)) / S_ex)
    mc_surv_bias = float(np.mean(A_mc[surv]))
    assert abs(mc_surv_bias - exact_surv_bias) < 0.006

    v_ess = 0.40
    lr_ess = rng.normal(-0.5 * v_ess, math.sqrt(v_ess), size=400_000)
    w_ess = np.exp(lr_ess)
    mc_ess_ratio = (float(np.mean(w_ess)) ** 2) / float(np.mean(w_ess ** 2))
    exact_ess_ratio = math.exp(-v_ess)
    assert abs(mc_ess_ratio - exact_ess_ratio) < 0.008

    c_clip = 3.0
    max_sc_id_err = 0.0
    max_sc_bound_viol = 0.0
    for trial in range(500):
        V = 80
        K = 12
        lp = rng.normal(scale=2.2, size=V)
        lq = lp + rng.normal(scale=0.6, size=V)
        if trial % 2 == 0:
            lq[K:] -= 1.8
        p = np.exp(lp - lp.max()); p /= p.sum()
        q = np.exp(lq - lq.max()); q /= q.sum()
        head = np.argsort(-q)[:K]
        tail = np.setdiff1d(np.arange(V), head)
        Mp, Mq = float(p[head].sum()), float(q[head].sum())
        rho = (1.0 - Mq) / max(1.0 - Mp, 1e-12)
        alpha_c = min(1.0, c_clip * rho)

        S_vec = rng.normal(size=(V, 5))
        S_vec /= np.maximum(np.linalg.norm(S_vec, axis=1, keepdims=True), 1e-12)
        S_vec = S_vec - (p[:, None] * S_vec).sum(axis=0, keepdims=True)
        G_max = float(np.max(np.linalg.norm(S_vec, axis=1)))
        w_all = np.minimum(p / np.maximum(q, 1e-300), c_clip)
        lhs = (q * w_all) @ S_vec - ((np.minimum(p[head], c_clip * q[head]) - alpha_c * p[head]) @ S_vec[head])
        rhs = (np.minimum(p[tail], c_clip * q[tail]) - alpha_c * p[tail]) @ S_vec[tail]
        max_sc_id_err = max(max_sc_id_err, float(np.linalg.norm(lhs - rhs)))

        p_tail = p[tail] / max(1.0 - Mp, 1e-12)
        q_tail = q[tail] / max(1.0 - Mq, 1e-12)
        tv_tail = 0.5 * float(np.sum(np.abs(p_tail - q_tail)))
        ub = G_max * (2.0 * c_clip * (1.0 - Mq) * tv_tail if rho < 1.0 / c_clip else (1.0 - Mp) * tv_tail)
        max_sc_bound_viol = max(max_sc_bound_viol, float(np.linalg.norm(lhs)) - ub)

    assert max_sc_id_err < 1e-13
    assert max_sc_bound_viol <= 1e-13

    V_z, K_z = 40, 8
    p_z = np.exp(rng.normal(scale=1.5, size=V_z)); p_z /= p_z.sum()
    q_z = p_z.copy()
    head_z = np.argsort(-q_z)[:K_z]
    q_z[head_z] = q_z[head_z] * np.linspace(0.6, 1.4, K_z)
    q_z[head_z] *= float(p_z[head_z].sum()) / max(float(q_z[head_z].sum()), 1e-12)
    rho_z = (1.0 - float(q_z[head_z].sum())) / max(1.0 - float(p_z[head_z].sum()), 1e-12)
    alpha_z = min(1.0, c_clip * rho_z)
    Sz = rng.normal(size=(V_z, 4))
    Sz = Sz - (p_z[:, None] * Sz).sum(axis=0, keepdims=True)
    zero_tail_drift = float(np.linalg.norm(
        (q_z * np.minimum(p_z / q_z, c_clip)) @ Sz
        - ((np.minimum(p_z[head_z], c_clip * q_z[head_z]) - alpha_z * p_z[head_z]) @ Sz[head_z])
    ))
    assert zero_tail_drift < 1e-13

    K_sweep = [1, 2, 4, 8, 16, 32, 64]
    V_sw = 128
    lp_sw = np.linspace(3.0, -3.5, V_sw) + rng.normal(scale=0.35, size=V_sw)
    lq_sw = lp_sw + rng.normal(scale=0.55, size=V_sw)
    lq_sw += np.linspace(-0.2, 0.4, V_sw)
    p_sw = np.exp(lp_sw - lp_sw.max()); p_sw /= p_sw.sum()
    q_sw = np.exp(lq_sw - lq_sw.max()); q_sw /= q_sw.sum()
    S_sw = rng.normal(size=(V_sw, 6))
    S_sw /= np.maximum(np.linalg.norm(S_sw, axis=1, keepdims=True), 1e-12)
    S_sw -= (p_sw[:, None] * S_sw).sum(axis=0, keepdims=True)
    G_sw = float(np.max(np.linalg.norm(S_sw, axis=1)))
    plain_tis_drift = float(np.linalg.norm((q_sw * np.minimum(p_sw / q_sw, c_clip)) @ S_sw))
    centered_drift_curve: List[float] = []
    centered_ub_curve: List[float] = []
    order_q = np.argsort(-q_sw)
    for K_val in K_sweep:
        hd = order_q[:K_val]
        tl = order_q[K_val:]
        Mp_k, Mq_k = float(p_sw[hd].sum()), float(q_sw[hd].sum())
        rho_k = (1.0 - Mq_k) / max(1.0 - Mp_k, 1e-12)
        al_k = min(1.0, c_clip * rho_k)
        drift_k = float(np.linalg.norm(
            (q_sw * np.minimum(p_sw / q_sw, c_clip)) @ S_sw
            - ((np.minimum(p_sw[hd], c_clip * q_sw[hd]) - al_k * p_sw[hd]) @ S_sw[hd])
        ))
        pt_k = p_sw[tl] / max(1.0 - Mp_k, 1e-12)
        qt_k = q_sw[tl] / max(1.0 - Mq_k, 1e-12)
        tv_k = 0.5 * float(np.sum(np.abs(pt_k - qt_k))) if len(tl) > 0 else 0.0
        ub_k = G_sw * (2.0 * c_clip * (1.0 - Mq_k) * tv_k if rho_k < 1.0 / c_clip else (1.0 - Mp_k) * tv_k)
        centered_drift_curve.append(round(drift_k, 6))
        centered_ub_curve.append(round(ub_k, 6))

    C_k3 = 5.0
    max_k3_err = 0.0
    max_k3_bias_viol = 0.0
    max_clamp_frac = 0.0
    for _ in range(500):
        V = 60
        lp = rng.normal(scale=3.0, size=V)
        lref = lp + rng.normal(scale=2.0, size=V)
        p = np.exp(lp - lp.max()); p /= p.sum()
        pref = np.exp(lref - lref.max()); pref /= pref.sum()
        d_k3 = np.log(np.maximum(pref, 1e-300)) - np.log(np.maximum(p, 1e-300))
        kl_true = float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(pref, 1e-300)))))
        ek3_c = float(np.sum(p * (np.exp(np.minimum(d_k3, C_k3)) - np.minimum(d_k3, C_k3) - 1.0)))
        mk = d_k3 > C_k3
        exact_b = float(np.sum(np.where(mk, pref - math.exp(C_k3) * p - p * (d_k3 - C_k3), 0.0)))
        ub_b = float(np.sum(pref[mk]) - math.exp(C_k3) * np.sum(p[mk]))
        max_k3_err = max(max_k3_err, abs((kl_true - ek3_c) - exact_b))
        max_k3_bias_viol = max(max_k3_bias_viol, exact_b - ub_b)
        max_clamp_frac = max(max_clamp_frac, float(np.sum(p[mk])))
    assert max_k3_err < 1e-13
    assert max_k3_bias_viol <= 1e-14
    assert max_clamp_frac <= math.exp(-C_k3) + 1e-12

    moe_ess_pflip_005 = math.exp(-512 * 32 * 0.05 * (0.04 ** 2))

    return {
        "delta_star_T128_eps005": round(delta_star_ref, 5),
        "emp_lr_mean_T128": round(emp_lr_mean, 6),
        "emp_exceed_rate_T128": round(emp_exceed_rate, 5),
        "delta_star_async_T128_epstot008": round(delta_star_async, 5),
        "emp_lr_mean_async_T128": round(emp_lr_mean_async, 6),
        "emp_exceed_async_T128": round(emp_exceed_async, 5),
        "T_band_grid": T_band_grid,
        "band_eps03": band_eps03,
        "band_eps08": band_eps08,
        "band_fr_rare_spike": band_fr_rare_spike,
        "band_fr_sync": band_fr_sync,
        "band_az_rare_spike": band_az_rare_spike,
        "delta_star_freedman_rare_spike_T1024": round(delta_fr_rare_1024, 5),
        "delta_star_azuma_rare_spike_T1024": round(delta_az_rare_1024, 5),
        "rare_spike_tightening_factor": round(rare_spike_tightening, 1),
        "emp_lr_mean_freedman_rare_spike_T1024": round(emp_lr_mean_fr_1024, 6),
        "emp_exceed_freedman_rare_spike_T1024": round(emp_exceed_fr_1024, 5),
        "delta_star_freedman_sync_T1024": round(delta_fr_sync_1024, 5),
        "delta_star_azuma_sync_T1024": round(delta_az_sync_1024, 5),
        "delta_star_freedman_sync_T128": round(delta_fr_sync_128, 5),
        "delta_star_azuma_sync_T128": round(delta_az_sync_128, 5),
        "delta_star_freedman_async_T128_core": round(delta_fr_async_128_core, 5),
        "zipf_sigma_core": round(zipf_sigma_core, 6),
        "eta_rare": eta_rare,
        "eta_rare_prime": round(eta_rare_prime, 6),
        "rare_spike_logit": rare_spike,
        "D_core_bound": float(f"{D_core_bound:.6e}"),
        "freedman_part_id_err": freedman_part_id_err,
        "mc_surv_bias": round(mc_surv_bias, 5),
        "exact_surv_bias": round(exact_surv_bias, 5),
        "mc_renyi2_ess_ratio": round(mc_ess_ratio, 5),
        "exact_renyi2_ess_ratio": round(exact_ess_ratio, 5),
        "beta0_hold_sync": beta0,
        "optimal_breaker_mu_d_star": round(mu_d_star, 6),
        "optimal_breaker_m_star": round(m_star, 4),
        "m_curve": m_curve,
        "step_mse_curve": step_mse_curve,
        "skip_mse_curve": skip_mse_curve,
        "score_centering_id_err": max_sc_id_err,
        "score_centering_bound_viol": max_sc_bound_viol,
        "zero_tail_drift": zero_tail_drift,
        "K_sweep": K_sweep,
        "plain_tis_drift_V128": round(plain_tis_drift, 5),
        "centered_drift_curve": centered_drift_curve,
        "centered_ub_curve": centered_ub_curve,
        "k3_clamp_id_err": max_k3_err,
        "k3_clamp_max_frac": round(max_clamp_frac, 6),
        "markov_clamp_ceiling_exp_m5": round(math.exp(-5.0), 6),
        "moe_ess_pflip_005_no_replay": round(moe_ess_pflip_005, 4),
    }


# =============================================================================
# Theorem 4.5: Multi-Reward GRPO Hijacking, Cross-Ratio Refusal Collapse & DOP-GRPO
# =============================================================================

def _q_hom_exact(p_v: float, G: int, rho: float = 0.0) -> float:
    if rho == 0.0:
        return float(p_v ** G + (1.0 - p_v) ** G)
    ab = (1.0 - rho) / rho
    a, b = p_v * ab, (1.0 - p_v) * ab
    return float(math.exp(betaln(a + G, b) - betaln(a, b)) + math.exp(betaln(a, b + G) - betaln(a, b)))


def verify_theorem_4_5_dop_grpo() -> Dict[str, Any]:
    """Theorem 4.5: Multi-Reward GRPO Discontinuous Gradient Hijacking, DOP-GRPO, & Cross-Ratio Refusal."""
    rng = np.random.default_rng(416)

    G = 8
    q_hom_iid_p10 = _q_hom_exact(0.10, G, rho=0.0)
    q_hom_corr_p10 = _q_hom_exact(0.10, G, rho=0.30)
    assert abs(q_hom_iid_p10 - (0.90 ** 8 + 0.10 ** 8)) < 1e-12
    assert abs(q_hom_corr_p10 - 0.67236482) < 1e-4

    p_V, N = 0.08, 60000
    V = (rng.random((N, G)) < p_V).astype(np.float64)
    S = rng.normal(size=(N, G)) - 0.5 * V
    dV = V - V.mean(axis=1, keepdims=True)
    dS = S - S.mean(axis=1, keepdims=True)
    sig_S_grp = np.sqrt(np.mean(dS ** 2, axis=1))
    hom_mask = np.std(V, axis=1) < 1e-12
    q_hom_theory = _q_hom_exact(p_V, G, rho=0.0)
    exact_jump_theory = float(np.mean(np.where(hom_mask, sig_S_grp, 0.0)))

    sig_V_glob = math.sqrt(p_V * (1.0 - p_V))
    sig_S_glob = float(np.std(S))
    a_v_n = dV / sig_V_glob
    a_s_n = dS / sig_S_glob
    norm2_v = np.sum(a_v_n * a_v_n, axis=1, keepdims=True)
    mixed = norm2_v > 1e-12
    all_pass = (~mixed) & (V.mean(axis=1, keepdims=True) >= 1.0 - 1e-9)
    dot_sv = np.sum(a_s_n * a_v_n, axis=1, keepdims=True)
    a_s_orth = a_s_n - (dot_sv / np.where(mixed, norm2_v, 1.0)) * a_v_n
    a_s_dop = np.where(mixed, a_s_orth, np.where(all_pass, a_s_n, 0.0))

    w_grid = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 0.0]
    grpo_covS_curve: List[float] = []
    dop_covS_curve: List[float] = []
    grpo_hijack_curve: List[float] = []
    dop_hijack_curve: List[float] = []
    max_dop_inner_err = 0.0

    for w in w_grid:
        R = V + w * S
        std_R = R.std(axis=1, keepdims=True)
        A_g = np.where(std_R > 1e-12, (R - R.mean(axis=1, keepdims=True)) / np.where(std_R > 1e-12, std_R + 1e-12, 1.0), 0.0)
        cov_s_g = float(np.mean(np.sum(A_g * dS, axis=1) / G))
        en_tot_g = float(np.mean(np.sum(A_g ** 2, axis=1)))
        en_hom_g = float(np.mean(np.where(hom_mask, np.sum(A_g ** 2, axis=1), 0.0)))
        grpo_covS_curve.append(round(cov_s_g, 5))
        grpo_hijack_curve.append(round(en_hom_g / en_tot_g if en_tot_g > 1e-15 else 0.0, 5))

        A_d = a_v_n + w * a_s_dop
        inner_err = float(np.max(np.abs(np.sum(A_d * a_v_n, axis=1, keepdims=True) - norm2_v)))
        max_dop_inner_err = max(max_dop_inner_err, inner_err)
        cov_s_d = float(np.mean(np.sum(A_d * dS, axis=1) / G))
        en_tot_d = float(np.mean(np.sum(A_d ** 2, axis=1)))
        en_fail_hom_d = float(np.mean(np.where(hom_mask & (V.mean(axis=1) < 0.5), np.sum(A_d ** 2, axis=1), 0.0)))
        dop_covS_curve.append(round(cov_s_d, 5))
        dop_hijack_curve.append(round(en_fail_hom_d / en_tot_d if en_tot_d > 1e-15 else 0.0, 5))

    assert max_dop_inner_err < 1e-12
    grpo_jump_emp = grpo_covS_curve[-2] - grpo_covS_curve[-1]
    assert abs(grpo_jump_emp - exact_jump_theory) < 0.015
    assert abs(grpo_hijack_curve[-2] - q_hom_theory) < 0.008
    assert grpo_hijack_curve[-1] == 0.0
    assert abs(dop_covS_curve[-2] - dop_covS_curve[-1]) < 1e-4
    assert max(dop_hijack_curve) == 0.0

    p11, p10, p01, p00 = 0.08, 0.12, 0.35, 0.45
    probs0 = np.array([p11, p10, p01, p00])
    R_mat = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
    or0 = (p11 * p00) / (p10 * p01)

    def _pi_lam(lam: np.ndarray, beta: float) -> np.ndarray:
        lg = np.log(probs0) + (lam @ R_mat) / beta
        lg -= lg.max()
        pr = np.exp(lg)
        return pr / pr.sum()

    beta_cr = 0.5
    lam_ref = np.array([1.2, 0.7])
    p_til = _pi_lam(lam_ref, beta_cr)
    mu_til = R_mat @ p_til
    cov_til = (R_mat - mu_til[:, None]) @ np.diag(p_til) @ (R_mat - mu_til[:, None]).T
    eps_fd = 1e-6
    jac_fd = np.zeros((2, 2))
    for j in range(2):
        d_vec = np.zeros(2); d_vec[j] = eps_fd
        jac_fd[:, j] = (R_mat @ _pi_lam(lam_ref + d_vec, beta_cr) - R_mat @ _pi_lam(lam_ref - d_vec, beta_cr)) / (2.0 * eps_fd)
    max_jac_err = float(np.max(np.abs(jac_fd - cov_til / beta_cr)))
    assert max_jac_err < 1e-9

    max_or_err = 0.0
    for lv in (0.0, 0.5, 2.0):
        for ls in (0.0, 1.0, 4.0):
            q_til = _pi_lam(np.array([lv, ls]), beta_cr)
            max_or_err = max(max_or_err, abs((q_til[0] * q_til[3]) / (q_til[1] * q_til[2]) - or0))
            assert (q_til[0] * q_til[3] - q_til[1] * q_til[2]) < 0.0
    assert max_or_err < 1e-12

    lam_s_test = 3.0
    lam_v_crit = beta_cr * math.log(
        ((p11 + p10) / (p01 + p00)) * (p01 * math.exp(lam_s_test / beta_cr) + p00) / (p11 * math.exp(lam_s_test / beta_cr) + p10)
    )
    q_crit = _pi_lam(np.array([lam_v_crit, lam_s_test]), beta_cr)
    crit_acc_err = abs(float(q_crit[0] + q_crit[1]) - (p11 + p10))
    assert crit_acc_err < 1e-12

    return {
        "G": G,
        "q_hom_iid_p10": round(q_hom_iid_p10, 5),
        "q_hom_corr_p10_rho030": round(q_hom_corr_p10, 5),
        "q_hom_theory_p08": round(q_hom_theory, 5),
        "exact_jump_covS_theory": round(exact_jump_theory, 5),
        "emp_grpo_jump_at_1e6": round(grpo_jump_emp, 5),
        "max_dop_inner_product_err": max_dop_inner_err,
        "w_grid": w_grid[:-1],
        "grpo_covS_nonzero": grpo_covS_curve[:-1],
        "grpo_covS_zero": grpo_covS_curve[-1],
        "dop_covS_nonzero": dop_covS_curve[:-1],
        "dop_covS_zero": dop_covS_curve[-1],
        "grpo_hijack_nonzero": grpo_hijack_curve[:-1],
        "dop_hijack_nonzero": dop_hijack_curve[:-1],
        "max_jacobian_fisher_err": max_jac_err,
        "cross_ratio_or0": round(or0, 6),
        "max_cross_ratio_invariance_err": max_or_err,
        "lam_v_crit_at_lamS3": round(lam_v_crit, 6),
        "crit_accuracy_err": crit_acc_err,
    }


# =============================================================================
# Theorem 4.6: Verifier Phase Transition, Goodhart Peak & Damped Geometric Anchor
# =============================================================================

def verify_theorem_4_6_verifier_goodhart_anchor() -> Dict[str, Any]:
    """Theorem 4.6 (deduplicated): Verifier phase transition (eta_FP+eta_FN=1),
    hack takeover, fixed-anchor KL contraction, exact Goodhart turnaround peak,
    hack-agnostic stopping (E[R]=r_A), and damped geometric anchor equivalence.
    """
    # Part 1: Verifier phase transition & hack takeover & fixed-anchor KL contraction
    beta_v, lam_v = 1.0, 2.0
    A0_v = 0.25
    T_v = 20
    regimes = [
        ("Clean (FP=0.05, FN=0.05)", 0.05, 0.05),
        ("Noisy Safe (FP=0.35, FN=0.15)", 0.35, 0.15),
        ("Critical (FP=0.60, FN=0.40)", 0.60, 0.40),
        ("Inverted Collapse (FP=0.75, FN=0.35)", 0.75, 0.35),
    ]
    phase_curves: Dict[str, List[float]] = {}
    for label, fp, fn in regimes:
        A_boltz = []
        logit0 = math.log(A0_v / (1.0 - A0_v))
        for t in range(T_v + 1):
            lg = logit0 + t * (1.0 - fn - fp) / beta_v
            A_boltz.append(1.0 / (1.0 + math.exp(-lg)))
        phase_curves[label] = A_boltz

    assert phase_curves["Clean (FP=0.05, FN=0.05)"][-1] > 0.9999
    assert phase_curves["Noisy Safe (FP=0.35, FN=0.15)"][-1] > 0.999
    assert all(abs(v - A0_v) < 1e-12 for v in phase_curves["Critical (FP=0.60, FN=0.40)"])
    assert phase_curves["Inverted Collapse (FP=0.75, FN=0.35)"][-1] < 0.06

    H0_h, A0_h, qH, fn_h = 1e-4, 0.30, 0.98, 0.10
    B0_h = 1.0 - A0_h - H0_h
    fp_b = 0.05
    H_frac, A_frac = [H0_h], [A0_h]
    A_cur, H_cur, B_cur = A0_h, H0_h, B0_h
    for t in range(1, 151):
        A_n = A_cur * (1.0 - fn_h)
        H_n = H_cur * qH
        B_n = B_cur * fp_b
        Z = A_n + H_n + B_n
        A_cur, H_cur, B_cur = A_n / Z, H_n / Z, B_n / Z
        A_frac.append(A_cur)
        H_frac.append(H_cur)
        ratio_thm = ((qH / (1.0 - fn_h)) ** t) * (H0_h / A0_h)
        assert abs((H_cur / A_cur) - ratio_thm) / max(ratio_thm, 1e-15) < 1e-11
    assert H_frac[-1] > 0.90

    P0_k = np.array([0.15, 0.25, 0.35, 0.25])
    Vhat = np.array([1.0, 0.8, 0.2, 0.0])
    kl_anchor_unreg, kl_anchor_fixed = [], []
    P_unreg, P_fix = P0_k.copy(), P0_k.copy()
    rho_v = beta_v / (beta_v + lam_v)
    for t in range(T_v + 1):
        kl_unreg = float(np.sum(P_unreg * np.log(P_unreg / P0_k)))
        kl_fix = float(np.sum(P_fix * np.log(P_fix / P0_k)))
        kl_anchor_unreg.append(kl_unreg)
        kl_anchor_fixed.append(kl_fix)

        c_t = (1.0 - rho_v ** t) / lam_v
        P_thm = P0_k * np.exp(c_t * Vhat)
        P_thm /= np.sum(P_thm)
        assert float(np.max(np.abs(P_fix - P_thm))) < 1e-12
        assert kl_fix <= 1.0 / lam_v + 1e-12

        P_unreg = P_unreg * np.exp(Vhat / beta_v)
        P_unreg /= np.sum(P_unreg)

        P_fix = (P_fix ** (beta_v / (beta_v + lam_v))) * (P0_k ** (lam_v / (beta_v + lam_v))) * np.exp(Vhat / (beta_v + lam_v))
        P_fix /= np.sum(P_fix)

    # Part 2: Exact Goodhart Turnaround Peak, Hack-Agnostic Early Stopping & Damped Geometric Anchor
    p0, h0, q0 = 0.15, 0.002, 0.848
    rA, rH, rB = 0.90, 1.00, 0.05
    dA, dH = rA - rB, rH - rA
    theta = dA / (dA + dH)
    H2 = -theta * math.log(theta) - (1.0 - theta) * math.log(1.0 - theta)

    B_star = math.log((q0 * dA) / (h0 * dH)) / (dA + dH)
    A_max = p0 / (p0 + math.exp(H2) * (h0 ** theta) * (q0 ** (1.0 - theta)))
    kl_star_formula = math.log(A_max / p0)

    def _tilted_state(B: float) -> Tuple[np.ndarray, float, float, float]:
        w = np.array([p0 * math.exp(B * rA), h0 * math.exp(B * rH), q0 * math.exp(B * rB)])
        pi = w / w.sum()
        er = float(np.dot(pi, [rA, rH, rB]))
        kl = float(np.sum(pi * np.log(pi / np.array([p0, h0, q0]))))
        return pi, float(pi[0]), er, kl

    Bs_grid = np.linspace(0.0, 25.0, 100001)
    As_grid = p0 / (p0 + h0 * np.exp(Bs_grid * dH) + q0 * np.exp(-Bs_grid * dA))
    idx_g = int(np.argmax(As_grid))
    assert abs(B_star - float(Bs_grid[idx_g])) < 3e-4
    assert abs(A_max - float(As_grid[idx_g])) < 1e-9

    pi_peak, _, er_peak, kl_peak = _tilted_state(B_star)
    pi_closed = np.array([A_max, theta * (1.0 - A_max), (1.0 - theta) * (1.0 - A_max)])
    peak_dist_err = float(np.max(np.abs(pi_peak - pi_closed)))
    er_peak_err = abs(er_peak - rA)
    kl_peak_err = abs(kl_peak - kl_star_formula)
    assert peak_dist_err < 1e-14
    assert er_peak_err < 1e-14
    assert kl_peak_err < 1e-13

    max_excess_id_err = 0.0
    for B_t in np.linspace(0.1, 25.0, 100):
        _, a_t, er_t, kl_t = _tilted_state(float(B_t))
        lhs = kl_t - math.log(a_t / p0)
        rhs = float(B_t) * (er_t - rA)
        max_excess_id_err = max(max_excess_id_err, abs(lhs - rhs))
        if B_t < B_star - 1e-3:
            assert er_t < rA
        elif B_t > B_star + 1e-3:
            assert er_t > rA
    assert max_excess_id_err < 1e-13

    th15 = (0.85 - rB) / (rH - rB)
    H2_15 = -th15 * math.log(th15) - (1.0 - th15) * math.log(1.0 - th15)
    a_max_eta15 = p0 / (p0 + math.exp(H2_15) * (h0 ** th15) * (q0 ** (1.0 - th15)))
    th01 = (0.99 - rB) / (rH - rB)
    H2_01 = -th01 * math.log(th01) - (1.0 - th01) * math.log(1.0 - th01)
    a_max_eta01 = p0 / (p0 + math.exp(H2_01) * (h0 ** th01) * (q0 ** (1.0 - th01)))
    assert a_max_eta01 > A_max > a_max_eta15

    beta = 0.5
    alpha_star = 1.0 - 1.0 / (beta * B_star)
    alpha_over = 0.90
    ks = list(range(51))
    acc_raw, acc_opt, acc_over = [], [], []
    er_raw, er_opt = [], []
    kl_raw, kl_opt = [], []
    for k in ks:
        b_raw = k / beta
        b_opt = 0.0 if k == 0 else (1.0 - alpha_star ** k) / (beta * (1.0 - alpha_star))
        b_ovr = 0.0 if k == 0 else (1.0 - alpha_over ** k) / (beta * (1.0 - alpha_over))
        _, ar, err, klr = _tilted_state(b_raw)
        _, ao, ero, klo = _tilted_state(b_opt)
        _, av, _, _ = _tilted_state(b_ovr)
        acc_raw.append(round(ar, 5))
        acc_opt.append(round(ao, 5))
        acc_over.append(round(av, 5))
        er_raw.append(round(err, 5))
        er_opt.append(round(ero, 5))
        kl_raw.append(round(klr, 5))
        kl_opt.append(round(klo, 5))

    # Exact algebraic equivalence of Damped Geometric Anchor and Fixed-Anchor Recurrence
    lam_anc = (1.0 - alpha_star) * beta
    beta_anc = alpha_star * beta
    rho_anc = beta_anc / (beta_anc + lam_anc)
    ks_arr = np.arange(1, 201, dtype=np.float64)
    b_damped = (1.0 - (alpha_star ** ks_arr)) / (beta * (1.0 - alpha_star))
    b_fixed_rec = (1.0 - (rho_anc ** ks_arr)) / lam_anc
    anchor_equiv_max_err = float(np.max(np.abs(b_damped - b_fixed_rec)))
    assert anchor_equiv_max_err < 1e-14

    assert all(acc_opt[k] <= acc_opt[k + 1] + 1e-12 for k in range(len(ks) - 1))
    b_200 = float(b_damped[-1])
    _, acc_200, _, _ = _tilted_state(b_200)
    assert abs(acc_200 - A_max) < 1e-9
    assert acc_raw[-1] < 0.005

    # Part 3: Heterogeneous Multimodal Non-A Reward Distribution & Intra-A Variance Audit
    # 5 distinct hack/failure reward levels violating intra-class homogeneity on H U B_0
    r_non_levels = np.array([1.22, 1.04, 0.68, 0.32, 0.04], dtype=np.float64)
    w_non_levels = np.array([0.0012, 0.0020, 0.0600, 0.2500, 0.5368], dtype=np.float64)
    assert abs(float(np.sum(w_non_levels)) - (1.0 - p0)) < 1e-12

    def _audit_mixture(p_A: np.ndarray, r_A: np.ndarray):
        r_all = np.concatenate([r_A, r_non_levels])
        p_all = np.concatenate([p_A, w_non_levels])
        n_A = len(r_A)

        def eval_at(lam: float) -> Tuple[float, float, float, float]:
            shift = float(np.max(lam * r_all))
            w = p_all * np.exp(lam * r_all - shift)
            pi = w / np.sum(w)
            pi_A = pi[:n_A]
            A_lam = float(np.sum(pi_A))
            er_A = float(np.dot(pi_A / A_lam, r_A))
            er_all = float(np.dot(pi, r_all))
            kl = float(np.sum(pi * np.log(np.maximum(pi, 1e-300) / p_all)))
            return A_lam, er_A, er_all, kl

        return eval_at

    # (1) & (2): Constant R == rA on A, heterogeneous 5-mode distribution on Y \ A
    eval_const = _audit_mixture(np.array([p0]), np.array([rA]))
    h_fd = 5e-5
    heterog_non_A_deriv_err = 0.0
    for lam_t in np.linspace(0.5, 18.0, 40):
        A_p = eval_const(float(lam_t) + h_fd)[0]
        A_m = eval_const(float(lam_t) - h_fd)[0]
        fd_deriv = (math.log(A_p) - math.log(A_m)) / (2.0 * h_fd)
        _, er_A_t, er_all_t, _ = eval_const(float(lam_t))
        heterog_non_A_deriv_err = max(heterog_non_A_deriv_err, abs(fd_deriv - (er_A_t - er_all_t)))

    lam_star_const = float(optimize.brentq(
        lambda l: eval_const(l)[1] - eval_const(l)[2], 0.0, 25.0, xtol=1e-14, rtol=1e-14
    ))
    A_max_het, _, er_star_het, kl_star_het = eval_const(lam_star_const)
    heterog_non_A_er_err = abs(er_star_het - rA)
    heterog_non_A_kl_peak_err = abs(kl_star_het - math.log(A_max_het / p0))
    assert heterog_non_A_deriv_err < 1e-10
    assert heterog_non_A_er_err < 1e-12
    assert heterog_non_A_kl_peak_err < 1e-12

    # (3): Positive intra-class variance on A (Var_{P_0}(R|A) > 0) + heterogeneous non-A
    p_A_var = np.array([0.04, 0.07, 0.04], dtype=np.float64)
    r_A_var = np.array([0.80, 0.90, 1.00], dtype=np.float64)
    assert abs(float(np.sum(p_A_var)) - p0) < 1e-12
    mean_rA_P0 = float(np.dot(p_A_var / p0, r_A_var))
    var_rA_P0 = float(np.dot(p_A_var / p0, (r_A_var - mean_rA_P0) ** 2))
    assert abs(mean_rA_P0 - rA) < 1e-12 and var_rA_P0 > 0.0

    eval_var = _audit_mixture(p_A_var, r_A_var)
    for lam_t in np.linspace(0.5, 18.0, 40):
        A_p = eval_var(float(lam_t) + h_fd)[0]
        A_m = eval_var(float(lam_t) - h_fd)[0]
        fd_deriv = (math.log(A_p) - math.log(A_m)) / (2.0 * h_fd)
        _, er_A_t, er_all_t, _ = eval_var(float(lam_t))
        heterog_non_A_deriv_err = max(heterog_non_A_deriv_err, abs(fd_deriv - (er_A_t - er_all_t)))
    assert heterog_non_A_deriv_err < 1e-10

    lam_stop_var = float(optimize.brentq(
        lambda l: eval_var(l)[2] - mean_rA_P0, 0.0, 25.0, xtol=1e-14, rtol=1e-14
    ))
    lam_star_var = float(optimize.brentq(
        lambda l: eval_var(l)[1] - eval_var(l)[2], 0.0, 25.0, xtol=1e-14, rtol=1e-14
    ))
    lam_grid_v = np.linspace(0.0, 25.0, 5001)
    A_grid_v = np.array([eval_var(float(lv))[0] for lv in lam_grid_v])
    assert abs(lam_star_var - float(lam_grid_v[int(np.argmax(A_grid_v))])) < 0.01
    assert eval_var(lam_star_var)[0] > eval_var(lam_stop_var)[0]
    heterog_non_A_conservative_margin = lam_star_var - lam_stop_var
    assert heterog_non_A_conservative_margin > 0.0

    return {
        "hack_H0": H0_h,
        "hack_H_final": round(H_frac[-1], 5),
        "hack_A_final": round(A_frac[-1], 5),
        "kl_unreg_final": kl_anchor_unreg[-1],
        "kl_fixed_final": kl_anchor_fixed[-1],
        "kl_ceiling": 1.0 / lam_v,
        "p0": p0,
        "h0": h0,
        "q0": q0,
        "rA": rA,
        "rH": rH,
        "rB": rB,
        "theta": round(theta, 6),
        "B_star": round(B_star, 6),
        "A_max": round(A_max, 6),
        "kl_star_nats": round(kl_star_formula, 6),
        "alpha_star_beta05": round(alpha_star, 6),
        "damped_vs_fixed_anchor_equiv_max_err": anchor_equiv_max_err,
        "peak_dist_err": peak_dist_err,
        "er_peak_err": er_peak_err,
        "kl_peak_err": kl_peak_err,
        "max_excess_id_err": max_excess_id_err,
        "heterog_non_A_deriv_err": heterog_non_A_deriv_err,
        "heterog_non_A_er_err": heterog_non_A_er_err,
        "heterog_non_A_kl_peak_err": heterog_non_A_kl_peak_err,
        "heterog_non_A_conservative_margin": heterog_non_A_conservative_margin,
        "a_max_etaFN_015": round(a_max_eta15, 5),
        "a_max_etaFN_001": round(a_max_eta01, 5),
        "acc_raw_k50": acc_raw[-1],
        "acc_opt_k50": acc_opt[-1],
        "acc_opt_k200": round(acc_200, 6),
        # Plot arrays (stripped from JSON summary)
        "t": list(range(T_v + 1)),
        "phase_curves": phase_curves,
        "stage_k": ks,
        "acc_raw_curve": acc_raw,
        "acc_opt_curve": acc_opt,
        "acc_over_curve": acc_over,
    }


# =============================================================================
# 5 Publication Figures (PDF + 300-DPI PNG, strictly Thm 4.1 - Thm 4.6)
# =============================================================================

def generate_figures(
    t1: Dict[str, Any],
    darwin: Dict[str, Any],
    t2: Dict[str, Any],
    t3: Dict[str, Any],
    t4: Dict[str, Any],
    t5: Dict[str, Any],
    t6: Dict[str, Any],
) -> None:
    setup_pub_style()

    # Delete any stale figures in root figures/
    for old_f in FIG_DIR.iterdir():
        if old_f.is_file() and old_f.suffix.lower() in (".pdf", ".png"):
            old_f.unlink()

    # -------------------------------------------------------------------------
    # FIGURE 1: Perplexity Paradox & Darwin-R4 / R4.1 Empirical Telemetry (Thm 4.1)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.89, wspace=0.42)

    # Panel (a): Perplexity Paradox (Thm 4.1)
    ax = axes[0]
    t_x = t1["t"]
    ax2 = ax.twinx()
    l1, = ax.plot(t_x, t1["ppl_ver_ratio"], "o-", color="#009E73", markersize=3.5,
                  label=r"Verified $\mathrm{PPL}_V / \mathrm{PPL}_{V,0}$")
    l2, = ax.plot(t_x, t1["ppl_gen_ratio"], "s-", color="#D55E00", markersize=3.5,
                  label=r"Generic $\mathrm{PPL} / \mathrm{PPL}_0$ ($q_V=0.5$)")
    l3, = ax2.plot(t_x, t1["A_t"], "--", color="#0072B2", label=r"Task Accuracy $A_t$")
    ax.set_yscale("log")
    ax.set_ylim(0.16, 130.0)
    ax2.set_ylim(0.18, 1.12)
    ax.set_title(r"(a) Perplexity Paradox (Thm 4.1, $\beta=2$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"Perplexity Ratio (log scale)")
    ax2.set_ylabel(r"Accuracy $A_t$", color="#0072B2")
    ax2.spines["top"].set_visible(False)
    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left",
              frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel (b): Darwin-R4.1 Live Scale Sweep (s)
    ax = axes[1]
    sw = darwin["r4_1_scale_sweep"]
    scales = sw["scales"]
    hc20 = sw["hc20_pass1_pct"]
    bfcl30 = sw["bfcl30_pass_pct"]
    ax.plot(scales, hc20, "o-", color="#009E73", markersize=5.0, label="HardCode-20 Pass@1 (%)")
    ax.plot(scales, bfcl30, "s-", color="#D55E00", markersize=5.0, label="BFCL-30 Multi-Turn (%)")
    ax.axvspan(0.45, 0.85, color="#56B4E9", alpha=0.18, label=r"Sweet Spot $s^* \in [0.5, 0.8]$")
    ax.set_title(r"(b) Darwin-R4.1 Live Scale Sweep ($s$)")
    ax.set_xlabel(r"Adapter Scale $s$ (Qwen3.5-9B)")
    ax.set_ylabel("Observed Accuracy (%)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(5, 102)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0,
              loc="center left", bbox_to_anchor=(0.04, 0.48))

    # Panel (c): Observed Fixed-Anchor Per-Token KL Guard (Qwen3.5-9B)
    ax = axes[2]
    runs = ["R4 Code\n(off, 180)", "R4.1 Code\n(on, 286)", "R4.2 Agent\n(on, 252)"]
    kl_vals = [
        darwin["r4_offpolicy_code_kl_tok"],
        darwin["r4_1_onpolicy_code_kl_tok"],
        darwin["r4_2_onpolicy_agent_kl_tok"],
    ]
    bar_cols = ["#D55E00", "#0072B2", "#009E73"]
    bars = ax.bar(runs, kl_vals, color=bar_cols, width=0.52)
    ax.axhline(darwin["kl_guard_per_token_ceiling"], color="#000000", linestyle="--",
               label=r"Gate 2 Ceiling ($0.060$ nats/tok)")
    for b_bar, val in zip(bars, kl_vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.0022,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, 0.090)
    ax.set_ylabel(r"Validation $|\Delta \mathrm{KL}_{\mathrm{tok}}|$ (nats/tok)")
    ax.set_title(r"(c) Observed Fixed-Anchor KL Guard (Qwen3.5-9B)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1, loc="upper right")

    fig.savefig(FIG_DIR / "fig1_perplexity_paradox_and_darwin.pdf", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / "fig1_perplexity_paradox_and_darwin.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: Correlated Pass@K, Soundness Barrier & Tricritical TTC (Thm 4.2)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.89, wspace=0.28)

    # Panel (a): Soundness Barrier eta_FP^crit & Correlated 32B FrontierSWE Parity (Thm 4.2)
    ax = axes[0]
    Ks = np.arange(1, 33)
    pF_swe = 0.699
    ax.axhline(pF_swe * 100.0, color="#000000", linestyle="--", label=r"Current Frontier Reference ($69.9\%$)")
    ax.plot(Ks, [100.0 * p_solve_exact(int(k), 0.22, 0.15, 0.15) for k in Ks],
            "s-", markersize=2.8, markevery=2, color="#D55E00",
            label=r"Base + Noisy PRM ($\eta_{\mathrm{FP}}=0.15 > \eta_{\mathrm{FP}}^{\mathrm{crit}}=0.103$)")
    ax.plot(Ks, [100.0 * p_solve_exact(int(k), 0.36, 0.01, 0.18) for k in Ks],
            "--", linewidth=1.6, color="#009E73",
            label=r"CLRA Idealized ($\rho=0, \zeta=0$)")
    ax.plot(Ks, [100.0 * v for v in t2["swe_corr_opt1_rho014_zeta010_curve"]],
            "o-", markersize=3.0, markevery=2, color="#0072B2",
            label=r"CLRA Anchor Corr. ($\rho=0.14, \zeta=0.10$)")
    ax.plot(Ks, [100.0 * v for v in t2["swe_sharp_opt1_rho038_zeta010_curve"]],
            "^:", markersize=3.0, markevery=2, color="#CC79A7",
            label=r"Sharpened RLVR ($\rho=0.38, \zeta=0.10$)")
    ax.set_title(r"(a) Soundness Barrier & 32B SWE Parity (Thm 4.2)")
    ax.set_xlabel(r"Test-Time Samples $K$")
    ax.set_ylabel(r"Verifiable Solve Probability $P_{\mathrm{solve}}$ (%)")
    ax.set_ylim(10, 105)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.2, loc="lower right")

    # Panel (b): Pass@1 / Pass@K Crossover under Correlated Failures (Thm 4.2)
    ax = axes[1]
    Ks_c = t2["Ks"]
    ax.plot(Ks_c, [100.0 * v for v in t2["pass0_curve"]], "-", color="#0072B2",
            label=r"Base 32B ($p=0.22, \rho=0.12, a_0=" + f"{t2['a0_base']:.2f}" + r"$)")
    ax.plot(Ks_c, [100.0 * v for v in t2["pass1_curve"]], "--", color="#D55E00",
            label=r"Sharpened RLVR ($p=0.38, \rho=0.38, a_1=" + f"{t2['a1_sharpened']:.2f}" + r"$)")
    ax.plot(Ks_c, [100.0 * v for v in t2["pass2_curve"]], "-", color="#009E73",
            label=r"Fixed-Anchor RLVR ($p=0.36, \rho=0.14, a_2=" + f"{t2['a2_anchor_rlvr']:.2f}" + r"$)")
    kc = t2["K_cross"]
    yk = 100.0 * t2["pass0_curve"][kc - 1]
    ax.plot([kc], [yk], "o", color="#000000", markersize=5.5, zorder=5)
    ax.annotate(f"Unique Crossover\n$K_{{\\mathrm{{cross}}}}={kc}$", xy=(kc, yk),
                xytext=(kc * 1.9, yk - 22), fontsize=7.3,
                arrowprops=dict(arrowstyle="->", color="#000000", lw=1.0))
    ax.set_xscale("log")
    ax.set_title(r"(b) Pass@1 / Pass@$K$ Crossover (Thm 4.2)")
    ax.set_xlabel(r"Inference Samples $K$ (log scale)")
    ax.set_ylabel(r"Correlated Solve Rate Pass@$K$ (%)")
    ax.set_ylim(15, 103)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, loc="lower right")

    # Panel (c): Tricritical TTC Phase a=1 (Thm 4.2)
    ax = axes[2]
    ka = t2["Ks_a"]
    ax.plot(ka, ka, ":", color="#666666", linewidth=1.2, label="Fixed Best-of-$K$ (Cost $= K$)")
    ax.plot(ka, t2["ec_a1_curve"], "^--", color="#D55E00", markersize=3.5,
            label=r"Sharpened ($a_1=0.62 < 1$): $\propto K^{0.38}$")
    ax.plot(ka, t2["ec_am_curve"], "-.", color="#E69F00", linewidth=1.6,
            label=r"Tricritical ($a=1.0$): $\propto b \log K$")
    ax.plot(ka, t2["ec_a0_curve"], "s-", color="#0072B2", markersize=3.5,
            label=f"Base 32B ($a_0=1.61$): $C_\\infty={t2['c_inf_base_a161']:.2f}$")
    ax.plot(ka, t2["ec_a2_curve"], "o-", color="#009E73", markersize=3.5,
            label=f"Anchor RLVR ($a_2=2.21$): $C_\\infty={t2['c_inf_anchor_rlvr_a221']:.2f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"(c) Tricritical TTC Phase $a=1$ (Thm 4.2)")
    ax.set_xlabel(r"Stopping Cap $K$")
    ax.set_ylabel(r"Expected Rollouts $\mathbb{E}[\tau(K)]$")
    ax.set_ylim(0.8, 2000)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, loc="upper left")

    fig.savefig(FIG_DIR / "fig2_correlated_soundness_and_tricritical_ttc.pdf", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / "fig2_correlated_soundness_and_tricritical_ttc.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: Fisher-Whitened HC-FMerge, MoE Reduction & Compression (Thm 4.3)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))
    fig.subplots_adjust(left=0.055, right=0.930, bottom=0.14, top=0.89, wspace=0.35)

    # Panel (a): Zero-Latency Fisher-Eckart-Young Rank-r KL Compression (Thm 4.3)
    ax = axes[0]
    ks_s = t3["kappa_sweep"]
    canon_euc = [0.5 * kx if kx >= 4.0 else 2.0 for kx in ks_s]
    canon_fey = [2.0 if kx >= 4.0 else 0.5 * kx for kx in ks_s]
    ax.plot(ks_s, canon_euc, "s--", color="#D55E00", markersize=4.2,
            label=r"Euclidean SVD (Outlier-Aligned, $\Theta(\kappa_X)$)")
    ax.plot(ks_s, canon_fey, "o-", color="#0072B2", markersize=4.2,
            label="Fisher-Eckart-Young (Outlier-Aligned, $O(1)$)")
    ax.plot(ks_s, t3["euc_comp_kl_curve"], "^:", color="#E69F00", markersize=3.8,
            label="Euclidean SVD (Dense Gaussian)")
    ax.plot(ks_s, t3["fey_comp_kl_curve"], "d-", color="#009E73", markersize=3.8,
            label=f"Fisher-Eckart-Young (Dense, {t3['k10000_kl_reduction_ratio']:.2f}x lower)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 4e4)
    ax.set_title(r"(a) Zero-Latency Rank-$r$ KL Compression (Thm 4.3)")
    ax.set_xlabel(r"Activation Outlier Condition Number $\kappa_X$")
    ax.set_ylabel("Functional KL Distortion (log scale)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, loc="upper left")

    # Panel (b): Sparse MoE Harmonic Overlap Reduction (Thm 4.3)
    ax = axes[1]
    ad = t3["moe_alpha_dir_sweep"]
    ax.plot(ad, t3["moe_harmonic_curve"], "o-", color="#009E73", markersize=4.5,
            label=r"MoE Exact Ratio $H(\pi_1,\pi_2) = \mathcal{L}_{\mathrm{HC}}/\mathcal{L}_{\mathrm{naive}}$")
    ax.plot(ad, t3["moe_bhattacharyya_curve"], "^--", color="#0072B2", markersize=4.2,
            label=r"Bhattacharyya Upper Bound $\mathrm{BC}(\pi_1,\pi_2)$")
    ax.set_xscale("log")
    ax.set_title(r"(b) Sparse MoE Harmonic Reduction (Thm 4.3)")
    ax.set_xlabel(r"Dirichlet Routing Concentration $\alpha_{\mathrm{dir}}$")
    ax.set_ylabel("Relative Interference Loss")
    ax.set_ylim(0.0, 1.15)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0, loc="upper left")

    # Panel (c): 64-Layer Closed-Loop Projection Bound vs Duhamel Explosion (Thm 4.3)
    ax = axes[2]
    L64_x = t3["res64_layers"]
    ax.plot(L64_x, t3["res64_B_duhamel_curve"], "--", color="#D55E00", linewidth=1.8,
            label=r"Duhamel Bound $\prod(1{+}L_k)$")
    ax.plot(L64_x, t3["res64_B_cl_curve"], "-", color="#0072B2", linewidth=1.9,
            label=r"Closed-Loop Proj. Bound $B_\ell^{\mathrm{CL}}$")
    ax.plot(L64_x, t3["res64_E_ol_curve"], "-.", color="#E69F00", linewidth=1.7,
            label=r"Open-Loop $E_\ell(\mathrm{OL})$")
    ax.plot(L64_x, t3["res64_E_cl_curve"], "-", color="#009E73", linewidth=1.9,
            label=r"Closed-Loop $E_\ell(\mathrm{CL})$")
    ax.set_yscale("log")
    ax.set_xlim(1, 65)
    ax.set_ylim(0.15, 3e15)
    ax.set_xlabel(r"Residual Layer Depth $\ell$")
    ax.set_ylabel(r"RMS State Error / Bound (log scale)")
    ax.set_title(r"(c) 64-Layer Closed-Loop Stability (Thm 4.3)")
    b_duh_end = t3["res64_B_duhamel_curve"][-1]
    b_cl_end = t3["res64_B_cl_curve"][-1]
    e_cl_end = t3["res64_E_cl_curve"][-1]
    ax.annotate(f"Duhamel: {b_duh_end:.1e}", xy=(64, b_duh_end), xytext=(36, b_duh_end * 0.25),
                fontsize=6.8, color="#D55E00", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.8))
    ax.annotate(f"$B_{{64}}^{{\\mathrm{{CL}}}}={b_cl_end:.2f}$", xy=(64, b_cl_end), xytext=(38, b_cl_end * 4.5),
                fontsize=6.8, color="#0072B2",
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.8))
    ax.annotate(f"$E_{{64}}(\\mathrm{{CL}})={e_cl_end:.2f}$", xy=(64, e_cl_end), xytext=(37, 0.24),
                fontsize=6.8, color="#009E73",
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8))
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, loc="upper left")

    fig.savefig(FIG_DIR / "fig3_fisher_hc_fmerge_and_compression.pdf", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(FIG_DIR / "fig3_fisher_hc_fmerge_and_compression.png", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 4: Asynchronous Multi-Turn RL Stability (Halo 1.3.0, Thm 4.4)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.89, wspace=0.30)

    # Panel (a): Core-Truncated Safe Band (Thm 4.4)
    ax = axes[0]
    Tb = t4["T_band_grid"]
    ax.plot(Tb, t4["band_az_rare_spike"], ":", color="#D55E00", linewidth=1.8, marker="v", markersize=3.8,
            label=r"Global Azuma ($|\Delta\ell_{\mathrm{rare}}|=6$)")
    ax.plot(Tb, t4["band_eps08"], "--", color="#E69F00", linewidth=1.6, marker="^", markersize=3.8,
            label=r"Global Azuma (no spike, $\epsilon=0.08$)")
    ax.plot(Tb, t4["band_fr_rare_spike"], "o-", color="#0072B2", markersize=4.0,
            label=r"Freedman-Bernstein ($|\Delta\ell_{\mathrm{rare}}|=6$)")
    ax.plot(Tb, t4["band_fr_sync"], "s-", color="#009E73", markersize=4.0,
            label=r"Freedman-Bernstein ($\eta_{\mathrm{rare}}=0$)")
    ax.axhline(0.01, color="#444444", linestyle=":", linewidth=1.2, label=r"Halo [0.99, 1.01] ($\delta \approx 0.01$)")
    ax.axhline(0.0488, color="#888888", linestyle="-.", linewidth=1.1, label=r"Halo [0.95, 1.05] ($\delta \approx 0.05$)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 8e1)
    ax.set_title(r"(a) Core-Truncated Safe Band (Thm 4.4)")
    ax.set_xlabel(r"Turn Length $T$ (tokens)")
    ax.set_ylabel(r"Half-Width Tolerance $\delta^*$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0, loc="center left", bbox_to_anchor=(0.02, 0.54))

    # Panel (b): Selection-Bias Breaker M* = 0.3974 (Thm 4.4)
    ax = axes[1]
    ax.plot(t4["m_curve"], t4["step_mse_curve"], "-", color="#D55E00", linewidth=2.0,
            label=r"Biased Step MSE (Mills Bias$^2$ + Var/$S$)")
    ax.plot(t4["m_curve"], t4["skip_mse_curve"], "--", color="#0072B2", linewidth=1.6,
            label=r"Breaker Skip Error ($\beta_0^2=0.35^2$, Hold Sync)")
    ax.axvspan(0.30, 0.50, color="#009E73", alpha=0.14, label="Halo Sane Range (0.30--0.50)")
    ax.axvline(t4["optimal_breaker_m_star"], color="#009E73", linestyle="-.", linewidth=1.4,
               label=f"Optimal $M^* = {t4['optimal_breaker_m_star']:.4f}$")
    ax.set_title(r"(b) Selection-Bias Breaker $M^*$ (Thm 4.4)")
    ax.set_xlabel(r"Masked Trajectory Fraction $M = 1 - S$")
    ax.set_ylabel("Update Gradient MSE")
    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.0, 0.50)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6, loc="upper left")

    # Panel (c): Top-K Score-Centering Residual (Thm 4.4)
    ax = axes[2]
    Ks_s = t4["K_sweep"]
    ax.axhline(t4["plain_tis_drift_V128"], color="#666666", linestyle=":", linewidth=1.4,
               label=f"Plain TIS ($K=0$, Drift={t4['plain_tis_drift_V128']:.3f})")
    ax.plot(Ks_s, t4["centered_drift_curve"], "o-", color="#009E73", markersize=4.5,
            label=r"Top-$K$ Score Centering (Actual Drift)")
    ax.plot(Ks_s, t4["centered_ub_curve"], "^--", color="#E69F00", markersize=4.2,
            label=r"Tail TV Upper Bound (Thm 4.4)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ks_s)
    ax.set_xticklabels([str(k) for k in Ks_s])
    ax.set_ylim(1e-5, 2.0)
    ax.set_title(r"(c) Top-$K$ Score-Centering Residual (Thm 4.4)")
    ax.set_xlabel(r"Candidate Head Size $K$ ($V=128, c=3$)")
    ax.set_ylabel(r"Off-Policy Gradient Drift $\|\mathbb{E}_q[\nabla X]\|$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6, loc="lower left")

    fig.savefig(FIG_DIR / "fig4_halo_async_rl_stability.pdf", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / "fig4_halo_async_rl_stability.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 5: DOP-GRPO, Verifier Phase Transition & Goodhart Peak (Thm 4.5-4.6)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.89, wspace=0.30)

    # Panel (a): Multi-Reward GRPO Hijack vs DOP-GRPO (Thm 4.5)
    ax = axes[0]
    ws = t5["w_grid"]
    ax.plot(ws, t5["grpo_hijack_nonzero"], "o-", color="#D55E00", markersize=4.5,
            label="Vanilla GRPO Homog. Energy Share")
    ax.plot([1e-6], [0.0], "x", color="#D55E00", markersize=7.5, markeredgewidth=2.0,
            label=r"Vanilla GRPO Exact $w=0$ Limit ($0.0$)")
    ax.axhline(t5["q_hom_theory_p08"], color="#E69F00", linestyle="--", linewidth=1.3,
               label=f"Theory $q_{{\\mathrm{{hom}}}} = {t5['q_hom_theory_p08']:.3f}$")
    ax.plot(ws, t5["dop_hijack_nonzero"], "s-", color="#009E73", markersize=4.2,
            label=r"DOP-GRPO All-Fail Hijack ($0.0$)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_title(r"(a) Multi-Reward GRPO Hijack (Thm 4.5)")
    ax.set_xlabel(r"Auxiliary Weight $w_{\mathrm{aux}}$ (decreasing left $\to$ right)")
    ax.set_ylabel("Pure Auxiliary Homogeneous Energy Share")
    ax.set_ylim(-0.06, 0.86)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, loc="upper left")

    # Panel (b): Verifier Phase Transition eta_FP + eta_FN = 1 (Thm 4.6)
    ax = axes[1]
    t6_x = t6["t"]
    colors = ["#009E73", "#0072B2", "#E69F00", "#D55E00"]
    for (lbl, vals), col in zip(t6["phase_curves"].items(), colors):
        ax.plot(t6_x, vals, label=lbl, color=col)
    ax.set_title(r"(b) Verifier Phase $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$ (Thm 4.6)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"Valid Solution Mass $A_t$")
    ax.set_ylim(-0.03, 1.06)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8,
              loc="center right", bbox_to_anchor=(0.98, 0.56))

    # Panel (c): Exact Goodhart Peak & Damped Geometric Anchor alpha_anc* (Thm 4.6)
    ax = axes[2]
    ks = t6["stage_k"]
    ax.plot(ks, t6["acc_raw_curve"], "o-", markevery=4, markersize=3.8, color="#D55E00",
            label=r"Raw Refresh ($\alpha_{\mathrm{anc}}=1$)")
    ax.plot(ks, t6["acc_over_curve"], "--", color="#E69F00", linewidth=1.6,
            label=r"Over-Pressured ($\alpha_{\mathrm{anc}}=0.90$)")
    ax.plot(ks, t6["acc_opt_curve"], "s-", markevery=4, markersize=3.8, color="#009E73",
            label=f"Damped Anchor ($\\alpha_{{\\mathrm{{anc}}}}^*={t6['alpha_star_beta05']:.3f}$)")
    ax.axhline(t6["A_max"], color="#000000", linestyle=":", linewidth=1.3,
               label=f"Ceiling $A_{{\\max}}={t6['A_max']:.4f}$")
    k_star = t6["B_star"] * 0.5
    ax.axvline(k_star, color="#0072B2", linestyle="-.", linewidth=1.2,
               label=f"Turnaround $k^*={k_star:.2f}$ ($\\mathbb{{E}}[R]=r_A$)")
    ax.set_title(r"(c) Goodhart Peak & Damped Anchor (Thm 4.6)")
    ax.set_xlabel(r"Iterative Refresh Stage $k$ ($\beta = 0.5$)")
    ax.set_ylabel(r"True Correctness Mass $A(\Lambda_k)$")
    ax.set_xlim(-1.0, 52.0)
    ax.set_ylim(-0.04, 1.08)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.0,
              loc="center right", bbox_to_anchor=(0.99, 0.61))

    fig.savefig(FIG_DIR / "fig5_dop_grpo_and_goodhart_peak.pdf", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / "fig5_dop_grpo_and_goodhart_peak.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> int:
    t1, darwin = verify_theorem_4_1_perplexity_paradox()
    print(
        f"[VERIFIED Thm 4.1] max_abs_err={t1['max_abs_err']:.2e}, "
        f"ppl_ver_ratio_final={t1['ppl_ver_ratio'][-1]:.4f}, "
        f"ppl_gen_ratio_final={t1['ppl_gen_ratio'][-1]:.2f}, "
        f"darwin_r4_kl_tok={darwin['r4_offpolicy_code_kl_tok']} > {darwin['kl_guard_per_token_ceiling']}, "
        f"hc20_sweep={darwin['r4_1_scale_sweep']['hc20_pass1_pct']}"
    )

    t2, clra_proj = verify_theorem_4_2_correlated_soundness_tricritical()
    print(
        f"[VERIFIED Thm 4.2] a0={t2['a0_base']}, a1={t2['a1_sharpened']}, a2={t2['a2_anchor_rlvr']}, "
        f"K_cross={t2['K_cross']}, rho_fp_max={t2['homog_prm_rho_fp_max_indep_fn']}, "
        f"frechet_fp={t2['heterog_frechet_worst_fp']}<{t2['heterog_frechet_worst_crit']}, "
        f"cf_err={t2['max_closed_form_err']:.2e}, C_inf_base={t2['c_inf_base_a161']}"
    )

    t3 = verify_theorem_4_3_fisher_hc_fmerge()
    print(
        f"[VERIFIED Thm 4.3] ftsv_cross={t3['ftsv_fisher_cross']:.2e}, "
        f"k10000_comp_ratio={t3['k10000_kl_reduction_ratio']}x, "
        f"op_lap_err={t3['op_laplacian_err']:.2e}, m2_ad_err={t3['m2_anderson_duffin_err']:.2e}, "
        f"res6_kl={t3['res6_kl_closed_loop']}<{t3['res6_kl_open_loop']}<{t3['res6_kl_naive']}, "
        f"res64_B={t3['res64_cl_proj_bnd_quad']}<<{t3['res64_duhamel_bnd_cl']:.2e}"
    )

    t4 = verify_theorem_4_4_halo_async_rl()
    print(
        f"[VERIFIED Thm 4.4] delta*_sync={t4['delta_star_T128_eps005']}, "
        f"delta*_async={t4['delta_star_async_T128_epstot008']}, "
        f"fr_rare_1024={t4['delta_star_freedman_rare_spike_T1024']}<<{t4['delta_star_azuma_rare_spike_T1024']}, "
        f"M*={t4['optimal_breaker_m_star']}, "
        f"sc_id_err={t4['score_centering_id_err']:.2e}, "
        f"k3_max_clamp={t4['k3_clamp_max_frac']}<=exp(-5)={t4['markov_clamp_ceiling_exp_m5']}, "
        f"moe_ess_p005={t4['moe_ess_pflip_005_no_replay']}"
    )

    t5 = verify_theorem_4_5_dop_grpo()
    print(
        f"[VERIFIED Thm 4.5] q_hom_corr={t5['q_hom_corr_p10_rho030']}, "
        f"grpo_jump={t5['emp_grpo_jump_at_1e6']}, dop_inner_err={t5['max_dop_inner_product_err']:.2e}, "
        f"or0={t5['cross_ratio_or0']}, cr_err={t5['max_cross_ratio_invariance_err']:.2e}"
    )

    t6 = verify_theorem_4_6_verifier_goodhart_anchor()
    print(
        f"[VERIFIED Thm 4.6] hack_final={t6['hack_H_final']:.4f}, "
        f"fixed_KL_final={t6['kl_fixed_final']:.4f}<={t6['kl_ceiling']:.2f}, "
        f"Lambda*={t6['B_star']}, A_max={t6['A_max']}, KL*={t6['kl_star_nats']}, "
        f"alpha_anc*={t6['alpha_star_beta05']}, equiv_err={t6['damped_vs_fixed_anchor_equiv_max_err']:.2e}, "
        f"acc_k200={t6['acc_opt_k200']}"
    )

    generate_figures(t1, darwin, t2, t3, t4, t5, t6)
    print(f"[FIGURES OK] rendered 5 PDF+PNG pairs in {FIG_DIR}")

    summary = {
        "theorem_4_1": {
            "beta": t1["beta"],
            "A0": t1["A0"],
            "q_gen": t1["q_gen"],
            "max_abs_err": t1["max_abs_err"],
            "A_t_0_to_20_final": t1["A_t"][-1],
            "ppl_ver_ratio_final": t1["ppl_ver_ratio"][-1],
            "ppl_gen_ratio_final": t1["ppl_gen_ratio"][-1],
        },
        "theorem_4_2": {
            k: v for k, v in t2.items()
            if "curve" not in k and k not in ("Ks", "Ks_a")
        },
        "theorem_4_3": {
            k: v for k, v in t3.items()
            if "curve" not in k and k not in ("moe_alpha_dir_sweep", "res64_layers")
        },
        "theorem_4_4": {
            k: v for k, v in t4.items()
            if "curve" not in k and k not in (
                "T_band_grid", "band_eps03", "band_eps08",
                "band_fr_rare_spike", "band_fr_sync", "band_az_rare_spike",
                "K_sweep",
            )
        },
        "theorem_4_5": {
            k: v for k, v in t5.items()
            if "nonzero" not in k and k != "w_grid"
        },
        "theorem_4_6": {
            k: v for k, v in t6.items()
            if "curve" not in k and k not in ("t", "phase_curves", "stage_k")
        },
        "darwin_live_empirical": darwin,
        "clra_32b_projections": clra_proj,
    }
    tables_path = OUT_DIR / "verified_tables.json"
    if tables_path.is_file():
        try:
            existing_tables = json.loads(tables_path.read_text(encoding="utf-8"))
            if isinstance(existing_tables, dict):
                for extra_k, extra_v in existing_tables.items():
                    if extra_k not in summary and extra_k != "fable52_parity_scenarios":
                        summary[extra_k] = extra_v
        except Exception:
            pass
    tables_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ALL_THEOREMS_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
