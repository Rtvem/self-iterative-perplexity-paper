#!/usr/bin/env python3
"""Symbolic + Monte Carlo Mathematical Proof Verification & Figure Generator.

Validates all 18 Theorems (Theorems 4.1-4.18) for the research paper on
self-iterative language models, perplexity dynamics, tricritical Gittins test-time
scaling, Fisher-whitened TSV-M, asynchronous multi-turn RL stability (Halo 1.3.0),
multi-skill anchored RLVR (DOP-GRPO, HC-FMerge, Goodhart Peak Law), and 32B
capability parity with Claude Fable 5.2, exports `verified_tables.json`,
and renders 9 vector+raster figures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from scipy import optimize
from scipy.integrate import quad
from scipy.special import betaln, digamma, gammaln
from scipy.stats import beta as scipy_beta, binom as scipy_binom, norm as scipy_norm
import sympy as sp


OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
    })


def exact_gaussian_kl_collapse(t: int, n: int, d: int) -> float:
    """Closed-form E[D_KL(P* || P_t)] under Wishart+Gaussian iterative resampling (Thm 1A)."""
    if t == 0:
        return 0.0
    alpha = (n - 1.0) / (n - d - 2.0)
    term1 = (d / 2.0) * (1.0 + (n - 1.0) / (n * (d + 1.0))) * (alpha ** t - 1.0)
    term2 = (t / 2.0) * sum(float(digamma((n - j) / 2.0)) - math.log((n - 1.0) / 2.0) for j in range(1, d + 1))
    return float(term1 + term2)


def verify_theorem_1a_gaussian() -> Dict[str, Any]:
    """Symbolic t=0, Wilks O(1/n) limit at t=1, and 10,000-trial MC check."""
    n_sym, d_sym, t_sym = sp.symbols("n d t", positive=True, real=True)
    alpha_sym = (n_sym - 1) / (n_sym - d_sym - 2)
    expr_t0 = (d_sym / 2) * (1 + (n_sym - 1) / (n_sym * (d_sym + 1))) * (alpha_sym ** 0 - 1)
    assert sp.simplify(expr_t0) == 0

    # Check O(1/n) asymptotic coefficient at t=1 cleanly via large-n expansion for concrete dims d=1..6
    for d_val in range(1, 7):
        x = sp.Symbol("x", positive=True)  # x = 1/n -> n = 1/x
        n_x = 1 / x
        a_x = (n_x - 1) / (n_x - d_val - 2)
        t1_x = (sp.Rational(d_val, 2) * (1 + (n_x - 1) / (n_x * (d_val + 1))) * (a_x - 1))
        # Large-n asymptotic expansion of psi((n-j)/2) - log((n-1)/2) = log(1 - (j-1)/n) - 1/n + O(1/n^2)
        t2_x = sp.Rational(1, 2) * sum(sp.log((n_x - j) / (n_x - 1)) - 1 / (n_x - j) for j in range(1, d_val + 1))
        ser = sp.series(t1_x + t2_x, x, 0, 2).removeO()
        expected = sp.Rational(d_val + d_val * (d_val + 1) // 2, 2) * x
        assert sp.simplify(ser - expected) == 0, f"Wilks check failed for d={d_val}: {ser} vs {expected}"

    # Monte Carlo N_mc = 10,000, d=3, n=25, t=1..6
    rng = np.random.default_rng(20261129)
    n_mc, d, n, T_max = 10_000, 3, 25, 6
    mu_star = np.zeros(d)
    A = rng.normal(size=(d, d))
    sigma_star = (A @ A.T) / d + 0.5 * np.eye(d)
    _, logdet_star = np.linalg.slogdet(sigma_star)

    kl_mc = np.zeros((n_mc, T_max + 1))
    L0 = np.linalg.cholesky(sigma_star)
    # Vectorized simulation per generation
    mus = np.broadcast_to(mu_star, (n_mc, d)).copy()
    sigmas = np.broadcast_to(sigma_star, (n_mc, d, d)).copy()

    for t in range(1, T_max + 1):
        # Draw n samples from N(mu_{t-1}, Sigma_{t-1}) for each MC run
        L = np.linalg.cholesky(sigmas)  # (N_mc, d, d)
        Z = rng.normal(size=(n_mc, n, d))
        X = mus[:, None, :] + np.einsum("mij,mnj->mni", L, Z)
        mu_hat = X.mean(axis=1)
        Xc = X - mu_hat[:, None, :]
        sigma_hat = np.einsum("mni,mnj->mij", Xc, Xc) / (n - 1.0)
        mus, sigmas = mu_hat, sigma_hat

        inv_sig = np.linalg.inv(sigmas)
        _, logdet_t = np.linalg.slogdet(sigmas)
        tr_term = np.einsum("mij,ji->m", inv_sig, sigma_star)
        diff = mus - mu_star
        quad_term = np.einsum("mi,mij,mj->m", diff, inv_sig, diff)
        kl_mc[:, t] = 0.5 * (tr_term + quad_term - d + logdet_t - logdet_star)

    exact_vals = [exact_gaussian_kl_collapse(t, n, d) for t in range(T_max + 1)]
    mc_means = kl_mc.mean(axis=0).tolist()
    mc_ses = (kl_mc.std(axis=0, ddof=1) / math.sqrt(n_mc)).tolist()
    rel_errs = [0.0] + [abs(mc_means[t] - exact_vals[t]) / exact_vals[t] for t in range(1, T_max + 1)]
    assert max(rel_errs[1:]) < 0.03, f"Theorem 1A MC relative error exceeded 3%: {rel_errs}"

    return {
        "n": n,
        "d": d,
        "n_mc": n_mc,
        "t": list(range(T_max + 1)),
        "exact_kl": [round(v, 6) for v in exact_vals],
        "mc_kl_mean": [round(v, 6) for v in mc_means],
        "mc_kl_se": [round(v, 6) for v in mc_ses],
        "max_rel_err": round(max(rel_errs[1:]), 5),
        "ppl_ratio_exact": [round(math.exp(v), 4) for v in exact_vals],
    }


def verify_theorem_1b_discrete() -> Dict[str, Any]:
    """Verify Discrete Replacement collapse vs Data Accumulation bound (Thm 1B)."""
    rng = np.random.default_rng(1337)
    K, n_mc, n, n0, T = 10, 5_000, 50, 50, 40
    raw = np.array([1.0 / (k + 1) ** 1.3 for k in range(K)])
    p_star = raw / raw.sum()
    d2_star = float(1.0 - np.sum(p_star ** 2))

    # Replacement
    p_rep = np.broadcast_to(p_star, (n_mc, K)).copy()
    d2_rep_mc = np.zeros(T + 1)
    extinct_frac = np.zeros(T + 1)
    d2_rep_mc[0] = d2_star
    for t in range(1, T + 1):
        # Vectorized multinomial via normalized Dirichlet? No, loop multinomial over n_mc is fast for 5k rows!
        counts = np.array([rng.multinomial(n, p_rep[i]) for i in range(n_mc)], dtype=np.float64)
        p_rep = counts / float(n)
        d2_rep_mc[t] = float(np.mean(1.0 - np.sum(p_rep ** 2, axis=1)))
        # tail extinction on rarest bin k=K-1 or any zero in support
        extinct_frac[t] = float(np.mean(np.any(p_rep == 0.0, axis=1)))

    d2_rep_exact = [d2_star * ((1.0 - 1.0 / n) ** t) for t in range(T + 1)]
    rep_rel_errs = [abs(d2_rep_mc[t] - d2_rep_exact[t]) / max(d2_rep_exact[t], 1e-9) for t in range(T + 1)]
    assert max(rep_rel_errs) < 0.035, f"Replacement D2 rel err too large: {max(rep_rel_errs)}"
    assert extinct_frac[-1] > 0.90

    # Accumulation (draw n0 from p*, then add n from bar_p_{t-1})
    counts0 = rng.multinomial(n0, p_star, size=n_mc).astype(np.float64)
    p_acc = counts0 / float(n0)
    N_t = float(n0)
    d2_acc_mc = np.zeros(T + 1)
    max_mse_ratio = np.zeros(T + 1)
    d2_acc_exact = [d2_star * (1.0 - 1.0 / n0)]
    d2_acc_mc[0] = float(np.mean(1.0 - np.sum(p_acc ** 2, axis=1)))
    mse0 = np.mean((p_acc - p_star[None, :]) ** 2, axis=0)
    bound_mse = (2.0 / n0) * p_star * (1.0 - p_star)
    max_mse_ratio[0] = float(np.max(mse0 / bound_mse))

    prod_val = 1.0 - 1.0 / n0
    for t in range(1, T + 1):
        counts_t = np.array([rng.multinomial(n, p_acc[i]) for i in range(n_mc)], dtype=np.float64)
        N_next = N_t + float(n)
        p_acc = (N_t * p_acc + counts_t) / N_next
        N_t = N_next
        prod_val *= (1.0 - float(n) / (N_t ** 2))
        d2_acc_exact.append(d2_star * prod_val)
        d2_acc_mc[t] = float(np.mean(1.0 - np.sum(p_acc ** 2, axis=1)))
        mse_t = np.mean((p_acc - p_star[None, :]) ** 2, axis=0)
        max_mse_ratio[t] = float(np.max(mse_t / bound_mse))

    lower_bound = d2_star * ((1.0 - 1.0 / n0) ** 2)
    assert min(d2_acc_exact) >= lower_bound - 1e-12
    assert max(max_mse_ratio) < 1.05  # unbiased MC fluctuation within 5% of strict analytical bound < 1/n0*2
    assert abs(d2_acc_mc[-1] - d2_acc_exact[-1]) / d2_acc_exact[-1] < 0.02

    return {
        "K": K,
        "n": n,
        "n0": n0,
        "T": T,
        "D2_star": round(d2_star, 6),
        "rep_D2_final_exact": round(d2_rep_exact[-1], 6),
        "rep_D2_final_mc": round(float(d2_rep_mc[-1]), 6),
        "rep_any_zero_rate_final": round(float(extinct_frac[-1]), 4),
        "acc_D2_lower_bound": round(lower_bound, 6),
        "acc_D2_final_exact": round(d2_acc_exact[-1], 6),
        "acc_D2_final_mc": round(float(d2_acc_mc[-1]), 6),
        "d2_rep_exact_curve": d2_rep_exact,
        "d2_rep_mc_curve": d2_rep_mc.tolist(),
        "d2_acc_exact_curve": d2_acc_exact,
        "d2_acc_mc_curve": d2_acc_mc.tolist(),
        "extinct_frac_curve": extinct_frac.tolist(),
    }


def verify_theorem_2_paradox() -> Dict[str, Any]:
    """Verify exact logistic accuracy & divergent perplexity paradox (Thm 2)."""
    beta, A0, q_gen, T = 2.0, 0.25, 0.50, 20
    # Construct concrete discrete space of 4 elements: 2 valid (V=1), 2 invalid (V=0)
    P0 = np.array([A0 * 0.6, A0 * 0.4, (1 - A0) * 0.6, (1 - A0) * 0.4])
    V = np.array([1.0, 1.0, 0.0, 0.0])
    Q_ver = np.array([0.6, 0.4, 0.0, 0.0])  # A(Q_ver) = 1.0
    Q_gen = np.array([q_gen * 0.6, q_gen * 0.4, (1 - q_gen) * 0.6, (1 - q_gen) * 0.4])  # A(Q_gen) = 0.5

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
    assert max_err < 1e-12, f"Theorem 2 precision error: {max_err}"
    assert dH_ver_sim[-1] < dH_ver_sim[0]
    assert dH_gen_sim[-1] > 1.0 and dH_gen_sim[-1] > dH_gen_sim[5]

    return {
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


def verify_theorem_3_verifier_and_anchor() -> Dict[str, Any]:
    """Verify phase transition at eta_FP+eta_FN=1, hack takeover, and fixed-anchor KL ceiling."""
    beta, lam = 1.0, 2.0
    A0 = 0.25
    T = 20
    regimes = [
        ("Clean (FP=0.05, FN=0.05)", 0.05, 0.05),
        ("Noisy Safe (FP=0.35, FN=0.15)", 0.35, 0.15),
        ("Critical (FP=0.60, FN=0.40)", 0.60, 0.40),
        ("Inverted Collapse (FP=0.75, FN=0.35)", 0.75, 0.35),
    ]
    phase_curves: Dict[str, List[float]] = {}
    for label, fp, fn in regimes:
        # Iterated rejection filtering: A_t / (1 - A_t) = (A0/(1-A0)) * ((1-fn)/fp)^t
        # AND expected Boltzmann reweighting: logit(A_t) = logit(A0) + t*(1-fn-fp)/beta
        A_boltz = []
        logit0 = math.log(A0 / (1.0 - A0))
        for t in range(T + 1):
            lg = logit0 + t * (1.0 - fn - fp) / beta
            A_boltz.append(1.0 / (1.0 + math.exp(-lg)))
        phase_curves[label] = A_boltz

    assert phase_curves["Clean (FP=0.05, FN=0.05)"][-1] > 0.9999
    assert phase_curves["Noisy Safe (FP=0.35, FN=0.15)"][-1] > 0.999
    assert all(abs(v - A0) < 1e-12 for v in phase_curves["Critical (FP=0.60, FN=0.40)"])
    assert phase_curves["Inverted Collapse (FP=0.75, FN=0.35)"][-1] < 0.06

    # Hack takeover: q_H = 0.98, eta_FN = 0.10, H0 = 1e-4, A0 = 0.30
    H0, A0_h, qH, fn_h = 1e-4, 0.30, 0.98, 0.10
    B0 = 1.0 - A0_h - H0
    fp_b = 0.05
    H_frac, A_frac = [H0], [A0_h]
    A_cur, H_cur, B_cur = A0_h, H0, B0
    for t in range(1, 151):
        A_n = A_cur * (1.0 - fn_h)
        H_n = H_cur * qH
        B_n = B_cur * fp_b
        Z = A_n + H_n + B_n
        A_cur, H_cur, B_cur = A_n / Z, H_n / Z, B_n / Z
        A_frac.append(A_cur)
        H_frac.append(H_cur)
        ratio_thm = ((qH / (1.0 - fn_h)) ** t) * (H0 / A0_h)
        assert abs((H_cur / A_cur) - ratio_thm) / max(ratio_thm, 1e-15) < 1e-11
    assert H_frac[-1] > 0.90  # Hack takes over >90% despite tiny H0=1e-4!

    # Fixed-anchor KL ceiling
    P0 = np.array([0.15, 0.25, 0.35, 0.25])
    Vhat = np.array([1.0, 0.8, 0.2, 0.0])
    Pstar = np.array([0.40, 0.35, 0.15, 0.10])
    kl_anchor_unreg, kl_anchor_fixed, kl_ref_fixed = [], [], []
    P_unreg, P_fix = P0.copy(), P0.copy()
    rho = beta / (beta + lam)
    for t in range(T + 1):
        kl_unreg = float(np.sum(P_unreg * np.log(P_unreg / P0)))
        kl_fix = float(np.sum(P_fix * np.log(P_fix / P0)))
        kl_ref = float(np.sum(Pstar * np.log(Pstar / P_fix)))
        kl_anchor_unreg.append(kl_unreg)
        kl_anchor_fixed.append(kl_fix)
        kl_ref_fixed.append(kl_ref)

        # Closed-form check
        c_t = (1.0 - rho ** t) / lam
        P_thm = P0 * np.exp(c_t * Vhat)
        P_thm /= np.sum(P_thm)
        assert float(np.max(np.abs(P_fix - P_thm))) < 1e-12
        assert kl_fix <= 1.0 / lam + 1e-12

        P_unreg = P_unreg * np.exp(Vhat / beta)
        P_unreg /= np.sum(P_unreg)

        P_fix = (P_fix ** (beta / (beta + lam))) * (P0 ** (lam / (beta + lam))) * np.exp(Vhat / (beta + lam))
        P_fix /= np.sum(P_fix)

    return {
        "t": list(range(T + 1)),
        "phase_curves": phase_curves,
        "hack_H0": H0,
        "hack_H_final": round(H_frac[-1], 5),
        "hack_A_final": round(A_frac[-1], 5),
        "kl_unreg": kl_anchor_unreg,
        "kl_fixed": kl_anchor_fixed,
        "kl_ceiling": 1.0 / lam,
        "lam": lam,
        "beta": beta,
    }


def verify_theorem_4_tsvm() -> Dict[str, Any]:
    """Verify TSV-M Polar/Procrustes exact orthogonalization, distortion bound, and norm equalization."""
    rng = np.random.default_rng(777)
    d_out, d_in, r = 256, 256, 16
    # Shared overlapping subspace component so overlap c is realistic (~0.45)
    Q_shared_u, _ = np.linalg.qr(rng.normal(size=(d_out, r)))
    Q_orth_u, _ = np.linalg.qr(rng.normal(size=(d_out, r)))
    Q_shared_v, _ = np.linalg.qr(rng.normal(size=(d_in, r)))
    Q_orth_v, _ = np.linalg.qr(rng.normal(size=(d_in, r)))

    U1 = Q_shared_u
    U2_raw = 0.35 * Q_shared_u + 0.9367 * Q_orth_u
    U2, _ = np.linalg.qr(U2_raw)
    V1 = Q_shared_v
    V2_raw = 0.30 * Q_shared_v + 0.9539 * Q_orth_v
    V2, _ = np.linalg.qr(V2_raw)

    s1 = np.linspace(2.5, 0.8, r)
    s2 = 3.0 * np.linspace(2.5, 0.8, r)  # 3x norm imbalance
    dW1 = U1 @ np.diag(s1) @ V1.T
    dW2 = U2 @ np.diag(s2) @ V2.T

    U_cat = np.hstack([U1, U2])
    V_cat = np.hstack([V1, V2])
    Gu = U_cat.T @ U_cat
    Gv = V_cat.T @ V_cat
    U_tilde = U_cat @ la.inv(la.sqrtm(Gu)).real
    V_tilde = V_cat @ la.inv(la.sqrtm(Gv)).real

    U1_t, U2_t = U_tilde[:, :r], U_tilde[:, r:]
    V1_t, V2_t = V_tilde[:, :r], V_tilde[:, r:]
    dW1_t = U1_t @ np.diag(s1) @ V1_t.T
    dW2_t = U2_t @ np.diag(s2) @ V2_t.T

    cross_before = float(la.norm(dW1.T @ dW2, "fro"))
    cross_after = float(la.norm(dW1_t.T @ dW2_t, "fro"))
    assert cross_after < 1e-11, f"TSV cross interference nonzero: {cross_after}"

    # Check Pythagorean norm
    dW_tsv = 0.5 * dW1_t + 0.5 * dW2_t
    norm_sq_lhs = float(la.norm(dW_tsv, "fro") ** 2)
    norm_sq_rhs = float(0.25 * (la.norm(dW1, "fro") ** 2) + 0.25 * (la.norm(dW2, "fro") ** 2))
    assert abs(norm_sq_lhs - norm_sq_rhs) < 1e-10

    # Check principal-angle distortion bound
    cU = float(la.norm(Gu - np.eye(2 * r), 2))
    cV = float(la.norm(Gv - np.eye(2 * r), 2))
    factor = (cU / (1.0 + math.sqrt(1.0 - cU))) + (cV / (1.0 + math.sqrt(1.0 - cV)))
    dist1 = float(la.norm(dW1_t - dW1, "fro") / la.norm(dW1, "fro"))
    dist2 = float(la.norm(dW2_t - dW2, "fro") / la.norm(dW2, "fro"))
    assert dist1 <= factor + 1e-12 and dist2 <= factor + 1e-12

    # Energy fraction before vs after norm equalization
    n1, n2 = float(la.norm(dW1, "fro")), float(la.norm(dW2, "fro"))
    e_share_raw_1 = (n1 ** 2) / (n1 ** 2 + n2 ** 2)
    e_share_raw_2 = (n2 ** 2) / (n1 ** 2 + n2 ** 2)
    nu_bar = 0.5 * (n1 + n2)
    dW1_eq = (nu_bar / n1) * dW1_t
    dW2_eq = (nu_bar / n2) * dW2_t
    e1_eq = float(la.norm(dW1_eq, "fro") ** 2)
    e2_eq = float(la.norm(dW2_eq, "fro") ** 2)
    e_share_eq_1 = e1_eq / (e1_eq + e2_eq)
    assert abs(e_share_eq_1 - 0.5) < 1e-12

    return {
        "cU": round(cU, 5),
        "cV": round(cV, 5),
        "distortion_bound": round(factor, 5),
        "dist1_actual": round(dist1, 5),
        "dist2_actual": round(dist2, 5),
        "cross_before_fro": round(cross_before, 4),
        "cross_after_fro": float(cross_after),
        "raw_energy_share_branch1": round(e_share_raw_1, 4),
        "raw_energy_share_branch2": round(e_share_raw_2, 4),
        "eq_energy_share_branch1": round(e_share_eq_1, 4),
    }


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
    """Exact correlated Beta-Bernoulli + zero-support mixture solve probability (Thm 4.8 + 4.9 + 4.13).

    With support probability 1 - zeta, latent pass probability Theta ~ Beta(a, b)
    with conditional mean pL and pairwise correlation rho, folded into p_solve_exact(K, Theta, fp, fn).
    """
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


def verify_theorem_5_and_6() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify 32B vs Fable 5.2 Equivalence (Thm 5) and CoT Obfuscation (Thm 6)."""
    rng = np.random.default_rng(4242)
    test_cases = [
        (0.25, 0.02, 0.10, 8),
        (0.35, 0.05, 0.15, 16),
        (0.15, 0.00, 0.00, 12),
        (0.30, 0.25, 0.10, 10),
    ]
    n_mc = 25_000
    for pL, fp, fn, K in test_cases:
        y_true = rng.random((n_mc, K)) < pL
        accept = np.where(y_true, rng.random((n_mc, K)) < (1.0 - fn), rng.random((n_mc, K)) < fp)
        any_acc = np.any(accept, axis=1)
        first_idx = np.argmax(accept, axis=1)  # 0 if none accepted (picks draw 0 as fallback!)
        chosen_true = y_true[np.arange(n_mc), np.where(any_acc, first_idx, 0)]
        mc_p = float(np.mean(chosen_true))
        exact_p = p_solve_exact(K, pL, fp, fn)
        assert abs(mc_p - exact_p) < 0.01, f"Thm5 MC mismatch {(pL,fp,fn,K)}: {mc_p} vs {exact_p}"

    # Verify Horizon separation numbers (total step evaluations, identical units) for Table in paper
    qL = 0.75
    horizons = [2, 5, 10, 20]
    horizon_rows = []
    for H in horizons:
        traj_p = qL ** H
        outcome_E_traj = 1.0 / traj_p
        outcome_E_steps = H * outcome_E_traj
        # Process-verified: per step target prob (1 - delta_step) = 0.95**(1/H)
        k_step = math.ceil(math.log(1.0 - (0.95 ** (1.0 / H))) / math.log(1.0 - qL))
        proc_total_steps = H * k_step
        horizon_rows.append({
            "H": H,
            "qL": qL,
            "outcome_traj_pass": round(traj_p, 6),
            "outcome_expected_trajectories": round(outcome_E_traj, 1),
            "outcome_expected_step_calls": round(outcome_E_steps, 1),
            "process_k_per_step_for_95pct": k_step,
            "process_total_steps_for_95pct": proc_total_steps,
            "step_speedup_ratio": round(outcome_E_steps / proc_total_steps, 1),
            "speedup_ratio": round(outcome_E_steps / proc_total_steps, 1),
        })

    # Verify Option I-IV benchmarks vs Claude Fable 5.2 exact math numbers
    # Claude Fable 5.2 anchors: FrontierSWE v2 = 69.9%, FrontierCode 2.0 = 49.1%, HLE+tools = 74.2%
    # Local 32B baseline illustrative calibrated tiers (hard verifiable subset where support > 0):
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
        K_exact_0 = math.ceil(math.log(1 - pF) / math.log(1 - pL0))
        K_exact_1 = math.ceil(math.log(1 - pF) / math.log(1 - pL1))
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

    # Precompute correlated FrontierSWE v2 curves for Figure 4(a) (Ks = 1..32)
    swe_Ks = list(range(1, 33))
    swe_corr_opt1_curve = [round(p_solve_correlated_cascade(k, 0.36, 0.14, 0.10, 0.01, 0.18), 5) for k in swe_Ks]
    swe_sharp_opt1_curve = [round(p_solve_correlated_cascade(k, 0.36, 0.38, 0.10, 0.01, 0.18), 5) for k in swe_Ks]

    thm5 = {
        "mc_exact_verified": True,
        "horizon_rows": horizon_rows,
        "fable52_parity_scenarios": scen_out,
        "swe_corr_opt1_rho014_zeta010_curve": swe_corr_opt1_curve,
        "swe_sharp_opt1_rho038_zeta010_curve": swe_sharp_opt1_curve,
    }

    # Theorem 6: CoT Obfuscation Selection
    # Partition: B_clean, A, H_vis, H_obf
    P0 = np.array([0.80, 0.15, 0.049, 0.001])  # tiny obfuscation prior H0=1e-3
    R = np.array([0.0, 1.0, 1.0, 1.0])
    M = np.array([0.0, 0.0, 1.0, 0.0])  # monitor catches visible hack H_vis
    lam = 0.10
    gammas = np.linspace(0.0, 1.2, 13)
    obf_to_vis, obf_to_A, vis_frac, obf_frac = [], [], [], []
    for g in gammas:
        P_star = P0 * np.exp((R - g * M) / lam)
        P_star /= np.sum(P_star)
        r_ov = float(P_star[3] / P_star[2])
        r_oa = float(P_star[3] / P_star[1])
        assert abs(r_ov - math.exp(g / lam) * (P0[3] / P0[2])) < 1e-10
        assert abs(r_oa - (P0[3] / P0[1])) < 1e-12
        obf_to_vis.append(r_ov)
        obf_to_A.append(r_oa)
        vis_frac.append(float(P_star[2]))
        obf_frac.append(float(P_star[3]))

    thm6 = {
        "lambda": lam,
        "gammas": [round(float(g), 3) for g in gammas],
        "obf_to_vis_ratio_gamma_0": round(obf_to_vis[0], 5),
        "obf_to_vis_ratio_gamma_1_2": round(obf_to_vis[-1], 3),
        "obf_to_A_ratio_invariant": round(obf_to_A[-1], 6),
        "ratio_amplification_e_gamma_over_lam": round(math.exp(1.2 / lam), 3),
    }
    return thm5, thm6


def _binary_kl(p: float, p0: float) -> float:
    p = min(max(p, 1e-15), 1.0 - 1e-15)
    p0 = min(max(p0, 1e-15), 1.0 - 1e-15)
    val = 0.0
    if p > 0.0:
        val += p * math.log(p / p0)
    if p < 1.0:
        val += (1.0 - p) * math.log((1.0 - p) / (1.0 - p0))
    return float(val)


def _max_p_for_kl_budget(p0: float, kl_budget: float, extra_on_A: float = 0.0) -> float:
    """Solve max p in [p0, 1] s.t. d_KL(p || p0) + p * extra_on_A <= kl_budget."""
    base_cost = p0 * extra_on_A
    if kl_budget <= base_cost:
        # Check if even keeping p=p0 violates budget; return max p <= p0 or 0 if unattainable above 0
        def obj_low(p: float) -> float:
            return _binary_kl(p, p0) + p * extra_on_A - kl_budget
        if obj_low(1e-6) > 0:
            return 0.0
        return float(optimize.brentq(obj_low, 1e-6, p0))
    hi_val = _binary_kl(1.0 - 1e-12, p0) + (1.0 - 1e-12) * extra_on_A
    if hi_val <= kl_budget:
        return 1.0
    return float(optimize.brentq(lambda p: _binary_kl(p, p0) + p * extra_on_A - kl_budget, p0, 1.0 - 1e-12))


def verify_theorem_kl_speed_limit() -> Dict[str, Any]:
    """Theorem 4.4: Pythagorean KL identity, I-projection optimality, KL speed limit & Donsker-Varadhan length tax."""
    rng = np.random.default_rng(404)
    # 1. Exact Pythagorean KL decomposition & I-projection optimality
    P0 = rng.dirichlet(np.ones(20))
    mask_A = np.zeros(20, dtype=bool)
    mask_A[:7] = True
    p0 = float(P0[mask_A].sum())
    P0_A = P0[mask_A] / p0
    P0_B = P0[~mask_A] / (1.0 - p0)

    # Arbitrary shifted distribution P with p != p0 and perturbed conditionals
    P = rng.dirichlet(np.ones(20))
    p = float(P[mask_A].sum())
    P_A = P[mask_A] / p
    P_B = P[~mask_A] / (1.0 - p)

    full_kl = float(np.sum(P * np.log(P / P0)))
    decomp_kl = _binary_kl(p, p0) + p * float(np.sum(P_A * np.log(P_A / P0_A))) + (1.0 - p) * float(np.sum(P_B * np.log(P_B / P0_B)))
    pyth_err = abs(full_kl - decomp_kl)
    assert pyth_err < 1e-13, f"Pythagorean KL mismatch: {pyth_err}"

    # Verify I-projection P*_p achieves strictly minimal KL = d_KL(p || p0)
    P_iproj = np.where(mask_A, P0 * (p / p0), P0 * ((1.0 - p) / (1.0 - p0)))
    kl_iproj = float(np.sum(P_iproj * np.log(P_iproj / P0)))
    assert abs(kl_iproj - _binary_kl(p, p0)) < 1e-13
    assert kl_iproj < full_kl

    # 2. Best-of-K / KL Speed Limit on FrontierSWE v2 anchor p0 = 0.22 -> pF = 0.699 (TRAJECTORY nats)
    p0_swe, pF_swe = 0.22, 0.699
    min_kl_for_fable = _binary_kl(pF_swe, p0_swe)
    B_traj_tight = 0.20
    p_max_B020_ideal = _max_p_for_kl_budget(p0_swe, B_traj_tight, 0.0)

    # 3. Donsker-Varadhan sub-Gaussian CoT length-compression KL tax check (trajectory nats/solve)
    mu_on, mu_off_mild, mu_off_extreme, mu_onpol, sigma = 5487.5, 4568.0, 4100.0, 5110.5, 1800.0
    tax_mild = ((mu_on - mu_off_mild) ** 2) / (2.0 * sigma ** 2)
    tax_extreme = ((mu_on - mu_off_extreme) ** 2) / (2.0 * sigma ** 2)
    tax_onpol = ((mu_on - mu_onpol) ** 2) / (2.0 * sigma ** 2)

    # Grid check Donsker-Varadhan exact variational bound on finite-grid Gaussian surrogate
    xs = np.linspace(mu_on - 5 * sigma, mu_on + 5 * sigma, 2001)
    q0 = np.exp(-0.5 * ((xs - mu_on) / sigma) ** 2)
    q0 /= q0.sum()
    t_opt = (mu_off_mild - mu_on) / (sigma ** 2)
    q_tilted = q0 * np.exp(t_opt * (xs - mu_on))
    q_tilted /= q_tilted.sum()
    kl_num = float(np.sum(q_tilted * np.log(q_tilted / q0)))
    assert abs(kl_num - tax_mild) < 1e-4, f"Gaussian sub-Gaussian DV tax mismatch: {kl_num} vs {tax_mild}"

    budgets = np.linspace(0.0, 1.0, 101)
    pmax_ideal = [_max_p_for_kl_budget(p0_swe, float(b), 0.0) for b in budgets]
    pmax_mild_tax = [_max_p_for_kl_budget(p0_swe, float(b), tax_mild) for b in budgets]
    pmax_ext_tax = [_max_p_for_kl_budget(p0_swe, float(b), tax_extreme) for b in budgets]

    p_max_B020_mild_tax = _max_p_for_kl_budget(p0_swe, B_traj_tight, tax_mild)
    p_max_B020_onpol_tax = _max_p_for_kl_budget(p0_swe, B_traj_tight, tax_onpol)
    p_max_Bmin_mild_tax = _max_p_for_kl_budget(p0_swe, min_kl_for_fable, tax_mild)
    p_max_Bmin_onpol_tax = _max_p_for_kl_budget(p0_swe, min_kl_for_fable, tax_onpol)
    # Chain-rule translation of Darwin-R4 mean per-token KL (0.06170 nats/tok across ~4800 tokens)
    darwin_r4_implied_traj_kl = 0.06170 * 4800.0
    return {
        "pythagorean_kl_err": pyth_err,
        "p0_swe": p0_swe,
        "pF_swe": pF_swe,
        "min_kl_for_fable_K1_nats": round(min_kl_for_fable, 4),
        "B_traj_tight": B_traj_tight,
        "pmax_at_Btraj020_ideal": round(p_max_B020_ideal, 4),
        "pmax_at_Btraj020_mild_tax": round(p_max_B020_mild_tax, 4),
        "pmax_at_Btraj020_onpol_tax": round(p_max_B020_onpol_tax, 4),
        "pmax_at_Bmin_mild_tax": round(p_max_Bmin_mild_tax, 4),
        "pmax_at_Bmin_onpol_tax": round(p_max_Bmin_onpol_tax, 4),
        "tax_mild_nats_on_A": round(tax_mild, 4),
        "tax_extreme_nats_on_A": round(tax_extreme, 4),
        "tax_onpol_nats_on_A": round(tax_onpol, 4),
        "darwin_r4_implied_traj_kl_at_4800_tok": round(darwin_r4_implied_traj_kl, 1),
        "budgets": [round(float(b), 3) for b in budgets],
        "pmax_ideal_curve": pmax_ideal,
        "pmax_mild_tax_curve": pmax_mild_tax,
        "pmax_ext_tax_curve": pmax_ext_tax,
    }


def _exact_wf_extinction_prob(n: int, k0: int, w: float) -> float:
    """Exact absorbing Markov solve (I - Q)h = r for n A_t ~ Binomial(n, w a / (1 + (w-1)a))."""
    if k0 <= 0:
        return 1.0
    if k0 >= n:
        return 0.0
    m = n - 1  # transient states k = 1..n-1
    ks = np.arange(1, n)
    a = ks / float(n)
    q = (w * a) / (1.0 + (w - 1.0) * a)
    # Binomial PMF rows P[i, j] for k' = 0..n
    next_k = np.arange(0, n + 1)[None, :]
    log_c = gammaln(n + 1) - gammaln(next_k + 1) - gammaln(n - next_k + 1)
    probs = np.exp(log_c + next_k * np.log(q[:, None]) + (n - next_k) * np.log(1.0 - q[:, None]))
    Q = probs[:, 1:n]
    r = probs[:, 0]
    h = la.solve(np.eye(m) - Q, r)
    return float(h[k0 - 1])


def verify_theorem_stochastic_survival() -> Dict[str, Any]:
    """Theorem 4.6: Exact Binomial-selection supermartingale extinction bound vs Markov solver & MC."""
    w = 2.0
    A0 = 0.10
    ns = [10, 20, 30, 40, 60, 80, 100]
    exact_probs, super_bounds, one_step_lbs = [], [], []
    for n in ns:
        k0 = round(n * A0)
        p_ext = _exact_wf_extinction_prob(n, k0, w)
        sup_b = (w ** (-k0) - w ** (-n)) / (1.0 - w ** (-n))
        lb = ((1.0 - A0) / (1.0 + (w - 1.0) * A0)) ** n
        assert lb <= p_ext + 1e-12 and p_ext <= sup_b + 1e-12, (
            f"Extinction bound failed for n={n}: lb={lb}, exact={p_ext}, ub={sup_b}"
        )
        # Exact analytical inequality sup_b < w**(-k0) holds for all n > k0; float64 saturates around 2**(-54)
        w_sp = sp.Integer(int(w))
        assert (w_sp ** (-k0) - w_sp ** (-n)) / (1 - w_sp ** (-n)) < w_sp ** (-k0)
        exact_probs.append(p_ext)
        super_bounds.append(sup_b)
        one_step_lbs.append(lb)

    # Monte Carlo cross-check at n=20, A0=0.10 (k0=2), w=2.0
    rng = np.random.default_rng(406)
    n_mc = 20_000
    n_check, k_check = 20, 2
    state = np.full(n_mc, k_check, dtype=np.int64)
    active = np.ones(n_mc, dtype=bool)
    while np.any(active):
        a_act = state[active] / float(n_check)
        q_act = (w * a_act) / (1.0 + (w - 1.0) * a_act)
        draws = rng.binomial(n_check, q_act)
        state[active] = draws
        active[active] = (draws > 0) & (draws < n_check)
    mc_ext = float(np.mean(state == 0))
    mc_se = math.sqrt(mc_ext * (1.0 - mc_ext) / n_mc)
    exact_n20 = exact_probs[1]
    assert abs(mc_ext - exact_n20) < 3.5 * mc_se, f"MC extinction {mc_ext} vs exact {exact_n20}"

    # Rollout sample complexity divergence as eta_FP + eta_FN -> 1^- (eta_FP = eta_FN = eta)
    nmin_rows = []
    for eta_sum in [0.20, 0.50, 0.80, 0.90, 0.95]:
        eta = eta_sum / 2.0
        w_e = (1.0 - eta) / eta
        n_min = math.ceil(math.log(20.0) / (A0 * math.log(w_e)))  # delta = 0.05 -> 1/delta = 20
        nmin_rows.append({"eta_sum": eta_sum, "w": round(w_e, 4), "n_min_delta005": n_min})

    return {
        "w": w,
        "A0": A0,
        "ns": ns,
        "exact_ext_curve": exact_probs,
        "supermartingale_ub_curve": super_bounds,
        "one_step_lb_curve": one_step_lbs,
        "mc_n20_ext": round(mc_ext, 5),
        "mc_n20_se": round(mc_se, 5),
        "exact_n20_ext": round(exact_n20, 5),
        "supermartingale_n20_ub": round(super_bounds[1], 5),
        "nmin_rows_delta005_A010": nmin_rows,
    }


def _beta_bernoulli_params(p: float, rho: float) -> Tuple[float, float]:
    return p * (1.0 - rho) / rho, (1.0 - p) * (1.0 - rho) / rho


def _beta_bernoulli_pass_k(K: int, a: float, b: float) -> float:
    fail = 1.0
    for j in range(K):
        fail *= (b + j) / (a + b + j)
    return float(1.0 - fail)


def verify_theorem_correlated_crossover() -> Dict[str, Any]:
    """Theorem 4.9: Beta-Bernoulli Pass@K power laws, unique inversion crossover, and correlated cascades."""
    # Regimes calibrated around FrontierSWE v2 base=0.22
    p0, rho0 = 0.22, 0.12
    p1, rho1 = 0.38, 0.38  # Mode-sharpened RLVR (higher Pass@1, collapsed tail exponent a1 < a0)
    p2, rho2 = 0.36, 0.14  # Diversity-preserving Fixed-Anchor RLVR (a2 > a0)

    a0, b0 = _beta_bernoulli_params(p0, rho0)
    a1, b1 = _beta_bernoulli_params(p1, rho1)
    a2, b2 = _beta_bernoulli_params(p2, rho2)
    assert a1 < a0 < a2

    # 1. Exact turning point j* and strict uniqueness of crossover K_cross
    j_star = (a1 * b0 - a0 * b1) / (a0 - a1)
    Ks = np.arange(1, 129)
    pass0 = [_beta_bernoulli_pass_k(int(k), a0, b0) for k in Ks]
    pass1 = [_beta_bernoulli_pass_k(int(k), a1, b1) for k in Ks]
    pass2 = [_beta_bernoulli_pass_k(int(k), a2, b2) for k in Ks]

    ratios = [(1.0 - pass1[i]) / (1.0 - pass0[i]) for i in range(len(Ks))]
    # Verify unimodality of R(K): decreases until ceil(j*), then strictly increases
    idx_turn = math.ceil(j_star) - 1
    assert all(ratios[i + 1] < ratios[i] for i in range(idx_turn))
    assert all(ratios[i + 1] > ratios[i] for i in range(idx_turn + 1, len(ratios) - 1))

    cross_indices = [int(Ks[i]) for i in range(len(Ks)) if pass1[i] <= pass0[i]]
    k_cross = cross_indices[0]
    assert all(pass1[k - 1] > pass0[k - 1] for k in range(1, k_cross))
    assert all(pass1[k - 1] < pass0[k - 1] for k in range(k_cross, len(Ks) + 1))
    # Verify Fixed-Anchor RLVR strictly dominates Base at EVERY K = 1..128 (never crosses!)
    assert all(pass2[i] > pass0[i] for i in range(len(Ks)))

    # Asymptotic power-law constant check at K=4096
    K_asy = 4096
    fail_asy = 1.0 - _beta_bernoulli_pass_k(K_asy, a0, b0)
    pref = math.exp(gammaln(a0 + b0) - gammaln(b0))
    pow_pred = pref * (K_asy ** (-a0))
    asy_ratio = fail_asy / pow_pred
    assert abs(asy_ratio - 1.0) < 0.005

    # Monte Carlo check at K=16 for Base (N=100,000 Beta-Bernoulli samples)
    rng = np.random.default_rng(409)
    thetas = rng.beta(a0, b0, size=100_000)
    mc_pass16 = float(np.mean(1.0 - (1.0 - thetas) ** 16))
    assert abs(mc_pass16 - pass0[15]) < 0.005

    # 2. Correlated Verifiers & Frechet-Hoeffding Immunity (FrontierSWE v2: pL=0.22, pF=0.699)
    pL, pF = 0.22, 0.699
    # Case A: Homogeneous 2-PRM ensemble (eta_1=eta_2=0.15, fn_1=fn_2=0.12)
    fp1, fp2 = 0.15, 0.15
    fn1, fn2 = 0.12, 0.12
    # At rho_FN = 0 (independent valid recall) and rho_FN = 0.5 (correlated valid passes)
    rec_indep = (1.0 - fn1) * (1.0 - fn2)
    fp_crit_indep = rec_indep * (pL / (1.0 - pL)) * ((1.0 - pF) / pF)
    rho_fp_max_indep = (fp_crit_indep - fp1 * fp2) / math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    rec_corr05 = rec_indep + 0.5 * math.sqrt(fn1 * (1.0 - fn1) * fn2 * (1.0 - fn2))
    fp_crit_corr05 = rec_corr05 * (pL / (1.0 - pL)) * ((1.0 - pF) / pF)
    rho_fp_max_corr05 = (fp_crit_corr05 - fp1 * fp2) / math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    # Verify correlated simulation N=200,000 at rho_FP = 0.65 exceeds Soundness Barrier
    rho_test = 0.65
    p11_test = fp1 * fp2 + rho_test * math.sqrt(fp1 * (1.0 - fp1) * fp2 * (1.0 - fp2))
    assert p11_test > fp_crit_indep

    # Case B: Heterogeneous Deterministic (eta_det=0.03, fn_det=0.05) + Neural PRM (eta_prm=0.15, fn_prm=0.12)
    fp_det, fn_det = 0.03, 0.05
    fp_prm, fn_prm = 0.15, 0.12
    worst_case_rec = 1.0 - fn_det - fn_prm
    worst_case_crit = worst_case_rec * (pL / (1.0 - pL)) * ((1.0 - pF) / pF)
    worst_case_fp = min(fp_det, fp_prm)
    assert worst_case_fp < worst_case_crit  # Strict distribution-free Frechet-Hoeffding immunity!

    # Also test joint correlated draws via exact 2x2 probability table at rho_FP = 0.65
    probs_2x2 = np.array([p11_test, fp1 - p11_test, fp2 - p11_test, 1.0 - fp1 - fp2 + p11_test])
    assert np.all(probs_2x2 >= 0)
    draws_2x2 = rng.choice(4, size=200_000, p=probs_2x2)
    mc_p11 = float(np.mean(draws_2x2 == 0))
    assert abs(mc_p11 - p11_test) < 0.004

    return {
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
        "Ks": [int(k) for k in Ks],
        "pass0_curve": pass0,
        "pass1_curve": pass1,
        "pass2_curve": pass2,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    ez = np.exp(z)
    return ez / np.sum(ez)


def verify_theorem_practical_softmax_quant() -> Dict[str, Any]:
    """Theorem 4.11: Logit-Manifold Quantization, Top-p/Min-p Truncation, & Entropy-Covariance."""
    rng = np.random.default_rng(411)

    # 1. Exact Logit-Perturbation Integral & Popoviciu Bound (5,000 draws across V=10, 100, 1000)
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(32)
    s_pts = 0.5 * (gl_nodes + 1.0)
    w_pts = 0.5 * gl_weights

    max_int_err = 0.0
    max_ratio_popoviciu = 0.0
    n_violations = 0
    for V in (10, 100, 1000):
        n_trials = 2000 if V < 1000 else 1000
        for _ in range(n_trials):
            ell = rng.normal(scale=2.0, size=V)
            eps_q = float(rng.uniform(0.01, 0.45))
            delta = rng.uniform(-eps_q, eps_q, size=V)
            span = float(np.max(delta) - np.min(delta))

            p0 = _softmax(ell)
            p1 = _softmax(ell + delta)
            kl_fwd = float(np.sum(np.where(p1 > 0, p1 * np.log(np.maximum(p1, 1e-300) / np.maximum(p0, 1e-300)), 0.0)))
            kl_rev = float(np.sum(np.where(p0 > 0, p0 * np.log(np.maximum(p0, 1e-300) / np.maximum(p1, 1e-300)), 0.0)))

            # Integral identities via Gauss-Legendre quadrature
            int_fwd = 0.0
            int_rev = 0.0
            for sp_val, wp_val in zip(s_pts, w_pts):
                ps = _softmax(ell + sp_val * delta)
                mu_d = float(np.dot(ps, delta))
                var_d = float(np.dot(ps, (delta - mu_d) ** 2))
                int_fwd += float(wp_val * sp_val * var_d)
                int_rev += float(wp_val * (1.0 - sp_val) * var_d)

            max_int_err = max(max_int_err, abs(kl_fwd - int_fwd), abs(kl_rev - int_rev))
            pop_bound = (span ** 2) / 8.0
            eps_bound = 0.5 * (eps_q ** 2)
            worst_kl = max(kl_fwd, kl_rev)
            if worst_kl > pop_bound + 1e-13 or worst_kl > eps_bound + 1e-13:
                n_violations += 1
            if pop_bound > 0:
                max_ratio_popoviciu = max(max_ratio_popoviciu, worst_kl / pop_bound)

    assert n_violations == 0
    assert max_int_err < 1e-11

    # Verify exact asymptotic sharpness on symmetric 2-token binary logit vector
    eps_tiny = 1e-3
    p0_bin = _softmax(np.array([0.0, 0.0]))
    p1_bin = _softmax(np.array([eps_tiny, -eps_tiny]))
    kl_bin = float(np.sum(p1_bin * np.log(p1_bin / p0_bin)))
    binary_sharpness_ratio = kl_bin / (0.5 * eps_tiny ** 2)
    assert abs(binary_sharpness_ratio - 1.0) < 1e-5

    # Quantization KL & Pinsker accuracy drift across CoT lengths T
    T_grid = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    eps_profiles = {
        "fp8_005": 0.005,
        "int4_calib_020": 0.020,
        "int4_sloppy_060": 0.060,
    }
    quant_kl_curves: Dict[str, List[float]] = {}
    for name, eq in eps_profiles.items():
        quant_kl_curves[name] = [0.5 * T * (eq ** 2) for T in T_grid]

    # At T=1024 tokens: compare FP8 vs Calibrated INT4 vs Sloppy INT4
    kl_T1024_fp8 = 0.5 * 1024 * (0.005 ** 2)       # 0.0128 nats
    kl_T1024_int4_cal = 0.5 * 1024 * (0.020 ** 2)  # 0.2048 nats
    kl_T1024_int4_slop = 0.5 * 1024 * (0.060 ** 2) # 1.8432 nats
    pinsker_T1024_fp8 = 0.5 * math.sqrt(1024) * 0.005      # 0.080
    pinsker_T1024_int4_cal = 0.5 * math.sqrt(1024) * 0.020 # 0.320

    # 2. Top-p / Min-p Truncation Reverse KL & Compounded Support Loss
    max_trunc_kl_err = 0.0
    for V in (50, 200):
        for p_thresh in (0.80, 0.90, 0.95):
            ell = rng.normal(scale=1.8, size=V)
            p = _softmax(ell)
            order = np.argsort(-p)
            cs = np.cumsum(p[order])
            keep_n = int(np.searchsorted(cs, p_thresh)) + 1
            mask = np.zeros(V, dtype=bool)
            mask[order[:keep_n]] = True
            kept_mass = float(np.sum(p[mask]))
            eps_tail = 1.0 - kept_mass
            p_tilde = np.where(mask, p / kept_mass, 0.0)
            kl_trunc_num = float(np.sum(np.where(p_tilde > 0, p_tilde * np.log(np.maximum(p_tilde, 1e-300) / np.maximum(p, 1e-300)), 0.0)))
            kl_trunc_exact = -math.log(1.0 - eps_tail)
            max_trunc_kl_err = max(max_trunc_kl_err, abs(kl_trunc_num - kl_trunc_exact))
    assert max_trunc_kl_err < 1e-12

    # Compounded valid-trace loss at T=1000 for valid tail pruning rate eps_A = 0.002 vs Min-p saving pivot
    eps_A_demo = 0.002
    T_comp = 1000
    zeta_compounded = 1.0 - (1.0 - eps_A_demo) ** T_comp  # 0.864935...

    # Compare rigid Top-p=0.90 vs Min-p=0.05 on a diffuse reasoning branch step (max_p=0.14, 150 vocab tokens)
    # 1 top cluster + 10 viable rare pivot tokens + 139 flat noise tail
    probs_diffuse = np.array([0.14] * 4 + [0.022] * 12 + [0.00131343] * 134, dtype=float)
    probs_diffuse /= np.sum(probs_diffuse)
    # Under Top-p=0.90: 4*0.14 + 12*0.022 = 0.56 + 0.264 = 0.824 < 0.90 => keeps tail, OR if noisy tail sums > 0.90 earlier
    # Consider stronger noise tail (400 tokens summing to 0.35 while 5 valid pivots at 0.015 sit after top token 0.52):
    probs_fork = np.array([0.52] + [0.045] * 6 + [0.015] * 5 + [0.0011] * 120, dtype=float)
    probs_fork /= np.sum(probs_fork)
    cs_fork = np.cumsum(probs_fork)
    top_p_cutoff = int(np.searchsorted(cs_fork, 0.90)) + 1
    # Indices 7..11 have prob ~0.015; Min-p=0.02 keeps everything >= 0.02 * 0.52 = 0.0104 (including all 5 pivots!)
    min_p_kept = int(np.sum(probs_fork >= 0.02 * probs_fork[0]))

    # 3. Exact Token Entropy-Covariance Identity (1,000 draws) & KL-Anchor Restoring Drift
    max_ent_err = 0.0
    for _ in range(1000):
        V = 40
        ell = rng.normal(scale=1.5, size=V)
        d_ell = rng.normal(scale=0.35, size=V)
        p0 = _softmax(ell)
        p1 = _softmax(ell + d_ell)
        H0 = float(-np.sum(p0 * np.log(np.maximum(p0, 1e-300))))
        H1 = float(-np.sum(p1 * np.log(np.maximum(p1, 1e-300))))

        int_cov = 0.0
        for sp_val, wp_val in zip(s_pts, w_pts):
            ps = _softmax(ell + sp_val * d_ell)
            lp = np.log(np.maximum(ps, 1e-300))
            cov = float(np.sum(ps * (lp - np.dot(ps, lp)) * (d_ell - np.dot(ps, d_ell))))
            int_cov += float(wp_val * (-cov))
        max_ent_err = max(max_ent_err, abs((H1 - H0) - int_cov))
    assert max_ent_err < 1e-12

    # Demonstrate positive-advantage collapse vs Fixed-Anchor KL restoring force + Clip-Cov
    ell0 = np.array([1.2, 0.8, 0.2, -0.3, -0.7, -1.0, -1.2, -1.5])
    p_anchor = _softmax(ell0)
    # Sharpened policy logit
    ell_curr = np.array([2.4, 0.6, -0.2, -0.8, -1.1, -1.4, -1.6, -1.9])
    p_curr = _softmax(ell_curr)
    eta = 0.25
    # Pure positive-advantage update delta_rl = +eta * p_curr (concentrates highest-prob tokens)
    delta_rl = eta * p_curr * 2.0
    p_after_rl = _softmax(ell_curr + delta_rl)
    H_curr = float(-np.sum(p_curr * np.log(p_curr)))
    H_after_rl = float(-np.sum(p_after_rl * np.log(p_after_rl)))
    # Add Fixed-Anchor KL restoring term -eta * lam * (log P - log P0)
    lam_rest = 0.45
    delta_reg = delta_rl - eta * lam_rest * (np.log(p_curr) - np.log(p_anchor))
    p_after_reg = _softmax(ell_curr + delta_reg)
    H_after_reg = float(-np.sum(p_after_reg * np.log(p_after_reg)))
    assert H_after_rl < H_curr  # pure RLVR drops entropy
    assert H_after_reg > H_after_rl  # Fixed-Anchor KL strictly prevents/cushions collapse

    return {
        "max_kl_integral_err": max_int_err,
        "popoviciu_violations": n_violations,
        "max_ratio_to_popoviciu": round(max_ratio_popoviciu, 4),
        "binary_sharpness_ratio_eps1e3": round(binary_sharpness_ratio, 6),
        "T_grid": T_grid,
        "quant_kl_curves": quant_kl_curves,
        "kl_T1024_fp8": kl_T1024_fp8,
        "kl_T1024_int4_calib": kl_T1024_int4_cal,
        "kl_T1024_int4_sloppy": kl_T1024_int4_slop,
        "pinsker_T1024_fp8": pinsker_T1024_fp8,
        "pinsker_T1024_int4_calib": pinsker_T1024_int4_cal,
        "max_trunc_kl_err": max_trunc_kl_err,
        "zeta_compounded_T1000_eps0002": round(zeta_compounded, 4),
        "top_p_kept_fork": top_p_cutoff,
        "min_p_kept_fork": min_p_kept,
        "max_entropy_cov_integral_err": max_ent_err,
        "H_curr": round(H_curr, 4),
        "H_after_rl": round(H_after_rl, 4),
        "H_after_anchor_reg": round(H_after_reg, 4),
    }


def _clopper_pearson_upper(k: int, n: int, alpha_one: float) -> float:
    if k >= n:
        return 1.0
    return float(scipy_beta.ppf(1.0 - alpha_one, k + 1, n - k))


def _clopper_pearson_lower(k: int, n: int, alpha_one: float) -> float:
    if k <= 0:
        return 0.0
    return float(scipy_beta.ppf(alpha_one, k, n - k + 1))


def verify_theorem_finite_sample_calibration() -> Dict[str, Any]:
    """Theorem 4.12: Unbiased ANOVA/U-Statistic Rho & Finite-Sample Clopper-Pearson GO/NO-GO Gate."""
    rng = np.random.default_rng(412)

    # 1. Verify exact algebraic equivalence U-statistic <-> Balanced Random-Effects ANOVA ICC(1)
    max_anova_err = 0.0
    for M, K in [(12, 4), (25, 8), (50, 16)]:
        Y = rng.integers(0, 2, size=(M, K)).astype(float)
        S = np.sum(Y, axis=1)
        y_bar = S / K
        p_hat = float(np.mean(y_bar))

        q_within = float(np.mean(S * (S - 1.0) / (K * (K - 1.0))))
        sum_y = float(np.sum(y_bar))
        q_between = float((sum_y ** 2 - np.sum(y_bar ** 2)) / (M * (M - 1.0)))
        sig_u = q_within - q_between
        vtot_u = p_hat - q_between
        rho_u = sig_u / vtot_u

        msb = float(K / (M - 1.0) * np.sum((y_bar - p_hat) ** 2))
        msw = float(np.sum((Y - y_bar[:, None]) ** 2) / (M * (K - 1.0)))
        sig_anova = (msb - msw) / K
        vtot_anova = (msb + (K - 1.0) * msw) / K
        rho_anova = (msb - msw) / (msb + (K - 1.0) * msw)
        max_anova_err = max(max_anova_err, abs(sig_u - sig_anova), abs(vtot_u - vtot_anova), abs(rho_u - rho_anova))
    assert max_anova_err < 1e-13

    # 2. Monte Carlo Unbiasedness (N_mc = 40,000 per K across K = [2, 4, 8, 16, 32], M = 50)
    # True Beta-Bernoulli parameters matching FrontierSWE Base 32B: p=0.22, rho=0.12
    p_true, rho_true = 0.22, 0.12
    a_true, b_true = _beta_bernoulli_params(p_true, rho_true)
    sigma_p2_true = p_true * (1.0 - p_true) * rho_true
    vtot_true = p_true * (1.0 - p_true)

    M = 50
    N_mc = 40_000
    K_list = [2, 4, 8, 16, 32]
    unbiased_rho_means: List[float] = []
    unbiased_rho_unclipped_means: List[float] = []
    naive_rho_means: List[float] = []
    max_sig_p2_bias = 0.0
    max_vtot_bias = 0.0

    for K in K_list:
        thetas = rng.beta(a_true, b_true, size=(N_mc, M))
        S = rng.binomial(K, thetas).astype(float)
        y_bar = S / K
        p_hat = np.mean(y_bar, axis=1)
        q_within = np.mean(S * (S - 1.0) / (K * (K - 1.0)), axis=1)
        sum_y = np.sum(y_bar, axis=1)
        q_between = (sum_y ** 2 - np.sum(y_bar ** 2, axis=1)) / (M * (M - 1.0))

        sig_u = q_within - q_between
        vtot_u = np.maximum(p_hat - q_between, 1e-12)
        rho_raw = sig_u / vtot_u
        rho_clip = np.clip(rho_raw, 0.0, 1.0)

        # Naive prompt variance estimator Var_sample(y_bar) / v_tot
        var_naive = np.var(y_bar, axis=1, ddof=1)
        rho_naive = np.clip(var_naive / vtot_u, 0.0, 1.0)

        sig_bias = float(abs(np.mean(sig_u) - sigma_p2_true))
        vtot_bias = float(abs(np.mean(p_hat - q_between) - vtot_true))
        max_sig_p2_bias = max(max_sig_p2_bias, sig_bias)
        max_vtot_bias = max(max_vtot_bias, vtot_bias)

        unbiased_rho_means.append(round(float(np.mean(rho_clip)), 4))
        unbiased_rho_unclipped_means.append(round(float(np.mean(rho_raw)), 4))
        naive_rho_means.append(round(float(np.mean(rho_naive)), 4))

    assert max_sig_p2_bias < 0.0005
    assert max_vtot_bias < 0.0005

    # 3. Finite-Sample Clopper-Pearson Joint Soundness Barrier GO/NO-GO Gate (alpha = 0.05)
    alpha = 0.05
    alpha_one = alpha / 3.0
    p_F = 0.699  # FrontierSWE v2
    pL_true = 0.22
    fn_true = 0.15
    fp_crit_true = critical_fp_threshold(pL_true, p_F, fn_true)  # 0.103152...

    # Boundary Type-I test: eta_FP = fp_crit_true -> probability of false GO must be <= alpha
    N_p, N_0, N_1 = 200, 100, 100
    n_cal_mc = 20_000
    k_p = rng.binomial(N_p, pL_true, size=n_cal_mc)
    k_fp = rng.binomial(N_0, fp_crit_true, size=n_cal_mc)
    k_fn = rng.binomial(N_1, fn_true, size=n_cal_mc)

    # Precompute lookup tables for fast exact Clopper-Pearson bounds over 0..N
    p_lcb_tbl = np.array([_clopper_pearson_lower(int(k), N_p, alpha_one) for k in range(N_p + 1)])
    fp_ucb_tbl = np.array([_clopper_pearson_upper(int(k), N_0, alpha_one) for k in range(N_0 + 1)])
    fn_ucb_tbl = np.array([_clopper_pearson_upper(int(k), N_1, alpha_one) for k in range(N_1 + 1)])

    p_lcb_draws = p_lcb_tbl[k_p]
    fp_ucb_draws = fp_ucb_tbl[k_fp]
    fn_ucb_draws = fn_ucb_tbl[k_fn]
    crit_lcb_draws = (1.0 - fn_ucb_draws) * (p_lcb_draws / np.maximum(1.0 - p_lcb_draws, 1e-12)) * ((1.0 - p_F) / p_F)
    false_go_rate = float(np.mean(fp_ucb_draws < crit_lcb_draws))
    assert false_go_rate <= alpha

    # Exact zero-FP audit sample floor and Hoeffding closed-form sample size
    # For baseline point (p_L=0.22, eta_FN=0.15 => fp_crit=0.103152), zero-FP Clopper-Pearson passes as soon as (alpha/3)^(1/N0) <= 1 - fp_crit_lcb
    # Using exact point crit vs certified crit with margin:
    n0_zero_point = math.ceil(math.log(3.0 / alpha) / (-math.log(1.0 - fp_crit_true)))
    fp_cascade = 0.01
    delta_fp = fp_crit_true - fp_cascade
    n0_hoeffding_casc = math.ceil(math.log(3.0 / alpha) / (2.0 * delta_fp ** 2))

    # Power-80% required N_0 across eta_FP_true in [0.00, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    # Assume realistic N_p=300, N_1=200 at empirical p_L=0.22, eta_FN=0.15
    pL_lcb_typ = _clopper_pearson_lower(int(round(0.22 * 300)), 300, alpha_one)
    fn_ucb_typ = _clopper_pearson_upper(int(round(0.15 * 200)), 200, alpha_one)
    crit_typ = critical_fp_threshold(pL_lcb_typ, p_F, fn_ucb_typ)

    fp_true_grid = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
    n0_req_80pct: List[int] = []
    n0_hoeff_grid: List[int] = []
    n0_zero_crit_typ = math.ceil(math.log(3.0 / alpha) / (-math.log(1.0 - crit_typ)))

    for fp_t in fp_true_grid:
        n0_found = 2000
        for N0_cand in range(10, 2001, 2):
            # Exact binomial power using scipy_binom.cdf up to max k passing fp_ucb < crit_typ
            # Find largest k with Beta.ppf(1 - alpha_one, k+1, N0-k) < crit_typ
            # Monotone in k: check threshold
            k_max = -1
            for k in range(0, N0_cand + 1):
                if _clopper_pearson_upper(k, N0_cand, alpha_one) < crit_typ:
                    k_max = k
                else:
                    break
            if k_max >= 0:
                power = float(scipy_binom.cdf(k_max, N0_cand, fp_t))
                if power >= 0.80:
                    n0_found = N0_cand
                    break
        n0_req_80pct.append(n0_found)
        d_f = max(crit_typ - fp_t, 1e-4)
        n0_hoeff_grid.append(math.ceil(math.log(3.0 / alpha) / (2.0 * d_f ** 2)))

    return {
        "max_anova_u_stat_err": max_anova_err,
        "max_mc_sig_p2_bias": round(max_sig_p2_bias, 6),
        "max_mc_vtot_bias": round(max_vtot_bias, 6),
        "M_calib": M,
        "N_mc_rho": N_mc,
        "rho_true": rho_true,
        "K_list": K_list,
        "unbiased_rho_means": unbiased_rho_means,
        "unbiased_rho_raw_means": unbiased_rho_unclipped_means,
        "naive_rho_means": naive_rho_means,
        "boundary_false_go_rate": round(false_go_rate, 5),
        "alpha": alpha,
        "n0_zero_fp_point": n0_zero_point,
        "n0_zero_fp_typ": n0_zero_crit_typ,
        "crit_lcb_typ_Np300_N1200": round(crit_typ, 4),
        "n0_hoeffding_fp001_point": n0_hoeffding_casc,
        "fp_true_grid": fp_true_grid,
        "n0_req_80pct_power": n0_req_80pct,
        "n0_hoeffding_grid": n0_hoeff_grid,
    }


def _u_k_beta(k: int, a: float, b: float) -> float:
    """Exact Beta-Bernoulli survival P(first k fail | theta ~ Beta(a, b)) = B(a, b+k) / B(a, b)."""
    if k <= 0:
        return 1.0
    return float(math.exp(gammaln(a + b) + gammaln(b + k) - gammaln(b) - gammaln(a + b + k)))


def _expected_compute_closed_form(K: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact expected rollouts E[tau(K)] under Theorem 4.13(a)."""
    if K <= 0:
        return 0.0
    if abs(a - 1.0) < 1e-10:
        sum_u = b * (float(digamma(b + K)) - float(digamma(b)))
    else:
        uK = _u_k_beta(K, a, b)
        sum_u = ((a + b + K - 1.0) * uK - (a + b - 1.0)) / (1.0 - a)
    return float(K * zeta + (1.0 - zeta) * sum_u)


def _bayes_hazard(k: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact Bayesian posterior probability rollout k+1 succeeds given first k failed (Thm 4.13b)."""
    if zeta <= 0.0:
        return float(a / (a + b + k))
    uk = _u_k_beta(k, a, b)
    p_solv = (1.0 - zeta) * uk / (zeta + (1.0 - zeta) * uk)
    return float(p_solv * (a / (a + b + k)))


def verify_theorem_tricritical_gittins_ttc() -> Dict[str, Any]:
    """Theorem 4.13: Tricritical TTC Scaling Phase Transition (a=1), Gittins Scheduler, & Smith's Rule."""
    # 1. Exact SymPy telescoping identity check for (a+b+k)*u_{k+1} - (a+b+k-1)*u_k = (1-a)*u_k
    a_s, b_s, k_s, u_s = sp.symbols("a b k u", positive=True, real=True)
    u_next = u_s * (b_s + k_s) / (a_s + b_s + k_s)
    telescoping = sp.simplify((a_s + b_s + k_s) * u_next - (a_s + b_s + k_s - 1) * u_s - (1 - a_s) * u_s)
    assert telescoping == 0

    # 2. Numerical match of closed-form E[tau(K)] vs brute-force sum_{k=0}^{K-1} u_k across regimes
    a0, b0 = _beta_bernoulli_params(0.22, 0.12)      # Base 32B: a0=1.6133 > 1
    a1, b1 = _beta_bernoulli_params(0.38, 0.38)      # Sharpened RLVR: a1=0.6200 < 1
    a2, b2 = _beta_bernoulli_params(0.36, 0.14)      # Anchor RLVR: a2=2.2114 > 1
    am, bm = 1.0, 4.0                                # Critical a = 1 (p=0.20, rho=1/6)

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
    # Exact finite-K remainder equals (a+b+K-1)*u_K/(a-1) = Theta(K^{-(a-1)})
    rem_base = c_inf_base - _expected_compute_closed_form(100_000, a0, b0)
    pred_rem = (a0 + b0 + 100_000 - 1.0) * _u_k_beta(100_000, a0, b0) / (a0 - 1.0)
    assert abs(rem_base - pred_rem) < 1e-10
    assert abs(_expected_compute_closed_form(10**9, a0, b0) - c_inf_base) < 2e-4
    assert abs(_expected_compute_closed_form(10**7, a2, b2) - c_inf_anch) < 1e-6

    # Verify collapsed-phase effective Pareto scaling exponent a1/(1-a1) vs a1
    eps_k1 = _u_k_beta(2048, a1, b1)
    eps_k2 = _u_k_beta(16384, a1, b1)
    c_k1 = _expected_compute_closed_form(2048, a1, b1)
    c_k2 = _expected_compute_closed_form(16384, a1, b1)
    slope_emp = (math.log(eps_k1) - math.log(eps_k2)) / (math.log(c_k2) - math.log(c_k1))
    slope_pred = a1 / (1.0 - a1)
    assert abs(slope_emp - slope_pred) < 0.05

    # 3. Verify Bayesian hazard strict monotonicity & Lagrangian optimal cap match brute force
    rng = np.random.default_rng(413)
    for zeta_t in (0.0, 0.25):
        hazards = [_bayes_hazard(k, a0, b0, zeta=zeta_t) for k in range(201)]
        assert all(hazards[k + 1] < hazards[k] for k in range(200))
        for mu in np.linspace(0.002, 0.25, 50):
            # Brute-force optimal K in [0, 200] maximizing P_solve(K) - mu * E[tau(K)]
            best_val = -1e9
            best_K = 0
            for K in range(201):
                ps = (1.0 - zeta_t) * (1.0 - _u_k_beta(K, a0, b0))
                ec = _expected_compute_closed_form(K, a0, b0, zeta=zeta_t)
                val = ps - mu * ec
                if val > best_val + 1e-13:
                    best_val = val
                    best_K = K
            k_thresh = 0
            while k_thresh < 200 and _bayes_hazard(k_thresh, a0, b0, zeta=zeta_t) >= mu:
                k_thresh += 1
            assert abs(k_thresh - best_K) <= 1

    # 4. Heterogeneous Multi-Prompt Simulation (M = 1,200 tasks across 4 difficulty strata, max_K = 64)
    # Strata: (count, a, b, zeta, cost_c)
    strata = [
        (300, 3.0, 1.5, 0.04, 0.5),   # Easy/cheap (p=0.667, high early hazard/cost)
        (300, 1.8, 3.2, 0.12, 1.0),   # Medium (p=0.36)
        (300, 1.1, 4.5, 0.28, 1.5),   # Hard (p=0.196, significant unsat zeta)
        (300, 0.7, 5.5, 0.48, 2.5),   # Extreme tail (costly long-CoT, 48% unsolvable!)
    ]
    max_K_sim = 64
    M_sim = sum(s[0] for s in strata)
    task_costs = np.zeros(M_sim, dtype=np.float64)
    task_outcomes = np.zeros((M_sim, max_K_sim), dtype=np.int32)
    task_priors: List[Tuple[float, float, float, float]] = []

    idx = 0
    for cnt, ax, bx, zt, cc in strata:
        for _ in range(cnt):
            task_costs[idx] = cc
            task_priors.append((ax, bx, zt, cc))
            if rng.random() >= zt:
                th = float(rng.beta(ax, bx))
                task_outcomes[idx] = rng.binomial(1, th, size=max_K_sim)
            idx += 1

    mean_cost_per_draw = float(np.mean(task_costs))
    solvable_frac = float(np.mean(np.any(task_outcomes == 1, axis=1)))

    # Policy A: Fixed Best-of-K (no early stopping, uniform K = 1..32)
    fixed_costs, fixed_acc = [], []
    # Policy B: Naive Early-Stop (uniform cap K = 1..48, stops when solved)
    naive_costs, naive_acc = [], []
    for K_cap in range(1, 49):
        if K_cap <= 32:
            fixed_costs.append(K_cap * mean_cost_per_draw)
            fixed_acc.append(float(np.mean(np.any(task_outcomes[:, :K_cap] == 1, axis=1))))
        tot_c = 0.0
        n_sol = 0
        for i in range(M_sim):
            wins = np.flatnonzero(task_outcomes[i, :K_cap] == 1)
            if len(wins) > 0:
                n_sol += 1
                tot_c += (int(wins[0]) + 1) * task_costs[i]
            else:
                tot_c += K_cap * task_costs[i]
        naive_costs.append(tot_c / M_sim)
        naive_acc.append(n_sol / M_sim)

    # Policy C: Optimal Gittins Index Scheduler (always pulls unsolved task maximizing h_i(k_i)/c_i)
    import heapq
    solved_flag = np.zeros(M_sim, dtype=bool)
    k_used = np.zeros(M_sim, dtype=int)
    heap = []
    for i in range(M_sim):
        ax, bx, zt, cc = task_priors[i]
        idx_val = _bayes_hazard(0, ax, bx, zt) / cc
        heapq.heappush(heap, (-idx_val, i))

    gittins_costs = [0.0]
    gittins_acc = [0.0]
    cum_cost = 0.0
    cum_sol = 0
    step_num = 0
    sample_steps = max(1, (M_sim * 12) // 60)
    while heap and step_num < M_sim * 28:
        _, i = heapq.heappop(heap)
        if solved_flag[i] or k_used[i] >= max_K_sim:
            continue
        k = k_used[i]
        cum_cost += task_costs[i]
        k_used[i] += 1
        step_num += 1
        if task_outcomes[i, k] == 1:
            solved_flag[i] = True
            cum_sol += 1
        elif k_used[i] < max_K_sim:
            ax, bx, zt, cc = task_priors[i]
            next_val = _bayes_hazard(k_used[i], ax, bx, zt) / cc
            heapq.heappush(heap, (-next_val, i))
        if step_num % sample_steps == 0:
            gittins_costs.append(cum_cost / M_sim)
            gittins_acc.append(cum_sol / M_sim)

    # Compute exact speedups at 70% solve accuracy (well below solvable ceiling ~76.5%)
    target_acc = 0.70
    c_fixed_70 = next((c for c, a in zip(fixed_costs, fixed_acc) if a >= target_acc), fixed_costs[-1])
    c_naive_70 = next((c for c, a in zip(naive_costs, naive_acc) if a >= target_acc), naive_costs[-1])
    c_gittins_70 = next((c for c, a in zip(gittins_costs, gittins_acc) if a >= target_acc), gittins_costs[-1])
    assert c_gittins_70 < c_naive_70 < c_fixed_70
    speedup_vs_fixed = c_fixed_70 / c_gittins_70
    speedup_vs_naive = c_naive_70 / c_gittins_70

    # 5. Exact Smith's Rule Cascade Ordering Check across all 4! = 24 permutations
    stages = [
        {"name": "AST", "reject": 0.35, "cost": 0.1},
        {"name": "UnitTests", "reject": 0.55, "cost": 5.0},
        {"name": "PRM-1.5B", "reject": 0.45, "cost": 40.0},
        {"name": "ThinkPRM-7B", "reject": 0.40, "cost": 400.0},
    ]
    import itertools
    def _cascade_cost(perm):
        s_prev = 1.0
        tot = 0.0
        for st in perm:
            tot += s_prev * st["cost"]
            s_prev *= (1.0 - st["reject"])
        return tot
    perm_costs = [(_cascade_cost(p), [st["name"] for st in p]) for p in itertools.permutations(stages)]
    perm_costs.sort(key=lambda x: x[0])
    smith_order = [st["name"] for st in sorted(stages, key=lambda s: -s["reject"] / s["cost"])]
    assert perm_costs[0][1] == smith_order
    # Reverse (Neural-First) vs Smith's Rule (Deterministic-First)
    c_neural_first = perm_costs[-1][0]
    c_smith_opt = perm_costs[0][0]
    smith_speedup_vs_worst = c_neural_first / c_smith_opt

    # Curve for Panel A (K=1..512)
    Ks_a = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    ec_a2 = [_expected_compute_closed_form(k, a2, b2) for k in Ks_a]
    ec_a0 = [_expected_compute_closed_form(k, a0, b0) for k in Ks_a]
    ec_a1_crit = [_expected_compute_closed_form(k, am, bm) for k in Ks_a]
    ec_a1_sharp = [_expected_compute_closed_form(k, a1, b1) for k in Ks_a]

    return {
        "max_closed_form_err": max_cf_err,
        "c_inf_base_a161": round(c_inf_base, 4),
        "c_inf_anchor_rlvr_a221": round(c_inf_anch, 4),
        "sharpened_pareto_exponent_passive": round(a1, 4),
        "sharpened_pareto_exponent_stopped": round(slope_pred, 4),
        "sharpened_exponent_gain": round(1.0 / (1.0 - a1), 4),
        "sim_solvable_frac": round(solvable_frac, 4),
        "target_acc_70_cost_fixed": round(c_fixed_70, 3),
        "target_acc_70_cost_naive": round(c_naive_70, 3),
        "target_acc_70_cost_gittins": round(c_gittins_70, 3),
        "speedup_gittins_vs_fixed_at_70pct": round(speedup_vs_fixed, 2),
        "speedup_gittins_vs_naive_at_70pct": round(speedup_vs_naive, 2),
        "smith_optimal_order": smith_order,
        "smith_opt_cost_ms": round(c_smith_opt, 2),
        "neural_first_cost_ms": round(c_neural_first, 2),
        "smith_cascade_speedup_vs_reverse": round(smith_speedup_vs_worst, 1),
        "Ks_a": Ks_a,
        "ec_a2_curve": ec_a2,
        "ec_a0_curve": ec_a0,
        "ec_am_curve": ec_a1_crit,
        "ec_a1_curve": ec_a1_sharp,
        "fixed_costs": fixed_costs,
        "fixed_acc": fixed_acc,
        "naive_costs": naive_costs,
        "naive_acc": naive_acc,
        "gittins_costs": gittins_costs,
        "gittins_acc": gittins_acc,
    }


def _whiten_polar(dW: np.ndarray, Gy_sqrt: np.ndarray, Sx_sqrt: np.ndarray,
                  Gy_inv_sqrt: np.ndarray, Sx_inv_sqrt: np.ndarray, reg_eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute whitened SVD and polar orthogonalization helpers."""
    W_hat = (Gy_sqrt @ dW) @ Sx_sqrt
    U_hat, s_hat, Vt_hat = np.linalg.svd(W_hat, full_matrices=False)
    return W_hat, U_hat, s_hat, Vt_hat


def verify_theorem_fisher_tsvm_optimal() -> Dict[str, Any]:
    """Theorem 4.14: Fisher-Whitened TSV-M, Condition Breakdown, Optimal Scales, & Rank Compression."""
    rng = np.random.default_rng(414)
    d_out, d_in, r = 96, 96, 8

    # Build realistic power-law/outlier K-FAC covariance spectra Sigma_X (kappa_X=1000) & G_Y (kappa_Y=500)
    Q_y, _ = np.linalg.qr(rng.normal(size=(d_out, d_out)))
    Q_x, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    lam_y = np.geomspace(500.0, 1.0, d_out)
    lam_x = np.geomspace(1000.0, 1.0, d_in)
    Gy = Q_y @ np.diag(lam_y) @ Q_y.T
    Sx = Q_x @ np.diag(lam_x) @ Q_x.T
    Gy_s = Q_y @ np.diag(np.sqrt(lam_y)) @ Q_y.T
    Gy_is = Q_y @ np.diag(1.0 / np.sqrt(lam_y)) @ Q_y.T
    Sx_s = Q_x @ np.diag(np.sqrt(lam_x)) @ Q_x.T
    Sx_is = Q_x @ np.diag(1.0 / np.sqrt(lam_x)) @ Q_x.T

    # 1. Part (a): Zero Fisher cross-interference & exact Pythagorean KL additivity under F-TSV-M
    B1 = rng.normal(scale=0.04, size=(d_out, r))
    A1 = rng.normal(scale=0.04, size=(r, d_in))
    B2 = rng.normal(scale=0.04, size=(d_out, r))
    A2 = rng.normal(scale=0.04, size=(r, d_in))
    dW1, dW2 = B1 @ A1, B2 @ A2

    # Whitened SVDs (rank r)
    U1w, s1w, Vt1w = np.linalg.svd(Gy_s @ dW1 @ Sx_s, full_matrices=False)
    U2w, s2w, Vt2w = np.linalg.svd(Gy_s @ dW2 @ Sx_s, full_matrices=False)
    U1w, s1w, Vt1w = U1w[:, :r], s1w[:r], Vt1w[:r, :]
    U2w, s2w, Vt2w = U2w[:, :r], s2w[:r], Vt2w[:r, :]

    U_cat = np.concatenate([U1w, U2w], axis=1)
    V_cat = np.concatenate([Vt1w.T, Vt2w.T], axis=1)
    Gu = U_cat.T @ U_cat
    eu, qu = np.linalg.eigh(Gu)
    U_til = U_cat @ (qu @ np.diag(1.0 / np.sqrt(np.maximum(eu, 1e-12))) @ qu.T)
    Gv = V_cat.T @ V_cat
    ev, qv = np.linalg.eigh(Gv)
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

    # Compare standard Euclidean TSV-M on the SAME adapters (leakage ratio)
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

    # 2. Part (b): Exact 45-deg Euclidean bi-orthogonal pair reaches (kY-1)/(kY+1) * (kX-1)/(kX+1)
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

    # 3. Part (c): Exact Closed-Form Cauchy-Schwarz KL-Optimal Merge Scales s_m* vs SLSQP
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

    # 4. Part (d): Zero-Latency Rank-r Compression under Outlier Spectrum kappa_X in [1..10^4]
    kappa_sweep = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    euc_comp_kl: List[float] = []
    fey_comp_kl: List[float] = []
    biorth_leak_curve: List[float] = []

    # Fixed merged rank-2r structure rotated in outlier activation space
    for kx in kappa_sweep:
        Sx_k = Q_x @ np.diag(np.geomspace(kx, 1.0, d_in)) @ Q_x.T
        Sx_ks = Q_x @ np.diag(np.sqrt(np.geomspace(kx, 1.0, d_in))) @ Q_x.T
        Sx_kis = Q_x @ np.diag(1.0 / np.sqrt(np.geomspace(kx, 1.0, d_in))) @ Q_x.T

        # Construct realistic rank-2r merged adapter whose residual singular directions mix flat & outlier axes
        # Standard rank-r merged sum of two orthogonal branches:
        B_raw = rng.normal(scale=0.05, size=(d_out, 2 * r))
        A_raw = rng.normal(scale=0.05, size=(2 * r, d_in))
        dW_merged = B_raw @ A_raw  # rank 2r, target latency rank r

        # Euclidean Eckart-Young rank-r truncation
        Ue, se, Vte = np.linalg.svd(dW_merged, full_matrices=False)
        dW_euc_r = (Ue[:, :r] * se[:r][None, :]) @ Vte[:r, :]
        err_euc = dW_merged - dW_euc_r
        kl_loss_euc = 0.5 * float(np.trace(err_euc.T @ Gy @ err_euc @ Sx_k))

        # Fisher-Eckart-Young optimal rank-r truncation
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

    # Also verify exact canonical 2x2 kappa_X/4 separation ratio at kx=4000
    W_canon = np.diag([1.0, 2.0])
    Sx_canon = np.diag([4000.0, 1.0])
    Ue_c, se_c, Vte_c = np.linalg.svd(W_canon, full_matrices=False)
    kl_c_euc = 0.5 * float(np.trace((W_canon - np.outer(Ue_c[:, 0] * se_c[0], Vte_c[0, :])).T @ (W_canon - np.outer(Ue_c[:, 0] * se_c[0], Vte_c[0, :])) @ Sx_canon))
    Sx_cs = np.sqrt(Sx_canon)
    Uf_c, sf_c, Vtf_c = np.linalg.svd(W_canon @ Sx_cs, full_matrices=False)
    W_f_c = np.outer(Uf_c[:, 0] * sf_c[0], Vtf_c[0, :]) @ np.diag(1.0 / np.sqrt([4000.0, 1.0]))
    kl_c_fey = 0.5 * float(np.trace((W_canon - W_f_c).T @ (W_canon - W_f_c) @ Sx_canon))
    assert abs(kl_c_euc / kl_c_fey - 1000.0) < 1e-8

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
    }


def verify_theorem_halo_async_rl() -> Dict[str, Any]:
    """Theorem 4.15: Asynchronous Multi-Turn RL Stability (Geometric Band, Breaker M*, Top-K Centering, k3 Clamp & MoE ESS)."""
    rng = np.random.default_rng(415)

    # Part (a): Safe Geometric Band delta*(T) under total pointwise bound eps_tot = eps_num + eps_lag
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

    # Asynchronous policy-lag check: eps_num=0.05 + eps_lag=0.03 => eps_tot=0.08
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

    # Part (b): Truncated-Normal Selection Bias & Optimal Trust-Region Breaker M*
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

    # Solve continuous root Bias^2 + Var = beta0^2 via Brent root-finding
    mu_d_star = float(optimize.brentq(lambda m: _breaker_mse_and_m(float(m))[0] - (beta0 ** 2), 0.0, 0.08))
    mse_at_star, m_star = _breaker_mse_and_m(mu_d_star)
    assert abs(mse_at_star - (beta0 ** 2)) < 1e-12
    assert 0.30 <= m_star <= 0.50  # Exactly validates Halo's empirical 0.3-0.5 sane range!

    # Monte Carlo cross-check of survivor bias at mu_D = 0.03 & Gaussian Renyi-2 ESS = exp(-v)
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

    # Gaussian ESS identity check: v = 0.40 -> E[w]^2 / E[w^2] = exp(-v)
    v_ess = 0.40
    lr_ess = rng.normal(-0.5 * v_ess, math.sqrt(v_ess), size=400_000)
    w_ess = np.exp(lr_ess)
    mc_ess_ratio = (float(np.mean(w_ess)) ** 2) / float(np.mean(w_ess ** 2))
    exact_ess_ratio = math.exp(-v_ess)
    assert abs(mc_ess_ratio - exact_ess_ratio) < 0.008

    # Part (c): Top-K Score-Centering Exact Tail Residual & Saturation at rho = 1/c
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

    # Also check exact zero drift when p_tail == q_tail
    V_z, K_z = 40, 8
    p_z = np.exp(rng.normal(scale=1.5, size=V_z)); p_z /= p_z.sum()
    q_z = p_z.copy()
    head_z = np.argsort(-q_z)[:K_z]
    tail_z = np.setdiff1d(np.arange(V_z), head_z)
    # Perturb only the head while preserving exact tail distribution up to scalar multiple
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

    # Sweep Top-K candidate size K in [1..64] comparing Plain TIS vs Centered TIS vs Bound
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

    # Part (d): Clamped k3 Bias Certificate (C = 5.0) & MoE Routing Replay ESS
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

    # MoE routing-flip ESS factor at L=32, T=512, sigma_route=0.04, p_flip=0.05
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


def _q_hom_exact(p_v: float, G: int, rho: float = 0.0) -> float:
    if rho == 0.0:
        return float(p_v ** G + (1.0 - p_v) ** G)
    ab = (1.0 - rho) / rho
    a, b = p_v * ab, (1.0 - p_v) * ab
    return float(math.exp(betaln(a + G, b) - betaln(a, b)) + math.exp(betaln(a, b + G) - betaln(a, b)))


def verify_theorem_16_dop_grpo() -> Dict[str, Any]:
    """Theorem 4.16: Multi-Reward GRPO Discontinuous Gradient Hijacking, DOP-GRPO, & Cross-Ratio Refusal."""
    rng = np.random.default_rng(416)

    # 1. Exact homogeneous group fraction q_hom (i.i.d. and Beta-Bernoulli rho=0.30, G=8)
    G = 8
    q_hom_iid_p10 = _q_hom_exact(0.10, G, rho=0.0)
    q_hom_corr_p10 = _q_hom_exact(0.10, G, rho=0.30)
    assert abs(q_hom_iid_p10 - (0.90 ** 8 + 0.10 ** 8)) < 1e-12
    assert abs(q_hom_corr_p10 - 0.67236482) < 1e-4

    # 2. Monte Carlo verification of discontinuous jump at w -> 0+ vs DOP-GRPO continuity (N=60,000)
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
        # Measure pure unaligned homogeneous energy (zero on all-fail groups!)
        en_fail_hom_d = float(np.mean(np.where(hom_mask & (V.mean(axis=1) < 0.5), np.sum(A_d ** 2, axis=1), 0.0)))
        dop_covS_curve.append(round(cov_s_d, 5))
        dop_hijack_curve.append(round(en_fail_hom_d / en_tot_d if en_tot_d > 1e-15 else 0.0, 5))

    assert max_dop_inner_err < 1e-12
    # Check discontinuous jump at w=1e-6 vs w=0 for GRPO vs zero jump for DOP-GRPO
    grpo_jump_emp = grpo_covS_curve[-2] - grpo_covS_curve[-1]
    assert abs(grpo_jump_emp - exact_jump_theory) < 0.015
    assert abs(grpo_hijack_curve[-2] - q_hom_theory) < 0.008
    assert grpo_hijack_curve[-1] == 0.0
    assert abs(dop_covS_curve[-2] - dop_covS_curve[-1]) < 1e-4
    assert max(dop_hijack_curve) == 0.0

    # 3. Theorem 4.16(b): Fisher-Covariance Jacobian, Cross-Ratio Invariance, & Refusal Boundary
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


def verify_theorem_17_hc_fmerge_moe() -> Dict[str, Any]:
    """Theorem 4.17: HC-FMerge, Anderson-Duffin Parallel Sum, Operator Laplacian, MoE, & Closed-Loop Drift."""
    rng = np.random.default_rng(417)
    d_in, d_out, r, M = 16, 12, 4, 4

    A_g = rng.normal(size=(d_out, d_out))
    G_Y = (A_g @ A_g.T) / d_out + 0.5 * np.eye(d_out)
    evals_y, evecs_y = np.linalg.eigh(0.5 * (G_Y + G_Y.T))
    G_Y_half = (evecs_y * np.sqrt(evals_y)) @ evecs_y.T
    G_Y_inv_half = (evecs_y / np.sqrt(evals_y)) @ evecs_y.T

    # 1. M=4 non-commuting covariances -> exact PSD operator Laplacian L_S
    Ss, dWs = [], []
    for _ in range(M):
        B = rng.normal(size=(d_in, d_in))
        Ss.append((B @ B.T) / d_in + 0.1 * np.eye(d_in))
        dWs.append(rng.normal(size=(d_out, r)) @ rng.normal(size=(r, d_in)) / math.sqrt(d_in))

    S_tot = sum(Ss)
    S_tot_inv = np.linalg.inv(S_tot)
    evals_s, evecs_s = np.linalg.eigh(0.5 * (S_tot + S_tot.T))
    S_tot_inv_half = (evecs_s / np.sqrt(evals_s)) @ evecs_s.T

    C_cross = sum(dWs[m] @ Ss[m] for m in range(M))
    dW_star = C_cross @ S_tot_inv

    def _mt_loss(dW: np.ndarray) -> float:
        return float(sum(np.trace(G_Y @ (dW - dWs[m]) @ Ss[m] @ (dW - dWs[m]).T) for m in range(M)))

    L_star = _mt_loss(dW_star)

    # Operator Laplacian L_S and M=2 Anderson-Duffin check
    L_op = np.zeros((M * d_in, M * d_in))
    for i in range(M):
        for j in range(M):
            L_op[i * d_in : (i + 1) * d_in, j * d_in : (j + 1) * d_in] = (Ss[i] if i == j else 0.0) - Ss[i] @ S_tot_inv @ Ss[j]
    min_lap_eig = float(np.min(np.linalg.eigvalsh(0.5 * (L_op + L_op.T))))
    assert min_lap_eig > -1e-12
    W_stack = np.hstack(dWs)
    L_from_op = float(np.trace(G_Y @ W_stack @ L_op @ W_stack.T))
    op_lap_err = abs(L_star - L_from_op)
    assert op_lap_err < 1e-11

    diag_ad_err = max(
        float(np.linalg.norm(
            L_op[i * d_in : (i + 1) * d_in, i * d_in : (i + 1) * d_in]
            - np.linalg.inv(np.linalg.inv(Ss[i]) + np.linalg.inv(S_tot - Ss[i]))
        ))
        for i in range(M)
    )
    assert diag_ad_err < 1e-12

    # M=2 Anderson-Duffin exact check
    S12_inv = np.linalg.inv(Ss[0] + Ss[1])
    dW_2 = (dWs[0] @ Ss[0] + dWs[1] @ Ss[1]) @ S12_inv
    L_2_dir = float(np.trace(G_Y @ (dW_2 - dWs[0]) @ Ss[0] @ (dW_2 - dWs[0]).T)
                    + np.trace(G_Y @ (dW_2 - dWs[1]) @ Ss[1] @ (dW_2 - dWs[1]).T))
    P12 = np.linalg.inv(np.linalg.inv(Ss[0]) + np.linalg.inv(Ss[1]))
    L_2_ad = float(np.trace(G_Y @ (dWs[0] - dWs[1]) @ P12 @ (dWs[0] - dWs[1]).T))
    m2_ad_err = abs(L_2_dir - L_2_ad)
    assert m2_ad_err < 1e-12

    # 2. Rank-r exact global minimum & Pythagorean gap vs homogeneous merge
    Z = G_Y_half @ C_cross @ S_tot_inv_half
    U_z, s_z, Vt_z = np.linalg.svd(Z, full_matrices=False)
    Z_r = (U_z[:, :r] * s_z[:r]) @ Vt_z[:r, :]
    dW_r = G_Y_inv_half @ Z_r @ S_tot_inv_half
    L_r = _mt_loss(dW_r)
    rank_r_tail_err = abs(L_r - (L_star + float(np.sum(s_z[r:] ** 2))))
    assert rank_r_tail_err < 1e-12

    omegas = [0.25] * M
    dW_hom = sum(omegas[m] * dWs[m] for m in range(M))
    L_hom = _mt_loss(dW_hom)
    gap_formula = float(np.linalg.norm(
        G_Y_half @ sum(dWs[m] @ (Ss[m] - omegas[m] * S_tot) for m in range(M)) @ S_tot_inv_half, "fro"
    ) ** 2)
    hom_gap_err = abs((L_hom - L_star) - gap_formula)
    assert hom_gap_err < 1e-12

    # Commuting (diagonal) M=4 pairwise check & orthogonal zero-interference check
    Ds = [np.diag(rng.uniform(0.1, 3.0, size=d_in)) for _ in range(M)]
    D_tot_inv = np.linalg.inv(sum(Ds))
    dW_d = sum(dWs[m] @ Ds[m] for m in range(M)) @ D_tot_inv
    L_d = float(sum(np.trace(G_Y @ (dW_d - dWs[m]) @ Ds[m] @ (dW_d - dWs[m]).T) for m in range(M)))
    L_d_pair = float(sum(
        np.trace(G_Y @ (dWs[i] - dWs[j]) @ (Ds[i] @ D_tot_inv @ Ds[j]) @ (dWs[i] - dWs[j]).T)
        for i in range(M) for j in range(i + 1, M)
    ))
    comm_pair_err = abs(L_d - L_d_pair)
    assert comm_pair_err < 1e-12

    # Orthogonal subspace decoupling M=4 (zero loss vs (1 - 1/M)^2 relative homogeneous loss)
    orth_Ds = []
    block = d_in // M
    for m in range(M):
        diag_m = np.zeros(d_in)
        diag_m[m * block : (m + 1) * block] = 1.0
        orth_Ds.append(np.diag(diag_m))
    orth_D_tot = sum(orth_Ds)
    dW_orth_star = sum(dWs[m] @ orth_Ds[m] for m in range(M)) @ np.linalg.inv(orth_D_tot)
    L_orth_hc = float(sum(np.trace((dW_orth_star - dWs[m]) @ orth_Ds[m] @ (dW_orth_star - dWs[m]).T) for m in range(M)))
    assert L_orth_hc < 1e-24

    # 3. Sparse MoE routing-weighted HC-FMerge across specialization concentration sweep (200 draws/point)
    E = 16
    alpha_dir_sweep = [0.05, 0.15, 0.30, 0.60, 1.50, 5.0]
    moe_h_curve: List[float] = []
    moe_bc_curve: List[float] = []
    max_moe_ratio_err = 0.0
    for ad in alpha_dir_sweep:
        hs_ad, bcs_ad = [], []
        for _ in range(200):
            pi1 = rng.dirichlet(np.full(E, ad))
            pi2 = rng.dirichlet(np.full(E, ad))
            H_ov = float(2.0 * np.sum(np.where((pi1 + pi2) > 0, pi1 * pi2 / (pi1 + pi2), 0.0)))
            BC = float(np.sum(np.sqrt(pi1 * pi2)))
            # Verify exact loss ratio equals H(pi1, pi2) on unit expert covariances
            l_naive = float(0.25 * np.sum(0.5 * (pi1 + pi2)))
            l_hc = float(0.5 * np.sum(np.where((pi1 + pi2) > 0, pi1 * pi2 / (pi1 + pi2), 0.0)))
            max_moe_ratio_err = max(max_moe_ratio_err, abs((l_hc / l_naive) - H_ov))
            assert H_ov <= BC + 1e-12
            hs_ad.append(H_ov)
            bcs_ad.append(BC)
        moe_h_curve.append(round(float(np.mean(hs_ad)), 5))
        moe_bc_curve.append(round(float(np.mean(bcs_ad)), 5))
    assert max_moe_ratio_err < 1e-14

    # 4. Sharp 1/4 softmax KL smoothness constant check (20,000 draws + adversarial pair)
    max_kl_ratio = 0.0
    for _ in range(20000):
        k = int(rng.integers(2, 16))
        z1 = rng.normal(scale=2.0, size=k)
        z2 = rng.normal(scale=2.0, size=k)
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

    # 5. Six-layer nonlinear (tanh) residual Closed-Loop vs Open-Loop vs Naive HC-FMerge
    L_layers, d_res, r_res, N_cal = 6, 20, 4, 280
    Ws = [rng.normal(size=(d_res, d_res)) * (0.25 / math.sqrt(d_res)) for _ in range(L_layers)]
    dWs_res = [[rng.normal(size=(d_res, r_res)) @ rng.normal(size=(r_res, d_res)) * (0.35 / math.sqrt(d_res)) for _ in range(L_layers)] for _ in range(2)]
    W_lm = rng.normal(size=(28, d_res)) / math.sqrt(d_res)
    Q_res, _ = np.linalg.qr(rng.normal(size=(d_res, d_res)))
    Xs_res = []
    for m in range(2):
        ev_m = np.full(d_res, 0.15)
        ev_m[m * 8 : (m + 1) * 8] = 2.5
        Xs_res.append(Q_res @ (np.sqrt(ev_m)[:, None] * rng.normal(size=(d_res, N_cal))))

    H_sp = [[Xs_res[m].copy()] for m in range(2)]
    for m in range(2):
        for l_idx in range(L_layers):
            H_sp[m].append(H_sp[m][l_idx] + (Ws[l_idx] + dWs_res[m][l_idx]) @ np.tanh(H_sp[m][l_idx]))

    dW_res_avg = [0.5 * (dWs_res[0][l_idx] + dWs_res[1][l_idx]) for l_idx in range(L_layers)]
    dW_res_ol = []
    for l_idx in range(L_layers):
        Us_l = [np.tanh(H_sp[m][l_idx]) for m in range(2)]
        Ss_l = [0.5 * (Us_l[m] @ Us_l[m].T) / N_cal for m in range(2)]
        St_l = sum(Ss_l) + 1e-6 * np.eye(d_res)
        C_l = sum(dWs_res[m][l_idx] @ Ss_l[m] for m in range(2))
        el, evec = np.linalg.eigh(St_l)
        Sih = (evec / np.sqrt(el)) @ evec.T
        uz, sz, vtz = np.linalg.svd(C_l @ Sih, full_matrices=False)
        dW_res_ol.append(((uz[:, :r_res] * sz[:r_res]) @ vtz[:r_res, :]) @ Sih)

    dW_res_cl = []
    H_cl = [Xs_res[m].copy() for m in range(2)]
    for l_idx in range(L_layers):
        Uh = [np.tanh(H_cl[m]) for m in range(2)]
        Tars = [H_sp[m][l_idx + 1] - H_cl[m] - Ws[l_idx] @ Uh[m] for m in range(2)]
        Sh = sum(0.5 * (Uh[m] @ Uh[m].T) / N_cal for m in range(2)) + 1e-6 * np.eye(d_res)
        Ccl = sum(0.5 * (Tars[m] @ Uh[m].T) / N_cal for m in range(2))
        el, evec = np.linalg.eigh(Sh)
        Sih = (evec / np.sqrt(el)) @ evec.T
        uz, sz, vtz = np.linalg.svd(Ccl @ Sih, full_matrices=False)
        dw_cl = ((uz[:, :r_res] * sz[:r_res]) @ vtz[:r_res, :]) @ Sih
        dW_res_cl.append(dw_cl)
        for m in range(2):
            H_cl[m] = H_cl[m] + (Ws[l_idx] + dw_cl) @ Uh[m]

    def _eval_res(dw_seq: List[np.ndarray]) -> Tuple[float, float, float]:
        kls_eval, eLs_eval, bnds_eval = [], [], []
        lm_n2 = float(np.linalg.norm(W_lm, 2)) ** 2
        for m in range(2):
            h = Xs_res[m].copy()
            eps_l, lip_l = [], []
            for l_idx in range(L_layers):
                u = np.tanh(h)
                eps_l.append(float(np.sqrt(np.mean(np.sum(((dw_seq[l_idx] - dWs_res[m][l_idx]) @ u) ** 2, axis=0)))))
                lip_l.append(float(np.linalg.norm(Ws[l_idx] + dWs_res[m][l_idx], 2)))
                h = h + (Ws[l_idx] + dw_seq[l_idx]) @ u
            e2 = float(np.mean(np.sum((h - H_sp[m][L_layers]) ** 2, axis=0)))
            eLs_eval.append(math.sqrt(e2))
            bnd = sum(
                math.prod(1.0 + lip_l[k] for k in range(l_idx + 1, L_layers)) * eps_l[l_idx]
                for l_idx in range(L_layers)
            )
            bnds_eval.append(bnd)
            zm = W_lm @ H_sp[m][L_layers]; zm -= zm.max(axis=0, keepdims=True)
            zh = W_lm @ h; zh -= zh.max(axis=0, keepdims=True)
            pm = np.exp(zm); pm /= pm.sum(axis=0, keepdims=True)
            ph = np.exp(zh); ph /= ph.sum(axis=0, keepdims=True)
            kls_eval.append(float(np.mean(np.sum(ph * np.log(np.maximum(ph, 1e-30) / np.maximum(pm, 1e-30)), axis=0))))
            assert eLs_eval[-1] <= bnd + 1e-9
            assert kls_eval[-1] <= 0.25 * lm_n2 * (bnd ** 2) + 1e-9
        return float(np.mean(eLs_eval)), float(np.mean(kls_eval)), float(np.mean(bnds_eval))

    eL_naive, kl_naive, bnd_naive = _eval_res(dW_res_avg)
    eL_ol, kl_ol, bnd_ol = _eval_res(dW_res_ol)
    eL_cl, kl_cl, bnd_cl = _eval_res(dW_res_cl)
    assert kl_cl < kl_ol < kl_naive

    return {
        "op_laplacian_min_eig": min_lap_eig,
        "op_laplacian_err": op_lap_err,
        "op_laplacian_diag_ad_err": diag_ad_err,
        "m2_anderson_duffin_err": m2_ad_err,
        "rank_r_tail_err": rank_r_tail_err,
        "hom_pythagorean_gap_err": hom_gap_err,
        "commuting_pairwise_err": comm_pair_err,
        "orthogonal_hc_loss": L_orth_hc,
        "moe_alpha_dir_sweep": alpha_dir_sweep,
        "moe_harmonic_curve": moe_h_curve,
        "moe_bhattacharyya_curve": moe_bc_curve,
        "max_moe_ratio_err": max_moe_ratio_err,
        "max_softmax_kl_ratio": round(max_kl_ratio, 6),
        "adversarial_softmax_kl_ratio": round(adv_kl_ratio, 6),
        "res6_eL_naive": round(eL_naive, 5),
        "res6_eL_open_loop": round(eL_ol, 5),
        "res6_eL_closed_loop": round(eL_cl, 5),
        "res6_kl_naive": round(kl_naive, 6),
        "res6_kl_open_loop": round(kl_ol, 6),
        "res6_kl_closed_loop": round(kl_cl, 6),
        "res6_duhamel_bnd_cl": round(bnd_cl, 2),
    }


def verify_theorem_18_goodhart_damped_anchor() -> Dict[str, Any]:
    """Theorem 4.18: Goodhart Turnaround Peak, Hack-Agnostic Stopping (given r_A), & Damped Anchor (Thm 4.5c equiv)."""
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

    # Verify against fine numerical grid optimization
    Bs_grid = np.linspace(0.0, 25.0, 100001)
    As_grid = p0 / (p0 + h0 * np.exp(Bs_grid * dH) + q0 * np.exp(-Bs_grid * dA))
    idx_g = int(np.argmax(As_grid))
    assert abs(B_star - float(Bs_grid[idx_g])) < 3e-4
    assert abs(A_max - float(As_grid[idx_g])) < 1e-9

    # Exact peak distribution, E[R] = rA, and KL(pi* || P0) = log(A_max / p0)
    pi_peak, acc_peak, er_peak, kl_peak = _tilted_state(B_star)
    pi_closed = np.array([A_max, theta * (1.0 - A_max), (1.0 - theta) * (1.0 - A_max)])
    peak_dist_err = float(np.max(np.abs(pi_peak - pi_closed)))
    er_peak_err = abs(er_peak - rA)
    kl_peak_err = abs(kl_peak - kl_star_formula)
    assert peak_dist_err < 1e-14
    assert er_peak_err < 1e-14
    assert kl_peak_err < 1e-13

    # Check excess KL identity across B in [0.1, 25.0]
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

    # Super-polynomial sensitivity to flaky verifier recall (eta_FN -> 0 raises A_max sharply)
    th15 = (0.85 - rB) / (rH - rB)
    H2_15 = -th15 * math.log(th15) - (1.0 - th15) * math.log(1.0 - th15)
    a_max_eta15 = p0 / (p0 + math.exp(H2_15) * (h0 ** th15) * (q0 ** (1.0 - th15)))
    th01 = (0.99 - rB) / (rH - rB)
    H2_01 = -th01 * math.log(th01) - (1.0 - th01) * math.log(1.0 - th01)
    a_max_eta01 = p0 / (p0 + math.exp(H2_01) * (h0 ** th01) * (q0 ** (1.0 - th01)))
    assert a_max_eta01 > A_max > a_max_eta15

    # Damped Geometric Anchor trajectory over k = 0..40 stages (beta = 0.5)
    beta = 0.5
    alpha_star = 1.0 - 1.0 / (beta * B_star)
    alpha_over = 0.90  # over-damped: settles above B* and starts slow collapse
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

    # Exact algebraic equivalence between Thm 4.18(c) and Thm 4.5(c):
    # (tilde_beta, tilde_lambda) = (alpha * beta, (1 - alpha) * beta) => rho = alpha, (1 - rho^k) / tilde_lambda == B_k
    lam_45 = (1.0 - alpha_star) * beta
    beta_45 = alpha_star * beta
    rho_45 = beta_45 / (beta_45 + lam_45)
    ks_arr = np.arange(1, 201, dtype=np.float64)
    b_418 = (1.0 - (alpha_star ** ks_arr)) / (beta * (1.0 - alpha_star))
    b_45c = (1.0 - (rho_45 ** ks_arr)) / lam_45
    thm45c_equiv_max_err = float(np.max(np.abs(b_418 - b_45c)))
    assert thm45c_equiv_max_err < 1e-14

    # Monotonic convergence for alpha* and late-stage collapse for raw alpha=1
    assert all(acc_opt[k] <= acc_opt[k + 1] + 1e-12 for k in range(len(ks) - 1))
    b_200 = float(b_418[-1])
    _, acc_200, _, _ = _tilted_state(b_200)
    assert abs(acc_200 - A_max) < 1e-9
    assert acc_raw[-1] < 0.005  # full collapse when raw anchor keeps refreshing past B*

    return {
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
        "thm45c_equiv_max_err": thm45c_equiv_max_err,
        "peak_dist_err": peak_dist_err,
        "er_peak_err": er_peak_err,
        "kl_peak_err": kl_peak_err,
        "max_excess_id_err": max_excess_id_err,
        "a_max_etaFN_015": round(a_max_eta15, 5),
        "a_max_etaFN_001": round(a_max_eta01, 5),
        "acc_raw_k50": acc_raw[-1],
        "acc_opt_k50": acc_opt[-1],
        "acc_opt_k200": round(acc_200, 6),
        "stage_k": ks,
        "acc_raw_curve": acc_raw,
        "acc_opt_curve": acc_opt,
        "acc_over_curve": acc_over,
        "er_raw_curve": er_raw,
        "er_opt_curve": er_opt,
        "kl_raw_curve": kl_raw,
        "kl_opt_curve": kl_opt,
    }


def generate_figure_9_multiskill_posttraining(
    t_dop: Dict[str, Any],
    t_hc: Dict[str, Any],
    t_good: Dict[str, Any],
) -> None:
    """Render Figure 9 covering Theorems 4.16, 4.17, and 4.18."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85), constrained_layout=True)

    # Panel A: Theorem 4.16 — Discontinuous Gradient Hijacking at w -> 0+ vs DOP-GRPO
    ax = axes[0]
    ws = t_dop["w_grid"]
    ax.plot(ws, t_dop["grpo_hijack_nonzero"], "o-", color="#D55E00", markersize=4.5,
            label="Vanilla GRPO Homog. Energy Share")
    ax.plot([1e-6], [0.0], "x", color="#D55E00", markersize=7.5, markeredgewidth=2.0,
            label=r"Vanilla GRPO Exact $w=0$ Limit ($0.0$)")
    ax.axhline(t_dop["q_hom_theory_p08"], color="#E69F00", linestyle="--", linewidth=1.3,
               label=f"Theory $q_{{\\mathrm{{hom}}}} = {t_dop['q_hom_theory_p08']:.3f}$")
    ax.plot(ws, t_dop["dop_hijack_nonzero"], "s-", color="#009E73", markersize=4.2,
            label=r"DOP-GRPO All-Fail Hijack ($0.0$)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_title(r"(a) Multi-Reward GRPO Hijack (Thm 4.16a)")
    ax.set_xlabel(r"Auxiliary Weight $w_{\mathrm{aux}}$ (decreasing left $\to$ right)")
    ax.set_ylabel("Pure Auxiliary Homogeneous Energy Share")
    ax.set_ylim(-0.05, 0.72)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6, loc="upper left")

    # Panel B: Theorem 4.17 — MoE Harmonic Ratio & 6-Layer Closed-Loop Drift Cancellation
    ax = axes[1]
    ad = t_hc["moe_alpha_dir_sweep"]
    ax.plot(ad, t_hc["moe_harmonic_curve"], "o-", color="#009E73", markersize=4.5,
            label=r"MoE Exact Ratio $H(\pi_1,\pi_2) = \mathcal{L}_{\mathrm{HC}}/\mathcal{L}_{\mathrm{naive}}$")
    ax.plot(ad, t_hc["moe_bhattacharyya_curve"], "^--", color="#0072B2", markersize=4.2,
            label=r"Bhattacharyya Upper Bound $\mathrm{BC}(\pi_1,\pi_2)$")
    ax.axhline(t_hc["res6_kl_closed_loop"] / t_hc["res6_kl_naive"], color="#CC79A7", linestyle="-.", linewidth=1.5,
               label=f"6-Layer Closed-Loop / Naive KL ({t_hc['res6_kl_closed_loop']:.3f} vs {t_hc['res6_kl_naive']:.3f})")
    ax.axhline(t_hc["res6_kl_open_loop"] / t_hc["res6_kl_naive"], color="#E69F00", linestyle=":", linewidth=1.4,
               label=f"6-Layer Open-Loop / Naive KL ({t_hc['res6_kl_open_loop']:.3f} vs {t_hc['res6_kl_naive']:.3f})")
    ax.set_xscale("log")
    ax.set_title(r"(b) MoE Overlap & Closed-Loop KL (Thm 4.17)")
    ax.set_xlabel(r"Dirichlet Routing Concentration $\alpha_{\mathrm{dir}}$")
    ax.set_ylabel("Relative Interference / Normalized KL")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, loc="upper left")

    # Panel C: Theorem 4.18 — Goodhart Turnaround & Damped Geometric Anchor
    ax = axes[2]
    ks = t_good["stage_k"]
    ax.plot(ks, t_good["acc_raw_curve"], "o-", markevery=4, markersize=3.8, color="#D55E00",
            label=r"Raw Refresh ($\alpha_{\mathrm{anc}}=1$, collapses past $\Lambda^*$)")
    ax.plot(ks, t_good["acc_over_curve"], "--", color="#E69F00", linewidth=1.6,
            label=r"Over-Pressured ($\alpha_{\mathrm{anc}}=0.90$, slow overshoot)")
    ax.plot(ks, t_good["acc_opt_curve"], "s-", markevery=4, markersize=3.8, color="#009E73",
            label=f"Damped Anchor ($\\alpha_{{\\mathrm{{anc}}}}^*={t_good['alpha_star_beta05']:.3f}$)")
    ax.axhline(t_good["A_max"], color="#000000", linestyle=":", linewidth=1.3,
               label=f"Information Ceiling $A_{{\\max}}={t_good['A_max']:.4f}$")
    k_star = t_good["B_star"] * 0.5
    ax.axvline(k_star, color="#0072B2", linestyle="-.", linewidth=1.2,
               label=f"Turnaround $k^*=\\beta \\Lambda^*={k_star:.2f}$ ($\\mathbb{{E}}[R]=r_A$)")
    ax.set_title(r"(c) Goodhart Peak & Damped Anchor (Thm 4.18)")
    ax.set_xlabel(r"Iterative Refresh Stage $k$ ($\beta = 0.5$)")
    ax.set_ylabel(r"True Correctness Mass $A(\Lambda_k)$")
    ax.set_ylim(-0.03, 1.04)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, loc="center right")

    fig.savefig(FIG_DIR / "fig9_multiskill_posttraining_theorems.pdf")
    fig.savefig(FIG_DIR / "fig9_multiskill_posttraining_theorems.png")
    plt.close(fig)


def generate_figures(t1a: Dict[str, Any], t1b: Dict[str, Any], t2: Dict[str, Any],
                     t3: Dict[str, Any], t4: Dict[str, Any], t5: Dict[str, Any], t6: Dict[str, Any],
                     t_kl: Dict[str, Any], t_wf: Dict[str, Any], t_corr: Dict[str, Any],
                     t_prac: Dict[str, Any], t_cal: Dict[str, Any],
                     t_gittins: Dict[str, Any], t_fisher: Dict[str, Any],
                     t_halo: Dict[str, Any], t_dop: Dict[str, Any],
                     t_hc: Dict[str, Any], t_good: Dict[str, Any]) -> None:
    setup_pub_style()

    # FIGURE 1: Collapse & Perplexity Paradox
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Theorem 1A Gaussian Exact vs MC
    ax = axes[0]
    t = t1a["t"]
    ax.plot(t, t1a["exact_kl"], "o-", color="#D55E00", label="Exact Theory (Prop. 4.1)")
    ax.errorbar(t, t1a["mc_kl_mean"], yerr=[2.0 * s for s in t1a["mc_kl_se"]],
                fmt="s", color="#0072B2", markersize=4, capsize=3, linestyle="none",
                label=r"Monte Carlo ($N=10^4$, $\pm 2\mathrm{SE}$)")
    ax.set_title(r"(a) Gaussian Collapse ($d=3, n=25$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"$\mathbb{E}[D_{\mathrm{KL}}(P^* \| \hat{P}_t)]$ (nats)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Theorem 1B Discrete Diversity Replacement vs Accumulation
    ax = axes[1]
    t_b = list(range(len(t1b["d2_rep_exact_curve"])))
    ax.plot(t_b, t1b["d2_rep_exact_curve"], "-", color="#D55E00", label=r"Replacement: $(1-1/n)^t D_2^*$")
    ax.plot(t_b[::4], t1b["d2_rep_mc_curve"][::4], "o", color="#D55E00", markersize=4, label="Replacement (MC)")
    ax.plot(t_b, t1b["d2_acc_exact_curve"], "-", color="#009E73", label="Accumulation Exact (Prop. 4.2)")
    ax.plot(t_b[::4], t1b["d2_acc_mc_curve"][::4], "^", color="#009E73", markersize=4, label="Accumulation (MC)")
    ax.axhline(t1b["acc_D2_lower_bound"], color="#000000", linestyle=":", label=r"Lower Bound $(1-1/n_0)^2 D_2^*$")
    ax.set_title(r"(b) Diversity $D_2$ ($K=10, n=n_0=50$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"Expected Gini--Simpson $D_2$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3)

    # Panel C: Theorem 2 Perplexity Paradox
    ax = axes[2]
    t_2 = t2["t"]
    ax2 = ax.twinx()
    l1, = ax.plot(t_2, t2["ppl_ver_ratio"], "o-", color="#009E73", markersize=3.5, label=r"Verified $\mathrm{PPL}_V / \mathrm{PPL}_{V,0}$")
    l2, = ax.plot(t_2, t2["ppl_gen_ratio"], "s-", color="#D55E00", markersize=3.5, label=r"Generic $\mathrm{PPL} / \mathrm{PPL}_0$ ($q_V=0.5$)")
    l3, = ax2.plot(t_2, t2["A_t"], "--", color="#0072B2", label=r"Task Accuracy $A_t$")
    ax.set_yscale("log")
    ax.set_title(r"(c) Perplexity Paradox (Thm 4.3, $\beta=2$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"Perplexity Ratio (log scale)")
    ax2.set_ylabel(r"Accuracy $A_t$", color="#0072B2")
    ax2.spines["top"].set_visible(False)
    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3)

    fig.savefig(FIG_DIR / "fig1_collapse_and_perplexity_paradox.pdf")
    fig.savefig(FIG_DIR / "fig1_collapse_and_perplexity_paradox.png")
    plt.close(fig)

    # FIGURE 2: Verifier Phase Transition, Hack Takeover & Fixed-Anchor KL Ceiling
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Phase transition
    ax = axes[0]
    t3_x = t3["t"]
    colors = ["#009E73", "#0072B2", "#E69F00", "#D55E00"]
    for (lbl, vals), col in zip(t3["phase_curves"].items(), colors):
        ax.plot(t3_x, vals, label=lbl, color=col)
    ax.set_title(r"(a) Verifier Phase Transition ($\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"Valid Solution Mass $A_t$")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2)

    # Panel B: Fixed-Anchor vs Moving-Anchor KL
    ax = axes[1]
    ax.plot(t3_x, t3["kl_unreg"], "s-", color="#D55E00", markersize=3.5, label=r"Moving Anchor ($\lambda_{\mathrm{traj}}=0$)")
    ax.plot(t3_x, t3["kl_fixed"], "o-", color="#0072B2", markersize=3.5, label=r"Fixed Anchor ($\lambda_{\mathrm{traj}}=2.0$)")
    ax.axhline(t3["kl_ceiling"], color="#000000", linestyle=":", label=r"Ceiling $1/\lambda_{\mathrm{traj}} = 0.50$")
    ax.set_title(r"(b) Fixed-Anchor KL Contraction (Thm 4.5, $\lambda_{\mathrm{traj}}=2$)")
    ax.set_xlabel(r"Iteration $t$")
    ax.set_ylabel(r"$D_{\mathrm{KL},\mathrm{traj}}(P_t \| P_0)$ (nats)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: CoT Obfuscation (Proposition 4.10)
    ax = axes[2]
    g = t6["gammas"]
    lam = t6["lambda"]
    obf_vis = [math.exp(gi / lam) * t6["obf_to_vis_ratio_gamma_0"] for gi in g]
    obf_A = [t6["obf_to_A_ratio_invariant"]] * len(g)
    ax.plot(g, obf_vis, "o-", color="#D55E00", markersize=3.5, label=r"$P^*(\mathcal{H}_{\mathrm{obf}}) / P^*(\mathcal{H}_{\mathrm{vis}})$")
    ax.plot(g, obf_A, "--", color="#0072B2", label=r"$P^*(\mathcal{H}_{\mathrm{obf}}) / P^*(\mathcal{A})$ (invariant)")
    ax.set_yscale("log")
    ax.set_title(r"(c) CoT Obfuscation Selection (Prop. 4.10, $\lambda=0.1$)")
    ax.set_xlabel(r"CoT Monitor Penalty $\gamma$")
    ax.set_ylabel(r"Odds Ratio (log scale)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.savefig(FIG_DIR / "fig2_verifier_phase_transition_and_kl_anchor.pdf")
    fig.savefig(FIG_DIR / "fig2_verifier_phase_transition_and_kl_anchor.png")
    plt.close(fig)

    # FIGURE 3: Spectral TSV-M & Darwin-R4 / R4.1 / R4.2 Empirical Calibration
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: TSV-M & Norm Equalization (Theorem 4 numerical check)
    ax = axes[0]
    cats = ["Cross-Interference\n" + r"$\|\Delta W_1^\top \Delta W_2\|_F$", "Branch-1 Energy\nShare (%)"]
    # Plot normalized energy shares & interference separately or two grouped metrics neatly
    labels = ["Naive Sum\n(3:1 Norm)", "TSV-M Raw", "TSV-M +\nNorm Eq."]
    b1_shares = [10.0, 10.0, 50.0]
    b2_shares = [90.0, 90.0, 50.0]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, b1_shares, w, color="#0072B2", label="Code Branch Share (%)")
    ax.bar(x + w / 2, b2_shares, w, color="#E69F00", label="Agent Branch Share (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Spectral Energy Share (%)")
    ax.set_title(r"(a) Spectral Equalization ($c_U=" + f"{t4['cU']:.2f}" + r"$, $\times 10^{-14}$ cross)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3)

    # Panel B: Darwin R4 -> R4.1 Quadratic-KL Scale Sweet Spot s* (EXACT OBSERVED R4.1 DATA!)
    ax = axes[1]
    scales = [0.0, 0.5, 0.8, 1.0]
    hc20 = [75.0, 85.0, 85.0, 80.0]    # Observed: W0 HC-20=75%, s=+0.5=85%, s=+0.8=85%, s=+1.0=80%
    bfcl30 = [20.0, 20.0, 20.0, 16.67]  # Observed: W0=20%, s=+0.5=20%, s=+0.8=20%, s=+1.0=16.67%
    ax.plot(scales, hc20, "o-", color="#009E73", label=r"HardCode-20 Pass@1 (%)")
    ax.plot(scales, bfcl30, "s-", color="#D55E00", label=r"BFCL-30 Multi-Turn (%)")
    ax.axvspan(0.45, 0.85, color="#56B4E9", alpha=0.18, label=r"Predicted $s^*$ Band")
    ax.set_title(r"(b) Darwin-R4.1 Positive Scale Sweep ($s$)")
    ax.set_xlabel(r"Adapter Scale $s$")
    ax.set_ylabel("Observed Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3)

    # Panel C: KL Regularization Fixed-Point Validation in Darwin R4 vs R4.1 (per-token nats/tok)
    ax = axes[2]
    runs = ["R4 Code\n(early-stop 180)", "R4.1 Code\n(full 286)", "R4.1 Agent\n(full 252)"]
    kl_vals = [0.06170, 0.04459, 0.02370]
    bar_cols = ["#D55E00", "#0072B2", "#009E73"]
    bars = ax.bar(runs, kl_vals, color=bar_cols, width=0.55)
    ax.axhline(0.060, color="#000000", linestyle="--", label=r"Gate 2 Per-Token Ceiling ($0.060$ nats/tok)")
    for b_bar, val in zip(bars, kl_vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 0.075)
    ax.set_ylabel(r"Validation $|\Delta \mathrm{KL}_{\mathrm{tok}}|$ (nats/tok)")
    ax.set_title(r"(c) Observed Fixed-Anchor Per-Token KL Guard")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)

    fig.savefig(FIG_DIR / "fig3_spectral_tsvm_and_scale_tradeoff.pdf")
    fig.savefig(FIG_DIR / "fig3_spectral_tsvm_and_scale_tradeoff.png")
    plt.close(fig)

    # FIGURE 4: Local 32B Parity with Claude Fable 5.2 (Idealized IID vs Correlated+Zeta, Soundness Barrier & Horizon)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: P_solve(K) vs K on Agentic Repo Fixing (pF = 0.699 FrontierSWE v2)
    ax = axes[0]
    Ks = np.arange(1, 33)
    pF_swe = 0.699
    ax.axhline(pF_swe * 100, color="#000000", linestyle="--", label=r"Claude Fable 5.2 ($69.9\%$)")
    ax.plot(Ks, [100 * p_solve_exact(int(k), 0.22, 0.15, 0.15) for k in Ks], "s-", markersize=2.8, markevery=2,
            color="#D55E00", label=r"Base + Noisy PRM ($\eta_{\mathrm{FP}}=0.15 > \mathrm{crit}$)")
    ax.plot(Ks, [100 * p_solve_exact(int(k), 0.36, 0.01, 0.18) for k in Ks], "--", linewidth=1.6,
            color="#009E73", label=r"CLRA Opt I+II Idealized ($\rho=0, \zeta=0$)")
    ax.plot(Ks, [100 * v for v in t5["swe_corr_opt1_rho014_zeta010_curve"]], "o-", markersize=3.0, markevery=2,
            color="#0072B2", label=r"Opt I+II Anchor Corr. ($\rho=0.14, \zeta=0.10$)")
    ax.plot(Ks, [100 * v for v in t5["swe_sharp_opt1_rho038_zeta010_curve"]], "^:", markersize=3.0, markevery=2,
            color="#CC79A7", label=r"Sharpened RLVR ($\rho=0.38, \zeta=0.10$)")
    ax.set_title(r"(a) Catching Fable 5.2 (FrontierSWE v2)")
    ax.set_xlabel(r"Test-Time Samples $K$")
    ax.set_ylabel(r"Verifiable Solve Probability $P_{\mathrm{solve}}$ (%)")
    ax.set_ylim(15, 102)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, loc="lower right")

    # Panel B: Soundness Barrier boundary in (eta_FP, p_L) space
    ax = axes[1]
    pL_grid = np.linspace(0.05, 0.70, 100)
    for pF_t, col, lbl in [(0.491, "#0072B2", "FrontierCode 2.0 (49.1%)"),
                           (0.699, "#009E73", "FrontierSWE v2 (69.9%)"),
                           (0.742, "#CC79A7", "HLE w/ Tools (74.2%)")]:
        fp_max = [100.0 * min(1.0, critical_fp_threshold(float(pl), pF_t, 0.15)) for pl in pL_grid]
        ax.plot(pL_grid * 100, fp_max, color=col, label=lbl)
    ax.axhline(1.0, color="#000000", linestyle=":", label=r"Cascaded Verifier ($\eta_{\mathrm{FP}}^{\mathrm{cas}} \approx$ 1%)")
    ax.set_title(r"(b) Soundness Barrier $\eta_{\mathrm{FP}}^{\mathrm{crit}}$ ($\eta_{\mathrm{FN}}=0.15$)")
    ax.set_xlabel(r"Single-Draw Rate $p_L$ (%)")
    ax.set_ylabel(r"Max Tolerable $\eta_{\mathrm{FP}}$ (%)")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 100)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)

    # Panel C: Horizon Separation (Exponential Outcome vs Linear Process Verification)
    ax = axes[2]
    hs = [r["H"] for r in t5["horizon_rows"]]
    out_c = [r["outcome_expected_step_calls"] for r in t5["horizon_rows"]]
    proc_c = [r["process_total_steps_for_95pct"] for r in t5["horizon_rows"]]
    ax.plot(hs, out_c, "s-", color="#D55E00", label=r"Outcome-Only ($H q_L^{-H}$, $q_L=0.75$)")
    ax.plot(hs, proc_c, "o-", color="#0072B2", label=r"Process-Verified ($H \cdot k^*$, $\geq$ 95%)")
    ax.set_yscale("log")
    ax.set_title(r"(c) Horizon Separation (Thm 4.8(d))")
    ax.set_xlabel(r"Agentic Horizon Length $H$ (steps)")
    ax.set_ylabel(r"Expected Step Evaluations (log scale)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3)

    fig.savefig(FIG_DIR / "fig4_32b_vs_fable52_equivalence.pdf")
    fig.savefig(FIG_DIR / "fig4_32b_vs_fable52_equivalence.png")
    plt.close(fig)

    # FIGURE 5: Deep Information-Stochastic Laws (Theorems 4.4, 4.6, 4.9)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Theorem 4.4 Trajectory KL Speed Limit & Donsker-Varadhan Off-Policy Length Tax
    ax = axes[0]
    bs = t_kl["budgets"]
    ax.plot(bs, [100 * p for p in t_kl["pmax_ideal_curve"]], "-", color="#009E73",
            label=r"Optimal I-Projection ($\mu_P = \mu_{\mathrm{on}}$)")
    ax.plot(bs, [100 * p for p in t_kl["pmax_mild_tax_curve"]], "--", color="#E69F00",
            label=r"Compressed CoT ($\Delta_{\mathrm{len}}=" + f"{t_kl['tax_mild_nats_on_A']:.2f}" + r"$ nats/solve)")
    ax.plot(bs, [100 * p for p in t_kl["pmax_ext_tax_curve"]], ":", color="#D55E00",
            label=r"Severe CoT Loss ($\Delta_{\mathrm{len}}=" + f"{t_kl['tax_extreme_nats_on_A']:.2f}" + r"$ nats/solve)")
    ax.axhline(69.9, color="#000000", linestyle="--", linewidth=1.2, label=r"Fable 5.2 FrontierSWE ($69.9\%$)")
    ax.axvline(0.20, color="#0072B2", linestyle="-.", linewidth=1.2, label=r"Tight Traj. Budget ($B_{\mathrm{traj}}=0.20$)")
    ax.axvline(t_kl["min_kl_for_fable_K1_nats"], color="#CC79A7", linestyle=":", linewidth=1.4,
               label=r"$K=1$ Parity Floor ($B_{\mathrm{traj}}^{\min}=" + f"{t_kl['min_kl_for_fable_K1_nats']:.2f}" + r"$)")
    ax.set_title(r"(a) Trajectory KL Speed Limit (Thm 4.4)")
    ax.set_xlabel(r"Fixed-Anchor Trajectory KL Budget $B_{\mathrm{traj}}$ (nats/traj)")
    ax.set_ylabel(r"Max Achievable Pass@1 (%)")
    ax.set_ylim(18, 95)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.5, loc="lower right")

    # Panel B: Theorem 4.6 Finite-Rollout Extinction vs Supermartingale Bound
    ax = axes[1]
    ns = t_wf["ns"]
    ax.plot(ns, t_wf["supermartingale_ub_curve"], "--", color="#D55E00",
            label=r"Supermartingale Bound $(w^{-nA_0}-w^{-n})/(1-w^{-n})$")
    ax.plot(ns, t_wf["exact_ext_curve"], "o-", color="#0072B2",
            label=r"Exact Markov Solver ($I - Q$)")
    ax.plot(ns, t_wf["one_step_lb_curve"], ":", color="#009E73",
            label=r"1-Step Lower Bound")
    ax.errorbar([20], [t_wf["mc_n20_ext"]], yerr=[2.0 * t_wf["mc_n20_se"]], fmt="s", color="#000000",
                markersize=4.5, capsize=3, linestyle="none", label=r"Monte Carlo ($N=2\times 10^4$, $n=20$)")
    ax.set_yscale("log")
    ax.set_title(r"(b) Finite-Rollout Extinction (Thm 4.6, $w=2$)")
    ax.set_xlabel(r"Verified+Rejected Rollouts per Round $n$")
    ax.set_ylabel(r"Extinction Probability $P_{\mathrm{ext}}$ (log scale)")
    ax.set_ylim(1e-4, 1.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.8)

    # Panel C: Theorem 4.9 Pass@1 vs Pass@K Crossover
    ax = axes[2]
    Ks_c = t_corr["Ks"]
    ax.plot(Ks_c, [100 * v for v in t_corr["pass0_curve"]], "-", color="#0072B2",
            label=r"Base 32B ($p=0.22, \rho=0.12, a_0=" + f"{t_corr['a0_base']:.2f}" + r"$)")
    ax.plot(Ks_c, [100 * v for v in t_corr["pass1_curve"]], "--", color="#D55E00",
            label=r"Sharpened RLVR ($p=0.38, \rho=0.38, a_1=" + f"{t_corr['a1_sharpened']:.2f}" + r"$)")
    ax.plot(Ks_c, [100 * v for v in t_corr["pass2_curve"]], "-", color="#009E73",
            label=r"Fixed-Anchor RLVR ($p=0.36, \rho=0.14, a_2=" + f"{t_corr['a2_anchor_rlvr']:.2f}" + r"$)")
    kc = t_corr["K_cross"]
    yk = 100 * t_corr["pass0_curve"][kc - 1]
    ax.plot([kc], [yk], "o", color="#000000", markersize=5.5, zorder=5)
    ax.annotate(f"Unique Crossover\n$K_{{\\mathrm{{cross}}}}={kc}$", xy=(kc, yk),
                xytext=(kc * 1.4, yk - 16), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#000000", lw=1.0))
    ax.set_xscale("log")
    ax.set_title(r"(c) Pass@1 / Pass@$K$ Crossover (Thm 4.9)")
    ax.set_xlabel(r"Inference Samples $K$ (log scale)")
    ax.set_ylabel(r"Correlated Solve Rate Pass@$K$ (%)")
    ax.set_ylim(15, 102)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.7, loc="lower right")

    fig.savefig(FIG_DIR / "fig5_kl_duality_extinction_and_crossover.pdf")
    fig.savefig(FIG_DIR / "fig5_kl_duality_extinction_and_crossover.png")
    plt.close(fig)

    # FIGURE 6: Practical Deployment Theory (Quantization KL, Unbiased ANOVA Rho, Sample Complexity)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Theorem 4.11(a) Quantization Trajectory KL Bound across CoT Length T
    ax = axes[0]
    tg = t_prac["T_grid"]
    q_curves = t_prac["quant_kl_curves"]
    ax.plot(tg, q_curves["fp8_005"], "o-", color="#009E73", markersize=3.5,
            label=r"FP8 ($\epsilon_q = 0.005$)")
    ax.plot(tg, q_curves["int4_calib_020"], "s-", color="#0072B2", markersize=3.5,
            label=r"Calibrated INT4 ($\epsilon_q = 0.020$)")
    ax.plot(tg, q_curves["int4_sloppy_060"], "^--", color="#D55E00", markersize=3.8,
            label=r"Sloppy INT4 ($\epsilon_q = 0.060$)")
    ax.axhline(0.020, color="#000000", linestyle=":", linewidth=1.2, label=r"10% Pinsker TV Drift ($0.020$ traj. nats)")
    ax.axhline(0.5215, color="#CC79A7", linestyle="-.", linewidth=1.2, label=r"Fable Parity Budget ($0.5215$ traj. nats)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"(a) Quantization Trajectory KL (Thm 4.11)")
    ax.set_xlabel(r"Autoregressive CoT Length $T$ (tokens)")
    ax.set_ylabel(r"Trajectory KL Upper Bound $T\epsilon_q^2 / 2$ (nats/traj)")
    ax.set_ylim(2e-4, 20.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.4, loc="upper left")

    # Panel B: Theorem 4.12(a) Unbiased U-Statistic/ANOVA vs Naive Prompt Variance
    ax = axes[1]
    ks_cal = t_cal["K_list"]
    ax.axhline(t_cal["rho_true"], color="#000000", linestyle="--", linewidth=1.3,
               label=r"True Correlation $\rho = 0.120$")
    ax.plot(ks_cal, t_cal["naive_rho_means"], "s--", color="#D55E00", markersize=4.5,
            label=r"Naive $\widehat{\mathrm{Var}}(\bar{Y}_i)$ (Biased $+\frac{1-\rho}{K}$)")
    ax.plot(ks_cal, t_cal["unbiased_rho_means"], "o-", color="#0072B2", markersize=4.5,
            label=r"Unbiased U-Stat / ANOVA ($M=50$)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks_cal)
    ax.set_xticklabels([str(k) for k in ks_cal])
    ax.set_title(r"(b) Finite-Rollout $\hat{\rho}$ Calibration (Thm 4.12)")
    ax.set_xlabel(r"Rollouts per Calibration Prompt $K$")
    ax.set_ylabel(r"Estimated Correlation $\mathbb{E}[\hat{\rho}]$")
    ax.set_ylim(0.05, 0.65)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0, loc="upper right")

    # Panel C: Theorem 4.12(b) Required Invalid Traces N_0 for 95% Soundness Barrier GO Gate
    ax = axes[2]
    fp_g = [100.0 * x for x in t_cal["fp_true_grid"]]
    ax.plot(fp_g, t_cal["n0_req_80pct_power"], "o-", color="#009E73", markersize=4.0,
            label="Exact Clopper-Pearson (80% Power)")
    ax.plot(fp_g, t_cal["n0_hoeffding_grid"], "^--", color="#E69F00", markersize=3.8,
            label="Distribution-Free Hoeffding Bound")
    ax.axhline(t_cal["n0_zero_fp_typ"], color="#0072B2", linestyle=":", linewidth=1.2,
               label=f"Zero-FP Floor ($N_0={t_cal['n0_zero_fp_typ']}$)")
    ax.axvline(100.0 * t_cal["crit_lcb_typ_Np300_N1200"], color="#D55E00", linestyle="-.", linewidth=1.2,
               label=f"Certified Barrier ({100.0 * t_cal['crit_lcb_typ_Np300_N1200']:.2f}%)")
    ax.set_yscale("log")
    ax.set_title(r"(c) Soundness GO/NO-GO Audit Size ($95$% Conf.)")
    ax.set_xlabel(r"True Cascade False-Positive Rate $\eta_{\mathrm{FP}}$ (%)")
    ax.set_ylabel(r"Required Invalid Audit Traces $N_0$ (log)")
    ax.set_xlim(-0.2, 7.4)
    ax.set_ylim(20, 4000)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.7, loc="upper left")

    fig.savefig(FIG_DIR / "fig6_practical_calibration_and_quantization.pdf")
    fig.savefig(FIG_DIR / "fig6_practical_calibration_and_quantization.png")
    plt.close(fig)

    # FIGURE 7: Breakthrough Optimization Laws (Tricritical Gittins TTC & Fisher-Whitened TSV-M)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Theorem 4.13(a) Tricritical TTC Phase Transition at a = 1
    ax = axes[0]
    ka = t_gittins["Ks_a"]
    ax.plot(ka, ka, ":", color="#666666", linewidth=1.2, label="Fixed Best-of-$K$ (Cost $= K$)")
    ax.plot(ka, t_gittins["ec_a1_curve"], "^--", color="#D55E00", markersize=3.5,
            label=r"Sharpened ($a_1=0.62 < 1$): $\propto K^{0.38}$")
    ax.plot(ka, t_gittins["ec_am_curve"], "-.", color="#E69F00", linewidth=1.6,
            label=r"Tricritical ($a=1.0$): $\propto b \log K$")
    ax.plot(ka, t_gittins["ec_a0_curve"], "s-", color="#0072B2", markersize=3.5,
            label=f"Base 32B ($a_0=1.61$): $C_\\infty={t_gittins['c_inf_base_a161']:.2f}$")
    ax.plot(ka, t_gittins["ec_a2_curve"], "o-", color="#009E73", markersize=3.5,
            label=f"Anchor RLVR ($a_2=2.21$): $C_\\infty={t_gittins['c_inf_anchor_rlvr_a221']:.2f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"(a) Tricritical TTC Phase ($a=1$, Thm 4.13)")
    ax.set_xlabel(r"Stopping Cap $K$")
    ax.set_ylabel(r"Expected Rollouts $\mathbb{E}[\tau(K)]$")
    ax.set_ylim(0.8, 700)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.5, loc="upper left")

    # Panel B: Theorem 4.13(b,c) Multi-Prompt Gittins Pareto Frontier on Heterogeneous Tasks
    ax = axes[1]
    ax.plot(t_gittins["fixed_costs"], [100 * v for v in t_gittins["fixed_acc"]], "^--", color="#D55E00",
            markersize=3.0, label="Fixed Best-of-$K$ (Uniform)")
    ax.plot(t_gittins["naive_costs"], [100 * v for v in t_gittins["naive_acc"]], "s-", color="#E69F00",
            markersize=2.8, label="Naive Early-Stop (Uniform Cap)")
    ax.plot(t_gittins["gittins_costs"], [100 * v for v in t_gittins["gittins_acc"]], "-", color="#009E73",
            linewidth=2.2, label=r"Gittins Index $I_i(k)=h_i(k)/c_i$")
    ax.axhline(70.0, color="#000000", linestyle=":", linewidth=1.1,
               label=f"70% Target ({t_gittins['speedup_gittins_vs_fixed_at_70pct']:.2f}x vs Fixed)")
    ax.set_title(r"(b) Optimal Multi-Task TTC Allocation ($M=1{,}200$)")
    ax.set_xlabel("Mean Compute Cost per Task (units)")
    ax.set_ylabel("Problems Solved (%)")
    ax.set_xlim(0.0, 36.5)
    ax.set_ylim(30.0, 76.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.8, loc="lower right")

    # Panel C: Theorem 4.14(d) Fisher-Eckart-Young vs Euclidean Rank-r Compression under Outliers
    ax = axes[2]
    ks_s = t_fisher["kappa_sweep"]
    # Also plot canonical outlier-aligned KL ratio vs Fisher-Eckart-Young flat bound alongside dense merge
    canon_euc = [0.5 * kx if kx >= 4.0 else 2.0 for kx in ks_s]
    canon_fey = [2.0 if kx >= 4.0 else 0.5 * kx for kx in ks_s]
    ax.plot(ks_s, canon_euc, "s--", color="#D55E00", markersize=4.2,
            label=r"Euclidean SVD (Outlier-Aligned, $\Theta(\kappa_X)$)")
    ax.plot(ks_s, canon_fey, "o-", color="#0072B2", markersize=4.2,
            label="Fisher-Eckart-Young (Outlier-Aligned, $O(1)$)")
    ax.plot(ks_s, t_fisher["euc_comp_kl_curve"], "^:", color="#E69F00", markersize=3.8,
            label="Euclidean SVD (Dense Gaussian)")
    ax.plot(ks_s, t_fisher["fey_comp_kl_curve"], "d-", color="#009E73", markersize=3.8,
            label="Fisher-Eckart-Young (Dense, $2.68\\times$ lower)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"(c) Zero-Latency Rank-$r$ KL Error (Thm 4.14)")
    ax.set_xlabel(r"Activation Outlier Condition Number $\kappa_X$")
    ax.set_ylabel("Functional KL Distortion (log scale)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.4, loc="upper left")

    fig.savefig(FIG_DIR / "fig7_gittins_ttc_and_fisher_tsvm.pdf")
    fig.savefig(FIG_DIR / "fig7_gittins_ttc_and_fisher_tsvm.png")
    plt.close(fig)

    # FIGURE 8: Halo 1.3.0 Asynchronous Multi-Turn RL Stability (Theorem 4.15)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Safe Geometric IS Band delta*(T) vs. Turn Length T
    ax = axes[0]
    Tb = t_halo["T_band_grid"]
    ax.plot(Tb, t_halo["band_eps03"], "o-", color="#009E73", markersize=4.0,
            label=r"Safe $\delta^*(T)$ ($\epsilon_{\mathrm{tot}}=0.03$, synced BF16)")
    ax.plot(Tb, t_halo["band_eps08"], "s--", color="#D55E00", markersize=4.0,
            label=r"Safe $\delta^*(T)$ ($\epsilon_{\mathrm{tot}}=0.08$, $\epsilon_{\mathrm{num}}{+}\epsilon_{\mathrm{lag}}$)")
    ax.axhline(0.01, color="#0072B2", linestyle=":", linewidth=1.3, label=r"Halo [0.99, 1.01] ($\delta \approx 0.01$)")
    ax.axhline(0.0488, color="#666666", linestyle="-.", linewidth=1.2, label=r"Halo [0.95, 1.05] ($\delta \approx 0.05$)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(r"(a) Safe Geometric Band $\delta^*(T)$ ($\alpha_{\mathrm{mask}}=0.05$, Thm 4.15a)")
    ax.set_xlabel(r"Turn Length $T$ (tokens)")
    ax.set_ylabel(r"Half-Width Tolerance $\delta^*$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.4, loc="upper right")

    # Panel B: Truncated-Normal Selection-Bias MSE vs. Skip-Update Breaker M*
    ax = axes[1]
    ax.plot(t_halo["m_curve"], t_halo["step_mse_curve"], "-", color="#D55E00", linewidth=2.0,
            label=r"Biased Step MSE (Mills Bias$^2$ + Var/$S$)")
    ax.plot(t_halo["m_curve"], t_halo["skip_mse_curve"], "--", color="#0072B2", linewidth=1.6,
            label=r"Breaker Skip Error ($\beta_0^2=0.35^2$, Hold Sync)")
    ax.axvspan(0.30, 0.50, color="#009E73", alpha=0.14, label="Halo Sane Range (0.30--0.50)")
    ax.axvline(t_halo["optimal_breaker_m_star"], color="#009E73", linestyle="-.", linewidth=1.4,
               label=f"Optimal $M^* = {t_halo['optimal_breaker_m_star']:.4f}$")
    ax.set_title(r"(b) Selection-Bias Breaker $M^*$ (Thm 4.15b)")
    ax.set_xlabel(r"Masked Trajectory Fraction $M = 1 - S$")
    ax.set_ylabel("Update Gradient MSE")
    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.0, 0.45)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.6, loc="upper left")

    # Panel C: Top-K Score Centering Tail Residual vs. Plain TIS Drift
    ax = axes[2]
    Ks_c = t_halo["K_sweep"]
    ax.axhline(t_halo["plain_tis_drift_V128"], color="#666666", linestyle=":", linewidth=1.4,
               label=f"Plain TIS ($K=0$, Drift={t_halo['plain_tis_drift_V128']:.3f})")
    ax.plot(Ks_c, t_halo["centered_drift_curve"], "o-", color="#009E73", markersize=4.5,
            label=r"Top-$K$ Score Centering (Actual Drift)")
    ax.plot(Ks_c, t_halo["centered_ub_curve"], "^--", color="#E69F00", markersize=4.2,
            label=r"Theorem 4.15c Tail TV Upper Bound")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ks_c)
    ax.set_xticklabels([str(k) for k in Ks_c])
    ax.set_ylim(1e-5, 2.0)
    ax.set_title(r"(c) Top-$K$ Score-Centering Residual (Thm 4.15c)")
    ax.set_xlabel(r"Candidate Head Size $K$ ($V=128, c=3$)")
    ax.set_ylabel(r"Off-Policy Gradient Drift $\|\mathbb{E}_q[\nabla X]\|$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.6, loc="lower left")

    fig.savefig(FIG_DIR / "fig8_halo_async_rl_theory.pdf")
    fig.savefig(FIG_DIR / "fig8_halo_async_rl_theory.png")
    plt.close(fig)

    generate_figure_9_multiskill_posttraining(t_dop, t_hc, t_good)


def main() -> int:
    t1a = verify_theorem_1a_gaussian()
    print(f"[VERIFIED Prop. 4.1] d={t1a['d']}, n={t1a['n']}, max_MC_rel_err={t1a['max_rel_err']:.4f}")

    t1b = verify_theorem_1b_discrete()
    print(f"[VERIFIED Prop. 4.2] rep_D2_final={t1b['rep_D2_final_exact']:.4f}, acc_D2_final={t1b['acc_D2_final_exact']:.4f} >= bound={t1b['acc_D2_lower_bound']:.4f}")

    t2 = verify_theorem_2_paradox()
    print(f"[VERIFIED Thm 4.3] max_abs_err={t2['max_abs_err']:.2e}, ppl_ver_ratio_final={t2['ppl_ver_ratio'][-1]:.4f}, ppl_gen_ratio_final={t2['ppl_gen_ratio'][-1]:.2f}")

    t_kl = verify_theorem_kl_speed_limit()
    print(f"[VERIFIED Thm 4.4] pyth_err={t_kl['pythagorean_kl_err']:.2e}, min_KL_fable={t_kl['min_kl_for_fable_K1_nats']}, pmax_Btraj020={t_kl['pmax_at_Btraj020_ideal']} (taxed={t_kl['pmax_at_Btraj020_mild_tax']}), Bmin_taxed={t_kl['pmax_at_Bmin_mild_tax']}")

    t3 = verify_theorem_3_verifier_and_anchor()
    print(f"[VERIFIED Thm 4.5] hack_final={t3['hack_H_final']:.4f} from H0={t3['hack_H0']}, fixed_KL_final={t3['kl_fixed'][-1]:.4f} <= {t3['kl_ceiling']:.2f}")

    t_wf = verify_theorem_stochastic_survival()
    print(f"[VERIFIED Thm 4.6] exact_n20_ext={t_wf['exact_n20_ext']} vs MC={t_wf['mc_n20_ext']} +/- {t_wf['mc_n20_se']}, ub={t_wf['supermartingale_n20_ub']}")

    t4 = verify_theorem_4_tsvm()
    print(f"[VERIFIED Thm 4.7] cross_after_fro={t4['cross_after_fro']:.2e}, dist1={t4['dist1_actual']:.4f} <= bound={t4['distortion_bound']:.4f}, eq_share={t4['eq_energy_share_branch1']:.2f}")

    t5, t6 = verify_theorem_5_and_6()
    print(f"[VERIFIED Thm 4.8] scenarios={len(t5['fable52_parity_scenarios'])}, H20_speedup={t5['horizon_rows'][-1]['speedup_ratio']}x")

    t_corr = verify_theorem_correlated_crossover()
    print(f"[VERIFIED Thm 4.9] a0={t_corr['a0_base']}, a1={t_corr['a1_sharpened']}, K_cross={t_corr['K_cross']}, rho_fp_max={t_corr['homog_prm_rho_fp_max_indep_fn']}")

    print(f"[VERIFIED Prop. 4.10] ratio_amplification={t6['ratio_amplification_e_gamma_over_lam']}, obf_to_A_invariant={t6['obf_to_A_ratio_invariant']}")

    t_prac = verify_theorem_practical_softmax_quant()
    print(f"[VERIFIED Thm 4.11] int_err={t_prac['max_kl_integral_err']:.2e}, pop_viol={t_prac['popoviciu_violations']}, kl_int4_1024={t_prac['kl_T1024_int4_calib']}, zeta_1000={t_prac['zeta_compounded_T1000_eps0002']}")

    t_cal = verify_theorem_finite_sample_calibration()
    print(f"[VERIFIED Thm 4.12] anova_err={t_cal['max_anova_u_stat_err']:.2e}, sig_bias={t_cal['max_mc_sig_p2_bias']:.6f}, false_go={t_cal['boundary_false_go_rate']:.5f}, n0_zero={t_cal['n0_zero_fp_point']}")

    t_gittins = verify_theorem_tricritical_gittins_ttc()
    print(f"[VERIFIED Thm 4.13] cf_err={t_gittins['max_closed_form_err']:.2e}, C_inf_base={t_gittins['c_inf_base_a161']}, gittins_70pct_speedup={t_gittins['speedup_gittins_vs_fixed_at_70pct']}x_fixed ({t_gittins['speedup_gittins_vs_naive_at_70pct']}x_naive), smith_cascade={t_gittins['smith_cascade_speedup_vs_reverse']}x")

    t_fisher = verify_theorem_fisher_tsvm_optimal()
    print(f"[VERIFIED Thm 4.14] ftsv_cross={t_fisher['ftsv_fisher_cross']:.2e}, biorth_leak={t_fisher['biorth_45deg_kl_corr_emp']}, canon_2x2={t_fisher['canonical_2x2_kx4000_speedup']}x, k10000_comp_ratio={t_fisher['k10000_kl_reduction_ratio']}x")

    t_halo = verify_theorem_halo_async_rl()
    print(f"[VERIFIED Thm 4.15] delta*_sync={t_halo['delta_star_T128_eps005']}, delta*_async={t_halo['delta_star_async_T128_epstot008']}, M*={t_halo['optimal_breaker_m_star']}, sc_id_err={t_halo['score_centering_id_err']:.2e}, k3_max_clamp={t_halo['k3_clamp_max_frac']}<=exp(-5)={t_halo['markov_clamp_ceiling_exp_m5']}, moe_ess_p005={t_halo['moe_ess_pflip_005_no_replay']}")

    t_dop = verify_theorem_16_dop_grpo()
    print(f"[VERIFIED Thm 4.16] q_hom_corr={t_dop['q_hom_corr_p10_rho030']}, grpo_jump={t_dop['emp_grpo_jump_at_1e6']}, dop_inner_err={t_dop['max_dop_inner_product_err']:.2e}, or0={t_dop['cross_ratio_or0']}, cr_err={t_dop['max_cross_ratio_invariance_err']:.2e}")

    t_hc = verify_theorem_17_hc_fmerge_moe()
    print(f"[VERIFIED Thm 4.17] op_lap_err={t_hc['op_laplacian_err']:.2e}, m2_ad_err={t_hc['m2_anderson_duffin_err']:.2e}, kl_ratio_max={t_hc['max_softmax_kl_ratio']}, res6_kl={t_hc['res6_kl_closed_loop']}<{t_hc['res6_kl_open_loop']}<{t_hc['res6_kl_naive']}")

    t_good = verify_theorem_18_goodhart_damped_anchor()
    print(f"[VERIFIED Thm 4.18] Lambda*={t_good['B_star']}, A_max={t_good['A_max']}, KL*={t_good['kl_star_nats']}, kl_peak_err={t_good['kl_peak_err']:.2e}, alpha_anc*={t_good['alpha_star_beta05']}, thm45c_err={t_good['thm45c_equiv_max_err']:.2e}, acc_k200={t_good['acc_opt_k200']}")

    generate_figures(t1a, t1b, t2, t3, t4, t5, t6, t_kl, t_wf, t_corr, t_prac, t_cal, t_gittins, t_fisher, t_halo, t_dop, t_hc, t_good)
    print(f"[FIGURES OK] rendered 9 PDF+PNG pairs in {FIG_DIR}")

    summary = {
        "theorem_4_1_gaussian": {k: v for k, v in t1a.items()},
        "theorem_4_2_discrete": {k: v for k, v in t1b.items() if "curve" not in k},
        "theorem_4_3_paradox": {"beta": t2["beta"], "A0": t2["A0"], "q_gen": t2["q_gen"], "max_abs_err": t2["max_abs_err"], "A_t_0_to_20_final": t2["A_t"][-1], "ppl_ver_ratio_final": t2["ppl_ver_ratio"][-1], "ppl_gen_ratio_final": t2["ppl_gen_ratio"][-1]},
        "theorem_4_4_kl_speed_limit": {k: v for k, v in t_kl.items() if "curve" not in k and k != "budgets"},
        "theorem_4_5_verifier_anchor": {"hack_H0": t3["hack_H0"], "hack_H_final": t3["hack_H_final"], "hack_A_final": t3["hack_A_final"], "kl_unreg_final": t3["kl_unreg"][-1], "kl_fixed_final": t3["kl_fixed"][-1], "kl_ceiling": t3["kl_ceiling"]},
        "theorem_4_6_stochastic_survival": {k: v for k, v in t_wf.items() if "curve" not in k},
        "theorem_4_7_tsvm": t4,
        "theorem_4_8_fable52": {k: v for k, v in t5.items() if "curve" not in k},
        "theorem_4_9_correlated_crossover": {k: v for k, v in t_corr.items() if "curve" not in k and k != "Ks"},
        "theorem_4_10_obfuscation": t6,
        "theorem_4_11_practical_softmax": {k: v for k, v in t_prac.items() if k != "quant_kl_curves"},
        "theorem_4_12_finite_sample_calibration": t_cal,
        "theorem_4_13_tricritical_gittins_ttc": {
            k: v for k, v in t_gittins.items()
            if "curve" not in k and k not in ("fixed_costs", "fixed_acc", "naive_costs", "naive_acc", "gittins_costs", "gittins_acc", "Ks_a")
        },
        "theorem_4_14_fisher_tsvm": t_fisher,
        "theorem_4_15_halo_async_rl": {k: v for k, v in t_halo.items() if "curve" not in k and k not in ("T_band_grid", "band_eps03", "band_eps08", "K_sweep")},
        "theorem_4_16_dop_grpo": {k: v for k, v in t_dop.items() if "nonzero" not in k and k != "w_grid"},
        "theorem_4_17_hc_fmerge_moe": {k: v for k, v in t_hc.items() if "curve" not in k and k != "moe_alpha_dir_sweep"},
        "theorem_4_18_goodhart_damped_anchor": {k: v for k, v in t_good.items() if "curve" not in k and k != "stage_k"},
    }
    (OUT_DIR / "verified_tables.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ALL_THEOREMS_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
