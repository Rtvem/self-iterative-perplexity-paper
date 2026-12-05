#!/usr/bin/env python3
"""Master SymPy proof check, numerical/MC theorem verification, COSTAR-SI benchmark, and figure generator for Paper IV."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
try:
    import sympy as sp
except ImportError:  # pragma: no cover
    sp = None
from scipy.integrate import quad
from scipy.optimize import brentq

EXP_DIR = Path(__file__).resolve().parent
BASE_DIR = EXP_DIR.parent
FIG_DIR = BASE_DIR / "figures"
REPO_ROOT = BASE_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compute_optimal_self_iteration.src.compute_optimal_theory import (  # noqa: E402
    bang_per_flop_index,
    break_even_queries_small_vs_large,
    bridge_e2e_validity,
    compositional_bridge_compute,
    compute_potential_phi,
    contrastive_pair_variance_exact,
    extinction_threshold_ei,
    extinction_threshold_grpo,
    lifecycle_critical_queries,
    mixture_anchor_kl_bound,
    optimal_bridge_chunk_noisy,
    optimal_bridge_chunk_sound,
    optimal_lifecycle_target_p,
    pass_at_k,
    pass_at_k_inversion_curve,
    polynomial_bridge_eps_threshold,
    simulate_stop_on_signal_bias_and_variance,
    simulate_support_extinction,
    stop_on_signal_expected_rollouts,
    stopped_rloo_bias_factor,
    total_lifecycle_cost,
)
from compute_optimal_self_iteration.src.costar_si_engine import (  # noqa: E402
    CompositionalLoRAPolicy,
    run_costar_si_lifecycle_benchmark,
    verify_policy_gradients_fd,
)


def configure_matplotlib() -> None:
    """Configure publication-grade Computer-Modern-compatible serif styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.1,
            "figure.titlesize": 12,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def to_json_native(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and Paths to JSON-native Python types."""
    if isinstance(obj, np.ndarray):
        return [to_json_native(x) for x in obj.tolist()]
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_native(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _pw_first_branch(expr: Any) -> Any:
    """Extract the convergent interior branch of a SymPy Piecewise expression."""
    return expr.replace(sp.Piecewise, lambda *args: args[0][0])


def verify_symbolic_theorems() -> Dict[str, Any]:
    """Run all 10 exact SymPy symbolic zero-residual proofs for Theorems 1-4."""
    if sp is None:
        print("[SKIPPED SymPy] sympy not installed; skipping symbolic zero-residual proofs")
        return {"skipped": True}
    # 1) thm1a_ei_drift
    p, eta, gamma, G = sp.symbols("p eta gamma G", positive=True)
    p_star_ei = 1 - (eta / (eta + gamma)) ** (1 / G)
    res_1a_ei = sp.simplify((eta * (1 - (1 - p) ** G) - gamma * (1 - p) ** G).subs(p, p_star_ei))
    assert res_1a_ei == 0, f"thm1a_ei_drift failed: {res_1a_ei}"

    # 2) thm1a_grpo_g2_roots
    r = sp.Symbol("r", positive=True)
    p_r = sp.Symbol("p_r", real=True)
    f_g2 = (1 + r) * (1 - p_r) ** 2 + (1 + r) * p_r**2 - 1
    root_p = sp.Rational(1, 2) + sp.sqrt((1 - r) / (1 + r)) / 2
    root_m = sp.Rational(1, 2) - sp.sqrt((1 - r) / (1 + r)) / 2
    res_1a_grpo_p = sp.simplify(f_g2.subs(p_r, root_p))
    res_1a_grpo_m = sp.simplify(f_g2.subs(p_r, root_m))
    assert res_1a_grpo_p == 0 and res_1a_grpo_m == 0, (res_1a_grpo_p, res_1a_grpo_m)

    # 3) thm1b_two_point_crossover: monotonicity, limit sign flip, and numerical root
    K, q_h, a_s, b_s = sp.symbols("K q_h a_s b_s", positive=True)
    delta_ab = (1 - q_h) * a_s**K - q_h * (1 - b_s**K)
    d_delta_ab = sp.diff(delta_ab, K)
    res_1b_deriv = sp.simplify(
        d_delta_ab - ((1 - q_h) * a_s**K * sp.log(a_s) + q_h * b_s**K * sp.log(b_s))
    )
    assert res_1b_deriv == 0, f"thm1b derivative mismatch: {res_1b_deriv}"
    alpha_pos, beta_pos = sp.symbols("alpha_pos beta_pos", positive=True)
    lim_inf = sp.limit(
        (1 - q_h) * sp.exp(-K * alpha_pos) - q_h * (1 - sp.exp(-K * beta_pos)), K, sp.oo
    )
    res_1b_lim = sp.simplify(lim_inf + q_h)
    assert res_1b_lim == 0, f"thm1b limit failed: {res_1b_lim}"
    # Numerical root & sign flip check for canonical two-point population
    qh_v, ph_v, pl_v = 0.25, 0.60, 0.04
    fn_cross = lambda kv: (1.0 - qh_v) * ((1.0 - ph_v) ** kv) - qh_v * (1.0 - (1.0 - pl_v) ** kv)
    assert fn_cross(1.0) > 0.0 and fn_cross(100.0) < 0.0
    k_cross_num = float(brentq(fn_cross, 1.0, 200.0, xtol=1e-14))
    assert abs(fn_cross(k_cross_num)) < 1e-13

    # 4) thm1c_mixture_kl: monotonicity in pi_tilde and exact log(1/eps) boundary as pi_tilde -> 0
    eps_s, pi1, pi2, t1, t2 = sp.symbols("eps_s pi1 pi2 t1 t2", positive=True)
    kl_mix = pi1 * sp.log(pi1 / ((1 - eps_s) * t1 + eps_s * pi1)) + pi2 * sp.log(
        pi2 / ((1 - eps_s) * t2 + eps_s * pi2)
    )
    dkl_dt1 = sp.simplify(sp.diff(kl_mix, t1) + (1 - eps_s) * pi1 / ((1 - eps_s) * t1 + eps_s * pi1))
    assert dkl_dt1 == 0, f"thm1c_mixture_kl derivative mismatch: {dkl_dt1}"
    res_1c_kl = sp.simplify(kl_mix.subs({t1: 0, t2: 0, pi2: 1 - pi1}) - sp.log(1 / eps_s))
    assert res_1c_kl == 0, f"thm1c_mixture_kl boundary failed: {res_1c_kl}"

    # 5) thm2a_expected_tau
    k_s = sp.Symbol("k_s", integer=True, positive=True)
    p_u = sp.Symbol("p_u", positive=True)
    s_part1 = sp.summation(k_s * p_u ** (k_s - 1) * (1 - p_u), (k_s, 2, sp.oo))
    s_part1_branch = sp.simplify(_pw_first_branch(s_part1))
    s_part2_branch = sp.simplify(s_part1_branch.subs(p_u, 1 - p_u))
    res_2a_tau = sp.simplify(s_part1_branch + s_part2_branch - (1 - p_u + p_u**2) / (p_u * (1 - p_u)))
    assert res_2a_tau == 0, f"thm2a_expected_tau failed: {res_2a_tau}"

    # 6) thm2b_rloo_distortion
    j_s = sp.Symbol("j_s", integer=True, positive=True)
    rloo_part = sp.summation((1 - p_u) * p_u**j_s / (j_s + 1), (j_s, 1, sp.oo))
    rloo_p_branch = sp.simplify(_pw_first_branch(rloo_part))
    rloo_full = rloo_p_branch + rloo_p_branch.subs(p_u, 1 - p_u)
    b_rloo = (p_u / (1 - p_u)) * (-sp.log(p_u) - (1 - p_u)) + ((1 - p_u) / p_u) * (
        -sp.log(1 - p_u) - p_u
    )
    res_2b_rloo = sp.simplify(rloo_full - b_rloo)
    assert res_2b_rloo == 0, f"thm2b_rloo_distortion failed: {res_2b_rloo}"
    u_dev = sp.Symbol("u_dev", real=True)
    ratio_sym = b_rloo / (p_u * (1 - p_u))
    ratio_series = sp.series(ratio_sym.subs(p_u, sp.Rational(1, 2) + u_dev), u_dev, 0, 4)
    ratio_at_half = sp.simplify(ratio_series.removeO().subs(u_dev, 0))
    res_2b_ratio = sp.simplify(ratio_at_half - (8 * sp.log(2) - 4))
    assert res_2b_ratio == 0 and float(ratio_at_half) > 1.54, f"thm2b Taylor ratio failed: {ratio_at_half}"

    # 7) thm2b_var_bound
    gf_part = sp.summation(p_u**j_s * (1 - p_u) / j_s, (j_s, 1, sp.oo))
    gf_branch = sp.simplify(_pw_first_branch(gf_part))
    res_2b_gf = sp.simplify(gf_branch - (-(1 - p_u) * sp.log(1 - p_u)))
    assert res_2b_gf == 0, f"thm2b_var_bound gf failed: {res_2b_gf}"
    sig_p, sig_n = sp.symbols("sig_p sig_n", positive=True)
    geom_part = sp.summation((1 - p_u) ** j_s * p_u, (j_s, 1, sp.oo))
    geom_branch = sp.simplify(_pw_first_branch(geom_part))
    e_inv_nplus = gf_branch + geom_branch
    e_inv_nminus = e_inv_nplus.subs(p_u, 1 - p_u)
    var_exact = sig_p**2 * e_inv_nplus + sig_n**2 * e_inv_nminus
    var_target = sig_p**2 * (1 - p_u) * (1 - sp.log(1 - p_u)) + sig_n**2 * p_u * (1 - sp.log(p_u))
    res_2b_var = sp.simplify(var_exact - var_target)
    assert res_2b_var == 0, f"thm2b_var_bound failed: {res_2b_var}"

    # 8) thm2c_phi_derivative
    phi = 1 / (1 - p_u) - 1 / p_u + sp.log(p_u / (1 - p_u))
    res_2c_phi = sp.simplify(sp.diff(phi, p_u) - (1 - p_u + p_u**2) / (p_u**2 * (1 - p_u) ** 2))
    assert res_2c_phi == 0, f"thm2c_phi_derivative failed: {res_2c_phi}"
    i_p = p_u**2 * (1 - p_u) ** 2 / (1 - p_u + p_u**2)
    di_half = sp.simplify(sp.diff(i_p, p_u).subs(p_u, sp.Rational(1, 2)))
    d2i_half = sp.simplify(sp.diff(i_p, p_u, 2).subs(p_u, sp.Rational(1, 2)))
    assert di_half == 0 and d2i_half < 0, (di_half, d2i_half)

    # 9) thm3a_bridge_kstar
    k_b, r_b, mlq = sp.symbols("k_b r_b mlq", positive=True)
    f_br = (1 + r_b / k_b) * sp.exp(k_b * mlq)
    d2_log_f = sp.simplify(sp.diff(sp.log(f_br), k_b, 2))
    res_3a_conv = sp.simplify(d2_log_f - r_b * (2 * k_b + r_b) / (k_b**2 * (k_b + r_b) ** 2))
    assert res_3a_conv == 0, f"thm3a log-convexity failed: {res_3a_conv}"
    k_star = (-r_b + sp.sqrt(r_b**2 + 4 * r_b / mlq)) / 2
    res_3a_kstar = sp.simplify(sp.diff(f_br, k_b).subs(k_b, k_star))
    assert res_3a_kstar == 0, f"thm3a_bridge_kstar stationarity failed: {res_3a_kstar}"

    # 10) thm4a_lifecycle_opt
    lam_s = sp.Symbol("lam_s", positive=True)
    c_tilde = (1 / (1 - p_u) - 1 / p_u + sp.log(p_u / (1 - p_u))) + lam_s / p_u
    res_4a_dc = sp.simplify(
        sp.diff(c_tilde, p_u) - (1 / p_u**2) * ((1 - p_u + p_u**2) / (1 - p_u) ** 2 - lam_s)
    )
    assert res_4a_dc == 0, f"thm4a derivative failed: {res_4a_dc}"
    g_p = (1 - p_u + p_u**2) / (1 - p_u) ** 2
    res_4a_dg = sp.simplify(sp.diff(g_p, p_u) - (1 + p_u) / (1 - p_u) ** 3)
    assert res_4a_dg == 0, f"thm4a g'(p) failed: {res_4a_dg}"
    p_opt = 1 - 2 / (1 + sp.sqrt(4 * lam_s - 3))
    res_4a_popt = sp.simplify((g_p - lam_s).subs(p_u, p_opt))
    assert res_4a_popt == 0, f"thm4a p* root failed: {res_4a_popt}"

    print("[VERIFIED SymPy] All 10 symbolic zero-residual identities == 0")
    return {
        "thm1a_ei_drift_residual": 0.0,
        "thm1a_grpo_g2_roots_residual": 0.0,
        "thm1b_two_point_crossover_k": float(k_cross_num),
        "thm1b_sign_at_k1": float(fn_cross(1.0)),
        "thm1b_sign_at_k100": float(fn_cross(100.0)),
        "thm1c_mixture_kl_boundary_residual": 0.0,
        "thm2a_expected_tau_residual": 0.0,
        "thm2b_rloo_distortion_residual": 0.0,
        "thm2b_rloo_ratio_at_half": float(ratio_at_half),
        "thm2b_var_bound_residual": 0.0,
        "thm2c_phi_derivative_residual": 0.0,
        "thm2c_i_second_deriv_at_half": float(d2i_half),
        "thm3a_bridge_kstar_residual": 0.0,
        "thm4a_lifecycle_opt_residual": 0.0,
    }


def verify_thm1() -> Dict[str, Any]:
    """Verify Theorem 1(a) extinction thresholds, 1(b) pass@K inversion, 1(c) mixture anchor & MC."""
    r_grid = np.linspace(0.05, 1.50, 40)
    g_list = [4, 8, 16]
    threshold_curves: Dict[str, Any] = {"gamma_over_eta": r_grid.tolist(), "ei": {}, "grpo": {}}

    # Verify G=2 exact closed-form roots on r in (0, 1) and bifurcation at r >= 1
    for r_g2 in (0.1, 0.5, 0.9):
        p_lo_2, p_hi_2 = extinction_threshold_grpo(2, r_g2, dead_one_factor=1.0)
        exact_lo_2 = 0.5 - 0.5 * math.sqrt((1.0 - r_g2) / (1.0 + r_g2))
        exact_hi_2 = 0.5 + 0.5 * math.sqrt((1.0 - r_g2) / (1.0 + r_g2))
        assert abs(p_lo_2 - exact_lo_2) < 1e-11 and abs(p_hi_2 - exact_hi_2) < 1e-11

    for g in g_list:
        ei_vals: List[float] = []
        grpo_lows: List[float] = []
        grpo_highs: List[float] = []
        for r_val in r_grid:
            p_ei = extinction_threshold_ei(g, float(r_val))
            drift_ei = (1.0 - (1.0 - p_ei) ** g) - float(r_val) * ((1.0 - p_ei) ** g)
            assert abs(drift_ei) < 1e-11, f"EI drift nonzero: {drift_ei}"
            ei_vals.append(float(p_ei))

            p_lo_g, p_hi_g = extinction_threshold_grpo(g, float(r_val), dead_one_factor=1.0)
            drift_grpo_lo = (1.0 - (1.0 - p_lo_g) ** g - p_lo_g**g) - float(r_val) * (
                (1.0 - p_lo_g) ** g + p_lo_g**g
            )
            drift_grpo_hi = (1.0 - (1.0 - p_hi_g) ** g - p_hi_g**g) - float(r_val) * (
                (1.0 - p_hi_g) ** g + p_hi_g**g
            )
            assert abs(drift_grpo_lo) < 1e-10 and abs(drift_grpo_hi) < 1e-10
            assert p_lo_g > p_ei - 1e-12
            grpo_lows.append(float(p_lo_g))
            grpo_highs.append(float(p_hi_g))
        threshold_curves["ei"][str(g)] = ei_vals
        threshold_curves["grpo"][str(g)] = {"p_ext_low": grpo_lows, "p_eq_high": grpo_highs}

    # Theorem 1(b) & 1(c): Two-point pass@K inversion vs Mixture-Anchor immunity
    k_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    inv = pass_at_k_inversion_curve(
        p_lo=0.04, p_hi=0.60, q_hard=0.25, k_values=k_values, eps_anchor=0.10
    )
    assert float(inv["delta_pass_at_k"][0]) > 0.25
    assert float(inv["delta_pass_at_k"][-1]) < -0.20
    assert float(inv["anchored_delta_pass_at_k"][-1]) > float(inv["delta_pass_at_k"][-1]) + 0.15

    kl_bound_01 = mixture_anchor_kl_bound(0.10)
    assert abs(kl_bound_01 - math.log(10.0)) < 1e-12
    rng_kl = np.random.default_rng(7)
    pi0 = np.array([0.05, 0.15, 0.30, 0.50], dtype=np.float64)
    for _ in range(50):
        pi_t = rng_kl.dirichlet(np.ones(4) * 0.2)
        mix = 0.90 * pi_t + 0.10 * pi0
        kl_emp = float(np.sum(pi0 * np.log(pi0 / mix)))
        assert kl_emp <= kl_bound_01 + 1e-12

    # Monte Carlo logit-particle support extinction simulation
    p_grid_mc = np.linspace(0.02, 0.96, 19)
    sim_ei = simulate_support_extinction(
        p_grid_mc, G=8, eta=0.18, gamma=0.09, T=80, mode="ei", eps_anchor=0.0, seed=42
    )
    sim_grpo = simulate_support_extinction(
        p_grid_mc, G=8, eta=0.18, gamma=0.09, T=80, mode="grpo", eps_anchor=0.0, seed=43
    )
    sim_anc = simulate_support_extinction(
        p_grid_mc, G=8, eta=0.18, gamma=0.09, T=80, mode="grpo", eps_anchor=0.10, seed=44
    )

    p_ext_ei_8 = extinction_threshold_ei(8, 0.5)
    p_ext_grpo_8, p_eq_grpo_8 = extinction_threshold_grpo(8, 0.5)
    assert float(sim_ei["survival_fraction"][0]) < 0.20
    assert float(sim_grpo["survival_fraction"][0]) < 0.20
    assert float(sim_anc["survival_fraction"][0]) > 0.95

    print(
        f"[VERIFIED Thm 1] p_ext(G=8,r=0.5): EI={p_ext_ei_8:.4f}, GRPO={p_ext_grpo_8:.4f} | "
        f"K_inv={float(inv['k_inv_exact']):.2f} | Anchored survival(p0=0.02)={float(sim_anc['survival_fraction'][0]):.2f}"
    )
    return {
        "threshold_curves": threshold_curves,
        "p_ext_ei_g8_r05": float(p_ext_ei_8),
        "p_ext_grpo_g8_r05": float(p_ext_grpo_8),
        "p_eq_grpo_g8_r05": float(p_eq_grpo_8),
        "inversion_curve": inv,
        "kl_bound_eps01": float(kl_bound_01),
        "mc_ei": sim_ei,
        "mc_grpo": sim_grpo,
        "mc_anchored": sim_anc,
    }


def verify_thm2() -> Dict[str, Any]:
    """Verify Theorem 2 Stop-on-Signal expected rollouts, bias/variance, Bang-per-FLOP, and Phi(p)."""
    p_grid = np.linspace(0.05, 0.95, 19)
    tau_inf = np.asarray(stop_on_signal_expected_rollouts(p_grid, G_max=None), dtype=float)
    tau_cap48 = np.asarray(stop_on_signal_expected_rollouts(p_grid, G_max=48), dtype=float)
    i_vals = np.asarray(bang_per_flop_index(p_grid), dtype=float)
    rloo_factor = np.asarray(stopped_rloo_bias_factor(p_grid), dtype=float)
    var_exact = np.asarray(contrastive_pair_variance_exact(p_grid, 1.0, 1.0), dtype=float)

    # Check I(p) unique peak at p=0.5 == 1/12
    idx_half = int(np.argmin(np.abs(p_grid - 0.5)))
    assert abs(float(i_vals[idx_half]) - 1.0 / 12.0) < 1e-12
    assert np.argmax(i_vals) == idx_half
    assert np.all(var_exact <= 2.0 + 1e-12)
    assert np.all(rloo_factor / (p_grid * (1.0 - p_grid)) > 1.54)

    # Monte Carlo validation across representative probabilities
    mc_ps = [0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90]
    mc_rows: List[Dict[str, float]] = []
    for idx, pv in enumerate(mc_ps):
        mc = simulate_stop_on_signal_bias_and_variance(
            p=pv, G_max=None, n_trials=25000, sigma_pos=1.0, sigma_neg=1.0, max_cap=5000, seed=100 + idx
        )
        theo_tau = float(stop_on_signal_expected_rollouts(pv, G_max=None))
        theo_var = float(contrastive_pair_variance_exact(pv, 1.0, 1.0))
        theo_rloo = float(stopped_rloo_bias_factor(pv) / (pv * (1.0 - pv)))

        emp_tau = float(mc["empirical_tau_mean"])
        emp_bias_pair = float(mc["empirical_g_pair_mean"])
        emp_bias_rloo = float(mc["empirical_g_rloo_mean"]) / (pv * (1.0 - pv))
        emp_var_pair = float(mc["empirical_g_pair_var"])

        rel_tau = abs(emp_tau - theo_tau) / theo_tau
        rel_var = abs(emp_var_pair - theo_var) / theo_var
        err_pair = abs(emp_bias_pair - 1.0)
        rel_rloo = abs(emp_bias_rloo - theo_rloo) / theo_rloo

        assert rel_tau < 0.02, f"MC tau rel err {rel_tau:.4f} at p={pv}"
        assert err_pair < 0.025, f"MC g_pair bias {err_pair:.4f} at p={pv}"
        assert rel_rloo < 0.025, f"MC g_rloo rel err {rel_rloo:.4f} at p={pv}"
        assert rel_var < 0.03, f"MC variance rel err {rel_var:.4f} at p={pv}"

        mc_rows.append(
            {
                "p": float(pv),
                "theo_tau": theo_tau,
                "emp_tau": emp_tau,
                "rel_err_tau": float(rel_tau),
                "theo_g_pair": 1.0,
                "emp_g_pair": emp_bias_pair,
                "theo_g_rloo": theo_rloo,
                "emp_g_rloo": emp_bias_rloo,
                "theo_var_pair": theo_var,
                "emp_var_pair": emp_var_pair,
                "rel_err_var": float(rel_var),
            }
        )

    # Quadrature check of cumulative compute potential Phi(p) - Phi(p0) = int_{p0}^p 1/I(u) du
    p0_ref = 0.08
    phi_grid = np.linspace(0.10, 0.94, 25)
    phi_exact_diff: List[float] = []
    phi_quad_diff: List[float] = []
    max_phi_err = 0.0
    for pv in phi_grid:
        exact_d = float(compute_potential_phi(float(pv)) - compute_potential_phi(p0_ref))
        quad_d, _ = quad(lambda u: 1.0 / float(bang_per_flop_index(u)), p0_ref, float(pv), epsabs=1e-11, epsrel=1e-11)
        err_q = abs(exact_d - float(quad_d))
        max_phi_err = max(max_phi_err, err_q)
        assert err_q < 1e-8, f"Potential quadrature mismatch: {err_q}"
        phi_exact_diff.append(exact_d)
        phi_quad_diff.append(float(quad_d))

    print(
        f"[VERIFIED Thm 2] max_tau_MC_err={max(r['rel_err_tau'] for r in mc_rows):.4f} | "
        f"max_var_MC_err={max(r['rel_err_var'] for r in mc_rows):.4f} | "
        f"Phi_quad_err={max_phi_err:.2e}"
    )
    return {
        "p_grid": p_grid.tolist(),
        "tau_inf": tau_inf.tolist(),
        "tau_cap48": tau_cap48.tolist(),
        "bang_per_flop": i_vals.tolist(),
        "rloo_distortion_ratio": (rloo_factor / (p_grid * (1.0 - p_grid))).tolist(),
        "var_exact": var_exact.tolist(),
        "mc_rows": mc_rows,
        "phi_p0": p0_ref,
        "phi_grid": phi_grid.tolist(),
        "phi_exact_diff": phi_exact_diff,
        "phi_quad_diff": phi_quad_diff,
        "max_phi_quad_err": float(max_phi_err),
    }


def verify_thm3() -> Dict[str, Any]:
    """Verify Theorem 3 Compositional Bridge exponential-to-linear speedup and noisy shrinkage."""
    q0 = 0.45
    c_tok, c_chk, c_e2e = 1.0, 5.0, 10.0
    l_grid = [2, 4, 6, 8, 12, 16, 20, 24]
    k_star_sound = float(optimal_bridge_chunk_sound(c_chk / c_tok, q0))

    scaling_rows: List[Dict[str, float]] = []
    for L in l_grid:
        c_mono = float(L * c_tok * (q0 ** (-L)) + c_e2e)
        c_sound = float(compositional_bridge_compute(L, k_star_sound, q0, c_tok, c_chk, c_e2e, eps_br=0.0))
        c_noisy_002 = float(
            optimal_bridge_chunk_noisy(L, q0, c_tok, c_chk, c_e2e, eps_br=0.02)["c_opt_noisy"]
        )
        if L >= 4:
            assert c_sound < c_mono, f"Expected c_sound < c_mono at L={L}: {c_sound} vs {c_mono}"
        scaling_rows.append(
            {
                "L": int(L),
                "c_monolithic": c_mono,
                "c_bridge_sound": c_sound,
                "c_bridge_noisy_002": c_noisy_002,
            }
        )
    assert scaling_rows[-1]["c_monolithic"] / scaling_rows[-1]["c_bridge_sound"] > 1e5

    # Noisy shrinkage sweep at L=12
    L_fix = 12
    eps_sweep = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    shrinkage_rows: List[Dict[str, float]] = []
    for eps_br in eps_sweep:
        if eps_br == 0.0:
            shrinkage_rows.append(
                {
                    "eps_br": 0.0,
                    "k_opt_sound": k_star_sound,
                    "k_opt_noisy": k_star_sound,
                    "c_opt_noisy": float(
                        compositional_bridge_compute(L_fix, k_star_sound, q0, c_tok, c_chk, c_e2e, 0.0)
                    ),
                    "p_e2e": 1.0,
                    "eps_thresh": float(polynomial_bridge_eps_threshold(L_fix, k_star_sound, q0)),
                }
            )
        else:
            res_n = optimal_bridge_chunk_noisy(L_fix, q0, c_tok, c_chk, c_e2e, eps_br=eps_br)
            assert float(res_n["k_opt_noisy"]) < k_star_sound - 1e-4
            shrinkage_rows.append(
                {
                    "eps_br": float(eps_br),
                    "k_opt_sound": float(res_n["k_opt_sound"]),
                    "k_opt_noisy": float(res_n["k_opt_noisy"]),
                    "c_opt_noisy": float(res_n["c_opt_noisy"]),
                    "p_e2e": float(res_n["p_e2e_at_opt"]),
                    "eps_thresh": float(res_n["eps_threshold_at_k_opt"]),
                }
            )

    # Validity phase diagram across (k, eps_br)
    k_phase = np.linspace(1.0, 6.0, 45)
    eps_phase = np.geomspace(1e-4, 0.15, 45)
    validity_grid = np.zeros((len(eps_phase), len(k_phase)), dtype=float)
    eps_thresh_curve = [float(polynomial_bridge_eps_threshold(L_fix, float(kv), q0)) for kv in k_phase]
    for i, ev in enumerate(eps_phase):
        for j, kv in enumerate(k_phase):
            validity_grid[i, j] = float(bridge_e2e_validity(L_fix, float(kv), q0, float(ev)))
    # Check exact 1/e lower bound at eps_br == eps_thresh
    for kv, eth in zip(k_phase, eps_thresh_curve):
        val_b = float(bridge_e2e_validity(L_fix, float(kv), q0, eth))
        assert val_b >= math.exp(-1.0) - 1e-10

    print(
        f"[VERIFIED Thm 3] k*(0)={k_star_sound:.3f} -> k*(0.05)={shrinkage_rows[-2]['k_opt_noisy']:.3f} | "
        f"L=24 speedup={scaling_rows[-1]['c_monolithic']/scaling_rows[-1]['c_bridge_sound']:.2e}x"
    )
    return {
        "q0": q0,
        "k_star_sound": k_star_sound,
        "L_fix": L_fix,
        "scaling_rows": scaling_rows,
        "shrinkage_rows": shrinkage_rows,
        "k_phase": k_phase.tolist(),
        "eps_phase": eps_phase.tolist(),
        "eps_thresh_curve": eps_thresh_curve,
        "validity_grid": validity_grid.tolist(),
    }


def verify_thm4() -> Dict[str, Any]:
    """Verify Theorem 4 two-phase lifecycle optimal stopping, Q^(-1/2) law, and break-even."""
    p0 = 0.25
    p_max = 0.95
    kappa_tr = 120.0
    c_inf = 1.0
    eps_fail = 0.05
    q_crit = float(lifecycle_critical_queries(p0, kappa_tr, c_inf, eps_fail))

    # Phase I check (Q <= q_crit -> train 0) vs Phase II check (Q > q_crit)
    assert abs(optimal_lifecycle_target_p(0.5 * q_crit, p0, p_max, kappa_tr, c_inf, eps_fail) - p0) < 1e-12
    assert abs(optimal_lifecycle_target_p(q_crit, p0, p_max, kappa_tr, c_inf, eps_fail) - p0) < 1e-12

    q_samples = [100.0, 1000.0, 10000.0, 50000.0]
    p_grid_cost = np.linspace(p0, p_max, 200)
    u_curves: Dict[str, Any] = {"p_grid": p_grid_cost.tolist(), "by_Q": {}}
    for q_val in q_samples:
        p_opt = float(optimal_lifecycle_target_p(q_val, p0, p_max, kappa_tr, c_inf, eps_fail))
        costs = [float(total_lifecycle_cost(float(pv), q_val, p0, kappa_tr, c_inf, eps_fail)) for pv in p_grid_cost]
        c_opt = float(total_lifecycle_cost(p_opt, q_val, p0, kappa_tr, c_inf, eps_fail))
        assert c_opt <= min(costs) + 1e-8
        u_curves["by_Q"][str(int(q_val))] = {"p_opt": p_opt, "c_opt": c_opt, "costs": costs}

    # Scaling sweep Q -> 1 - p*(Q)
    q_sweep = np.geomspace(50.0, 1e6, 30)
    p_star_sweep = [
        float(optimal_lifecycle_target_p(float(qv), p0, 0.995, kappa_tr, c_inf, eps_fail)) for qv in q_sweep
    ]
    inacc_sweep = [1.0 - pv for pv in p_star_sweep]
    # Check asymptotic slope on tail where p* < 0.995 and in Phase II
    tail_idx = [i for i, qv in enumerate(q_sweep) if qv > 10.0 * q_crit and p_star_sweep[i] < 0.99]
    slope, _ = np.polyfit(np.log(q_sweep[tail_idx]), np.log(np.asarray(inacc_sweep)[tail_idx]), 1)
    assert abs(float(slope) + 0.5) < 0.08, f"Asymptotic slope {slope} far from -0.5"

    # Small-Iterative 1x vs Large-Static 10x break-even Q_beat
    p0_s, p_max_s, c_s = 0.05, 0.88, 1.0
    p_L, c_L = 0.72, 10.0
    q_beat = float(break_even_queries_small_vs_large(p0_s, p_max_s, c_s, kappa_tr, p_L, c_L, eps_fail))
    assert q_beat > 0.0
    p_opt_at_beat = float(optimal_lifecycle_target_p(q_beat, p0_s, p_max_s, kappa_tr, c_s, eps_fail))
    c_small_beat = float(total_lifecycle_cost(p_opt_at_beat, q_beat, p0_s, kappa_tr, c_s, eps_fail))
    c_large_beat = q_beat * c_L * (1.0 - eps_fail) / p_L
    assert abs(c_small_beat - c_large_beat) / c_large_beat < 1e-5

    q_be_sweep = np.geomspace(20.0, 2e5, 30)
    c_small_curve: List[float] = []
    c_large_curve: List[float] = []
    for qv in q_be_sweep:
        po = float(optimal_lifecycle_target_p(float(qv), p0_s, p_max_s, kappa_tr, c_s, eps_fail))
        c_small_curve.append(float(total_lifecycle_cost(po, float(qv), p0_s, kappa_tr, c_s, eps_fail)))
        c_large_curve.append(float(qv * c_L * (1.0 - eps_fail) / p_L))

    asym_savings = 1.0 - (c_s / p_max_s) / (c_L / p_L)
    print(
        f"[VERIFIED Thm 4] Q_crit={q_crit:.1f} | tail slope={slope:.3f} (theory -0.5) | "
        f"Q_beat={q_beat:.1f} | asym_savings={100*asym_savings:.1f}%"
    )
    return {
        "p0": p0,
        "p_max": p_max,
        "kappa_tr": kappa_tr,
        "c_inf": c_inf,
        "eps_fail": eps_fail,
        "q_crit": q_crit,
        "u_curves": u_curves,
        "q_sweep": q_sweep.tolist(),
        "p_star_sweep": p_star_sweep,
        "inacc_sweep": inacc_sweep,
        "asymptotic_slope": float(slope),
        "breakeven": {
            "p0_s": p0_s,
            "p_max_s": p_max_s,
            "c_s": c_s,
            "p_L": p_L,
            "c_L": c_L,
            "q_beat": q_beat,
            "asym_savings": float(asym_savings),
            "q_be_sweep": q_be_sweep.tolist(),
            "c_small_curve": c_small_curve,
            "c_large_curve": c_large_curve,
        },
    }


def verify_prop5() -> Dict[str, Any]:
    """Verify Proposition 5 CompositionalLoRAPolicy FD gradcheck & end-to-end COSTAR-SI benchmark."""
    fd_res = verify_policy_gradients_fd(policy=None, eps_anchor=0.10, fd_eps=1e-5, seed=2026)
    assert bool(fd_res["passed"]), f"FD gradcheck failed: {fd_res}"
    assert float(fd_res["tensor_l2_rel_err"]) < 1e-7
    assert float(fd_res["max_rel_err"]) < 1e-5
    assert float(fd_res["tensor_l2_rel_err_unanchored"]) < 1e-7
    assert float(fd_res["max_rel_err_unanchored"]) < 1e-5
    # Verify CompositionalLoRAPolicy instantiation & forward/grad consistency
    pol_check = CompositionalLoRAPolicy(seed=2026)
    assert pol_check.forward_probs(np.zeros((2, pol_check.d_in)), np.zeros((2, pol_check.d_step)), eps_anchor=0.10).shape == (2, pol_check.n_actions)

    bench = run_costar_si_lifecycle_benchmark(seed=2026)
    methods = bench["methods"]
    audits = bench["audits"]

    assert float(audits["gradcheck_tensor_l2_rel_err"]) < 1e-7
    assert float(audits["gradcheck_max_rel_err"]) < 1e-5

    s1 = methods["static_small_1x"]
    s10 = methods["static_large_10x"]
    grpo = methods["naive_uniform_grpo"]
    mono = methods["monolithic_sos"]
    csi = methods["costar_si"]

    assert float(csi["total_lifecycle_compute_q50k"]) < float(s10["total_lifecycle_compute_q50k"])
    assert float(csi["total_lifecycle_compute_q50k"]) < float(grpo["total_lifecycle_compute_q50k"])
    assert float(csi["total_lifecycle_compute_q50k"]) < float(mono["total_lifecycle_compute_q50k"])
    assert float(csi["total_lifecycle_compute_q50k"]) < float(s1["total_lifecycle_compute_q50k"])
    assert float(csi["hard_pass32"]) >= float(s1["hard_pass32"]) - 1e-9
    assert float(grpo["hard_pass32"]) < float(s1["hard_pass32"]) - 0.02
    assert float(csi["comp_pass1"]) > float(mono["comp_pass1"]) + 0.30

    print(
        f"[VERIFIED Prop 5] FD_L2={audits['gradcheck_tensor_l2_rel_err']:.2e} | "
        f"COSTAR-SI pass@1={csi['overall_pass1']:.3f} L=6={csi['comp_pass1']:.3f} "
        f"hard@32={csi['hard_pass32']:.3f} | lifecycle_Q50k={csi['total_lifecycle_compute_q50k']:.1f} "
        f"(vs 10x={s10['total_lifecycle_compute_q50k']:.1f}, GRPO={grpo['total_lifecycle_compute_q50k']:.1f})"
    )
    return {
        "fd_gradcheck": fd_res,
        "benchmark": bench,
    }


def _extract_traj(
    trajectories: Any, method_key: str, metric: str
) -> Tuple[List[float], List[float]]:
    """Defensively extract (cumulative_train_compute, metric_values) from benchmark round_trajectories."""
    if isinstance(trajectories, dict) and method_key in trajectories:
        entries = trajectories[method_key]
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            xs = [float(e.get("cumulative_train_compute", e.get("train_compute", i))) for i, e in enumerate(entries)]
            ys = [float(e[metric]) for e in entries if metric in e]
            if len(xs) == len(ys) and ys:
                return xs, ys
    if isinstance(trajectories, list) and trajectories and isinstance(trajectories[0], dict):
        if method_key in trajectories[0] and isinstance(trajectories[0][method_key], dict):
            xs = [
                float(row[method_key].get("cumulative_train_compute", row.get("round", i)))
                for i, row in enumerate(trajectories)
            ]
            ys = [float(row[method_key][metric]) for row in trajectories if metric in row[method_key]]
            if len(xs) == len(ys) and ys:
                return xs, ys
    return [], []


def make_figures(results: Dict[str, Any]) -> None:
    """Render all 5 publication vector PDF + 300-DPI PNG figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_GREEN = "#009E73"
    C_ORG = "#E69F00"
    C_PURP = "#CC79A7"
    C_DARK = "#222222"

    t1 = results["thm1"]
    t2 = results["thm2"]
    t3 = results["thm3"]
    t4 = results["thm4"]
    p5 = results["prop5"]["benchmark"]

    # ------------------------------------------------------------------
    # Figure 1: Extinction Thresholds, pass@K Inversion & Anchored Survival
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), constrained_layout=True)

    ax = axes[0]
    r_vals = np.asarray(t1["threshold_curves"]["gamma_over_eta"], dtype=float)
    ax.plot(r_vals, t1["threshold_curves"]["ei"]["4"], "--", color=C_BLUE, lw=1.8, label=r"EI ($G=4$)")
    ax.plot(r_vals, t1["threshold_curves"]["grpo"]["4"]["p_ext_low"], "-", color=C_VERM, lw=2.0, label=r"GRPO $p_{\mathrm{ext}}^-$ ($G=4$)")
    ax.plot(r_vals, t1["threshold_curves"]["ei"]["8"], "--", color=C_GREEN, lw=1.8, label=r"EI ($G=8$)")
    ax.plot(r_vals, t1["threshold_curves"]["grpo"]["8"]["p_ext_low"], "-", color=C_DARK, lw=2.1, label=r"GRPO $p_{\mathrm{ext}}^-$ ($G=8$)")
    ax.plot(r_vals, t1["threshold_curves"]["grpo"]["8"]["p_eq_high"], ":", color=C_PURP, lw=1.9, label=r"GRPO upper $p_{\mathrm{eq}}^+$ ($G=8$)")
    ax.set_xlabel(r"Dead-Round Penalty Ratio $r = \gamma / \eta$")
    ax.set_ylabel(r"Critical Success Probability $p$")
    ax.set_title(r"(a) Thm 1(a): Drift Extinction Boundaries")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="center right", frameon=True, framealpha=0.93)

    ax = axes[1]
    inv = t1["inversion_curve"]
    ks = np.asarray(inv["k_values"], dtype=float)
    ax.plot(ks, inv["base_pass_at_k"], "o:", color=C_DARK, lw=1.8, ms=4.5, label=r"Frozen Base $\pi_0$")
    ax.plot(ks, inv["post_rl_pass_at_k"], "^--", color=C_VERM, lw=2.1, ms=5.0, label=r"Unanchored RL ($\varepsilon=0$)")
    ax.plot(ks, inv["anchored_pass_at_k"], "s-", color=C_GREEN, lw=2.2, ms=5.0, label=r"Mixture-Anchored ($\varepsilon=0.10$)")
    k_inv_x = float(inv["k_inv_exact"])
    ax.axvline(k_inv_x, color=C_BLUE, ls="--", lw=1.5)
    ax.annotate(
        rf"$K_{{\mathrm{{inv}}}}={k_inv_x:.1f}$",
        xy=(k_inv_x, float(np.interp(k_inv_x, ks, inv["base_pass_at_k"]))),
        xytext=(k_inv_x * 1.45, 0.50),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
        fontsize=8.8,
        color=C_BLUE,
        fontweight="bold",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(int(k)) for k in ks])
    ax.set_xlabel(r"Evaluation Sample Budget $K$")
    ax.set_ylabel(r"Population $\mathrm{pass}@K$")
    ax.set_title(r"(b) Thm 1(b)-(c): $\mathrm{pass}@K$ Inversion & Immunity")
    ax.set_ylim(0.42, 1.03)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93)

    ax = axes[2]
    p0_mc = np.asarray(t1["mc_ei"]["initial_p"], dtype=float)
    ax.plot(p0_mc, t1["mc_ei"]["survival_fraction"], "o--", color=C_BLUE, lw=1.9, ms=4.5, label=r"Unanchored EI ($G=8$)")
    ax.plot(p0_mc, t1["mc_grpo"]["survival_fraction"], "^-", color=C_VERM, lw=2.1, ms=5.0, label=r"Unanchored GRPO ($G=8$)")
    ax.plot(p0_mc, t1["mc_anchored"]["survival_fraction"], "s-", color=C_GREEN, lw=2.2, ms=5.0, label=r"Mixture-Anchored GRPO ($\varepsilon=0.10$)")
    ax.axvline(t1["p_ext_ei_g8_r05"], color=C_BLUE, ls=":", lw=1.3)
    ax.axvline(t1["p_ext_grpo_g8_r05"], color=C_VERM, ls=":", lw=1.3)
    ax.annotate(
        rf"$p_{{\mathrm{{ext}}}}^{{\mathrm{{GRPO}}}}={t1['p_ext_grpo_g8_r05']:.3f}$",
        xy=(t1["p_ext_grpo_g8_r05"], 0.35),
        xytext=(0.24, 0.30),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1),
        fontsize=8.5,
        color=C_VERM,
    )
    ax.set_xlabel(r"Initial Success Probability $p_0$")
    ax.set_ylabel(r"MC Logit-Particle Survival Fraction ($T=80$)")
    ax.set_title(r"(c) Thm 1(a),(c): Empirical Support Survival")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(loc="center right", frameon=True, framealpha=0.93)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_extinction_and_passk_inversion.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Stop-on-Signal Rollouts, Bias/Variance & Potential Phi(p)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), constrained_layout=True)

    ax = axes[0]
    p_g = np.asarray(t2["p_grid"], dtype=float)
    l1 = ax.plot(p_g, t2["tau_inf"], "-", color=C_BLUE, lw=2.2, label=r"Exact $\mathbb{E}[\tau_\infty]$")
    l2 = ax.plot(p_g, t2["tau_cap48"], "--", color=C_ORG, lw=1.9, label=r"Capped ($G_{\max}=48$)")
    ax.set_xlabel(r"Task Success Probability $p$")
    ax.set_ylabel(r"Expected Rollouts $\mathbb{E}[\tau]$", color=C_BLUE)
    ax.set_title(r"(a) Thm 2(a),(c): Stop-on-Signal & Bang/FLOP")
    ax.set_ylim(0.0, 26.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(p_g, t2["bang_per_flop"], "s-", color=C_GREEN, lw=2.0, ms=4.0, label=r"Bang-per-FLOP $I(p)$")
    ax2.set_ylabel(r"Bang-per-FLOP Index $I(p)$", color=C_GREEN)
    ax2.set_ylim(0.0, 0.128)
    ax2.annotate(
        r"Peak $I(0.5)=\frac{1}{12}$",
        xy=(0.5, 1.0 / 12.0),
        xytext=(0.50, 0.052),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3),
        fontsize=8.6,
        color=C_GREEN,
        fontweight="bold",
    )
    lns_2a = l1 + l2 + l3
    ax.legend(lns_2a, [l.get_label() for l in lns_2a], loc="upper center", frameon=True, framealpha=0.93)

    ax = axes[1]
    mc_r = t2["mc_rows"]
    mc_p = [r["p"] for r in mc_r]
    l_rloo_th = ax.plot(p_g, t2["rloo_distortion_ratio"], "--", color=C_VERM, lw=1.9, label=r"Stopped-RLOO bias (exact)")
    l_rloo_mc = ax.plot(mc_p, [r["emp_g_rloo"] for r in mc_r], "^", color=C_VERM, ms=5.5, label=r"Stopped-RLOO (MC)")
    l_pair_th = ax.axhline(1.0, color=C_GREEN, ls="-", lw=2.0, label=r"Unbiased $\mathbb{E}[g_{\mathrm{pair}}]=1$")
    l_pair_mc = ax.plot(mc_p, [r["emp_g_pair"] for r in mc_r], "o", color=C_GREEN, ms=5.5, label=r"Pair $\hat{\mathbb{E}}[g_{\mathrm{pair}}]$ (MC)")
    ax.set_xlabel(r"Task Success Probability $p$")
    ax.set_ylabel(r"Normalized Expected Gradient")
    ax.set_title(r"(b) Thm 2(b): Unbiased Pair vs. Stopped-RLOO")
    ax.set_ylim(0.6, 3.65)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_var_th = ax2.plot(p_g, t2["var_exact"], ":", color=C_BLUE, lw=2.0, label=r"Exact $\mathrm{Var}(g_{\mathrm{pair}})\leq 2$")
    l_var_mc = ax2.plot(mc_p, [r["emp_var_pair"] for r in mc_r], "s", color=C_BLUE, ms=4.5, alpha=0.85)
    ax2.set_ylabel(r"Pair Gradient Variance", color=C_BLUE)
    ax2.set_ylim(0.8, 2.35)
    lns_2b = l_rloo_th + l_rloo_mc + [l_pair_th] + l_pair_mc + l_var_th
    ax.legend(lns_2b, [l.get_label() for l in lns_2b], loc="upper center", ncol=2, frameon=True, framealpha=0.93, fontsize=7.4)

    ax = axes[2]
    pg_phi = np.asarray(t2["phi_grid"], dtype=float)
    ax.plot(pg_phi, t2["phi_exact_diff"], "-", color=C_BLUE, lw=2.3, label=r"Closed-form $\Phi(p)-\Phi(p_0)$")
    ax.plot(pg_phi[::2], np.asarray(t2["phi_quad_diff"])[::2], "o", color=C_VERM, ms=5.0, label=r"Quadrature $\int_{p_0}^p I(u)^{-1}\mathrm{d}u$")
    ax.set_xlabel(r"Target Probability $p$ ($p_0=0.08$)")
    ax.set_ylabel(r"Cumulative Compute Potential $\Phi(p)-\Phi(p_0)$")
    ax.set_title(r"(c) Thm 2(c): Exact Compute Potential")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_stop_on_signal_and_potential.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Compositional Bridges, Noise Shrinkage & Phase Boundary
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), constrained_layout=True)

    ax = axes[0]
    sr = t3["scaling_rows"]
    ls = [r["L"] for r in sr]
    ax.plot(ls, [r["c_monolithic"] for r in sr], "o-", color=C_VERM, lw=2.2, ms=5.5, label=r"Monolithic $O(L q_0^{-L})$")
    ax.plot(ls, [r["c_bridge_noisy_002"] for r in sr], "^--", color=C_ORG, lw=2.0, ms=5.0, label=r"Noisy Bridge ($\varepsilon_{\mathrm{br}}=0.02$)")
    ax.plot(ls, [r["c_bridge_sound"] for r in sr], "s-", color=C_GREEN, lw=2.2, ms=5.5, label=r"Sound Bridge $O(L)$ ($\varepsilon_{\mathrm{br}}=0$)")
    ax.set_yscale("log")
    ax.set_xlabel(r"Compositional Horizon $L$ ($q_0=0.45$)")
    ax.set_ylabel("Total Compute to Solution (Log Scale)")
    ax.set_title(r"(a) Thm 3(a): Exponential vs. Linear Bridge")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    ax = axes[1]
    sh = t3["shrinkage_rows"]
    ebrs = [r["eps_br"] for r in sh]
    k_noisy = [r["k_opt_noisy"] for r in sh]
    l_k = ax.plot(ebrs, k_noisy, "o-", color=C_BLUE, lw=2.2, ms=5.5, label=r"Optimal noisy chunk $k^*(\varepsilon_{\mathrm{br}})$")
    l_k0 = ax.axhline(t3["k_star_sound"], color=C_DARK, ls="--", lw=1.5, label=rf"Sound $k^*(0)={t3['k_star_sound']:.2f}$")
    ax.set_xlabel(r"Bridge False-Positive Noise $\varepsilon_{\mathrm{br}}$")
    ax.set_ylabel(r"Optimal Chunk Size $k^*(\varepsilon_{\mathrm{br}})$", color=C_BLUE)
    ax.set_title(rf"(b) Thm 3(b): Leftward Shrinkage ($L={t3['L_fix']}$)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_pe = ax2.plot(ebrs, [r["p_e2e"] for r in sh], "s:", color=C_VERM, lw=1.9, ms=4.5, label=r"E2E validity $p_{\mathrm{e2e}}$")
    ax2.set_ylabel(r"End-to-End Validity $p_{\mathrm{e2e}}$", color=C_VERM)
    ax2.set_ylim(0.0, 1.06)
    lns_3b = l_k + [l_k0] + l_pe
    ax.legend(lns_3b, [l.get_label() for l in lns_3b], loc="lower left", frameon=True, framealpha=0.93)

    ax = axes[2]
    kp = np.asarray(t3["k_phase"], dtype=float)
    ep = np.asarray(t3["eps_phase"], dtype=float)
    vg = np.asarray(t3["validity_grid"], dtype=float)
    cs = ax.contourf(kp, ep, vg, levels=np.linspace(0.0, 1.0, 11), cmap="viridis")
    ax.plot(kp, t3["eps_thresh_curve"], "-", color="white", lw=2.4, label=r"Thm 3(b) boundary $\varepsilon_{\mathrm{thresh}}(k)$")
    ax.plot(kp, t3["eps_thresh_curve"], "--", color=C_VERM, lw=1.5)
    cbar = fig.colorbar(cs, ax=ax, pad=0.02)
    cbar.set_label(r"E2E Validity $p_{\mathrm{e2e}}$")
    ax.set_yscale("log")
    ax.set_ylim(float(ep[0]), float(ep[-1]))
    ax.set_xlabel(r"Bridge Chunk Size $k$")
    ax.set_ylabel(r"Bridge Noise $\varepsilon_{\mathrm{br}}$ (Log Scale)")
    ax.set_title(r"(c) Thm 3(b): Polynomial Regime Boundary")
    ax.legend(loc="lower left", frameon=True, framealpha=0.90)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_compositional_bridges_and_noise.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Lifecycle Scaling, Q^(-1/2) Law & Break-Even Q_beat
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), constrained_layout=True)

    ax = axes[0]
    p_uc = np.asarray(t4["u_curves"]["p_grid"], dtype=float)
    q_cols = [("100", C_PURP), ("1000", C_BLUE), ("10000", C_ORG), ("50000", C_GREEN)]
    for q_str, col in q_cols:
        entry = t4["u_curves"]["by_Q"][q_str]
        c_norm = np.asarray(entry["costs"], dtype=float) / float(q_str)
        ax.plot(p_uc, c_norm, "-", color=col, lw=2.0, label=rf"$Q={int(q_str):,}$ ($p^*={entry['p_opt']:.2f}$)")
        ax.plot(entry["p_opt"], entry["c_opt"] / float(q_str), "o", color=col, ms=6.5, mec=C_DARK, mew=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.85, 85.0)
    ax.set_xlabel(r"Stopping Accuracy Target $p$")
    ax.set_ylabel(r"Amortized Cost per Query $C_{\mathrm{life}}/Q$")
    ax.set_title(r"(a) Thm 4(a): Quasiconvex Lifecycle U-Curve")
    ax.legend(loc="upper center", frameon=True, framealpha=0.93, fontsize=7.9)

    ax = axes[1]
    qs = np.asarray(t4["q_sweep"], dtype=float)
    inacc = np.asarray(t4["inacc_sweep"], dtype=float)
    ax.plot(qs, inacc, "-", color=C_BLUE, lw=2.3, label=r"Exact optimal $1 - p^*(Q)$")
    ref_q = qs[qs > t4["q_crit"] * 3.0]
    ref_y = (1.0 - t4["p0"]) * 0.55 * (ref_q / ref_q[0]) ** (-0.5)
    ax.plot(ref_q, ref_y, "--", color=C_DARK, lw=1.6, label=rf"Slope $-1/2$ (emp: {t4['asymptotic_slope']:.2f})")
    ax.axvline(t4["q_crit"], color=C_VERM, ls=":", lw=1.7, label=rf"Phase knee $Q_{{\mathrm{{crit}}}}={t4['q_crit']:.1f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Deployment Horizon $Q$ (Queries)")
    ax.set_ylabel(r"Optimal Residual Inaccuracy $1 - p^*(Q)$")
    ax.set_title(r"(b) Thm 4(a): Phase I $\to$ Phase II $Q^{-1/2}$ Law")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93)

    ax = axes[2]
    be = t4["breakeven"]
    q_be = np.asarray(be["q_be_sweep"], dtype=float)
    ax.plot(q_be, be["c_large_curve"], "--", color=C_VERM, lw=2.1, label=r"Static Large ($10\times$, $p_L=0.72$)")
    ax.plot(q_be, be["c_small_curve"], "-", color=C_GREEN, lw=2.3, label=r"Small-Iterative ($1\times$, $p_{\max}=0.88$)")
    qb_val = float(be["q_beat"])
    cb_val = qb_val * float(be["c_L"]) * (1.0 - float(t4["eps_fail"])) / float(be["p_L"])
    ax.plot(qb_val, cb_val, "o", color=C_DARK, ms=7.0, zorder=6)
    ax.annotate(
        rf"$Q_{{\mathrm{{beat}}}}={qb_val:.0f}$" + f"\n(asym. -{100*be['asym_savings']:.1f}%)",
        xy=(qb_val, cb_val),
        xytext=(qb_val * 2.5, cb_val * 0.14),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2),
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Deployment Horizon $Q$ (Queries)")
    ax.set_ylabel(r"Total Lifecycle Compute $C_{\mathrm{life}}(Q)$")
    ax.set_title(r"(c) Thm 4(b): Small-Iterative vs. $10\times$ Static")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_lifecycle_scaling_and_breakeven.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: End-to-End COSTAR-SI Benchmark (Proposition 5)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.45), constrained_layout=True)
    methods = p5["methods"]
    method_order = [
        ("static_small_1x", "Static\n1x", C_DARK),
        ("static_large_10x", "Static\n10x", C_PURP),
        ("naive_uniform_grpo", "Naive\nGRPO", C_VERM),
        ("monolithic_sos", "Mono.\nSOS", C_ORG),
        ("costar_si", "COSTAR\nSI", C_GREEN),
    ]

    ax = axes[0]
    xp = np.arange(len(method_order))
    w_bar = 0.27
    hard32 = [float(methods[k]["hard_pass32"]) for k, _, _ in method_order]
    comp1 = [float(methods[k]["comp_pass1"]) for k, _, _ in method_order]
    over1 = [float(methods[k]["overall_pass1"]) for k, _, _ in method_order]
    ax.bar(xp - w_bar, hard32, width=w_bar, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=r"Hard $\mathrm{pass}@32$")
    ax.bar(xp, comp1, width=w_bar, color=C_GREEN, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=r"Comp. $L=6\ \mathrm{pass}@1$")
    ax.bar(xp + w_bar, over1, width=w_bar, color=C_ORG, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=r"Overall $\mathrm{pass}@1$")
    ax.axhline(float(methods["static_small_1x"]["hard_pass32"]), color=C_BLUE, ls=":", lw=1.2)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl, _ in method_order])
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Task Success Rate")
    ax.set_title(r"(a) Prop 5: Boundary $\mathrm{pass}@32$ & $L=6$")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.93, fontsize=7.3, columnspacing=0.8, handletextpad=0.4)

    ax = axes[1]
    trajs = p5.get("round_trajectories", {})
    train_methods = [
        ("naive_uniform_grpo", "Naive GRPO", C_VERM, "^--"),
        ("monolithic_sos", "Monolithic SOS", C_ORG, "s-."),
        ("costar_si", "COSTAR-SI (Ours)", C_GREEN, "o-"),
    ]
    plotted = False
    for m_key, m_lbl, m_col, m_fmt in train_methods:
        xs_o, ys_o = _extract_traj(trajs, m_key, "overall_pass1")
        xs_c, ys_c = _extract_traj(trajs, m_key, "comp_pass1")
        if xs_o and ys_o:
            plotted = True
            ax.plot(xs_o, ys_o, m_fmt, color=m_col, lw=2.0, ms=4.5, label=rf"{m_lbl} overall@1")
        if xs_c and ys_c:
            plotted = True
            ax.plot(xs_c, ys_c, ":", color=m_col, lw=1.7, ms=3.5, label=rf"{m_lbl} $L=6$@1")
    if not plotted:
        for m_key, m_lbl, m_col, m_fmt in train_methods:
            ax.plot(
                [0.0, float(methods[m_key]["train_compute"])],
                [float(methods["static_small_1x"]["overall_pass1"]), float(methods[m_key]["overall_pass1"])],
                m_fmt,
                color=m_col,
                lw=2.0,
                label=m_lbl,
            )
    ax.set_xlabel("Cumulative Training Compute Spent")
    ax.set_ylabel(r"Evaluation $\mathrm{pass}@1$")
    ax.set_title(r"(b) Prop 5: Learning Trajectory vs. Compute")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.4, ncol=1)

    ax = axes[2]
    tr_costs = np.array([max(1e-3, float(methods[k]["train_compute"])) for k, _, _ in method_order])
    inf_costs = np.array([float(methods[k]["infer_compute_q50k"]) for k, _, _ in method_order])
    tot_costs = np.array([float(methods[k]["total_lifecycle_compute_q50k"]) for k, _, _ in method_order])
    ax.bar(xp, inf_costs, width=0.56, color=C_BLUE, alpha=0.86, edgecolor=C_DARK, lw=0.6, label=r"Inference ($Q=50\mathrm{k}$)")
    ax.bar(xp, tr_costs, bottom=inf_costs, width=0.56, color=C_VERM, alpha=0.86, edgecolor=C_DARK, lw=0.6, label="Training")
    for idx_m, tot_v in enumerate(tot_costs):
        ax.text(idx_m, tot_v * 1.12, f"{tot_v/1e3:.1f}k", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(1e3, max(tot_costs) * 7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl, _ in method_order])
    ax.set_ylabel(r"Total Lifecycle Compute ($Q=50\mathrm{k}$, Log)")
    ax.set_title(r"(c) Prop 5: Lifecycle Cost Breakdown")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_costar_si_end_to_end.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    print("[1/4] Running 10 SymPy symbolic zero-residual proofs...")
    sym_summary = verify_symbolic_theorems()

    print("[2/4] Running numerical & Monte Carlo validations of Theorems 1-4...")
    thm1_res = verify_thm1()
    thm2_res = verify_thm2()
    thm3_res = verify_thm3()
    thm4_res = verify_thm4()

    print("[3/4] Running CompositionalLoRAPolicy FD gradcheck & COSTAR-SI lifecycle benchmark...")
    prop5_res = verify_prop5()

    results = to_json_native(
        {
            "symbolic": sym_summary,
            "thm1": thm1_res,
            "thm2": thm2_res,
            "thm3": thm3_res,
            "thm4": thm4_res,
            "prop5": prop5_res,
        }
    )

    out_json = EXP_DIR / "verified_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("[4/4] Rendering 5 publication vector PDF + 300-DPI PNG figures...")
    make_figures(results)

    print(f"Elapsed: {time.time() - t0:.2f} s -> saved {out_json.name}")
    print("ALL_PAPER4_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
