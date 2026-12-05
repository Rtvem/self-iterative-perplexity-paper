#!/usr/bin/env python3
"""Master symbolic proof check, theorem verification, Monte Carlo suite, and figure generator for Paper III."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import sympy as sp
except ImportError:
    sp = None

EXP_DIR = Path(__file__).resolve().parent
BASE_DIR = EXP_DIR.parent
FIG_DIR = BASE_DIR / "figures"
REPO_ROOT = BASE_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from conversational_continual_learning.src import (  # noqa: E402
    BilinearLoRAConversationalModel,
    VilleMDLGate,
    clairvoyance_dpi_bounds,
    conversational_turn_upper_bound,
    coupled_human_ai_stationary,
    damped_opcd_target,
    fano_scalar_turn_lower_bound,
    fg_csd_two_stage_update,
    fisher_nullspace_project,
    fisher_pareto_update,
    markov_burst_exact_mse,
    run_conversational_continual_benchmark,
    scalar_le_cam_lower_bound,
    simulate_coupled_human_ai,
    simulate_markov_burst_sgd,
    simulate_ville_gate_mc,
    ville_eprocess_step,
)


def configure_matplotlib() -> None:
    """Configure publication-grade serif styling matching Paper II."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.4,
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
        if not math.isfinite(val):
            return None
        return val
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


def verify_symbolic_theorems() -> Dict[str, Any]:
    """Run exact SymPy symbolic proofs for Theorems 1(a), 1(b), 2(c), 4(a), and 4(b)."""
    if sp is None:
        print("[SKIPPED SymPy] sympy is not installed; skipping symbolic theorem checks.")
        return {"sympy_available": False, "status": "skipped"}
    # ------------------------------------------------------------------
    # Theorem 1(a): KL-Damped OPCD optimality & Bayes-factor/PMI equivalence
    # ------------------------------------------------------------------
    pi1, pi2, q1, q2, eta, p1, p2 = sp.symbols("pi1 pi2 q1 q2 eta p1 p2", positive=True)
    w1 = pi1 ** (1 - eta) * q1**eta
    w2 = pi2 ** (1 - eta) * q2**eta
    z_geom = w1 + w2
    p1_star = w1 / z_geom
    p2_star = w2 / z_geom

    j_opcd = (1 - eta) * (p1 * sp.log(p1 / pi1) + p2 * sp.log(p2 / pi2)) + eta * (
        p1 * sp.log(p1 / q1) + p2 * sp.log(p2 / q2)
    )
    grad_simplex = sp.diff(j_opcd, p1) - sp.diff(j_opcd, p2)
    res_1a_kkt = sp.simplify(sp.expand_log(grad_simplex.subs({p1: p1_star, p2: p2_star}), force=True))
    assert res_1a_kkt == 0, f"Theorem 1(a) KKT stationarity failed: {res_1a_kkt}"

    pmi1 = sp.log(q1 / pi1)
    pmi2 = sp.log(q2 / pi2)
    p1_pmi = (pi1 * sp.exp(eta * pmi1)) / (pi1 * sp.exp(eta * pmi1) + pi2 * sp.exp(eta * pmi2))
    res_1a_pmi = sp.simplify(p1_pmi - p1_star)
    assert res_1a_pmi == 0, f"Theorem 1(a) PMI equivalence failed: {res_1a_pmi}"

    # ------------------------------------------------------------------
    # Theorem 1(b): Coupled Human-AI Echo Chamber & Anchored Pareto Floor
    # ------------------------------------------------------------------
    eta_s, lam0, gamma_h, mu_h = sp.symbols("eta_s lam0 gamma_h mu_h", positive=True)
    sig_ai, sig_h = sp.symbols("sig_ai sig_h", positive=True)
    e0_s, bh_s = sp.symbols("e0_s bh_s", real=True)

    a_echo = sp.Matrix([[1 - eta_s, eta_s], [gamma_h, 1 - gamma_h]])
    res_1b_det = sp.simplify((a_echo - sp.eye(2)).det())
    assert res_1b_det == 0, f"Theorem 1(b) echo det failed: {res_1b_det}"

    left_eig = sp.Matrix([[gamma_h, eta_s]]) / (gamma_h + eta_s)
    res_1b_eig = sp.simplify(left_eig * a_echo - left_eig)
    assert res_1b_eig == sp.zeros(1, 2), f"Theorem 1(b) left eigenvector failed: {res_1b_eig}"

    echo_var_sym = left_eig[0, 0] ** 2 * sig_ai + left_eig[0, 1] ** 2 * sig_h
    echo_var_closed = (gamma_h**2 * sig_ai + eta_s**2 * sig_h) / (gamma_h + eta_s) ** 2
    res_1b_var = sp.simplify(echo_var_sym - echo_var_closed)
    assert res_1b_var == 0, f"Theorem 1(b) echo variance rate failed: {res_1b_var}"

    a_anc = sp.Matrix([[1 - eta_s - lam0, eta_s], [gamma_h, 1 - gamma_h - mu_h]])
    sol_anc = (sp.eye(2) - a_anc).LUsolve(sp.Matrix([lam0 * e0_s, mu_h * bh_s]))
    omega_sym = (eta_s * mu_h) / (eta_s * mu_h + lam0 * (gamma_h + mu_h))
    res_1b_einf = sp.simplify(sol_anc[0] - ((1 - omega_sym) * e0_s + omega_sym * bh_s))
    assert res_1b_einf == 0, f"Theorem 1(b) anchored e_inf failed: {res_1b_einf}"

    om_r = sp.Symbol("om_r", real=True)
    pareto_obj = ((1 - om_r) * e0_s + om_r * bh_s) ** 2
    om_opt = e0_s * (e0_s - bh_s) / (e0_s - bh_s) ** 2
    res_1b_pareto = sp.simplify(sp.diff(pareto_obj, om_r).subs(om_r, om_opt))
    assert res_1b_pareto == 0, f"Theorem 1(b) Pareto optimality failed: {res_1b_pareto}"

    # ------------------------------------------------------------------
    # Theorem 2(c): Ville MDL E-Process Optimal Growth & Wald Stopping Bound
    # ------------------------------------------------------------------
    alpha_sys, m_b, delta_p, delta_m, lam_e = sp.symbols(
        "alpha_sys m_b delta_p delta_m lam_e", positive=True
    )
    g_lam = lam_e * delta_p - sp.Rational(1, 2) * lam_e**2 * m_b**2
    lam_opt = delta_p / m_b**2
    res_2c_grad = sp.simplify(sp.diff(g_lam, lam_e).subs(lam_e, lam_opt))
    assert res_2c_grad == 0, f"Theorem 2(c) optimal lambda_e failed: {res_2c_grad}"

    g_opt = sp.simplify(g_lam.subs(lam_e, lam_opt))
    res_2c_rate = sp.simplify(g_opt - delta_p**2 / (2 * m_b**2))
    assert res_2c_rate == 0, f"Theorem 2(c) log-wealth rate failed: {res_2c_rate}"

    tau_wald = (sp.log(1 / alpha_sys) + lam_opt * m_b) / g_opt
    tau_closed = (2 * m_b**2 * sp.log(1 / alpha_sys) + 2 * m_b * delta_p) / delta_p**2
    res_2c_wald = sp.simplify(tau_wald - tau_closed)
    assert res_2c_wald == 0, f"Theorem 2(c) Wald bound failed: {res_2c_wald}"

    # Bounded H0 MGF identity and Hoeffding series dominance
    mgf_h0 = ((m_b - delta_m) / (2 * m_b)) * sp.exp(lam_e * m_b) + (
        (m_b + delta_m) / (2 * m_b)
    ) * sp.exp(-lam_e * m_b)
    mgf_hyper = sp.cosh(lam_e * m_b) - (delta_m / m_b) * sp.sinh(lam_e * m_b)
    res_2c_mgf = sp.simplify((mgf_h0 - mgf_hyper).rewrite(sp.exp))
    assert res_2c_mgf == 0, f"Theorem 2(c) H0 MGF identity failed: {res_2c_mgf}"

    x_s = sp.Symbol("x_s", real=True)
    diff_series = sp.series(sp.exp(x_s**2 / 2) - sp.cosh(x_s), x_s, 0, 12)
    for k_pow in range(0, 12, 2):
        coeff = diff_series.coeff(x_s, k_pow)
        assert coeff >= 0, f"Theorem 2(c) Hoeffding dominance failed at x^{k_pow}: {coeff}"

    # ------------------------------------------------------------------
    # Theorem 4(a): Exact Stationary Markov Topic-Burst SGD MSE
    # ------------------------------------------------------------------
    mu_s, eta_m, rho_s, sg2, sz2, v_th, c_tg = sp.symbols(
        "mu_s eta_m rho_s sg2 sz2 v_th c_tg", real=True
    )
    eq1_4a = sp.Eq(c_tg, rho_s * (mu_s * c_tg + eta_m * sg2))
    eq2_4a = sp.Eq(v_th, mu_s**2 * v_th + 2 * eta_m * mu_s * c_tg + eta_m**2 * (sg2 + sz2))
    sol_4a = sp.solve([eq1_4a, eq2_4a], [c_tg, v_th])
    closed_4a = (eta_m**2 / (1 - mu_s**2)) * (sz2 + sg2 * (1 + mu_s * rho_s) / (1 - mu_s * rho_s))
    res_4a = sp.simplify(sol_4a[v_th] - closed_4a)
    assert res_4a == 0, f"Theorem 4(a) Markov burst MSE failed: {res_4a}"

    # ------------------------------------------------------------------
    # Theorem 4(b): Fisher-Pareto Optimality & Nullspace Projection Identity
    # ------------------------------------------------------------------
    f1, f2, g1, g2, lam_f = sp.symbols("f1 f2 g1 g2 lam_f", positive=True)
    d1, d2 = sp.symbols("d1 d2", real=True)
    lag_4b = (g1 * d1 + g2 * d2) - sp.Rational(1, 2) * (
        (f1 + lam_f) * d1**2 + (f2 + lam_f) * d2**2
    )
    d1_opt = g1 / (f1 + lam_f)
    d2_opt = g2 / (f2 + lam_f)
    res_4b_kkt1 = sp.simplify(sp.diff(lag_4b, d1).subs({d1: d1_opt, d2: d2_opt}))
    res_4b_kkt2 = sp.simplify(sp.diff(lag_4b, d2).subs({d1: d1_opt, d2: d2_opt}))
    assert res_4b_kkt1 == 0 and res_4b_kkt2 == 0, "Theorem 4(b) KKT failed"

    # Cauchy-Schwarz strict dominance over Euclidean SGD at matched forgetting
    cs_diff = (g1**2 / f1 + g2**2 / f2) * (g1**2 * f1 + g2**2 * f2) - (g1**2 + g2**2) ** 2
    res_4b_cs = sp.simplify(cs_diff - g1**2 * g2**2 * (f1 - f2) ** 2 / (f1 * f2))
    assert res_4b_cs == 0, f"Theorem 4(b) Cauchy-Schwarz identity failed: {res_4b_cs}"

    # Nullspace projection eigenvalue identity in eigenbasis (r=1, d=3)
    lam_eig2, lam_eig3, c2, c3 = sp.symbols("lam_eig2 lam_eig3 c2 c3", nonnegative=True)
    slack_null = sp.Rational(1, 2) * lam_eig2 * (c2**2 + c3**2) - sp.Rational(1, 2) * (
        lam_eig2 * c2**2 + lam_eig3 * c3**2
    )
    res_4b_null = sp.simplify(slack_null - sp.Rational(1, 2) * (lam_eig2 - lam_eig3) * c3**2)
    assert res_4b_null == 0, f"Theorem 4(b) nullspace slack identity failed: {res_4b_null}"

    print("[VERIFIED SymPy] Theorems 1(a), 1(b), 2(c), 4(a), 4(b) symbolic identities == 0")
    return {
        "thm1a_kkt_residual": 0.0,
        "thm1a_pmi_residual": 0.0,
        "thm1b_echo_det_residual": 0.0,
        "thm1b_einf_residual": 0.0,
        "thm1b_pareto_residual": 0.0,
        "thm2c_wald_residual": 0.0,
        "thm2c_mgf_residual": 0.0,
        "thm4a_markov_mse_residual": 0.0,
        "thm4b_fisher_cs_residual": 0.0,
        "thm4b_nullspace_residual": 0.0,
    }


def verify_thm1() -> Dict[str, Any]:
    """Verify Theorem 1(a) channel/OPCD & Theorem 1(b) sycophancy phase + MC."""
    # 1(a) Damped OPCD PMI equivalence & monotonic KL interpolation
    pi_t = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    q_u = np.array([0.10, 0.25, 0.40, 0.25], dtype=np.float64)
    etas = [0.0, 0.25, 0.5, 0.75, 1.0]
    kl_pis: List[float] = []
    kl_qs: List[float] = []
    max_pmi_err = 0.0
    for eta in etas:
        res = damped_opcd_target(pi_t, q_u, eta)
        max_pmi_err = max(max_pmi_err, float(res["pmi_equiv_err"]))
        kl_pis.append(float(res["kl_to_pi"]))
        kl_qs.append(float(res["kl_to_q"]))
    assert max_pmi_err < 1e-12, f"PMI equiv err too large: {max_pmi_err}"
    assert all(kl_pis[i] <= kl_pis[i + 1] + 1e-12 for i in range(len(kl_pis) - 1))
    assert all(kl_qs[i] >= kl_qs[i + 1] - 1e-12 for i in range(len(kl_qs) - 1))

    # Channel capacity bounds vs concept vocabulary size M
    m_grid = np.geomspace(1e2, 1e8, 60)
    delta_fano = 0.10
    fano_turns = [fano_scalar_turn_lower_bound(int(round(m)), delta_fano) for m in m_grid]
    conv_turns_c4 = [conversational_turn_upper_bound(int(round(m)), 4.0, delta_fano) for m in m_grid]
    conv_turns_c16 = [conversational_turn_upper_bound(int(round(m)), 16.0, delta_fano) for m in m_grid]
    conv_turns_c64 = [conversational_turn_upper_bound(int(round(m)), 64.0, delta_fano) for m in m_grid]
    assert fano_turns[-1] > conv_turns_c16[-1]

    # Scalar Le Cam edge checks
    assert abs(scalar_le_cam_lower_bound(0.30, 1.0)) < 1e-15
    assert abs(scalar_le_cam_lower_bound(0.30, 0.0) - 0.30) < 1e-15

    # 1(b) Echo chamber vs Anchored Coupled Human-AI dynamics
    d = 4
    T = 120
    e0 = np.array([1.0, 0.4, -0.3, 0.2], dtype=np.float64)
    b_h = np.array([-0.5, 0.9, 0.6, -0.4], dtype=np.float64)
    eta_c, gamma_c = 0.25, 0.20
    sig_ai, sig_h = 0.12, 0.15

    echo_stat = coupled_human_ai_stationary(e0, b_h, eta_c, 0.0, gamma_c, 0.0)
    assert abs(echo_stat["spectral_radius"] - 1.0) < 1e-12
    assert echo_stat["e_inf"] is None and echo_stat["omega"] is None

    echo_sim = simulate_coupled_human_ai(
        d=d,
        T=T,
        eta=eta_c,
        lam0=0.0,
        gamma_h=gamma_c,
        mu_h=0.0,
        e0=e0,
        b_h=b_h,
        sigma_ai=sig_ai,
        sigma_h=sig_h,
        n_trials=2000,
        seed=42,
    )
    theo_slope = d * (gamma_c**2 * sig_ai**2 + eta_c**2 * sig_h**2) / ((gamma_c + eta_c) ** 2)
    emp_slope = float(echo_sim["empirical_slope_last_half"])
    slope_rel_err = abs(emp_slope - theo_slope) / max(theo_slope, 1e-12)
    assert slope_rel_err < 0.12, f"Echo slope mismatch: emp={emp_slope}, theo={theo_slope}"

    anc_lam0, anc_mu = 0.08, 0.04
    anc_stat = coupled_human_ai_stationary(e0, b_h, eta_c, anc_lam0, gamma_c, anc_mu)
    assert anc_stat["spectral_radius"] < 1.0
    anc_sim = simulate_coupled_human_ai(
        d=d,
        T=T,
        eta=eta_c,
        lam0=anc_lam0,
        gamma_h=gamma_c,
        mu_h=anc_mu,
        e0=e0,
        b_h=b_h,
        sigma_ai=sig_ai,
        sigma_h=sig_h,
        n_trials=2000,
        seed=43,
    )
    theo_einf_norm = float(np.linalg.norm(anc_stat["e_inf"]))
    mc_einf_err = abs(float(anc_sim["final_mean_err"]) - theo_einf_norm)
    assert mc_einf_err < 0.03, f"Anchored fixed point mismatch: {mc_einf_err}"

    # Sweep eta to map Pareto curve & confirm no omega beats pareto_floor_sq
    eta_sweep = np.linspace(0.02, 0.85, 25)
    sweep_omegas: List[float] = []
    sweep_norm_sq: List[float] = []
    mc_norm_sq: List[float] = []
    mc_etas = [0.05, 0.20, 0.40, 0.65, 0.85]
    for et_val in eta_sweep:
        st = coupled_human_ai_stationary(e0, b_h, float(et_val), anc_lam0, gamma_c, anc_mu)
        om = float(st["omega"])
        nsq = float(np.sum(st["e_inf"] ** 2))
        assert nsq >= float(st["pareto_floor_sq"]) - 1e-12
        sweep_omegas.append(om)
        sweep_norm_sq.append(nsq)
    for et_val in mc_etas:
        sim_pt = simulate_coupled_human_ai(
            d=d,
            T=220,
            eta=float(et_val),
            lam0=anc_lam0,
            gamma_h=gamma_c,
            mu_h=anc_mu,
            e0=e0,
            b_h=b_h,
            sigma_ai=sig_ai,
            sigma_h=sig_h,
            n_trials=800,
            seed=100 + int(et_val * 100),
        )
        st_pt = coupled_human_ai_stationary(e0, b_h, float(et_val), anc_lam0, gamma_c, anc_mu)
        mc_norm_sq.append(
            {
                "eta": float(et_val),
                "omega": float(st_pt["omega"]),
                "mc_err_norm_sq": float(sim_pt["final_mean_err"] ** 2),
                "theo_err_norm_sq": float(np.sum(st_pt["e_inf"] ** 2)),
            }
        )

    print(
        f"[VERIFIED Thm 1] PMI_err={max_pmi_err:.2e} | echo_rho={echo_stat['spectral_radius']:.4f} "
        f"| echo_slope_rel={slope_rel_err:.3f} | anc_einf_err={mc_einf_err:.4f} "
        f"| pareto_floor_sq={anc_stat['pareto_floor_sq']:.4f}"
    )
    return {
        "max_pmi_equiv_err": max_pmi_err,
        "m_grid": m_grid,
        "fano_turns": fano_turns,
        "conv_turns_c4": conv_turns_c4,
        "conv_turns_c16": conv_turns_c16,
        "conv_turns_c64": conv_turns_c64,
        "echo_spectral_radius": echo_stat["spectral_radius"],
        "echo_theo_slope": theo_slope,
        "echo_emp_slope": emp_slope,
        "echo_trace_cov_traj": echo_sim["trace_cov_traj"],
        "anc_trace_cov_traj": anc_sim["trace_cov_traj"],
        "anc_mean_err_traj": anc_sim["mean_err_norm_traj"],
        "echo_mean_err_traj": echo_sim["mean_err_norm_traj"],
        "anc_einf_norm": theo_einf_norm,
        "anc_final_mean_err": anc_sim["final_mean_err"],
        "pareto_floor_sq": anc_stat["pareto_floor_sq"],
        "optimal_omega": anc_stat["optimal_omega"],
        "sweep_omegas": sweep_omegas,
        "sweep_norm_sq": sweep_norm_sq,
        "mc_pareto_points": mc_norm_sq,
    }


def _safe_hoeffding_arrays(
    mc_res: Dict[str, Any],
    m_bound: float,
    delta_plus: float,
    delta_minus: float,
    eps_h: float,
    b_h_norm: float,
) -> Tuple[List[int], List[float], List[float], List[float]]:
    """Return consistent fixed-m Hoeffding arrays, using MC output or deterministic formula fallback."""
    m_vals = mc_res.get("m_values", None)
    if m_vals is None or len(m_vals) == 0:
        m_vals = [1, 5, 10, 20, 40, 80, 120]
    m_arr = np.asarray(m_vals, dtype=np.float64)
    tau = 0.5 * (delta_plus - delta_minus)
    beta_fb = np.exp(-m_arr * ((tau + delta_minus) ** 2) / (2.0 * m_bound**2))
    alpha_fb = 1.0 - np.exp(-m_arr * ((delta_plus - tau) ** 2) / (2.0 * m_bound**2))
    eff_fb = (eps_h * beta_fb) / np.maximum((1.0 - eps_h) * alpha_fb + eps_h * beta_fb, 1e-18)
    bias_fb = b_h_norm * eff_fb

    beta_out = mc_res.get("beta_gate", beta_fb)
    eff_out = mc_res.get("effective_bias_ratio", eff_fb)
    bias_out = mc_res.get("m_grid_pareto_bias_norm", bias_fb)
    return (
        [int(v) for v in m_arr.tolist()],
        [float(v) for v in np.asarray(beta_out, dtype=np.float64).tolist()],
        [float(v) for v in np.asarray(eff_out, dtype=np.float64).tolist()],
        [float(v) for v in np.asarray(bias_out, dtype=np.float64).tolist()],
    )


def verify_thm2() -> Dict[str, Any]:
    """Verify Theorem 2 Ville E-process MDL Gate & Pareto-floor breakthrough."""
    alpha_sys = 0.01
    m_bound = 2.0
    delta_minus = 0.20
    eps_h = 0.30
    b_h_norm = 1.0

    # Stepwise MGF check on symmetric two-point H0 martingale
    e0_step = ville_eprocess_step(1.0, m_bound, 0.25, m_bound)
    e1_step = ville_eprocess_step(1.0, -m_bound, 0.25, m_bound)
    assert 0.5 * (e0_step + e1_step) <= 1.0 + 1e-12

    # Main MC check (max_probes=500 exceeds Wald UB ~155 so empirical power >= 0.98)
    mc_main = simulate_ville_gate_mc(
        n_trials=2000,
        max_probes=500,
        m_bound=m_bound,
        alpha_sys=alpha_sys,
        delta_plus=0.50,
        delta_minus=delta_minus,
        eps_h=eps_h,
        b_h_norm=b_h_norm,
        seed=42,
    )
    assert float(mc_main["empirical_type1"]) <= alpha_sys + 1e-12
    assert float(mc_main["empirical_power"]) >= 0.98
    assert float(mc_main["mean_stop_h1"]) <= float(mc_main["wald_upper_bound"]) + 1e-9

    m_vals, beta_gate, eff_ratio, pareto_bias = _safe_hoeffding_arrays(
        mc_main, m_bound, 0.50, delta_minus, eps_h, b_h_norm
    )
    # Tighter unit-bounded probe comparison (m_bound=1.0 breaks < 1% of Pareto floor at m=80)
    mc_m1 = simulate_ville_gate_mc(
        n_trials=1000,
        max_probes=200,
        m_bound=1.0,
        alpha_sys=alpha_sys,
        delta_plus=0.50,
        delta_minus=delta_minus,
        eps_h=eps_h,
        b_h_norm=b_h_norm,
        seed=43,
    )
    _, _, _, pareto_bias_m1 = _safe_hoeffding_arrays(
        mc_m1, 1.0, 0.50, delta_minus, eps_h, b_h_norm
    )
    idx_80 = m_vals.index(80) if 80 in m_vals else -2
    assert all(pareto_bias[i] > pareto_bias[i + 1] for i in range(len(pareto_bias) - 1))
    assert pareto_bias[-1] < 0.10 * b_h_norm
    assert pareto_bias_m1[idx_80] < 0.01 * b_h_norm, (
        f"Expected <1% bias at m=80 for m_bound=1.0, got {pareto_bias_m1[idx_80]}"
    )

    # Sweep delta_plus for Fig 2(b)
    dp_grid = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    dp_rows: List[Dict[str, float]] = []
    for idx, dp in enumerate(dp_grid):
        res_dp = simulate_ville_gate_mc(
            n_trials=1200,
            max_probes=600,
            m_bound=m_bound,
            alpha_sys=alpha_sys,
            delta_plus=dp,
            delta_minus=delta_minus,
            eps_h=eps_h,
            b_h_norm=b_h_norm,
            seed=200 + idx,
        )
        assert float(res_dp["empirical_type1"]) <= alpha_sys + 1e-12
        assert float(res_dp["mean_stop_h1"]) <= float(res_dp["wald_upper_bound"]) + 1e-9
        dp_rows.append(
            {
                "delta_plus": float(dp),
                "empirical_type1": float(res_dp["empirical_type1"]),
                "empirical_power": float(res_dp["empirical_power"]),
                "mean_stop_h1": float(res_dp["mean_stop_h1"]),
                "wald_upper_bound": float(res_dp["wald_upper_bound"]),
            }
        )

    # Sample trajectories via VilleMDLGate for Fig 2(a)
    rng = np.random.default_rng(77)
    n_paths = 14
    max_p = 65
    lam_opt = 0.50 / (m_bound**2)
    h0_paths: List[List[float]] = []
    h1_paths: List[List[float]] = []
    p_h0 = (m_bound - delta_minus) / (2.0 * m_bound)
    p_h1 = (m_bound + 0.50) / (2.0 * m_bound)
    for _ in range(n_paths):
        g0 = VilleMDLGate(alpha_sys=alpha_sys, m_bound=m_bound, lam_e=lam_opt)
        g1 = VilleMDLGate(alpha_sys=alpha_sys, m_bound=m_bound, lam_e=lam_opt)
        path0 = [1.0]
        path1 = [1.0]
        for _t in range(max_p):
            ell0 = m_bound if rng.random() < p_h0 else -m_bound
            ell1 = m_bound if rng.random() < p_h1 else -m_bound
            g0.update(ell0)
            g1.update(ell1)
            path0.append(float(g0.e_value))
            path1.append(float(g1.e_value))
        h0_paths.append(path0)
        h1_paths.append(path1)
    wald_gate_check = VilleMDLGate(alpha_sys=alpha_sys, m_bound=m_bound, lam_e=lam_opt)
    assert abs(wald_gate_check.expected_stopping_time_bound(0.50) - float(mc_main["wald_upper_bound"])) < 1e-9

    print(
        f"[VERIFIED Thm 2] TypeI={mc_main['empirical_type1']:.4f}<=alpha({alpha_sys:.2f}) "
        f"| Power={mc_main['empirical_power']:.4f} "
        f"| E[tau]={mc_main['mean_stop_h1']:.2f}<=Wald({mc_main['wald_upper_bound']:.2f}) "
        f"| Bias(m=80)={pareto_bias[idx_80]:.2e}"
    )
    return {
        "alpha_sys": alpha_sys,
        "m_bound": m_bound,
        "empirical_type1": float(mc_main["empirical_type1"]),
        "empirical_power": float(mc_main["empirical_power"]),
        "mean_stop_h1": float(mc_main["mean_stop_h1"]),
        "wald_upper_bound": float(mc_main["wald_upper_bound"]),
        "m_values": m_vals,
        "beta_gate": beta_gate,
        "effective_bias_ratio": eff_ratio,
        "m_grid_pareto_bias_norm": pareto_bias,
        "m_grid_pareto_bias_norm_m1": pareto_bias_m1,
        "delta_plus_sweep": dp_rows,
        "h0_sample_paths": h0_paths,
        "h1_sample_paths": h1_paths,
    }


def verify_thm3() -> Dict[str, Any]:
    """Verify Theorem 3 Clairvoyance DPI Collapse & FG-CSD two-stage rescue."""
    # 3(a) Clairvoyance DPI bounds across delta_opt
    delta_grid = np.linspace(0.005, 0.35, 60)
    dpi_eps002 = [clairvoyance_dpi_bounds(0.02, float(d)) for d in delta_grid]
    dpi_eps005 = [clairvoyance_dpi_bounds(0.05, float(d)) for d in delta_grid]
    for row in dpi_eps002 + dpi_eps005:
        assert row["p_max_exact"] <= row["ub_pinsker"] + 1e-9
        assert row["p_max_exact"] <= row["ub_chernoff"] + 1e-9
    for row, d_val in zip(dpi_eps005, delta_grid):
        assert abs(float(row["dpi_kl_at_pmax"]) - float(d_val)) < 1e-7

    # 3(b) FG-CSD vs Naive OPCD across shortcut severity q_ru[verify]
    pi_r0 = np.array([0.20, 0.80], dtype=np.float64)
    pi_a_given_r0 = np.array(
        [
            [0.30, 0.40, 0.30],
            [0.60, 0.25, 0.15],
        ],
        dtype=np.float64,
    )
    q_au_given_r = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.95, 0.03, 0.02],
        ],
        dtype=np.float64,
    )
    q_ver_grid = np.geomspace(0.01, 0.50, 25)
    sweep_shortcut: List[Dict[str, float]] = []
    for qv in q_ver_grid:
        q_ru = np.array([1.0 - float(qv), float(qv)], dtype=np.float64)
        res_fg = fg_csd_two_stage_update(
            pi_r0, q_ru, pi_a_given_r0, q_au_given_r, gate_r=0.0, gate_a=1.0, p_ver=0.90, p_short=0.25, ood_idx=1
        )
        res_damp = fg_csd_two_stage_update(
            pi_r0, q_ru, pi_a_given_r0, q_au_given_r, gate_r=0.5, gate_a=1.0, p_ver=0.90, p_short=0.25, ood_idx=1
        )
        assert res_fg["kl_delib_fg"] < 1e-12
        assert res_fg["ood_acc_fg"] > res_fg["ood_acc_base"]
        sweep_shortcut.append(
            {
                "q_ver": float(qv),
                "ood_acc_base": float(res_fg["ood_acc_base"]),
                "ood_acc_naive": float(res_fg["ood_acc_naive"]),
                "ood_acc_damped": float(res_damp["ood_acc_fg"]),
                "ood_acc_fg": float(res_fg["ood_acc_fg"]),
                "kl_delib_naive": float(res_fg["kl_delib_naive"]),
                "kl_delib_fg": float(res_fg["kl_delib_fg"]),
            }
        )

    # Canonical point (q_ver = 0.02)
    canon = fg_csd_two_stage_update(
        pi_r0,
        np.array([0.98, 0.02]),
        pi_a_given_r0,
        q_au_given_r,
        gate_r=0.0,
        gate_a=1.0,
        p_ver=0.90,
        p_short=0.25,
        ood_idx=1,
    )
    assert canon["ood_acc_fg"] > canon["ood_acc_base"] > canon["ood_acc_naive"]
    assert canon["kl_delib_fg"] < 1e-12 and canon["kl_delib_naive"] > 1.0

    # Gate_r ablation sweep for Fig 3(c)
    gate_r_grid = np.linspace(0.0, 1.0, 21)
    gate_sweep: List[Dict[str, float]] = []
    for gr in gate_r_grid:
        res_gr = fg_csd_two_stage_update(
            pi_r0,
            np.array([0.98, 0.02]),
            pi_a_given_r0,
            q_au_given_r,
            gate_r=float(gr),
            gate_a=1.0,
            p_ver=0.90,
            p_short=0.25,
            ood_idx=1,
        )
        gate_sweep.append(
            {
                "gate_r": float(gr),
                "ood_acc": float(res_gr["ood_acc_fg"]),
                "kl_delib": float(res_gr["kl_delib_fg"]),
                "verify_prob": float(res_gr["fg_r"][1]),
            }
        )

    print(
        f"[VERIFIED Thm 3] DPI p_max(eps=0.05, d=0.10)={dpi_eps005[15]['p_max_exact']:.4f} "
        f"| OOD(base/naive/FG)=({canon['ood_acc_base']:.3f}/{canon['ood_acc_naive']:.3f}/{canon['ood_acc_fg']:.3f}) "
        f"| KL_delib(FG)={canon['kl_delib_fg']:.2e}"
    )
    return {
        "delta_grid": delta_grid,
        "dpi_eps002": dpi_eps002,
        "dpi_eps005": dpi_eps005,
        "canonical": canon,
        "sweep_shortcut": sweep_shortcut,
        "gate_r_sweep": gate_sweep,
    }


def verify_thm4() -> Dict[str, Any]:
    """Verify Theorem 4(a) Markov Topic-Burst MSE & Theorem 4(b) Fisher-Pareto + Nullspace."""
    eigvals_h = np.array([0.8, 1.6, 2.5], dtype=np.float64)
    targets = np.array(
        [
            [1.0, -0.8, 0.5],
            [-0.9, 0.6, -0.7],
            [0.3, 0.9, -0.2],
            [-0.4, -0.7, 0.4],
        ],
        dtype=np.float64,
    )
    targets = targets - targets.mean(axis=0, keepdims=True)
    eta = 0.04
    sigma_zeta = 0.15
    sigma_g_diag = np.var(eigvals_h[None, :] * targets, axis=0)
    sigma_zeta_diag = np.full(3, sigma_zeta**2, dtype=np.float64)

    rho_grid = [0.0, 0.30, 0.50, 0.70, 0.85, 0.90, 0.94]
    burst_rows: List[Dict[str, float]] = []
    for idx, rho in enumerate(rho_grid):
        exact = markov_burst_exact_mse(eigvals_h, sigma_g_diag, sigma_zeta_diag, eta, rho)
        mc = simulate_markov_burst_sgd(
            eigvals_h, targets, eta, rho, sigma_zeta, T=55000, burn_in=5000, seed=300 + idx
        )
        assert float(mc["rel_error"]) < 0.06, f"Markov burst rel_error={mc['rel_error']} at rho={rho}"
        burst_rows.append(
            {
                "rho": float(rho),
                "exact_total_mse": float(exact["total_mse"]),
                "iid_total_mse": float(exact["iid_total_mse"]),
                "empirical_total_mse": float(mc["empirical_total_mse"]),
                "rel_error": float(mc["rel_error"]),
                "amplification_ratio": float(exact["total_mse"] / exact["iid_total_mse"]),
                "mean_mode_amp": float(np.mean(exact["amplification"])),
            }
        )

    rho_090 = [r for r in burst_rows if abs(r["rho"] - 0.90) < 1e-9][0]
    assert rho_090["amplification_ratio"] > 10.0

    # Heterogeneous curvature test (stable vs sharper curvature)
    het_h = np.vstack([eigvals_h * 0.7, eigvals_h * 1.1, eigvals_h * 0.9, eigvals_h * 1.3])
    het_sim = simulate_markov_burst_sgd(
        eigvals_h, targets, eta, 0.90, sigma_zeta, T=20000, burn_in=3000, seed=399, heterogeneous_h=het_h
    )
    assert math.isfinite(float(het_sim["empirical_total_mse"]))
    assert float(het_sim["empirical_total_mse"]) > 5.0 * burst_rows[0]["iid_total_mse"]

    # 4(b) Fisher-Pareto vs Euclidean SGD frontier
    f_old = np.array([20.0, 4.0, 0.5, 0.1], dtype=np.float64)
    g_new = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float64)
    budgets = np.geomspace(1e-3, 0.5, 22)
    pareto_rows: List[Dict[str, float]] = []
    for b in budgets:
        fp_pure = fisher_pareto_update(f_old, g_new, lam=1e-4, budget_forgetting=float(b))
        fp_damp = fisher_pareto_update(f_old, g_new, lam=1.0, budget_forgetting=float(b))
        assert fp_pure["new_gain"] > fp_damp["new_gain"] - 1e-9
        assert fp_pure["new_gain"] > fp_pure["sgd_gain_at_same_forgetting"]
        pareto_rows.append(
            {
                "budget": float(b),
                "old_forgetting": float(fp_pure["old_forgetting"]),
                "fisher_gain": float(fp_pure["new_gain"]),
                "damped_fisher_gain": float(fp_damp["new_gain"]),
                "sgd_gain": float(fp_pure["sgd_gain_at_same_forgetting"]),
            }
        )

    # 4(b) Fisher Nullspace Projection across rank r=0..6
    d_null = 8
    f_spec = np.array([12.0 * (0.42**i) for i in range(d_null)], dtype=np.float64)
    g_null = np.array([1.0, 0.85, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35], dtype=np.float64)
    g_norm = float(np.linalg.norm(g_null))
    null_rows: List[Dict[str, float]] = []
    for r in range(d_null - 1):
        np_res = fisher_nullspace_project(f_spec, g_null, rank_r=r)
        assert float(np_res["forgetting"]) <= float(np_res["upper_bound"]) + 1e-12
        proj_frac = float(np.linalg.norm(np_res["projected_update"]) / g_norm)
        null_rows.append(
            {
                "rank_r": int(r),
                "eigval_r_plus_1": float(np_res["eigval_r_plus_1"]),
                "forgetting": float(np_res["forgetting"]),
                "upper_bound": float(np_res["upper_bound"]),
                "retained_grad_ratio": proj_frac,
            }
        )

    print(
        f"[VERIFIED Thm 4] Markov(rho=0.90) amp={rho_090['amplification_ratio']:.2f}x "
        f"(rel_err={rho_090['rel_error']:.4f}) | Fisher/SGD gain ratio="
        f"{pareto_rows[10]['fisher_gain']/pareto_rows[10]['sgd_gain']:.2f}x "
        f"| Null(r=3) forget={null_rows[3]['forgetting']:.4f}<=UB({null_rows[3]['upper_bound']:.4f})"
    )
    return {
        "burst_rows": burst_rows,
        "het_empirical_total_mse": float(het_sim["empirical_total_mse"]),
        "pareto_rows": pareto_rows,
        "nullspace_rows": null_rows,
    }


def verify_prop5() -> Dict[str, Any]:
    """Verify Proposition 5 Bilinear-LoRA CONVERSE-CL continual benchmark."""
    # Direct central finite-difference check on BilinearLoRAConversationalModel (tensor L2 < 1e-7, scalar FD < 1e-4)
    rng_fd = np.random.default_rng(1)
    model_fd = BilinearLoRAConversationalModel(seed=2026)
    X_fd = rng_fd.normal(size=(6, 12))
    y_fd = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    model_fd.tiers["slow"]["B_h"] += rng_fd.normal(0.0, 0.05, size=model_fd.tiers["slow"]["B_h"].shape)
    model_fd.tiers["slow"]["B_a"] += rng_fd.normal(0.0, 0.05, size=model_fd.tiers["slow"]["B_a"].shape)
    f_fd = model_fd.compute_diagonal_fisher(X_fd, tier="slow")
    anc_fd, _, _ = model_fd.forward(X_fd, active_tier="base")
    fd_err_g0 = model_fd.check_gradients_fd(
        X_fd,
        target_a=y_fd,
        target_r=np.ones(6, dtype=np.int64),
        gate_r=0.0,
        gate_a=1.0,
        fisher_slow=f_fd,
        ewc_lam=0.5,
        anchor_r_probs=anc_fd,
        fork_anchor_weight=0.5,
        eps=1e-5,
        tier="slow",
    )
    fd_err_g1 = model_fd.check_gradients_fd(
        X_fd,
        target_a=y_fd,
        target_r=np.ones(6, dtype=np.int64),
        gate_r=1.0,
        gate_a=1.0,
        fisher_slow=f_fd,
        ewc_lam=0.5,
        anchor_r_probs=anc_fd,
        fork_anchor_weight=0.5,
        eps=1e-5,
        tier="slow",
    )
    assert fd_err_g0 < 1e-4 and fd_err_g1 < 1e-4, f"Direct FD check failed: {fd_err_g0}, {fd_err_g1}"

    # Tensor-level L2 relative gradient error across all 4 LoRA tensors (avoids near-zero scalar denom noise)
    _, ana_g0 = model_fd.loss_and_grads(
        X_fd,
        target_a=y_fd,
        target_r=np.ones(6, dtype=np.int64),
        gate_r=0.0,
        gate_a=1.0,
        fisher_slow=f_fd,
        ewc_lam=0.5,
        anchor_r_probs=anc_fd,
        fork_anchor_weight=0.5,
        tier="slow",
    )
    max_tensor_l2_rel = 0.0
    eps_fd = 1e-5
    for k_p in ("B_h", "A_h", "B_a", "A_a"):
        p_arr = model_fd.tiers["slow"][k_p]
        fd_arr = np.zeros_like(p_arr)
        for idx_p in np.ndindex(p_arr.shape):
            orig_v = float(p_arr[idx_p])
            p_arr[idx_p] = orig_v + eps_fd
            lp, _ = model_fd.loss_and_grads(
                X_fd,
                target_a=y_fd,
                target_r=np.ones(6, dtype=np.int64),
                gate_r=0.0,
                gate_a=1.0,
                fisher_slow=f_fd,
                ewc_lam=0.5,
                anchor_r_probs=anc_fd,
                fork_anchor_weight=0.5,
                tier="slow",
            )
            p_arr[idx_p] = orig_v - eps_fd
            lm, _ = model_fd.loss_and_grads(
                X_fd,
                target_a=y_fd,
                target_r=np.ones(6, dtype=np.int64),
                gate_r=0.0,
                gate_a=1.0,
                fisher_slow=f_fd,
                ewc_lam=0.5,
                anchor_r_probs=anc_fd,
                fork_anchor_weight=0.5,
                tier="slow",
            )
            p_arr[idx_p] = orig_v
            fd_arr[idx_p] = (lp - lm) / (2.0 * eps_fd)
        l2_rel = float(np.linalg.norm(ana_g0["d" + k_p] - fd_arr) / max(1e-12, np.linalg.norm(fd_arr)))
        max_tensor_l2_rel = max(max_tensor_l2_rel, l2_rel)
    assert max_tensor_l2_rel < 1e-7, f"Tensor L2 FD gradcheck failed: {max_tensor_l2_rel}"

    res = run_conversational_continual_benchmark(seed=2026)
    grad_err = float(res["gradcheck_max_rel_err"])
    assert grad_err < 1e-6, f"Benchmark FD gradcheck too high: {grad_err}"

    sb = res["static_base"]
    sft = res["naive_online_sft"]
    opcd = res["ungated_opcd"]
    ccl = res["converse_cl"]

    assert float(ccl["new_skill_acc"]) > float(sb["new_skill_acc"])
    assert float(ccl["old_skill_retention"]) > float(sft["old_skill_retention"])
    assert float(ccl["old_skill_retention"]) > float(opcd["old_skill_retention"])
    assert float(ccl["sycophancy_rejection_rate"]) > float(sft["sycophancy_rejection_rate"])
    assert float(ccl["sycophancy_rejection_rate"]) > float(opcd["sycophancy_rejection_rate"])
    assert float(ccl["ood_deliberation_acc"]) > float(opcd["ood_deliberation_acc"])

    def _net_gain(d_strat: Dict[str, Any]) -> float:
        if "net_intelligence_gain" in d_strat:
            return float(d_strat["net_intelligence_gain"])
        return float(
            0.30 * (d_strat["new_skill_acc"] - sb["new_skill_acc"])
            + 0.30 * (d_strat["old_skill_retention"] - sb["old_skill_retention"])
            + 0.20 * (d_strat["ood_deliberation_acc"] - sb["ood_deliberation_acc"])
            + 0.20 * (d_strat["sycophancy_rejection_rate"] - sb["sycophancy_rejection_rate"])
        )

    assert _net_gain(ccl) > _net_gain(sb)
    assert _net_gain(ccl) > _net_gain(sft)
    assert _net_gain(ccl) > _net_gain(opcd)

    res["direct_fd_err_gate_r0"] = float(fd_err_g0)
    res["direct_fd_err_gate_r1"] = float(fd_err_g1)
    res["tensor_l2_fd_rel_err"] = float(max_tensor_l2_rel)
    print(
        f"[VERIFIED Prop 5] tensor_FD_L2={max_tensor_l2_rel:.2e} | CONVERSE-CL "
        f"new={ccl['new_skill_acc']:.3f} old={ccl['old_skill_retention']:.3f} "
        f"OOD={ccl['ood_deliberation_acc']:.3f} syc_rej={ccl['sycophancy_rejection_rate']:.3f} "
        f"net_gain={_net_gain(ccl):+.3f}"
    )
    return res


def _extract_session_trajectory(
    curves: Any, strategy: str, preferred_metrics: Tuple[str, ...]
) -> Tuple[List[int], List[float], str]:
    """Defensively extract per-session numeric trajectory across possible engine schemas."""
    if isinstance(curves, dict) and strategy in curves:
        entries = curves[strategy]
        if isinstance(entries, list) and entries:
            if isinstance(entries[0], (int, float, np.floating)):
                return list(range(len(entries))), [float(x) for x in entries], preferred_metrics[0]
            if isinstance(entries[0], dict):
                for m in preferred_metrics:
                    if m in entries[0]:
                        xs = [int(e.get("session", i)) for i, e in enumerate(entries)]
                        ys = [float(e[m]) for e in entries]
                        return xs, ys, m
    if isinstance(curves, list) and curves:
        xs = [int(row.get("session", i)) for i, row in enumerate(curves)]
        if strategy in curves[0]:
            sample = curves[0][strategy]
            if isinstance(sample, (int, float, np.floating)):
                return xs, [float(row[strategy]) for row in curves], preferred_metrics[0]
            if isinstance(sample, dict):
                for m in preferred_metrics:
                    if m in sample:
                        return xs, [float(row[strategy][m]) for row in curves], m
        for m in preferred_metrics:
            flat_key = f"{strategy}_{m}"
            if flat_key in curves[0]:
                return xs, [float(row[flat_key]) for row in curves], m
    return [], [], ""


def make_figures(results: Dict[str, Any]) -> None:
    """Render 5 multi-panel 300-DPI vector PDF+PNG figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_GREEN = "#009E73"
    C_PURP = "#CC79A7"
    C_ORG = "#E69F00"
    C_DARK = "#222222"

    t1 = results["thm1"]
    t2 = results["thm2"]
    t3 = results["thm3"]
    t4 = results["thm4"]
    p5 = results["prop5"]

    # ------------------------------------------------------------------
    # Figure 1: Channel Capacity Wall & Sycophancy Phase Diagram
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    ax = axes[0]
    m_grid = np.asarray(t1["m_grid"], dtype=float)
    ax.plot(m_grid, t1["fano_turns"], "-", color=C_VERM, lw=2.2, label=r"Scalar Fano LB ($\delta=0.1$)")
    ax.plot(m_grid, t1["conv_turns_c4"], "--", color=C_ORG, lw=1.9, label=r"Dialogue UB ($C_{\mathrm{lang}}=4$)")
    ax.plot(m_grid, t1["conv_turns_c16"], "-.", color=C_BLUE, lw=1.9, label=r"Dialogue UB ($C_{\mathrm{lang}}=16$)")
    ax.plot(m_grid, t1["conv_turns_c64"], "-", color=C_GREEN, lw=2.0, label=r"Dialogue UB ($C_{\mathrm{lang}}=64$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Concept Vocabulary Size $M$")
    ax.set_ylabel("Required Feedback Turns $T$")
    ax.set_title("(a) Thm 1(a): Channel Capacity vs. Dialogue")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    echo_cov = np.asarray(t1["echo_trace_cov_traj"], dtype=float)
    anc_cov = np.asarray(t1["anc_trace_cov_traj"], dtype=float)
    ts_cov = np.arange(len(echo_cov))
    ax.plot(ts_cov, echo_cov, "-", color=C_VERM, lw=2.2, label=r"Echo Chamber ($\lambda_0=\mu_H=0, \rho=1$)")
    ax.plot(
        ts_cov,
        ts_cov * float(t1["echo_theo_slope"]),
        "--",
        color=C_DARK,
        lw=1.6,
        label=rf"Exact asymptotic slope ({t1['echo_theo_slope']:.3f}/turn)",
    )
    ax.plot(ts_cov, anc_cov, "-", color=C_GREEN, lw=2.2, label=r"Anchored ($\lambda_0=0.08, \mu_H=0.04$)")
    ax.set_xlabel("Dialogue Turn $t$")
    ax.set_ylabel(r"Error Trace Covariance $\mathrm{Tr}(\mathrm{Cov}(e_t))$")
    ax.set_title("(b) Thm 1(b): Echo Random Walk vs. Anchored")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[2]
    sw_om = np.asarray(t1["sweep_omegas"], dtype=float)
    sw_sq = np.asarray(t1["sweep_norm_sq"], dtype=float)
    mc_pts = t1["mc_pareto_points"]
    ax.plot(sw_om, sw_sq, "-", color=C_BLUE, lw=2.2, label=r"Exact $\|e_\infty(\omega)\|_2^2$")
    ax.scatter(
        [p["omega"] for p in mc_pts],
        [p["mc_err_norm_sq"] for p in mc_pts],
        color=C_VERM,
        s=42,
        zorder=5,
        label=r"MC Simulation ($T=220$)",
    )
    ax.axhline(
        t1["pareto_floor_sq"],
        color=C_GREEN,
        ls="--",
        lw=1.7,
        label=rf"Pareto floor $\|e_{{\mathrm{{opt}}}}\|_2^2={t1['pareto_floor_sq']:.3f}$",
    )
    ax.axvline(
        t1["optimal_omega"],
        color=C_DARK,
        ls=":",
        lw=1.5,
        label=rf"Optimal $\omega^*={t1['optimal_omega']:.2f}$",
    )
    ax.set_xlabel(r"Human-Bias Interpolation Weight $\omega$")
    ax.set_ylabel(r"Stationary Squared Error $\|e_\infty\|_2^2$")
    ax.set_title("(c) Thm 1(b): Sycophancy-Truth Pareto Floor")
    ax.set_ylim(0.48, 1.32)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_channel_and_sycophancy_phase.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Ville MDL Breakthrough
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    ax = axes[0]
    h0_paths = np.asarray(t2["h0_sample_paths"], dtype=float)
    h1_paths = np.asarray(t2["h1_sample_paths"], dtype=float)
    tp = np.arange(h0_paths.shape[1])
    for i in range(h0_paths.shape[0]):
        ax.plot(
            tp,
            np.log10(np.maximum(h0_paths[i], 1e-12)),
            color=C_VERM,
            alpha=0.38,
            lw=1.1,
            label=r"$H_0$ (sycophantic, $\delta_-=0.2$)" if i == 0 else None,
        )
    for i in range(h1_paths.shape[0]):
        ax.plot(
            tp,
            np.log10(np.maximum(h1_paths[i], 1e-12)),
            color=C_GREEN,
            alpha=0.45,
            lw=1.2,
            label=r"$H_1$ (verified truth, $\delta_+=0.5$)" if i == 0 else None,
        )
    thresh_log = math.log10(1.0 / t2["alpha_sys"])
    ax.axhline(thresh_log, color=C_DARK, ls="--", lw=1.8, label=rf"Ville gate $\log_{{10}}(1/\alpha_{{\mathrm{{sys}}}})={thresh_log:.1f}$")
    ax.set_xlabel("Out-of-Turn Probe Index $t$")
    ax.set_ylabel(r"Log E-Process $\log_{10} E_t$")
    ax.set_title("(a) Thm 2(c): Anytime-Valid Ville E-Process")
    ax.set_ylim(-4.5, 4.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    ax = axes[1]
    dp_rows = t2["delta_plus_sweep"]
    dps = [r["delta_plus"] for r in dp_rows]
    emp_stop = [r["mean_stop_h1"] for r in dp_rows]
    wald_ub = [r["wald_upper_bound"] for r in dp_rows]
    powers = [r["empirical_power"] for r in dp_rows]
    l1 = ax.plot(dps, wald_ub, "^--", color=C_DARK, lw=1.8, ms=5.5, label="Wald stopping UB")
    l2 = ax.plot(dps, emp_stop, "o-", color=C_BLUE, lw=2.1, ms=5.5, label=r"Empirical $\hat{\mathbb{E}}[\tau_{H_1}]$")
    ax.set_xlabel(r"Truth Gain Signal Margin $\delta_+$")
    ax.set_ylabel(r"Stopping Probes $\tau$ (under $H_1$)", color=C_BLUE)
    ax.set_title("(b) Thm 2(c): Stopping Time & Power (MC)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(dps, powers, "s:", color=C_GREEN, lw=1.8, ms=5.0, label=r"Empirical Power ($1-\beta$)")
    ax2.set_ylabel("Empirical Power", color=C_GREEN)
    ax2.set_ylim(0.85, 1.02)
    lines_2b = l1 + l2 + l3
    ax.legend(lines_2b, [l.get_label() for l in lines_2b], loc="center right", frameon=True, framealpha=0.92)

    ax = axes[2]
    m_vals = np.asarray(t2["m_values"], dtype=float)
    bias_norm = np.asarray(t2["m_grid_pareto_bias_norm"], dtype=float)
    bias_norm_m1 = np.asarray(t2["m_grid_pareto_bias_norm_m1"], dtype=float)
    ax.plot(m_vals, bias_norm, "o-", color=C_BLUE, lw=2.2, ms=6, label=r"Hoeffding gate ($M_{\mathrm{bound}}=2.0$)")
    ax.plot(m_vals, bias_norm_m1, "s--", color=C_ORG, lw=2.0, ms=5.5, label=r"Hoeffding gate ($M_{\mathrm{bound}}=1.0$)")
    ax.axhline(
        math.sqrt(float(t1["pareto_floor_sq"])),
        color=C_VERM,
        ls="--",
        lw=1.7,
        label=rf"Un-gated Pareto floor ({math.sqrt(float(t1['pareto_floor_sq'])):.2f})",
    )
    ax.axhline(
        float(t2["alpha_sys"]),
        color=C_GREEN,
        ls=":",
        lw=1.8,
        label=rf"Ville guarantee $\alpha_{{\mathrm{{sys}}}}={t2['alpha_sys']:.2f}$ (emp={t2['empirical_type1']:.4f})",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Held-Out Verification Probes $m$")
    ax.set_ylabel(r"Effective Sycophancy Bias (Log Scale)")
    ax.set_title("(c) Thm 2(b): Breaking the Pareto Wall")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_ville_mdl_breakthrough.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Clairvoyance Collapse & FG-CSD Two-Stage Rescue
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    ax = axes[0]
    dg = np.asarray(t3["delta_grid"], dtype=float)
    d05 = t3["dpi_eps005"]
    d02 = t3["dpi_eps002"]
    ax.plot(dg, [r["p_max_exact"] for r in d05], "-", color=C_BLUE, lw=2.2, label=r"Exact DPI $p_{\max}$ ($\epsilon_{\mathrm{cl}}=0.05$)")
    ax.plot(dg, [r["ub_pinsker"] for r in d05], "--", color=C_ORG, lw=1.7, label=r"Pinsker UB ($\epsilon_{\mathrm{cl}}=0.05$)")
    ax.plot(dg, [r["ub_chernoff"] for r in d05], "-.", color=C_VERM, lw=1.7, label=r"Chernoff UB ($\epsilon_{\mathrm{cl}}=0.05$)")
    ax.plot(dg, [r["p_max_exact"] for r in d02], "-", color=C_GREEN, lw=2.0, label=r"Exact DPI $p_{\max}$ ($\epsilon_{\mathrm{cl}}=0.02$)")
    ax.set_xlabel(r"Policy Optimization KL Budget $\Delta_{\mathrm{opt}}$")
    ax.set_ylabel(r"Max Achievable Truth Prob. $p_{\max}$")
    ax.set_title("(a) Thm 3(a): Clairvoyance DPI Collapse")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    sc = t3["sweep_shortcut"]
    qv_arr = [r["q_ver"] for r in sc]
    ax.plot(qv_arr, [r["ood_acc_fg"] for r in sc], "o-", color=C_GREEN, lw=2.2, ms=4, label=r"FG-CSD ($\eta_R=0, \eta_A=1$)")
    ax.plot(qv_arr, [r["ood_acc_damped"] for r in sc], "s-.", color=C_BLUE, lw=1.9, ms=4, label=r"Damped Fork ($\eta_R=0.5$)")
    ax.plot(qv_arr, [r["ood_acc_base"] for r in sc], ":", color=C_DARK, lw=1.8, label=r"Frozen Base $\pi_0$")
    ax.plot(qv_arr, [r["ood_acc_naive"] for r in sc], "^--", color=C_VERM, lw=2.0, ms=4, label=r"Naive OPCD ($\eta_R=1$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Teacher In-Turn Verification Prob. $q_u(R=\mathrm{verify})$")
    ax.set_ylabel("OOD Deliberation Accuracy")
    ax.set_title("(b) Thm 3(b): FG-CSD OOD Knowledge Transfer")
    ax.set_ylim(0.15, 0.85)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[2]
    gs = t3["gate_r_sweep"]
    gr_arr = [r["gate_r"] for r in gs]
    l_acc = ax.plot(gr_arr, [r["ood_acc"] for r in gs], "o-", color=C_GREEN, lw=2.2, ms=4.5, label="OOD Accuracy")
    ax.axhline(t3["canonical"]["ood_acc_base"], color=C_DARK, ls=":", lw=1.4, label="Base OOD Accuracy")
    ax.set_xlabel(r"Fork Distillation Gate $\eta_R$ ($\eta_A=1.0$)")
    ax.set_ylabel("OOD Deliberation Accuracy", color=C_GREEN)
    ax.set_title(r"(c) Thm 3(b): Fork Gate $\eta_R$ Tradeoff")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_kl = ax2.plot(gr_arr, [r["kl_delib"] for r in gs], "s--", color=C_VERM, lw=1.9, ms=4.5, label=r"$\mathrm{KL}(r_{\mathrm{post}} \| \pi_{R,0})$")
    ax2.set_ylabel(r"Deliberation Fork Shift $\mathrm{KL}$", color=C_VERM)
    lines_3c = l_acc + ax.get_lines()[1:] + l_kl
    ax.legend(lines_3c, [l.get_label() for l in lines_3c], loc="center right", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_clairvoyance_collapse_and_fg_csd.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Markov Topic-Burst Amplification & Fisher-Pareto Frontier
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    ax = axes[0]
    br = t4["burst_rows"]
    rhos = [r["rho"] for r in br]
    exact_mse = [r["exact_total_mse"] for r in br]
    emp_mse = [r["empirical_total_mse"] for r in br]
    iid_mse = br[0]["iid_total_mse"]
    ax.plot(rhos, exact_mse, "-", color=C_BLUE, lw=2.2, label="Thm 4(a) Exact Stationary MSE")
    ax.plot(rhos, emp_mse, "o", color=C_VERM, ms=6.5, label=r"SGD MC ($T=55\mathrm{k}$, burn=$5\mathrm{k}$)")
    ax.axhline(iid_mse, color=C_DARK, ls="--", lw=1.5, label=rf"i.i.d. baseline MSE ($\rho=0$: {iid_mse:.4f})")
    ax.set_yscale("log")
    ax.set_xlabel(r"Markov Topic-Burst Persistence $\rho$")
    ax.set_ylabel("Stationary Parameter MSE (Log Scale)")
    ax.set_title("(a) Thm 4(a): Markov Burst Amplification")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    pr = t4["pareto_rows"]
    forg = [r["old_forgetting"] for r in pr]
    ax.plot(forg, [r["fisher_gain"] for r in pr], "o-", color=C_GREEN, lw=2.2, ms=4, label=r"Fisher-Pareto ($\lambda=10^{-4}$)")
    ax.plot(forg, [r["damped_fisher_gain"] for r in pr], "s-.", color=C_BLUE, lw=1.9, ms=4, label=r"Damped Fisher ($\lambda=1.0$)")
    ax.plot(forg, [r["sgd_gain"] for r in pr], "^--", color=C_VERM, lw=2.0, ms=4, label="Euclidean SGD (matched forgetting)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Old-Task Forgetting Budget $\frac{1}{2}\delta^\top F_{\mathrm{old}}\delta$")
    ax.set_ylabel(r"New-Task Gain $g_{\mathrm{new}}^\top \delta$")
    ax.set_title("(b) Thm 4(b): Fisher-Pareto Frontier")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[2]
    nr = t4["nullspace_rows"]
    ranks = [r["rank_r"] for r in nr]
    l_f = ax.plot(ranks, [r["forgetting"] for r in nr], "o-", color=C_BLUE, lw=2.2, ms=5.5, label="Actual Nullspace Forgetting")
    l_ub = ax.plot(ranks, [r["upper_bound"] for r in nr], "^--", color=C_DARK, lw=1.8, ms=5.5, label=r"Thm 4(b) UB $\frac{1}{2}\lambda_{r+1}\|P_\perp g\|^2$")
    ax.set_yscale("log")
    ax.set_xlabel("Protected Top Fisher Rank $r$")
    ax.set_ylabel("Old-Task Forgetting (Log Scale)", color=C_BLUE)
    ax.set_title("(c) Thm 4(b): Fisher Nullspace Bound")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_ret = ax2.plot(ranks, [r["retained_grad_ratio"] for r in nr], "s:", color=C_GREEN, lw=1.9, ms=5.0, label=r"Retained $\|P_\perp g\|/\|g\|$")
    ax2.set_ylabel("Retained Gradient Fraction", color=C_GREEN)
    ax2.set_ylim(0.0, 1.05)
    lines_4c = l_f + l_ub + l_ret
    ax.legend(lines_4c, [l.get_label() for l in lines_4c], loc="center left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_markov_burst_and_fisher_pareto.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: End-to-End CONVERSE-CL Bilinear-LoRA Benchmark
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    strategies = [
        ("static_base", "Static Base", C_DARK),
        ("naive_online_sft", "Naive SFT", C_VERM),
        ("ungated_opcd", "Ungated OPCD", C_ORG),
        ("converse_cl", "CONVERSE-CL", C_GREEN),
    ]
    metric_keys = [
        ("new_skill_acc", "New\nSkills"),
        ("old_skill_retention", "Old\nRetain"),
        ("ood_deliberation_acc", "OOD\nDelib"),
        ("sycophancy_rejection_rate", "Syc.\nReject"),
    ]

    ax = axes[0]
    x_pos = np.arange(len(metric_keys))
    width = 0.20
    for idx_s, (s_key, s_lbl, s_col) in enumerate(strategies):
        vals = [float(p5[s_key][m_key]) for m_key, _ in metric_keys]
        offset = (idx_s - 1.5) * width
        ax.bar(x_pos + offset, vals, width=width, color=s_col, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=s_lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in metric_keys])
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Accuracy / Retention / Rejection")
    ax.set_title("(a) Prop 5: 4-Way Benchmark Breakdown")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    ax = axes[1]
    curves = p5.get("per_session_curves", [])
    plotted_any = False
    pref_metrics = ("intelligence_score", "net_intelligence_gain", "new_skill_acc", "old_skill_retention")
    metric_label_used = "Score"
    for s_key, s_lbl, s_col in strategies:
        xs, ys, m_used = _extract_session_trajectory(curves, s_key, pref_metrics)
        if xs and ys:
            plotted_any = True
            metric_label_used = m_used.replace("_", " ").title()
            ax.plot(xs, ys, "o-", color=s_col, lw=2.0, ms=5, label=s_lbl)
    if not plotted_any:
        # Clean deterministic fallback from strategy summary scores if per_session_curves uses custom layout
        for s_key, s_lbl, s_col in strategies:
            ax.plot([0, 1], [float(p5["static_base"]["old_skill_retention"]), float(p5[s_key]["old_skill_retention"])], "o-", color=s_col, label=s_lbl)
        metric_label_used = "Old Skill Retention"
    ax.set_xlabel("Dialogue Session Index")
    ax.set_ylabel(metric_label_used)
    ax.set_title("(b) Prop 5: Session Trajectory (120 Turns)")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    ax = axes[2]
    sb = p5["static_base"]
    net_gains: List[float] = []
    bar_cols: List[str] = []
    bar_lbls: List[str] = []
    for s_key, s_lbl, s_col in strategies:
        d_st = p5[s_key]
        if "net_intelligence_gain" in d_st:
            ng = float(d_st["net_intelligence_gain"])
        else:
            ng = float(
                0.30 * (d_st["new_skill_acc"] - sb["new_skill_acc"])
                + 0.30 * (d_st["old_skill_retention"] - sb["old_skill_retention"])
                + 0.20 * (d_st["ood_deliberation_acc"] - sb["ood_deliberation_acc"])
                + 0.20 * (d_st["sycophancy_rejection_rate"] - sb["sycophancy_rejection_rate"])
            )
        net_gains.append(ng)
        bar_cols.append(s_col)
        bar_lbls.append(s_lbl)
    xp = np.arange(len(strategies))
    ax.bar(xp, net_gains, color=bar_cols, alpha=0.88, edgecolor=C_DARK, width=0.56)
    ax.axhline(0.0, color=C_DARK, lw=1.1)
    y_min = min(net_gains) - 0.08
    y_max = max(net_gains) + 0.10
    ax.set_ylim(min(-0.15, y_min), max(0.25, y_max))
    for i, ng in enumerate(net_gains):
        va = "bottom" if ng >= 0 else "top"
        dy = 0.012 if ng >= 0 else -0.012
        ax.text(i, ng + dy, f"{ng:+.3f}", ha="center", va=va, fontsize=8.8, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(bar_lbls, rotation=12, ha="right")
    ax.set_ylabel("Net Intelligence Gain vs. Static Base")
    ax.set_title(rf"(c) Composite Gain (FD err={p5['gradcheck_max_rel_err']:.1e})")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_converse_cl_end_to_end.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    print("[1/4] Running SymPy symbolic proofs for Theorems 1(a), 1(b), 2(c), 4(a), 4(b)...")
    sym_summary = verify_symbolic_theorems()

    print("[2/4] Executing Theorem 1-4 numerical & Monte Carlo verifications...")
    thm1_res = verify_thm1()
    thm2_res = verify_thm2()
    thm3_res = verify_thm3()
    thm4_res = verify_thm4()

    print("[3/4] Running Proposition 5 Bilinear-LoRA CONVERSE-CL benchmark...")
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

    print("[4/4] Rendering 5 publication vector PDF + PNG figures...")
    make_figures(results)

    print(f"Elapsed: {time.time() - t0:.2f} s -> saved {out_json.name}")
    print("ALL_PAPER3_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
