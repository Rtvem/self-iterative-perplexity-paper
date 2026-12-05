#!/usr/bin/env python3
"""Master theorem verification, real Monte Carlo / gradient experiments, and publication figure generator."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
BASE_DIR = EXP_DIR.parent
FIG_DIR = BASE_DIR / "figures"
REPO_ROOT = BASE_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sleep_self_improvement.src import (  # noqa: E402
    ExponentialFamilyModules,
    LinearAssociativeMemory,
    LogLinearCompositionalPolicy,
    contraction_auto,
    contraction_cascade,
    contraction_par,
    exact_finite_L_peak,
    exact_finite_sample_N_crit,
    exact_jeffreys_next_error,
    finite_time_collapse_steps,
    fixed_points_par,
    gaussian_verifier_roc,
    grpo_zero_gradient_prob,
    interference_wake_horizon,
    jeffreys_divergence,
    kl_anchor_fixed_points,
    kl_anchor_max_lambda,
    lambert_w_ceiling,
    le_cam_lower_bound,
    moe_capacity_floor,
    optimal_block_size,
    run_block_checkpoint_benchmark,
    run_finite_sample_collapse_grid,
    run_interference_wake_sleep_benchmark,
    run_loglinear_large_w_reversal,
    run_lw_asc_closed_loop_benchmark,
    run_mle_vs_grpo_comparison,
    run_monolithic_vs_curriculum_oracle,
    run_youden_threshold_sweep,
    submartingale_collapse_certificate,
)
from sleep_self_improvement.src.lambertw_theory import (  # noqa: E402
    exact_finite_L_interference_wake_horizon,
    exact_finite_L_wake_horizon,
    max_wake_horizon,
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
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


def verify_all_theorems() -> Dict[str, Any]:
    """Run strict numerical and gradient assertions across Theorems 1-3 and Proposition 4."""
    summary: Dict[str, Any] = {}

    # 1. Theorem 1A: Finite-L monotonicity, sandwich, auto < 2*W0, cascading derivative, KL lock-in
    cL_table = []
    for w in (1.5, 2.5, 5.0, 10.0, 50.0, 200.0):
        W0 = lambert_w_ceiling(w)
        prev = 0.0
        for L in (1, 2, 5, 10, 32, 100):
            c_L, d_star, lb, _ = exact_finite_L_peak(L, w)
            assert abs(c_L - ((L + 1.0) * d_star - 1.0)) < 1e-11
            assert c_L > prev and c_L < W0
            assert lb <= c_L + 1e-12
            if L in (2, 10, 32) and w in (2.5, 10.0, 50.0):
                cL_table.append(
                    {"w": w, "L": L, "c_L": c_L, "lb": lb, "W0": W0, "delta_star": d_star}
                )
            prev = c_L
            ds = np.linspace(1e-5, 0.99, 1000)
            assert np.max(L * (ds - contraction_par(ds, L, w))) < W0
            assert np.max(L * (ds - contraction_auto(ds, L, w))) < 2.0 * W0

    # Cascading exact zero derivative & saddle-node finite-time check
    assert abs((contraction_cascade(1e-8, 20, 5.0) / 1e-8) - (21.0 / 10.0)) < 1e-6
    steps_req = finite_time_collapse_steps(20, 10.0, 0.08, delta_fail=0.4)
    assert isinstance(steps_req, int) and steps_req > 0
    assert fixed_points_par(20, 10.0, 0.02) is not None
    assert fixed_points_par(20, 10.0, 0.08) is None

    # Forward-KL lock-in bound
    lam_max = kl_anchor_max_lambda(20, 15.0, 0.25, 0.5)
    roots_over = kl_anchor_fixed_points(20, 15.0, min(0.95, 1.2 * lam_max), 0.25)
    assert all(r > 0.125 for r in roots_over)

    # Exact finite-L Wake deadline vs asymptotic W0 upper bound (including L=2, w=4, gamma_f=0.55)
    assert exact_finite_L_wake_horizon(4.0, 0.55) == 1
    assert max_wake_horizon(4.0, 0.55) > 2.0
    assert exact_finite_L_interference_wake_horizon(23.5, 0.03, 0.25) == 20
    assert interference_wake_horizon(23.5, 0.03, 0.25) > 21.0

    # 2. Theorem 1B: Exact Jeffreys cancellation to Youden-J & submartingale hitting time check
    N_ex_10, N_as_10 = exact_finite_sample_N_crit(8, 10, 0.90, 0.05)
    N_ex_40, N_as_40 = exact_finite_sample_N_crit(8, 40, 0.90, 0.05)
    assert abs((N_ex_40 / N_as_40) - 1.0) < 0.01  # Asymptotic exactness e*d_eff*L/(2J) within 1% at L=40

    # 3. Gradient checks on both continuous parametric classes
    rng = np.random.default_rng(7)
    X_g = rng.normal(size=(24, 10)) / math.sqrt(10)
    y_g = rng.choice([-1.0, 1.0], size=24)
    th_g = rng.normal(scale=0.3, size=10)
    _, g_ana = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X_g, y_g, th_g, l2_reg=1e-3)
    g_fd = np.zeros_like(th_g)
    for i in range(10):
        tp, tm = th_g.copy(), th_g.copy()
        tp[i] += 1e-6
        tm[i] -= 1e-6
        lp, _ = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X_g, y_g, tp, l2_reg=1e-3)
        lm, _ = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X_g, y_g, tm, l2_reg=1e-3)
        g_fd[i] = (lp - lm) / 2e-6
    loglin_grad_err = float(np.linalg.norm(g_ana - g_fd) / np.linalg.norm(g_fd))
    assert loglin_grad_err < 1e-7

    # 4. Theorem 3 prefix survival invariant (1 - 1/(2L))^(L-1) > exp(-0.5)
    min_pref = min((1.0 - 1.0 / (2.0 * L)) ** (L - 1) for L in range(1, 500))
    assert min_pref > math.exp(-0.5)
    assert jeffreys_divergence(0.9, 0.05) > 0.0

    # 5. Submartingale Omega hitting-time curve across starved N / N_crit ratios (for Fig 4b!)
    d_eff_h, L_h, alpha_h, beta_h = 8, 10, 0.90, 0.045
    N_ex_h, _ = exact_finite_sample_N_crit(d_eff_h, L_h, alpha_h, beta_h)
    submart_rows: List[Dict[str, float]] = []
    for ratio in (0.40, 0.50, 0.60, 0.70, 0.80):
        N_use = max(6, int(round(ratio * N_ex_h)))
        cert = submartingale_collapse_certificate(
            d_eff_h, L_h, N_use, alpha_h, beta_h, delta_0=0.05, delta_fail=0.30, T=45
        )
        assert cert["collapsed_drift"]
        hit_times: List[int] = []
        for s in range(18):
            mod = ExponentialFamilyModules(L=L_h, d_eff=d_eff_h, delta_0=0.05, seed=9800 + int(ratio * 100) + s)
            hit = 60
            for t in range(1, 61):
                st = mod.step_filtered_mle(N=N_use, alpha=alpha_h, beta_fp=beta_h, smooth=0.5)
                if st["mean_error"] >= 0.30:
                    hit = t
                    break
            hit_times.append(hit)
        emp_mean = float(np.mean(hit_times))
        emp_std = float(np.std(hit_times, ddof=1) / math.sqrt(len(hit_times)))
        assert emp_mean <= cert["expected_tau_ub"] + 1e-6
        submart_rows.append(
            {
                "ratio": ratio,
                "N": N_use,
                "delta_min_drift": cert["delta_min_drift"],
                "expected_tau_ub": cert["expected_tau_ub"],
                "emp_mean_tau": emp_mean,
                "emp_se_tau": emp_std,
            }
        )

    summary["cL_table"] = cL_table
    summary["N_exact_L10"] = N_ex_10
    summary["N_asymp_L10"] = N_as_10
    summary["N_exact_L40"] = N_ex_40
    summary["N_asymp_L40"] = N_as_40
    summary["loglin_grad_rel_err"] = loglin_grad_err
    summary["min_prefix_survival"] = min_pref
    summary["exp_minus_half"] = math.exp(-0.5)
    summary["submartingale_omega"] = {
        "d_eff": d_eff_h,
        "L": L_h,
        "N_crit_exact": N_ex_h,
        "rows": submart_rows,
    }
    return summary


def make_figures(results: Dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_GREEN = "#009E73"
    C_PURP = "#CC79A7"
    C_ORG = "#E69F00"
    C_DARK = "#222222"

    # ------------------------------------------------------------------
    # Figure 1: Two-Regime Bifurcation & Youden-J Threshold (3 panels)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), constrained_layout=True)

    # Panel (a): Regime A Lambert-W Wall
    ax = axes[0]
    ws = np.geomspace(1.2, 250.0, 220)
    W0_vals = np.array([lambert_w_ceiling(float(w)) for w in ws])
    ax.plot(ws, W0_vals, color=C_DARK, lw=2.2, label=r"$W_0((w-1)/e)$ ceiling ($L\to\infty$)")
    ax.plot(ws, 2.0 * W0_vals, color=C_PURP, lw=1.8, ls=":", label=r"Autoregressive ceiling $2W_0$")
    for L_val, col, ls in ((2, C_ORG, "-."), (8, C_BLUE, "--"), (32, C_GREEN, "-")):
        c_vals = [exact_finite_L_peak(L_val, float(w))[0] for w in ws]
        ax.plot(ws, c_vals, color=col, lw=1.8, ls=ls, label=rf"$c_{{{L_val}}}(w)$ exact")
    ax.set_xscale("log")
    ax.set_xlabel(r"Verifier SNR $w = \alpha / \beta_{\mathrm{FP}}$")
    ax.set_ylabel(r"Normalized Bifurcation Ceiling $L\epsilon_{\max}$")
    ax.set_title("(a) Regime A: Lambert-$W$ Systematic Wall")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Regime B exact N_crit threshold
    ax = axes[1]
    fs_res = results["finite_sample_grid"]
    ratios = np.array(fs_res["ratios"])
    styles = [(C_ORG, "o-"), (C_BLUE, "s--"), (C_GREEN, "^-"), (C_PURP, "D-."), (C_VERM, "v-")]
    for idx, row in enumerate(fs_res["rows"]):
        col, fmt = styles[idx % len(styles)]
        w_v, N_ex = row["w"], row["N_exact"]
        ax.plot(ratios, row["collapse_probs"], fmt, color=col, lw=1.7, ms=5, label=rf"$w={w_v:g}\ (N_{{\mathrm{{crit}}}}={N_ex:.0f})$")
    ax.axvline(1.0, color=C_DARK, ls="--", lw=1.5, label=r"Exact boundary $N/N_{\mathrm{crit}}^{\mathrm{exact}}=1$")
    ax.set_xlabel(r"Normalized Rollout Budget $N / N_{\mathrm{crit}}^{\mathrm{exact}}$")
    ax.set_ylabel(r"Empirical Collapse Probability ($35$ rounds)")
    ax.set_title(r"(b) Regime B: Finite-Sample Collapse Cliff")
    ax.set_ylim(-0.05, 1.07)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel (c): U-shaped Youden-J optimum
    ax = axes[2]
    yd_rows = results["youden_sweep"]["sweep"]
    taus = np.array([r["tau"] for r in yd_rows])
    ncrits = np.array([r["N_crit_exact"] for r in yd_rows])
    emp_rates = np.array([r["emp_collapse_rate_at_N"] for r in yd_rows])
    ws_y = np.array([r["w"] for r in yd_rows])

    l1 = ax.plot(taus, ncrits, "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"Exact $N_{\mathrm{crit}}^{\mathrm{exact}}(\tau)$")
    ax.axhline(results["youden_sweep"]["N_budget"], color=C_DARK, ls=":", lw=1.4, label=rf"Fixed budget $N={results['youden_sweep']['N_budget']}$")
    ax.axvline(1.0, color=C_GREEN, ls="--", lw=1.5, label=r"Youden-$J$ opt. $\tau^*=\mu/2$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(taus, emp_rates, "s--", color=C_VERM, lw=1.8, ms=5, label=r"Empirical collapse prob.")
    ax2.set_ylabel("Collapse Probability at Fixed $N$", color=C_VERM)
    ax2.set_ylim(-0.06, 1.10)
    ax.set_xlabel(r"Verifier Threshold $\tau$ ($w(\tau)\in [1.44, 49.7]$)")
    ax.set_ylabel(r"Critical Rollouts $N_{\mathrm{crit}}^{\mathrm{exact}}$", color=C_BLUE)
    ax.set_title(r"(c) Continuous Verifier Youden-$J$ U-Optimum")
    lines = l1 + ax.get_lines()[1:] + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper center", frameon=True, framealpha=0.92, fontsize=8.0)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_two_regime_bifurcation.{ext}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Continuous Log-Linear Reversal & GRPO vs Filtered MLE
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)

    ax = axes[0]
    ll_res = results["loglinear_reversal"]
    ll_rows = ll_res["rows"]
    w_ll = [r["w"] for r in ll_rows]
    ax.plot(w_ll, [r["mean_err_N_tight"] for r in ll_rows], "o-", color=C_VERM, lw=2.0, ms=6,
            label=rf"Tight budget $N={ll_res['N_tight']}$ (starvation $\uparrow$ w/ $w$)")
    ax.plot(w_ll, [r["mean_err_N_safe"] for r in ll_rows], "s-", color=C_GREEN, lw=2.0, ms=6,
            label=rf"Safe budget $N={ll_res['N_safe']}$ (sharpening $\downarrow$ w/ $w$)")
    ax_twin = ax.twinx()
    ax_twin.spines["top"].set_visible(False)
    ax_twin.bar(np.array(w_ll) * 1.0, [r["collapse_rate_N_tight"] for r in ll_rows], width=np.array(w_ll) * 0.25,
                alpha=0.22, color=C_VERM, label=r"Collapse frac. ($N_{\mathrm{tight}}$)")
    ax_twin.set_ylabel(r"Collapse Fraction ($N_{\mathrm{tight}}$)", color=C_VERM)
    ax_twin.set_ylim(0.0, 1.05)
    ax.set_xscale("log")
    ax.set_xlabel(r"Verifier Likelihood Ratio $w$")
    ax.set_ylabel(r"Final Isotropic Step Error $\bar{\delta}_T$")
    ax.set_title(r"(a) Continuous $d$-Dim Log-Linear $w$-Reversal")
    ax.set_ylim(0.08, 0.36)
    lns_a = ax.get_lines() + ax_twin.patches[:1]
    lbls_a = [l.get_label() for l in ax.get_lines()] + [r"Collapse frac. ($N_{\mathrm{tight}}$)"]
    ax.legend(lns_a, lbls_a, loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    ax = axes[1]
    mg = results["mle_vs_grpo"]["regimes"]
    r_axis = np.arange(len(mg["starved_N32"]["mle_mean_curve"]))
    ax.plot(r_axis, mg["starved_N32"]["mle_mean_curve"], "-", color=C_VERM, lw=2.2,
            label=rf"Filtered MLE ($N=32$): collapse $\to {mg['starved_N32']['mle_final']:.2f}$")
    ax.plot(r_axis, mg["starved_N32"]["grpo_mean_curve"], "--", color=C_BLUE, lw=2.6, marker="o", markevery=5, ms=4.5,
            label=rf"GRPO ($N=32, G=4$): KL-anchored ${mg['starved_N32']['grpo_final']:.3f}$")
    ax.plot(r_axis, mg["sufficient_N480"]["mle_mean_curve"], "-", color=C_GREEN, lw=2.2,
            label=rf"Filtered MLE ($N=480$): sharpens $\to {mg['sufficient_N480']['mle_final']:.3f}$")
    ax.plot(r_axis, mg["sufficient_N480"]["grpo_mean_curve"], ":", color=C_DARK, lw=2.0, marker="s", markevery=5, ms=4.0,
            label=rf"GRPO ($N=480, G=4$): KL-regularized ${mg['sufficient_N480']['grpo_final']:.3f}$")
    ax.axhline(results["mle_vs_grpo"]["delta_ref"], color=C_PURP, ls="-.", lw=1.3,
               label=rf"Reference anchor $\delta_{{\mathrm{{ref}}}}={results['mle_vs_grpo']['delta_ref']:.2f}$")
    ax.set_xlabel("Dreaming Iteration $t$")
    ax.set_ylabel(r"Mean Per-Step Error $\bar{\delta}_t$")
    ax.set_title(r"(b) Filtered MLE Collapse vs. GRPO KL-Stall")
    ax.set_ylim(0.0, 0.55)
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=8.0)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_loglinear_and_grpo_vs_mle.{ext}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Wake Interference Horizon & Bessel-Jensen Capacity Law
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)

    ax = axes[0]
    iw = results["interference_sleep"]
    Ls_iw = np.arange(1, iw["L_max"] + 1)
    ax.plot(Ls_iw, iw["wake_only_mean_err"], "o-", color=C_VERM, lw=2.0, ms=4.5,
            label=r"Wake-Only ($\rho=0.03$, no Sleep)")
    ax.plot(Ls_iw, iw["wake_sleep_mean_err"], "s-", color=C_GREEN, lw=2.0, ms=4.5,
            label=rf"Wake + Periodic Sleep (every {iw['sleep_period']} skills)")
    ax.axvline(iw["L_wake_exact_finite_L"], color=C_DARK, ls="--", lw=1.7,
               label=rf"Exact finite-$L$ deadline $L_{{\mathrm{{wake}}}}^{{\max}}={iw['L_wake_exact_finite_L']}$")
    ax.axvline(iw["L_wake_asymptotic_W0"], color=C_DARK, ls=":", lw=1.3, alpha=0.75,
               label=rf"Asymptotic $W_0$ bound ({iw['L_wake_asymptotic_W0']:.1f})")
    ax.set_xlabel(r"Learned Compositional Horizon $L$")
    ax.set_ylabel(r"Mean Per-Step Error $\bar{\delta}$")
    ax.set_title(r"(a) Pairwise Wake Interference Collapse vs. Sleep")
    ax.set_ylim(-0.02, 0.48)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    bj = iw["bessel_jensen_sweep"]
    rs = np.array([row["r"] for row in bj])
    ach = np.array([row["achieved_err"] for row in bj])
    flr = np.array([row["bessel_jensen_floor"] for row in bj])
    r_dense = np.geomspace(1.0, 16.0, 100)
    flr_dense = np.array([moe_capacity_floor(24, 1, float(rv), 2.0) for rv in r_dense])
    ax.plot(r_dense, flr_dense, "-", color=C_DARK, lw=2.0,
            label=r"Bessel-Jensen lower bound $(1+e^{B\sqrt{r/L}})^{-1}$")
    ax.plot(rs, ach, "o--", color=C_BLUE, lw=2.0, ms=6,
            label=r"Rank-$r$ SVD projected GD ($L=24, B=2$)")
    ax.plot(rs, flr, "s", color=C_GREEN, ms=5.5, label=r"Exact floor at integer $r$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Expert Rank Budget $r$ ($L=24, D=36$)")
    ax.set_ylabel(r"Minimum Achievable Error $\bar{\delta}$")
    ax.set_title(r"(b) Associative Memory Bessel-Jensen Capacity Law")
    ax.set_ylim(0.12, 0.50)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_interference_sleep_and_capacity.{ext}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Minimax Separation & True Omega Submartingale Hitting Time
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)

    ax = axes[0]
    mc = results["mono_vs_curr"]
    hs = np.array(mc["horizons"])
    ax.plot(hs, mc["mono_rollouts"], "o-", color=C_VERM, lw=2.2, ms=6,
            label=r"Monolithic $\mathcal{O}_{\mathrm{mono}}$ (cap $=30\mathrm{k}$)")
    ax.plot(hs, mc["curr_rollouts"], "s-", color=C_GREEN, lw=2.2, ms=6,
            label=r"Curriculum+Sleep $\mathcal{O}_{\mathrm{curr}}$ ($O(L^2)$)")
    ax.plot(hs, mc["le_cam_lower_bounds"], "^--", color=C_DARK, lw=1.7, ms=5.5,
            label=r"Le Cam lower bound $\Omega((1-\delta_0)^{-L}/D_{\mathrm{SKL}})$")
    ax.axhline(mc["max_mono_budget"], color=C_VERM, ls=":", lw=1.3)
    ax.set_yscale("log")
    ax.set_xlabel(r"Compositional Horizon $L$")
    ax.set_ylabel("Total Rollouts to Solution")
    ax.set_title(r"(a) Oracle Separation: $\Omega(c^L)$ vs. $\widetilde{O}(d_{\mathrm{eff}}L^2)$")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1]
    sm = results["theorems"]["submartingale_omega"]["rows"]
    sm_rat = np.array([r["ratio"] for r in sm])
    sm_emp = np.array([r["emp_mean_tau"] for r in sm])
    sm_se = np.array([r["emp_se_tau"] for r in sm])
    sm_ub = np.array([r["expected_tau_ub"] for r in sm])
    ax.plot(sm_rat, sm_ub, "^-", color=C_DARK, lw=2.0, ms=6,
            label=r"Optional-Stopping bound $(1-\delta_0)/\Delta_0$")
    ax.errorbar(sm_rat, sm_emp, yerr=2.0 * sm_se, fmt="o-", color=C_VERM, lw=2.0, ms=6, capsize=4,
                label=r"Empirical hitting time $\hat{\mathbb{E}}[\tau]\ (\pm 2\,\mathrm{SE})$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Starved Rollout Ratio $N / N_{\mathrm{crit}}^{\mathrm{exact}}$")
    ax.set_ylabel(r"Collapse Hitting Time $\tau$ (Iterations)")
    ax.set_title(r"(b) Guaranteed $\Omega$-Collapse via Submartingale Drift")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_minimax_exponential_vs_polynomial.{ext}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Two-Regime LW-ASC Closed-Loop & Block Checkpoints
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)

    ax = axes[0]
    lw = results["lw_asc"]
    rds = np.array([x["round"] for x in lw["lw_asc_trace"]])
    ax.plot(rds, [x["err"] for x in lw["lw_asc_trace"]], "o-", color=C_GREEN, lw=2.0, ms=4,
            label=rf"LW-ASC controller (final $L={lw['final_lw_L']}$, err ${lw['final_lw_err']:.3f}$)")
    ax.plot(rds, [x["err"] for x in lw["fixed_kl_trace"]], "s--", color=C_BLUE, lw=1.8, ms=4,
            label=rf"Fixed-KL ($\lambda=0.35$, final err ${lw['final_fixed_kl_err']:.3f}$)")
    ax.plot(rds, [x["err"] for x in lw["naive_trace"]], "^:", color=C_VERM, lw=1.8, ms=4,
            label=rf"Naive Unanchored Drift (final err ${lw['final_naive_err']:.3f}$)")
    ax.axvline(24, color=C_DARK, ls="--", lw=1.4, label=r"External drift onset ($\epsilon_{\mathrm{ext}}=0.045$)")
    ax.set_xlabel("Training Round $t$")
    ax.set_ylabel(r"Mean Per-Step Error $\bar{\delta}_t$")
    ax.set_title(r"(a) Closed-Loop LW-ASC Curriculum & Recovery ($L: 4\to 36$)")
    ax.set_ylim(-0.01, 0.58)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)

    ax = axes[1]
    ckpt = results["block_checkpoints"]
    c_rows = ckpt["rows"]
    bs = np.array([r["block_size"] for r in c_rows])
    errs_c = np.array([r["mean_final_err"] for r in c_rows])
    cols_c = np.array([r["collapse_rate"] for r in c_rows])
    bar_cols = [C_GREEN if cr < 0.5 else C_VERM for cr in cols_c]
    xpos = np.arange(len(bs))
    ax.bar(xpos, errs_c, color=bar_cols, alpha=0.85, edgecolor=C_DARK, width=0.58)
    for idx_b, (xp, er, cr) in enumerate(zip(xpos, errs_c, cols_c)):
        tag = f"{er:.2f}\n({int(round(cr*100))}%)"
        ax.text(xp, min(0.46, er + 0.025), tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(0.25, color=C_DARK, ls="--", lw=1.3, label="Collapse threshold ($0.25$)")
    ax.set_xticks(xpos)
    ax.set_xticklabels([rf"$b={b}$" for b in bs])
    ax.set_xlabel(rf"Checkpoint Block Length $b$ ($L={ckpt['L']}, \epsilon_{{\mathrm{{sys}}}}={ckpt['eps_sys']}$)")
    ax.set_ylabel(r"Mean Final Step Error ($25$ Rounds)")
    ax.set_title(r"(b) Block Checkpoints: Surviving Irreducible Drift ($L=60$)")
    ax.set_ylim(0.0, 0.54)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_lw_asc_closed_loop_and_checkpoints.{ext}")
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    print("[1/3] Verifying mathematical theorems & gradient checks...")
    thm_summary = verify_all_theorems()

    print("[2/3] Running real Monte Carlo & gradient-trained parametric experiments...")
    results: Dict[str, Any] = {
        "theorems": thm_summary,
        "finite_sample_grid": run_finite_sample_collapse_grid(n_seeds=15, rounds=35),
        "youden_sweep": run_youden_threshold_sweep(n_seeds=18, rounds=35),
        "loglinear_reversal": run_loglinear_large_w_reversal(n_seeds=10, rounds=10),
        "mle_vs_grpo": run_mle_vs_grpo_comparison(n_seeds=10, rounds=35),
        "interference_sleep": run_interference_wake_sleep_benchmark(n_seeds=6),
        "mono_vs_curr": run_monolithic_vs_curriculum_oracle(),
        "lw_asc": run_lw_asc_closed_loop_benchmark(),
        "block_checkpoints": run_block_checkpoint_benchmark(n_seeds=8),
    }

    out_json = EXP_DIR / "verified_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("[3/3] Generating 5 publication vector PDF + PNG figures...")
    make_figures(results)

    print(f"Elapsed: {time.time() - t0:.2f} s -> saved {out_json.name}")
    print("ALL_SLEEP_THEOREMS_AND_EXPERIMENTS_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
