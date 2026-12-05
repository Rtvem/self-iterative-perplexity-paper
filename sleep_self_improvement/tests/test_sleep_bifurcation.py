"""Comprehensive mathematical, gradient-check, and empirical unit tests for Paper II."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT_PARENT = Path(__file__).resolve().parents[2]
if str(ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(ROOT_PARENT))

from sleep_self_improvement.src import (  # noqa: E402
    ExponentialFamilyModules,
    LWASCConfig,
    LWASCController,
    LinearAssociativeMemory,
    LogLinearCompositionalPolicy,
    clopper_pearson_interval,
    contraction_auto,
    contraction_cascade,
    contraction_par,
    estimate_verifier_snr_lcb,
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
    max_wake_horizon,
    min_moe_capacity,
    moe_capacity_floor,
    optimal_block_size,
    submartingale_collapse_certificate,
    youden_j,
)
from sleep_self_improvement.src.lambertw_theory import (  # noqa: E402
    exact_finite_L_interference_wake_horizon,
    exact_finite_L_wake_horizon,
)


class TestTheorem1RegimeA(unittest.TestCase):
    """Verify exact non-asymptotic Lambert-W bifurcation and KL lock-in laws."""

    def test_finite_L_monotonicity_and_closed_form_sandwich(self) -> None:
        for w in (1.5, 2.5, 10.0, 100.0, 1000.0):
            W0 = lambert_w_ceiling(w)
            c1 = (math.sqrt(w) - 1.0) / (math.sqrt(w) + 1.0)
            prev_c = 0.0
            for L in (1, 2, 5, 12, 30, 80, 200):
                c_L, d_star, lb, W0_ret = exact_finite_L_peak(L, w)
                self.assertAlmostEqual(W0, W0_ret, places=12)
                self.assertGreater(d_star, 0.0)
                self.assertLess(d_star, 1.0)
                # Exact algebraic peak identity c_L = (L + 1)*delta_star - 1
                self.assertAlmostEqual(c_L, (L + 1.0) * d_star - 1.0, places=11)
                self.assertGreater(c_L, prev_c)
                self.assertLess(c_L, W0)
                self.assertLessEqual(lb, c_L + 1e-12)
                if L == 1:
                    self.assertAlmostEqual(c_L, c1, places=12)
                prev_c = c_L

    def test_saddle_node_dichotomy_and_finite_time_collapse(self) -> None:
        L, w = 20, 10.0
        c_L, d_star, _, _ = exact_finite_L_peak(L, w)
        eps_safe = 0.7 * (c_L / L)
        fps = fixed_points_par(L, w, eps_safe)
        self.assertIsNotNone(fps)
        d_low, d_crit = fps  # type: ignore[misc]
        self.assertLess(0.0, d_low)
        self.assertLess(d_low, d_star)
        self.assertLess(d_star, d_crit)
        self.assertLess(d_crit, 1.0)
        self.assertTrue(math.isinf(finite_time_collapse_steps(L, w, eps_safe)))

        eps_bad = 1.2 * (c_L / L)
        self.assertIsNone(fixed_points_par(L, w, eps_bad))
        bound_steps = finite_time_collapse_steps(L, w, eps_bad, delta_fail=0.4)
        # Simulate exact trajectory starting from oracle delta_0 = 0
        d = 0.0
        for step in range(bound_steps):
            d = min(1.0, contraction_par(d, L, w) + eps_bad)
        self.assertGreaterEqual(d, 0.4)

    def test_autoregressive_and_cascading_cot_bounds(self) -> None:
        for w in (1.5, 4.0, 25.0, 200.0):
            W0 = lambert_w_ceiling(w)
            for L in (2, 10, 50):
                ds = np.linspace(1e-5, 0.99, 1500)
                par_diff = L * (ds - contraction_par(ds, L, w))
                auto_diff = L * (ds - contraction_auto(ds, L, w))
                self.assertLess(float(np.max(par_diff)), W0)
                self.assertLess(float(np.max(auto_diff)), 2.0 * W0)
        # Cascading derivative at 0 equals (L + 1) / (2 * w)
        L, w = 15, 4.0
        eps = 1e-8
        deriv_fd = contraction_cascade(eps, L, w) / eps
        self.assertAlmostEqual(deriv_fd, (L + 1.0) / (2.0 * w), places=6)

    def test_kl_anchor_lock_in_bound(self) -> None:
        L, w, delta_ref, kappa = 20, 15.0, 0.25, 0.5
        lam_max = kl_anchor_max_lambda(L, w, delta_ref, kappa)
        W0 = lambert_w_ceiling(w)
        # Above lam_max, NO fixed point achieves <= (1 - kappa) * delta_ref
        roots_high = kl_anchor_fixed_points(L, w, min(0.95, 1.15 * lam_max), delta_ref)
        for r in roots_high:
            self.assertGreater(delta_ref - r, -1e-9)
            self.assertLess(delta_ref - r, ((1.0 - (1.15 * lam_max)) / (1.15 * lam_max)) * W0 / L + 1e-9)


class TestTheorem1RegimeB(unittest.TestCase):
    """Verify exact Jeffreys finite-sample expectation, Youden-J threshold, AM-GM, and submartingale Omega."""

    def test_exact_jeffreys_expectation_matches_monte_carlo(self) -> None:
        d_eff, L, N, alpha, beta_fp, delta = 6, 8, 60, 0.9, 0.08, 0.07
        pred = exact_jeffreys_next_error(delta, d_eff, L, N, alpha, beta_fp)
        rng = np.random.default_rng(12345)
        n_trials = 25000
        # Draw all N accepted outcomes for each trial analytically vs vectorized MC
        w = alpha / beta_fp
        pC = (1.0 - delta) ** L
        p_acc = alpha * pC + beta_fp * (1.0 - pC)
        # Exact conditional error per accepted trial given V=1 equals F_L(delta)
        F_L = delta / (1.0 + (w - 1.0) * pC)
        # Count n_cell for state s=0 in Binomial(N, p_acc / d_eff), wrong ~ Binomial(n_cell, F_L)
        n_cell = rng.binomial(N, p_acc / d_eff, size=n_trials)
        k_err = rng.binomial(n_cell, F_L)
        mc_mean = float(np.mean((k_err + 0.5) / (n_cell + 1.0)))
        self.assertAlmostEqual(pred, mc_mean, delta=2.5e-3)

    def test_exact_jeffreys_next_error_edge_cases(self) -> None:
        # N == 0 returns exact 0.5 for scalar and ndarray inputs
        res0 = exact_jeffreys_next_error(0.0, d_eff=8, L=10, N=0, alpha=0.9, beta_fp=0.05)
        self.assertIsInstance(res0, float)
        self.assertEqual(res0, 0.5)
        arr0 = exact_jeffreys_next_error(np.array([0.0, 0.25, 1.0]), d_eff=8, L=10, N=0, alpha=0.9, beta_fp=0.05)
        self.assertIsInstance(arr0, np.ndarray)
        np.testing.assert_array_equal(arr0, np.array([0.5, 0.5, 0.5]))

        # q ~ 1e-15 avoids catastrophic cancellation (old clip/power gave ~0.49960036)
        d_eff_tiny = 9 * 10**14
        res_tiny = exact_jeffreys_next_error(0.0, d_eff=d_eff_tiny, L=2, N=1, alpha=0.9, beta_fp=0.1)
        q_tiny = 0.9 / float(d_eff_tiny)
        expected_tiny = 0.5 * (1.0 - 0.5 * 1.0 * q_tiny)
        self.assertIsInstance(res_tiny, float)
        self.assertLess(abs(res_tiny - expected_tiny), 1e-15)
        self.assertGreater(res_tiny, 0.499999999999)

        # q == 1.0 branch (d_eff=1, alpha=1.0, delta=0.0 -> p_acc=1.0, q=1.0)
        res_one = exact_jeffreys_next_error(0.0, d_eff=1, L=4, N=9, alpha=1.0, beta_fp=0.1)
        self.assertAlmostEqual(res_one, 0.05, places=14)

        # q == 0.0 underflow branch
        res_zero_q = exact_jeffreys_next_error(0.5, d_eff=10**300, L=1, N=5, alpha=1e-20, beta_fp=1e-30)
        self.assertEqual(res_zero_q, 0.5)

        # Float N (as passed by brentq) and ndarray preservation across branches
        res_float_n = exact_jeffreys_next_error(np.array([0.0, 0.5, 1.0]), d_eff=1, L=2, N=4.5, alpha=1.0, beta_fp=0.1)
        self.assertIsInstance(res_float_n, np.ndarray)
        self.assertEqual(res_float_n.shape, (3,))
        self.assertAlmostEqual(float(res_float_n[0]), 0.5 / 5.5, places=14)

        # Invalid N and delta domain
        with self.assertRaises(ValueError):
            exact_jeffreys_next_error(0.1, d_eff=4, L=4, N=float("nan"), alpha=0.9, beta_fp=0.1)
        with self.assertRaises(ValueError):
            exact_jeffreys_next_error(0.1, d_eff=4, L=4, N=float("inf"), alpha=0.9, beta_fp=0.1)
        with self.assertRaises(ValueError):
            exact_jeffreys_next_error(-0.01, d_eff=4, L=4, N=10, alpha=0.9, beta_fp=0.1)
        with self.assertRaises(ValueError):
            exact_jeffreys_next_error(np.array([0.1, 1.01]), d_eff=4, L=4, N=10, alpha=0.9, beta_fp=0.1)

    def test_am_gm_heterogeneity_degrades_expected_next_error(self) -> None:
        d_eff, L, N, alpha, beta_fp = 6, 8, 90, 0.9, 0.08
        mean_d = 0.08
        het_d = np.array([0.02, 0.02, 0.02, 0.02, 0.06, 0.12, 0.14, 0.24])
        self.assertAlmostEqual(float(np.mean(het_d)), mean_d, places=12)
        pC_het = float(np.prod(1.0 - het_d))
        pC_hom = (1.0 - mean_d) ** L
        self.assertLess(pC_het, pC_hom)
        w = alpha / beta_fp
        F_het = mean_d / (1.0 + (w - 1.0) * pC_het)
        F_hom = mean_d / (1.0 + (w - 1.0) * pC_hom)
        self.assertGreater(F_het, F_hom)

    def test_youden_j_u_shaped_threshold(self) -> None:
        mu, d_eff, L = 2.0, 8, 10
        taus = np.linspace(-0.5, 2.8, 15)
        n_crits = []
        Js = []
        for tau in taus:
            alpha, beta_fp, w, J = gaussian_verifier_roc(float(tau), mu)
            N_ex, N_asymp = exact_finite_sample_N_crit(d_eff, L, alpha, beta_fp)
            n_crits.append(N_ex)
            Js.append(J)
        best_idx = int(np.argmin(n_crits))
        best_tau = float(taus[best_idx])
        # Optimal threshold minimizing N_crit must sit near Youden-J maximizer tau* = mu/2 = 1.0
        self.assertLess(abs(best_tau - 1.0), 0.35)
        # Extremes must be strictly worse than interior minimum
        self.assertGreater(n_crits[0], n_crits[best_idx])
        self.assertGreater(n_crits[-1], n_crits[best_idx])

    def test_submartingale_omega_collapse_certificate_and_real_mc(self) -> None:
        d_eff, L, alpha, beta_fp = 8, 10, 0.9, 0.045
        N_ex, N_asymp = exact_finite_sample_N_crit(d_eff, L, alpha, beta_fp)
        self.assertGreater(youden_j(alpha, beta_fp), 0.8)
        self.assertGreater(N_asymp, 50.0)
        # Starved budget N = 0.65 * N_ex must certify guaranteed collapse (collapsed_drift = True)
        N_low = int(0.65 * N_ex)
        cert = submartingale_collapse_certificate(d_eff, L, N_low, alpha, beta_fp, delta_0=0.05, delta_fail=0.30, T=40)
        self.assertTrue(cert["collapsed_drift"])
        self.assertGreater(cert["delta_min_drift"], 0.0)
        self.assertTrue(math.isfinite(cert["expected_tau_ub"]))

        # Verify actual empirical hitting time <= Optional-Stopping upper bound
        taus_hit = []
        for s in range(12):
            mod = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.05, seed=910 + s)
            hit = 60
            for t in range(1, 61):
                st = mod.step_filtered_mle(N=N_low, alpha=alpha, beta_fp=beta_fp, smooth=0.5)
                if st["mean_error"] >= 0.30:
                    hit = t
                    break
            taus_hit.append(hit)
        self.assertLessEqual(float(np.mean(taus_hit)), cert["expected_tau_ub"])


class TestTheorems2And3AndProp4(unittest.TestCase):
    """Verify Wake horizon, Bessel-Jensen capacity, Le Cam / Curriculum separation, and GRPO."""

    def test_interference_wake_horizon(self) -> None:
        w, rho, gamma_0 = 20.0, 0.04, 0.5
        W0 = lambert_w_ceiling(w)
        L_wake_asymp = interference_wake_horizon(w, rho, gamma_0)
        self.assertLess(L_wake_asymp, math.sqrt(2.0 * W0 / (rho * gamma_0)) + 1.0)
        self.assertAlmostEqual(0.5 * rho * gamma_0 * L_wake_asymp * (L_wake_asymp - 1.0), W0, places=9)
        self.assertAlmostEqual(L_wake_asymp, max_wake_horizon(w, rho * gamma_0), places=12)

        L_wake_exact = exact_finite_L_interference_wake_horizon(w, rho, gamma_0)
        self.assertLessEqual(L_wake_exact, L_wake_asymp)
        c_ok, _, _, _ = exact_finite_L_peak(L_wake_exact, w)
        c_next, _, _, _ = exact_finite_L_peak(L_wake_exact + 1, w)
        self.assertLessEqual(0.5 * rho * gamma_0 * L_wake_exact * (L_wake_exact - 1), c_ok)
        self.assertGreater(0.5 * rho * gamma_0 * (L_wake_exact + 1) * L_wake_exact, c_next)

        # Finite-L counterexample: L=2, w=4, gamma_f=0.55 passes W0 bound (>2) but collapses >0.50 in <=5 steps
        self.assertGreater(max_wake_horizon(4.0, 0.55), 2.0)
        self.assertEqual(exact_finite_L_wake_horizon(4.0, 0.55), 1)
        d = 0.0
        for _ in range(5):
            d = min(1.0, contraction_par(d, 2, 4.0) + 0.5 * 0.55 * (2 - 1))
        self.assertGreater(d, 0.50)

        # Fig. 3a parameters: exact finite-L deadline is 20 (< asymptotic 21.33)
        self.assertEqual(exact_finite_L_interference_wake_horizon(23.5, 0.03, 0.25), 20)

    def test_bessel_jensen_and_superlinear_moe(self) -> None:
        L, D, d_v, K, B = 20, 32, 10, 1, 2.0
        for r in (2, 6):
            mem = LinearAssociativeMemory(L=L, D=D, d_v=d_v, K=K, r=r, B=B, seed=42 + r)
            achieved = mem.train_to_floor(steps=200, lr=1.4)
            floor = moe_capacity_floor(L, K, r, B)
            self.assertGreaterEqual(achieved, floor - 1e-10)
        W0 = lambert_w_ceiling(20.0)
        kr_min = min_moe_capacity(100, 20.0, 2.0)
        self.assertAlmostEqual(100.0 * moe_capacity_floor(100, kr_min, 1, 2.0), W0, places=8)

    def test_le_cam_and_prefix_survival_invariant(self) -> None:
        # Prove (1 - 1/(2L))^(L - 1) > exp(-0.5) strictly for all L >= 1
        for L in range(1, 200):
            val = (1.0 - 1.0 / (2.0 * L)) ** (L - 1)
            self.assertGreater(val, math.exp(-0.5))
        d_skl = jeffreys_divergence(0.90, 0.05)
        self.assertGreater(d_skl, 0.0)
        lb4 = le_cam_lower_bound(4, 0.25, 0.10, 0.05)
        lb16 = le_cam_lower_bound(16, 0.25, 0.10, 0.05)
        self.assertGreater(lb16 / lb4, 10.0)
        b_star = optimal_block_size(0.05, 20.0, safety=0.8)
        self.assertLess(b_star * 0.05, lambert_w_ceiling(20.0))

    def test_grpo_dead_zone_and_separation(self) -> None:
        p_acc, G = 0.12, 4
        p_dead_exact = grpo_zero_gradient_prob(p_acc, G)
        rng = np.random.default_rng(77)
        outcomes = rng.random((20000, G)) < p_acc
        mc_dead = float(np.mean(np.all(outcomes, axis=1) | np.all(~outcomes, axis=1)))
        self.assertAlmostEqual(p_dead_exact, mc_dead, delta=0.01)


class TestExactGradientChecksAndController(unittest.TestCase):
    """Verify exact analytical vs finite-difference gradients and LWASCController."""

    def test_loglinear_finite_difference_gradcheck(self) -> None:
        rng = np.random.default_rng(101)
        X = rng.normal(size=(30, 8)) / math.sqrt(8)
        y = rng.choice([-1.0, 1.0], size=30)
        theta = rng.normal(scale=0.5, size=8)
        _, grad_ana = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X, y, theta, l2_reg=1e-3)
        eps = 1e-6
        grad_fd = np.zeros_like(theta)
        for i in range(len(theta)):
            tp = theta.copy()
            tm = theta.copy()
            tp[i] += eps
            tm[i] -= eps
            lp, _ = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X, y, tp, l2_reg=1e-3)
            lm, _ = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X, y, tm, l2_reg=1e-3)
            grad_fd[i] = (lp - lm) / (2.0 * eps)
        rel_err = float(np.linalg.norm(grad_ana - grad_fd) / np.linalg.norm(grad_fd))
        self.assertLess(rel_err, 1e-6)

    def test_linear_associative_finite_difference_gradcheck(self) -> None:
        mem = LinearAssociativeMemory(L=10, D=16, d_v=6, K=2, r=3, B=2.0, seed=55)
        rng = np.random.default_rng(56)
        mem.experts = [rng.normal(scale=0.2, size=(6, 16)) for _ in range(2)]
        soft_targets = rng.uniform(0.1, 0.9, size=10)
        _, grads_ana = mem.compute_loss_and_grad(soft_targets)
        eps = 1e-6
        for k_idx in range(2):
            g_fd = np.zeros_like(mem.experts[k_idx])
            base = mem.experts[k_idx].copy()
            for i in range(6):
                for j in range(16):
                    mp = base.copy()
                    mm = base.copy()
                    mp[i, j] += eps
                    mm[i, j] -= eps
                    mem.experts[k_idx] = mp
                    lp, _ = mem.compute_loss_and_grad(soft_targets)
                    mem.experts[k_idx] = mm
                    lm, _ = mem.compute_loss_and_grad(soft_targets)
                    g_fd[i, j] = (lp - lm) / (2.0 * eps)
            mem.experts[k_idx] = base
            rel_err = float(np.linalg.norm(grads_ana[k_idx] - g_fd) / np.linalg.norm(g_fd))
            self.assertLess(rel_err, 1e-6)

    def test_clopper_pearson_and_lwasc_actions(self) -> None:
        lo, hi = clopper_pearson_interval(45, 50, alpha=0.05)
        self.assertLess(lo, 0.9)
        self.assertGreater(hi, 0.9)
        w_lcb = estimate_verifier_snr_lcb(90, 100, 4, 100, alpha=0.05)
        self.assertGreater(w_lcb, 1.0)
        self.assertLess(w_lcb, 0.9 / 0.04)

        ctrl = LWASCController(LWASCConfig(tau_margin=0.2, kappa_safe=0.2))
        # 1. Irreducible floor -> ENABLE_BLOCK_CHECKPOINTS
        d1 = ctrl.step(
            L=40, delta_hat=0.05, eps_hat=0.08, w_lcb=15.0, wake_steps=2, gamma_f_hat=0.01,
            current_Kr=64, B=2.0, delta_ref=0.2, L_target=60, irreducible_eps=True,
        )
        self.assertEqual(d1["action"], "ENABLE_BLOCK_CHECKPOINTS")
        self.assertLess(d1["recommended_block_size"] * 0.08, lambert_w_ceiling(15.0))

        # 2. Regime B rollout starvation -> INCREASE_ROLLOUT_BUDGET_OR_OPTIMIZE_TAU
        d2 = ctrl.step(
            L=10, delta_hat=0.05, eps_hat=0.0, w_lcb=15.0, wake_steps=0, gamma_f_hat=0.0,
            current_Kr=32, B=2.0, delta_ref=0.2, L_target=20,
            d_eff=8, N_rollouts=50, alpha_lcb=0.9, beta_fp_ucb=0.06,
        )
        self.assertEqual(d2["action"], "INCREASE_ROLLOUT_BUDGET_OR_OPTIMIZE_TAU")

        # 3. Safe basin + sufficient rollouts -> ADVANCE_CURRICULUM_HORIZON
        d3 = ctrl.step(
            L=6, delta_hat=0.03, eps_hat=0.0, w_lcb=20.0, wake_steps=0, gamma_f_hat=0.0,
            current_Kr=64, B=2.0, delta_ref=0.2, L_target=20,
            d_eff=2, N_rollouts=500, alpha_lcb=0.9, beta_fp_ucb=0.045,
        )
        self.assertEqual(d3["action"], "ADVANCE_CURRICULUM_HORIZON")
        self.assertGreater(d3["recommended_next_L"], 6)


class TestEdgeCasesAndEndToEndPhenomena(unittest.TestCase):
    """Domain validation, Clopper-Pearson boundaries, hysteresis, IRLS optimality, and Sleep triggers."""

    def test_domain_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            lambert_w_ceiling(1.0)
        with self.assertRaises(ValueError):
            exact_finite_L_peak(0, 5.0)
        with self.assertRaises(ValueError):
            youden_j(0.2, 0.3)
        with self.assertRaises(ValueError):
            optimal_block_size(0.0, 5.0)
        with self.assertRaises(ValueError):
            fixed_points_par(5, 5.0, -0.01)

    def test_clopper_pearson_zero_and_all_success_boundaries(self) -> None:
        lo0, hi0 = clopper_pearson_interval(0, 40, alpha=0.05)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 1.0 - (0.025 ** (1.0 / 40.0)), places=10)
        lo_all, hi_all = clopper_pearson_interval(40, 40, alpha=0.05)
        self.assertEqual(hi_all, 1.0)
        self.assertAlmostEqual(lo_all, 0.025 ** (1.0 / 40.0), places=10)

    def test_kl_anchor_bistable_hysteresis_vs_lockin(self) -> None:
        # Small lambda creates 3 fixed points (bistable hysteresis); large lambda leaves 1 locked high-error root
        roots_bistable = kl_anchor_fixed_points(20, 40.0, 0.04, 0.50)
        self.assertEqual(len(roots_bistable), 3)
        roots_locked = kl_anchor_fixed_points(20, 40.0, 0.35, 0.50)
        self.assertEqual(len(roots_locked), 1)
        self.assertGreater(roots_locked[0], 0.40)

    def test_moe_capacity_high_acc_monotonicity_in_M(self) -> None:
        f2 = moe_capacity_floor(24, 2, 4, 2.0, M=2, high_acc=True)
        f4 = moe_capacity_floor(24, 2, 4, 2.0, M=4, high_acc=True)
        f2_unc = moe_capacity_floor(24, 2, 4, 2.0, M=4, high_acc=False)
        self.assertAlmostEqual(f2, f2_unc, places=12)
        self.assertGreater(f4, f2)

    def test_submartingale_safe_budget_returns_not_collapsed(self) -> None:
        d_eff, L, alpha, beta_fp = 8, 10, 0.90, 0.045
        N_ex, _ = exact_finite_sample_N_crit(d_eff, L, alpha, beta_fp)
        cert_safe = submartingale_collapse_certificate(d_eff, L, int(math.ceil(1.35 * N_ex)), alpha, beta_fp)
        self.assertFalse(cert_safe["collapsed_drift"])
        self.assertLess(cert_safe["delta_min_drift"], 0.0)
        self.assertTrue(math.isinf(cert_safe["expected_tau_ub"]))

    def test_exponential_modules_forward_kl_lockin_empirical(self) -> None:
        L, w, delta_ref = 16, 15.0, 0.24
        beta_fp = 0.9 / w
        lam_high = min(0.8, 2.5 * kl_anchor_max_lambda(L, w, delta_ref, kappa=0.5))
        mod = ExponentialFamilyModules(L=L, d_eff=2, delta_0=delta_ref, delta_ref=delta_ref, seed=444)
        for _ in range(15):
            mod.step_filtered_mle(N=400, alpha=0.9, beta_fp=beta_fp, smooth=0.0, anchor_lam=lam_high)
        # Confirmed locked above (1 - 0.5) * delta_ref = 0.12
        self.assertGreater(mod.mean_error, 0.5 * delta_ref)

    def test_irls_stationarity_condition(self) -> None:
        rng = np.random.default_rng(202)
        X = rng.normal(size=(80, 6)) / math.sqrt(6)
        y = np.where(X[:, 0] + 0.2 * rng.normal(size=80) >= 0.0, 1.0, -1.0)
        th = LogLinearCompositionalPolicy.fit_logistic_irls(X, y, l2_reg=1e-3, max_steps=20)
        _, grad = LogLinearCompositionalPolicy.compute_logistic_loss_and_grad(X, y, th, l2_reg=1e-3)
        self.assertLess(float(np.linalg.norm(grad)), 1e-5)

    def test_lwasc_triggers_sleep_on_wake_expiry(self) -> None:
        ctrl = LWASCController(LWASCConfig(tau_margin=0.2, kappa_safe=0.2))
        dec = ctrl.step(
            L=12, delta_hat=0.04, eps_hat=0.02, w_lcb=20.0, wake_steps=20, gamma_f_hat=0.01,
            current_Kr=64, B=2.0, delta_ref=0.2, L_target=24,
        )
        self.assertEqual(dec["action"], "TRIGGER_SLEEP_AND_EXPAND_MOE")
        self.assertLessEqual(dec["wake_limit"], 20)

        # Exact finite-L Wake horizon regression: floor(sqrt(c_L / gamma_f)) gave 2 > exact=1
        dec_exact = ctrl.step(
            L=1000, delta_hat=0.01, eps_hat=0.0, w_lcb=1e6, wake_steps=1, gamma_f_hat=2.599270,
            current_Kr=10000, B=2.0, delta_ref=0.2, L_target=1000,
        )
        self.assertEqual(dec_exact["wake_limit"], 1)
        self.assertEqual(dec_exact["action"], "TRIGGER_SLEEP_AND_EXPAND_MOE")

        # Edge gamma_f_hat <= 0.0 safely yields large wake_limit without calling finite-L search
        dec_zero = ctrl.step(
            L=10, delta_hat=0.01, eps_hat=0.0, w_lcb=20.0, wake_steps=0, gamma_f_hat=0.0,
            current_Kr=64, B=2.0, delta_ref=0.2, L_target=10,
        )
        self.assertEqual(dec_zero["wake_limit"], 10 ** 9)

    def test_lwasc_handles_uncertified_verifier_w_le_1(self) -> None:
        ctrl = LWASCController()
        dec = ctrl.step(
            L=12, delta_hat=0.1, eps_hat=0.0, w_lcb=0.95, wake_steps=0, gamma_f_hat=0.0,
            current_Kr=32, B=2.0, delta_ref=0.2, L_target=20,
        )
        self.assertEqual(dec["action"], "ENABLE_BLOCK_CHECKPOINTS")
        self.assertEqual(dec["recommended_block_size"], 1)

    def test_am_gm_and_vector_array_inputs(self) -> None:
        ws = np.array([2.0, 10.0, 50.0])
        W0s = lambert_w_ceiling(ws)
        self.assertEqual(W0s.shape, (3,))
        self.assertTrue(np.all(np.diff(W0s) > 0.0))
        ds = np.array([0.01, 0.05, 0.15])
        fs = exact_jeffreys_next_error(ds, d_eff=8, L=10, N=150, alpha=0.9, beta_fp=0.05)
        self.assertEqual(fs.shape, (3,))

    def test_linear_associative_singular_value_and_rank_enforcement(self) -> None:
        mem = LinearAssociativeMemory(L=16, D=24, d_v=8, K=2, r=3, B=1.8, seed=71)
        mem.train_to_floor(steps=60, lr=1.2)
        for mat in mem.experts:
            svals = np.linalg.svd(mat, compute_uv=False)
            self.assertLessEqual(float(svals[0]), 1.8 + 1e-10)
            self.assertLess(float(svals[3]), 1e-10)


if __name__ == "__main__":
    unittest.main()
