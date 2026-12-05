"""Comprehensive mathematical, gradient-check, and empirical unit tests for Paper IV."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT_PARENT = Path(__file__).resolve().parents[2]
if str(ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(ROOT_PARENT))

from compute_optimal_self_iteration.src import (  # noqa: E402
    COSTARSIController,
    CompositionalLoRAPolicy,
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
    run_costar_si_lifecycle_benchmark,
    simulate_stop_on_signal_bias_and_variance,
    simulate_support_extinction,
    stop_on_signal_expected_rollouts,
    stopped_rloo_bias_factor,
    total_lifecycle_cost,
    verify_policy_gradients_fd,
)
from compute_optimal_self_iteration.src.costar_si_engine import TaskSpec  # noqa: E402


def _discrete_kl(p: np.ndarray, q: np.ndarray) -> float:
    """Compute KL(p || q) in nats for discrete probability vectors."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    mask = p_arr > 0.0
    return float(np.sum(p_arr[mask] * (np.log(p_arr[mask]) - np.log(q_arr[mask]))))


class TestInputValidation(unittest.TestCase):
    """Verify strict domain validation raises ValueError on invalid inputs."""

    def test_theorem1_extinction_and_passk_validation(self) -> None:
        with self.assertRaises(ValueError):
            extinction_threshold_ei(0, 1.0)
        with self.assertRaises(ValueError):
            extinction_threshold_ei(4, 0.0)
        with self.assertRaises(ValueError):
            extinction_threshold_ei(4, -0.5)

        with self.assertRaises(ValueError):
            extinction_threshold_grpo(1, 1.0)
        with self.assertRaises(ValueError):
            extinction_threshold_grpo(4, -1.0)
        with self.assertRaises(ValueError):
            extinction_threshold_grpo(4, 1.0, dead_one_factor=-0.1)
        # Everywhere non-positive drift: G=2, r=1.5 -> (1+1.5)*0.5 = 1.25 > 1
        with self.assertRaises(ValueError):
            extinction_threshold_grpo(2, 1.5, dead_one_factor=1.0)

        with self.assertRaises(ValueError):
            pass_at_k(-0.01, 4)
        with self.assertRaises(ValueError):
            pass_at_k(1.01, 4)
        with self.assertRaises(ValueError):
            pass_at_k(0.5, 0)
        with self.assertRaises(ValueError):
            pass_at_k(0.5, 2.5)

    def test_theorem1_inversion_anchor_and_sim_validation(self) -> None:
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.5, 0.3, 0.2, [1, 4])
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.0, 0.5, 0.2, [1, 4])
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.1, 0.8, 1.0, [1, 4])
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.1, 0.8, 0.2, [])
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.1, 0.8, 0.2, [1, 0])
        with self.assertRaises(ValueError):
            pass_at_k_inversion_curve(0.1, 0.8, 0.2, [1, 4], eps_anchor=1.0)

        with self.assertRaises(ValueError):
            mixture_anchor_kl_bound(0.0)
        with self.assertRaises(ValueError):
            mixture_anchor_kl_bound(-0.1)
        with self.assertRaises(ValueError):
            mixture_anchor_kl_bound(1.2)

        with self.assertRaises(ValueError):
            simulate_support_extinction([0.1, 0.5], G=4, eta=0.1, gamma=0.1, T=5, mode="invalid")
        with self.assertRaises(ValueError):
            simulate_support_extinction([0.1, 0.5], G=1, eta=0.1, gamma=0.1, T=5, mode="grpo")
        with self.assertRaises(ValueError):
            simulate_support_extinction([0.0, 0.5], G=4, eta=0.1, gamma=0.1, T=5, mode="ei")
        with self.assertRaises(ValueError):
            simulate_support_extinction([0.1, 0.5], G=4, eta=0.0, gamma=0.1, T=5, mode="ei")
        with self.assertRaises(ValueError):
            simulate_support_extinction([0.1, 0.5], G=4, eta=0.1, gamma=0.1, T=0, mode="ei")

    def test_theorem2_sos_and_potential_validation(self) -> None:
        for bad_p in (0.0, 1.0, -0.2, 1.2):
            with self.assertRaises(ValueError):
                stop_on_signal_expected_rollouts(bad_p)
            with self.assertRaises(ValueError):
                stopped_rloo_bias_factor(bad_p)
            with self.assertRaises(ValueError):
                contrastive_pair_variance_exact(bad_p)
            with self.assertRaises(ValueError):
                bang_per_flop_index(bad_p)
            with self.assertRaises(ValueError):
                compute_potential_phi(bad_p)

        with self.assertRaises(ValueError):
            stop_on_signal_expected_rollouts(0.5, G_max=1)
        with self.assertRaises(ValueError):
            contrastive_pair_variance_exact(0.5, sigma_pos=-1.0)
        with self.assertRaises(ValueError):
            bang_per_flop_index(0.5, cost=0.0)
        with self.assertRaises(ValueError):
            compute_potential_phi(0.5, eta_eff=0.0)
        with self.assertRaises(ValueError):
            simulate_stop_on_signal_bias_and_variance(0.5, G_max=1)
        with self.assertRaises(ValueError):
            simulate_stop_on_signal_bias_and_variance(0.5, n_trials=0)

    def test_theorem3_bridge_validation(self) -> None:
        with self.assertRaises(ValueError):
            optimal_bridge_chunk_sound(0.0, 0.5)
        with self.assertRaises(ValueError):
            optimal_bridge_chunk_sound(2.0, 1.0)
        with self.assertRaises(ValueError):
            optimal_bridge_chunk_sound(2.0, 0.0)

        with self.assertRaises(ValueError):
            bridge_e2e_validity(0, 2.0, 0.5, 0.01)
        with self.assertRaises(ValueError):
            bridge_e2e_validity(6, 0.0, 0.5, 0.01)
        with self.assertRaises(ValueError):
            bridge_e2e_validity(6, 2.0, 0.5, -0.01)
        with self.assertRaises(ValueError):
            bridge_e2e_validity(6, 2.0, 0.5, 1.01)

        with self.assertRaises(ValueError):
            compositional_bridge_compute(6, 2.0, 0.5, c_tok=0.0)
        with self.assertRaises(ValueError):
            optimal_bridge_chunk_noisy(6, 0.5, c_chk=0.0)
        with self.assertRaises(ValueError):
            polynomial_bridge_eps_threshold(0, 2.0, 0.5)

    def test_theorem4_lifecycle_validation(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle_critical_queries(0.0, 10.0, 1.0, 0.05)
        with self.assertRaises(ValueError):
            lifecycle_critical_queries(0.5, 10.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            optimal_lifecycle_target_p(-1.0, 0.3, 0.8, 10.0, 1.0, 0.05)
        with self.assertRaises(ValueError):
            optimal_lifecycle_target_p(100.0, 0.8, 0.3, 10.0, 1.0, 0.05)
        with self.assertRaises(ValueError):
            total_lifecycle_cost(0.0, 100.0, 0.3, 10.0, 1.0, 0.05)
        with self.assertRaises(ValueError):
            break_even_queries_small_vs_large(0.8, 0.5, 1.0, 10.0, 0.7, 10.0, 0.05)
        with self.assertRaises(ValueError):
            break_even_queries_small_vs_large(0.2, 0.8, 0.0, 10.0, 0.7, 10.0, 0.05)

    def test_boolean_and_nonfinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extinction_threshold_ei(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pass_at_k(True, 4)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pass_at_k(np.array([0.2, float("nan")]), 4)
        with self.assertRaises(ValueError):
            stop_on_signal_expected_rollouts(np.array([]))
        with self.assertRaises(ValueError):
            total_lifecycle_cost(0.5, float("inf"), 0.2, 10.0, 1.0, 0.05)

    def test_costar_si_policy_and_fd_validation(self) -> None:
        with self.assertRaises(ValueError):
            CompositionalLoRAPolicy(d_in=0)
        with self.assertRaises(ValueError):
            CompositionalLoRAPolicy(n_actions=1)
        with self.assertRaises(ValueError):
            CompositionalLoRAPolicy(alpha_lora=0.0)

        pol = CompositionalLoRAPolicy(d_in=6, d_step=4, d_hidden=8, n_actions=4, rank=2, seed=11)
        x = np.ones((2, 6))
        s = np.ones((2, 4))
        with self.assertRaises(ValueError):
            pol.forward_probs(x, s, eps_anchor=1.0)
        with self.assertRaises(ValueError):
            pol.forward_probs(x, s, eps_anchor=-0.1)
        with self.assertRaises(ValueError):
            pol.score_log_grad(x, s, [0, 4])
        with self.assertRaises(ValueError):
            pol.score_log_grad(x, s, [0, 1, 2])
        with self.assertRaises(ValueError):
            pol.compute_contrastive_grad_and_loss(x, np.ones((3, 4)), [0, 1], x, s, [1, 2])
        with self.assertRaises(ValueError):
            pol.set_params({"B1": pol.B1})
        with self.assertRaises(ValueError):
            bad_params = pol.get_params()
            bad_params["B1"] = np.zeros((1, 1))
            pol.set_params(bad_params)
        with self.assertRaises(ValueError):
            pol.step_adam_or_sgd(pol.get_params(), lr=0.0)
        with self.assertRaises(ValueError):
            pol.step_adam_or_sgd(pol.get_params(), lr=0.01, optimizer="rmsprop")
        with self.assertRaises(ValueError):
            verify_policy_gradients_fd(pol, fd_eps=0.0)


class TestTheorem1SupportExtinctionAndAnchor(unittest.TestCase):
    """Verify Theorem 1(a)-(c): extinction thresholds, pass@K inversion, mixture anchor."""

    def test_ei_threshold_zero_drift_exact_and_monotonic(self) -> None:
        eta, gamma = 0.08, 0.04
        r = gamma / eta
        prev = 1.0
        for g in (2, 4, 8, 16, 32):
            p_ext = extinction_threshold_ei(g, r)
            drift = eta * (1.0 - (1.0 - p_ext) ** g) - gamma * ((1.0 - p_ext) ** g)
            self.assertAlmostEqual(drift, 0.0, places=13)
            self.assertLess(p_ext, prev)
            prev = p_ext
        self.assertGreater(extinction_threshold_ei(8, 1.0), extinction_threshold_ei(8, 0.25))

    def test_grpo_threshold_exceeds_ei_and_dead_one_behavior(self) -> None:
        for g in (3, 4, 8):
            for r in (0.4, 0.8):
                p_ei = extinction_threshold_ei(g, r)
                p_low, p_high = extinction_threshold_grpo(g, r, dead_one_factor=1.0)
                self.assertGreater(p_low, p_ei)
                self.assertLess(p_low, p_high)
                lhs_low = (1.0 + r) * (1.0 - p_low) ** g + (1.0 + r) * p_low ** g
                lhs_high = (1.0 + r) * (1.0 - p_high) ** g + (1.0 + r) * p_high ** g
                self.assertAlmostEqual(lhs_low, 1.0, places=12)
                self.assertAlmostEqual(lhs_high, 1.0, places=12)

        # At larger G=16 with small r, p_ei^16 < machine epsilon so numerical roots match to 1e-13
        p_ei_16 = extinction_threshold_ei(16, 0.15)
        p_low_16, _ = extinction_threshold_grpo(16, 0.15, dead_one_factor=1.0)
        self.assertGreaterEqual(p_low_16, p_ei_16 - 1e-13)

        # Exact G=2 analytical roots: 0.5 +- 0.5*sqrt((1-r)/(1+r))
        r = 0.35
        p_low_2, p_high_2 = extinction_threshold_grpo(2, r, dead_one_factor=1.0)
        offset = 0.5 * math.sqrt((1.0 - r) / (1.0 + r))
        self.assertAlmostEqual(p_low_2, 0.5 - offset, places=13)
        self.assertAlmostEqual(p_high_2, 0.5 + offset, places=13)

        # dead_one_factor=0.0 gives upper equilibrium 1.0
        p_low_d0, p_high_d0 = extinction_threshold_grpo(8, 0.5, dead_one_factor=0.0)
        self.assertEqual(p_high_d0, 1.0)
        self.assertGreater(p_low_d0, extinction_threshold_ei(8, 0.5))

    def test_pass_at_k_scalar_array_and_identities(self) -> None:
        self.assertAlmostEqual(float(pass_at_k(0.0, 16)), 0.0, places=15)
        self.assertAlmostEqual(float(pass_at_k(1.0, 16)), 1.0, places=15)
        self.assertAlmostEqual(float(pass_at_k(0.37, 1)), 0.37, places=15)

        ps = np.array([0.05, 0.25, 0.7])
        ks = np.array([1, 8, 32])
        vals = np.asarray(pass_at_k(ps, ks))
        expected = 1.0 - (1.0 - ps) ** ks
        np.testing.assert_allclose(vals, expected, rtol=1e-14, atol=1e-14)
        self.assertTrue(np.all(np.diff(np.asarray(pass_at_k(0.2, [1, 4, 16, 64]))) > 0.0))

    def test_pass_at_k_inversion_curve_and_k_inv_crossing(self) -> None:
        p_lo, p_hi, q_hard = 0.04, 0.45, 0.35
        ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        out = pass_at_k_inversion_curve(p_lo, p_hi, q_hard, ks, eps_anchor=0.0)
        k_inv = out["k_inv_exact"]
        # Exact crossover equation residual
        lhs = (1.0 - q_hard) * ((1.0 - p_hi) ** k_inv)
        rhs = q_hard * (1.0 - ((1.0 - p_lo) ** k_inv))
        self.assertAlmostEqual(lhs, rhs, places=11)

        deltas = out["delta_pass_at_k"]
        k_arr = out["k_values"]
        self.assertTrue(np.all(deltas[k_arr < k_inv] > 0.0))
        self.assertTrue(np.all(deltas[k_arr > k_inv] < 0.0))
        self.assertTrue(math.isinf(out["crossover_kl_bound"]))

    def test_mixture_anchor_kl_bound_and_worst_case_distribution(self) -> None:
        eps = 0.12
        kl_bound = mixture_anchor_kl_bound(eps)
        self.assertAlmostEqual(kl_bound, math.log(1.0 / eps), places=14)

        rng = np.random.default_rng(7)
        for _ in range(25):
            pi0 = rng.dirichlet(np.ones(8))
            pi_tilde = rng.dirichlet(np.ones(8))
            pi_mix = (1.0 - eps) * pi_tilde + eps * pi0
            self.assertLessEqual(_discrete_kl(pi0, pi_mix), kl_bound + 1e-12)

        # Boundary approach when pi_tilde places vanishing mass on pi0's support
        pi0_edge = np.array([1.0, 0.0])
        pi_tilde_edge = np.array([1e-12, 1.0 - 1e-12])
        pi_mix_edge = (1.0 - eps) * pi_tilde_edge + eps * pi0_edge
        self.assertAlmostEqual(_discrete_kl(pi0_edge, pi_mix_edge), kl_bound, places=9)

    def test_pass_at_k_inversion_prevented_by_anchor(self) -> None:
        p_lo, p_hi, q_hard, eps = 0.05, 0.45, 0.35, 0.15
        ks = [1, 4, 16, 64, 256, 1024]
        out = pass_at_k_inversion_curve(p_lo, p_hi, q_hard, ks, eps_anchor=eps)
        self.assertAlmostEqual(out["crossover_kl_bound"], mixture_anchor_kl_bound(eps), places=14)
        # Anchored policy retains strictly positive hard-task exploration and beats unanchored at large K
        self.assertGreater(out["anchored_pass_at_k"][-1], out["post_rl_pass_at_k"][-1] + 0.30)
        self.assertGreater(out["anchored_pass_at_k"][-1], 0.99)

    def test_simulate_support_extinction_mc_ei_vs_grpo_and_anchor(self) -> None:
        # Use G=2, r=0.8 so p_ei (~0.255) and p_grpo (~0.333) are separated by ~0.079.
        g, eta, gamma = 2, 0.15, 0.12
        p_ei = extinction_threshold_ei(g, gamma / eta)
        p_grpo, _ = extinction_threshold_grpo(g, gamma / eta, dead_one_factor=1.0)
        p_mid = 0.5 * (p_ei + p_grpo)
        self.assertGreater(p_grpo - p_ei, 0.07)

        p_grid = [0.05, p_mid, 0.50]
        sim_ei = simulate_support_extinction(
            p_grid, G=g, eta=eta, gamma=gamma, T=80, mode="ei", eps_anchor=0.0, seed=101
        )
        sim_grpo = simulate_support_extinction(
            p_grid, G=g, eta=eta, gamma=gamma, T=80, mode="grpo", eps_anchor=0.0, seed=101
        )
        sim_anch = simulate_support_extinction(
            p_grid, G=g, eta=eta, gamma=gamma, T=80, mode="grpo", eps_anchor=0.12, seed=101
        )

        # Below threshold: unanchored GRPO suffers severe extinction and trails EI in the gap
        self.assertLess(sim_grpo["survival_fraction"][0], 0.05)
        self.assertLess(sim_grpo["survival_fraction"][1], sim_ei["survival_fraction"][1])
        # High p0=0.50 survives well under EI (note G=2 symmetric GRPO has p_high=2/3)
        self.assertGreater(sim_ei["survival_fraction"][2], 0.90)
        # Mixture anchor completely prevents support extinction at all p0
        np.testing.assert_allclose(sim_anch["survival_fraction"], np.ones(3), atol=1e-12)
        self.assertGreaterEqual(sim_anch["final_mean_p"][0], 0.12 * p_grid[0] - 1e-15)


class TestTheorem2StopOnSignalAndPotential(unittest.TestCase):
    """Verify Theorem 2(a)-(c): SOS expected rollouts, RLOO bias, variance bound, Phi(p)."""

    def test_stop_on_signal_expected_rollouts_exact_and_limit(self) -> None:
        for p in (0.1, 0.25, 0.5, 0.85):
            e_inf = stop_on_signal_expected_rollouts(p, G_max=None)
            self.assertAlmostEqual(e_inf, (1.0 - p + p ** 2) / (p * (1.0 - p)), places=14)

            prev = 0.0
            for g_max in (2, 4, 8, 16, 64):
                # Direct finite-horizon PMF expectation
                pmf_sum = 0.0
                for t in range(2, g_max + 1):
                    prob_t = (p ** (t - 1)) * (1.0 - p) + ((1.0 - p) ** (t - 1)) * p
                    pmf_sum += t * prob_t
                prob_cap = (p ** g_max) + ((1.0 - p) ** g_max)
                direct = pmf_sum + g_max * prob_cap
                val = float(stop_on_signal_expected_rollouts(p, G_max=g_max))
                self.assertAlmostEqual(val, direct, places=12)
                self.assertGreater(val, prev)
                self.assertLessEqual(val, e_inf + 1e-14)
                prev = val

            e_large = float(stop_on_signal_expected_rollouts(p, G_max=500))
            self.assertAlmostEqual(e_large, float(e_inf), places=10)

    def test_stopped_rloo_bias_factor_exact_series_and_ratio(self) -> None:
        # At p=0.5: E[1/tau_inf] = 2*ln(2) - 1; divided by p(1-p)=0.25 -> 8*ln(2) - 4
        b_half = float(stopped_rloo_bias_factor(0.5))
        self.assertAlmostEqual(b_half, 2.0 * math.log(2.0) - 1.0, places=14)
        self.assertAlmostEqual(b_half / 0.25, 8.0 * math.log(2.0) - 4.0, places=13)

        # Compare against truncated series sum_{j=1}^N (p^j(1-p) + (1-p)^j p)/(j+1)
        j = np.arange(1, 6000, dtype=np.float64)
        for p in (0.05, 0.2, 0.5, 0.85):
            series = float(np.sum((p ** j * (1.0 - p) + (1.0 - p) ** j * p) / (j + 1.0)))
            self.assertAlmostEqual(float(stopped_rloo_bias_factor(p)), series, places=11)

        # Amplification ratio b_RLOO(p)/(p(1-p)) grows monotonically as p -> 0+
        r_05 = float(stopped_rloo_bias_factor(0.5)) / 0.25
        r_01 = float(stopped_rloo_bias_factor(0.1)) / (0.1 * 0.9)
        r_001 = float(stopped_rloo_bias_factor(0.01)) / (0.01 * 0.99)
        self.assertGreater(r_01, r_05)
        self.assertGreater(r_001, r_01)

    def test_contrastive_pair_variance_exact_and_uniform_upper_bound(self) -> None:
        p_grid = np.concatenate(
            [np.array([1e-4, 0.01, 0.05]), np.linspace(0.1, 0.9, 17), np.array([0.95, 0.9999])]
        )
        for s_pos, s_neg in ((1.0, 1.0), (2.0, 0.5), (0.3, 1.7)):
            v_arr = np.asarray(contrastive_pair_variance_exact(p_grid, sigma_pos=s_pos, sigma_neg=s_neg))
            bound = s_pos ** 2 + s_neg ** 2
            self.assertTrue(np.all(v_arr > 0.0))
            self.assertTrue(np.all(v_arr <= bound + 1e-15))
            v_05 = float(contrastive_pair_variance_exact(0.05, sigma_pos=s_pos, sigma_neg=s_neg))
            self.assertLessEqual(v_05, bound)

        # Verify generating function identity sum_{j=1}^inf p^j/j == -ln(1-p)
        p_test = 0.35
        j = np.arange(1, 2000, dtype=np.float64)
        term_pos = (1.0 - p_test) * (1.0 + float(np.sum((p_test ** j) / j)))
        term_neg = p_test * (1.0 + float(np.sum(((1.0 - p_test) ** j) / j)))
        self.assertAlmostEqual(
            float(contrastive_pair_variance_exact(p_test, 1.5, 0.8)),
            (1.5 ** 2) * term_pos + (0.8 ** 2) * term_neg,
            places=12,
        )

    def test_bang_per_flop_index_peak_at_half(self) -> None:
        p_grid = np.linspace(0.02, 0.98, 97)
        vals = np.asarray(bang_per_flop_index(p_grid, cost=2.0, eta_eff=3.0))
        i_half = float(bang_per_flop_index(0.5, cost=2.0, eta_eff=3.0))
        self.assertAlmostEqual(i_half, (3.0 / 2.0) / 12.0, places=14)
        self.assertAlmostEqual(float(np.max(vals)), i_half, places=14)
        self.assertEqual(int(np.argmax(vals)), 48)
        # Symmetry I(p) == I(1-p)
        np.testing.assert_allclose(vals, vals[::-1], rtol=1e-14, atol=1e-14)
        # Zero derivative at p=0.5
        h = 1e-6
        deriv = (bang_per_flop_index(0.5 + h) - bang_per_flop_index(0.5 - h)) / (2.0 * h)
        self.assertAlmostEqual(float(deriv), 0.0, places=10)

    def test_compute_potential_phi_matches_quad_integral(self) -> None:
        cost, eta_eff = 2.5, 0.4
        for pa, pb in ((0.08, 0.45), (0.15, 0.82), (0.50, 0.93)):
            integral, err = integrate.quad(
                lambda p_val: float(stop_on_signal_expected_rollouts(p_val))
                * cost
                / (eta_eff * p_val * (1.0 - p_val)),
                pa,
                pb,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            self.assertLess(err, 1e-10)
            phi_diff = float(compute_potential_phi(pb, cost=cost, eta_eff=eta_eff)) - float(
                compute_potential_phi(pa, cost=cost, eta_eff=eta_eff)
            )
            self.assertAlmostEqual(phi_diff, integral, places=10)

    def test_simulate_sos_unbiased_pair_vs_biased_rloo_mc(self) -> None:
        sim = simulate_stop_on_signal_bias_and_variance(
            p=0.15, G_max=None, n_trials=40000, sigma_pos=1.2, sigma_neg=0.8, max_cap=5000, seed=2026
        )
        self.assertLess(
            abs(sim["empirical_tau_mean"] - sim["theoretical_tau_mean"]) / sim["theoretical_tau_mean"], 0.02
        )
        # Unbiased contrastive pair gradient: E[g_pair | E_pair] == 1.0
        self.assertLess(abs(sim["empirical_g_pair_mean"] - 1.0), 0.03)
        # Stopped RLOO exhibits exact optional-stopping bias != p*(1-p)
        self.assertLess(abs(sim["empirical_g_rloo_mean"] - sim["theoretical_rloo_bias_factor"]), 0.01)
        self.assertGreater(sim["empirical_g_rloo_mean"], 0.15 * 0.85 * 1.5)
        # Variance matches exact closed form and obeys uniform upper bound
        self.assertLess(
            abs(sim["empirical_g_pair_var"] - sim["theoretical_g_pair_var"]) / sim["theoretical_g_pair_var"],
            0.03,
        )
        self.assertLessEqual(sim["empirical_g_pair_var"], sim["var_upper_bound"] + 0.05)

    def test_simulate_sos_capped_Gmax_vs_exact(self) -> None:
        sim = simulate_stop_on_signal_bias_and_variance(
            p=0.25, G_max=16, n_trials=30000, sigma_pos=1.0, sigma_neg=1.0, seed=77
        )
        expected_tau = float(stop_on_signal_expected_rollouts(0.25, G_max=16))
        self.assertAlmostEqual(sim["theoretical_tau_mean"], expected_tau, places=14)
        self.assertLess(abs(sim["empirical_tau_mean"] - expected_tau) / expected_tau, 0.02)
        self.assertLess(abs(sim["empirical_g_pair_mean"] - 1.0), 0.025)


class TestTheorem3CompositionalBridges(unittest.TestCase):
    """Verify Theorem 3(a)-(b): sound/noisy bridge chunking and polynomial noise threshold."""

    def test_optimal_bridge_chunk_sound_minimizes_compute(self) -> None:
        L, q0, c_tok, c_chk, c_e2e = 24, 0.45, 1.0, 5.0, 10.0
        k_star = optimal_bridge_chunk_sound(c_chk / c_tok, q0)
        c_star = compositional_bridge_compute(L, k_star, q0, c_tok, c_chk, c_e2e, eps_br=0.0)

        h = 1e-6
        deriv = (
            compositional_bridge_compute(L, k_star + h, q0, c_tok, c_chk, c_e2e, eps_br=0.0)
            - compositional_bridge_compute(L, k_star - h, q0, c_tok, c_chk, c_e2e, eps_br=0.0)
        ) / (2.0 * h)
        self.assertAlmostEqual(deriv, 0.0, places=8)
        self.assertLess(c_star, compositional_bridge_compute(L, k_star * 0.9, q0, c_tok, c_chk, c_e2e, eps_br=0.0))
        self.assertLess(c_star, compositional_bridge_compute(L, k_star * 1.1, q0, c_tok, c_chk, c_e2e, eps_br=0.0))

    def test_compositional_vs_monolithic_exponential_separation(self) -> None:
        q0, c_tok, c_chk, c_e2e = 0.4, 1.0, 4.0, 10.0
        res12 = optimal_bridge_chunk_noisy(12, q0, c_tok, c_chk, c_e2e, eps_br=0.0)
        res24 = optimal_bridge_chunk_noisy(24, q0, c_tok, c_chk, c_e2e, eps_br=0.0)
        ratio_comp = (res24["c_opt_sound"] - c_e2e) / (res12["c_opt_sound"] - c_e2e)
        self.assertAlmostEqual(ratio_comp, 2.0, places=10)
        self.assertLess(res24["c_opt_sound"], 1e-6 * res24["c_monolithic"])

    def test_bridge_e2e_validity_limits_and_monotonicity(self) -> None:
        self.assertEqual(bridge_e2e_validity(12, 2.0, 0.4, 0.0), 1.0)
        v_base = bridge_e2e_validity(12, 2.0, 0.4, 0.01)
        self.assertGreater(v_base, 0.0)
        self.assertLess(v_base, 1.0)
        self.assertLess(bridge_e2e_validity(24, 2.0, 0.4, 0.01), v_base)
        self.assertLess(bridge_e2e_validity(12, 3.0, 0.4, 0.01), v_base)
        self.assertLess(bridge_e2e_validity(12, 2.0, 0.4, 0.05), v_base)

    def test_noisy_bridge_shrinks_k_and_raises_compute(self) -> None:
        L, q0, c_tok, c_chk, c_e2e = 12, 0.45, 1.0, 5.0, 10.0
        res_0 = optimal_bridge_chunk_noisy(L, q0, c_tok, c_chk, c_e2e, eps_br=0.0)
        res_1 = optimal_bridge_chunk_noisy(L, q0, c_tok, c_chk, c_e2e, eps_br=0.01)
        res_2 = optimal_bridge_chunk_noisy(L, q0, c_tok, c_chk, c_e2e, eps_br=0.03)

        self.assertAlmostEqual(res_0["k_opt_noisy"], res_0["k_opt_sound"], places=6)
        self.assertLess(res_1["k_opt_noisy"], res_1["k_opt_sound"])
        self.assertLess(res_2["k_opt_noisy"], res_1["k_opt_noisy"])
        self.assertGreater(res_1["c_opt_noisy"], res_1["c_opt_sound"])
        self.assertGreater(res_2["c_opt_noisy"], res_1["c_opt_noisy"])
        self.assertLess(res_2["c_opt_noisy"], res_2["c_monolithic"])

    def test_polynomial_bridge_eps_threshold_exact_exp_minus_one(self) -> None:
        for L, k, q0 in ((6, 2.0, 0.4), (12, 2.5, 0.5), (24, 3.0, 0.35)):
            eps_thresh = polynomial_bridge_eps_threshold(L, k, q0)
            p_e2e = bridge_e2e_validity(L, k, q0, eps_thresh)
            self.assertAlmostEqual(p_e2e, math.exp(-1.0), places=13)
            self.assertGreater(bridge_e2e_validity(L, k, q0, 0.5 * eps_thresh), math.exp(-1.0))
            self.assertLess(bridge_e2e_validity(L, k, q0, 1.5 * eps_thresh), math.exp(-1.0))

    def test_divisor_chunk_matches_grid_minimum(self) -> None:
        L, q0, c_tok, c_chk, c_e2e, eps = 12, 0.42, 1.0, 5.0, 10.0, 0.015
        res = optimal_bridge_chunk_noisy(L, q0, c_tok, c_chk, c_e2e, eps_br=eps)
        divisors = [d for d in range(1, L + 1) if L % d == 0]
        costs = {
            d: compositional_bridge_compute(L, float(d), q0, c_tok, c_chk, c_e2e, eps_br=eps)
            for d in divisors
        }
        best_d = min(divisors, key=lambda d: costs[d])
        self.assertEqual(res["k_best_divisor"], best_d)
        self.assertAlmostEqual(res["c_best_divisor"], costs[best_d], places=14)

    def test_small_overhead_noisy_bridge_below_point_one(self) -> None:
        res = optimal_bridge_chunk_noisy(L=12, q0=0.45, c_tok=1.0, c_chk=0.001, c_e2e=10.0, eps_br=0.05)
        self.assertLess(res["k_opt_sound"], 0.1)
        self.assertLess(res["k_opt_noisy"], res["k_opt_sound"])
        cost_at_point_one = compositional_bridge_compute(12, 0.1, 0.45, c_tok=1.0, c_chk=0.001, c_e2e=10.0, eps_br=0.05)
        self.assertLess(res["c_opt_noisy"], cost_at_point_one)

    def test_wald_noisy_bridge_exact_numerical_values(self) -> None:
        # (a) Canonical Wald noisy bridge compute at L=12, k=2, eps_br=0.05
        c_canonical = compositional_bridge_compute(12, 2, 0.45, 1.0, 5.0, 10.0, 0.05)
        self.assertAlmostEqual(c_canonical, 538.8950, places=4)

        # (b) When k = L and c_e2e = 0, Wald exponent (L/k - 1) = 0 cancels eps_br
        c_l4k4_noisy = compositional_bridge_compute(4, 4, 0.45, 1.0, 5.0, 0.0, 0.05)
        c_l4k4_sound = compositional_bridge_compute(4, 4, 0.45, 1.0, 5.0, 0.0, 0.0)
        self.assertAlmostEqual(c_l4k4_noisy, 219.4787, places=4)
        self.assertAlmostEqual(c_l4k4_noisy, c_l4k4_sound, places=12)

        # (d) Canonical L=12, eps_br=0.05 continuous noisy optimum
        res_noisy = optimal_bridge_chunk_noisy(12, 0.45, 1.0, 5.0, 10.0, 0.05)
        self.assertAlmostEqual(res_noisy["k_opt_noisy"], 0.8449, places=4)

    def test_small_L_zero_e2e_rightward_shift_counterexample(self) -> None:
        # (c) L=2, c_e2e=0, r=5, q0=0.45 exhibits rightward k* shift and discrete flip k=1 -> 2
        res_0 = optimal_bridge_chunk_noisy(2, 0.45, 1.0, 5.0, 0.0, 0.0)
        res_005 = optimal_bridge_chunk_noisy(2, 0.45, 1.0, 5.0, 0.0, 0.05)
        res_035 = optimal_bridge_chunk_noisy(2, 0.45, 1.0, 5.0, 0.0, 0.35)
        self.assertAlmostEqual(res_0["k_opt_noisy"], 1.0372, places=4)
        self.assertAlmostEqual(res_005["k_opt_noisy"], 1.0813, places=4)
        self.assertAlmostEqual(res_035["k_opt_noisy"], 1.9119, places=4)
        self.assertGreater(res_005["k_opt_noisy"], res_0["k_opt_noisy"])
        self.assertGreater(res_035["k_opt_noisy"], res_005["k_opt_noisy"])
        self.assertEqual(res_005["k_best_divisor"], 1)
        self.assertEqual(res_035["k_best_divisor"], 2)

    def test_verify_symbolic_theorems_skips_cleanly_without_sympy(self) -> None:
        from unittest.mock import patch
        import compute_optimal_self_iteration.experiments.verify_and_run_all as vra

        with patch.object(vra, "sp", None):
            out = vra.verify_symbolic_theorems()
        self.assertEqual(out, {"skipped": True})


class TestTheorem4LifecycleComputeLaw(unittest.TestCase):
    """Verify Theorem 4(a)-(b): two-phase optimal stopping and small-vs-large break-even."""

    def test_lifecycle_phase_one_below_q_crit(self) -> None:
        p0, p_max, kappa_tr, c_inf, eps_fail = 0.35, 0.95, 250.0, 1.0, 0.05
        q_crit = lifecycle_critical_queries(p0, kappa_tr, c_inf, eps_fail)
        for q in (0.0, 0.25 * q_crit, 0.99 * q_crit):
            p_star = optimal_lifecycle_target_p(q, p0, p_max, kappa_tr, c_inf, eps_fail)
            self.assertEqual(p_star, p0)
            p_grid = np.linspace(p0, p_max, 500)
            costs = np.asarray(total_lifecycle_cost(p_grid, q, p0, kappa_tr, c_inf, eps_fail))
            self.assertTrue(np.all(np.diff(costs) >= -1e-12))

        p_at_crit = optimal_lifecycle_target_p(q_crit, p0, p_max, kappa_tr, c_inf, eps_fail)
        self.assertAlmostEqual(p_at_crit, p0, places=13)

    def test_lifecycle_phase_two_minimizer_and_zero_derivative(self) -> None:
        p0, p_max, kappa_tr, c_inf, eps_fail = 0.25, 0.96, 200.0, 1.0, 0.05
        q_crit = lifecycle_critical_queries(p0, kappa_tr, c_inf, eps_fail)
        q_mid = 8.0 * q_crit
        p_star = optimal_lifecycle_target_p(q_mid, p0, p_max, kappa_tr, c_inf, eps_fail)
        self.assertGreater(p_star, p0)
        self.assertLess(p_star, p_max)

        h = 1e-6
        deriv = (
            float(total_lifecycle_cost(p_star + h, q_mid, p0, kappa_tr, c_inf, eps_fail))
            - float(total_lifecycle_cost(p_star - h, q_mid, p0, kappa_tr, c_inf, eps_fail))
        ) / (2.0 * h)
        self.assertAlmostEqual(deriv, 0.0, places=6)

        p_grid = np.linspace(p0, p_max, 2001)
        grid_min = float(np.min(np.asarray(total_lifecycle_cost(p_grid, q_mid, p0, kappa_tr, c_inf, eps_fail))))
        c_opt = float(total_lifecycle_cost(p_star, q_mid, p0, kappa_tr, c_inf, eps_fail))
        self.assertLessEqual(c_opt, grid_min + 1e-12)

        p_cap = optimal_lifecycle_target_p(1e6 * q_crit, p0, p_max, kappa_tr, c_inf, eps_fail)
        self.assertEqual(p_cap, p_max)

    def test_lifecycle_inaccuracy_asymptotic_scaling(self) -> None:
        p0, p_max, kappa_tr, c_inf, eps_fail = 0.2, 0.999, 100.0, 1.0, 0.05
        q1 = 1e5
        q2 = 4.0 * q1
        err1 = 1.0 - optimal_lifecycle_target_p(q1, p0, p_max, kappa_tr, c_inf, eps_fail)
        err2 = 1.0 - optimal_lifecycle_target_p(q2, p0, p_max, kappa_tr, c_inf, eps_fail)
        self.assertAlmostEqual(err1 / err2, 2.0, delta=0.05)

    def test_break_even_infinite_when_small_unit_cost_not_smaller(self) -> None:
        self.assertTrue(
            math.isinf(break_even_queries_small_vs_large(0.02, 0.072, 1.0, 200.0, 0.72, 10.0, 0.05))
        )
        self.assertTrue(
            math.isinf(break_even_queries_small_vs_large(0.02, 0.06, 1.0, 200.0, 0.72, 10.0, 0.05))
        )
        self.assertEqual(break_even_queries_small_vs_large(0.15, 0.85, 1.0, 200.0, 0.72, 10.0, 0.05), 0.0)

    def test_break_even_finite_crossing_and_strict_cost_flip(self) -> None:
        p0_s, p_max_s, c_s, kappa_tr = 0.05, 0.88, 1.0, 250.0
        p_L, c_L, eps_fail = 0.72, 10.0, 0.05
        q_beat = break_even_queries_small_vs_large(p0_s, p_max_s, c_s, kappa_tr, p_L, c_L, eps_fail)
        self.assertTrue(0.0 < q_beat < float("inf"))

        for mult, expect_small_wins in ((0.85, False), (1.15, True)):
            q_val = mult * q_beat
            p_star = optimal_lifecycle_target_p(q_val, p0_s, p_max_s, kappa_tr, c_s, eps_fail)
            c_small = float(total_lifecycle_cost(p_star, q_val, p0_s, kappa_tr, c_s, eps_fail))
            c_large = q_val * c_L * (1.0 - eps_fail) / p_L
            if expect_small_wins:
                self.assertLess(c_small, c_large)
            else:
                self.assertGreater(c_small, c_large)

    def test_total_lifecycle_cost_array_and_quasiconvexity(self) -> None:
        p0, kappa_tr, c_inf, eps_fail, q = 0.25, 150.0, 1.2, 0.05, 5000.0
        ps = np.linspace(0.15, 0.95, 81)
        cs = np.asarray(total_lifecycle_cost(ps, q, p0, kappa_tr, c_inf, eps_fail))
        expected = kappa_tr * (
            np.asarray(compute_potential_phi(ps, 1.0, 1.0)) - float(compute_potential_phi(p0, 1.0, 1.0))
        ) + q * c_inf * (1.0 - eps_fail) / ps
        np.testing.assert_allclose(cs, expected, rtol=1e-13, atol=1e-12)
        self.assertTrue(np.all(np.diff(cs, n=2) > 0.0))


class TestProposition5COSTARSI(unittest.TestCase):
    """Verify Proposition 5: CompositionalLoRAPolicy, exact FD gradcheck, COSTAR-SI dominance."""

    bench: dict
    bench_elapsed: float

    @classmethod
    def setUpClass(cls) -> None:
        t0 = time.perf_counter()
        cls.bench = run_costar_si_lifecycle_benchmark(seed=2026)
        cls.bench_elapsed = time.perf_counter() - t0

    def test_policy_simplex_and_base_initialization(self) -> None:
        pol = CompositionalLoRAPolicy(d_in=10, d_step=4, d_hidden=16, n_actions=6, rank=4, seed=42)
        rng = np.random.default_rng(123)
        x = rng.normal(size=(5, 10))
        s = rng.normal(size=(5, 4))

        probs_base = pol.forward_probs(x, s, active_lora=False, eps_anchor=0.0)
        probs_init = pol.forward_probs(x, s, active_lora=True, eps_anchor=0.0)
        probs_anch = pol.forward_probs(x, s, active_lora=True, eps_anchor=0.15)

        self.assertEqual(probs_base.shape, (5, 6))
        np.testing.assert_allclose(np.sum(probs_base, axis=1), np.ones(5), atol=1e-14)
        np.testing.assert_allclose(np.sum(probs_anch, axis=1), np.ones(5), atol=1e-14)
        self.assertTrue(np.all(probs_anch > 0.0))
        # B1=0, B2=0 at init -> active_lora=True matches frozen base
        np.testing.assert_allclose(probs_init, probs_base, rtol=1e-14, atol=1e-14)

    def test_zero_interference_frozen_base_vs_active_lora(self) -> None:
        pol = CompositionalLoRAPolicy(d_in=8, d_step=4, d_hidden=12, n_actions=5, rank=3, seed=99)
        rng = np.random.default_rng(99)
        x = rng.normal(size=(4, 8))
        s = rng.normal(size=(4, 4))

        w1_orig = pol.W1_base.copy()
        w2_orig = pol.W2_base.copy()
        probs_base_before = pol.forward_probs(x, s, active_lora=False)

        # Perturb LoRA weights and apply Adam steps
        pol.B1 = rng.normal(0.0, 0.2, size=pol.B1.shape)
        pol.B2 = rng.normal(0.0, 0.2, size=pol.B2.shape)
        grads, _ = pol.compute_contrastive_grad_and_loss(
            x[:2], s[:2], [0, 1], x[2:], s[2:], [2, 3], eps_anchor=0.10
        )
        pol.step_adam_or_sgd(grads, lr=0.05, optimizer="adam", maximize=True)

        np.testing.assert_array_equal(pol.W1_base, w1_orig)
        np.testing.assert_array_equal(pol.W2_base, w2_orig)
        probs_base_after = pol.forward_probs(x, s, active_lora=False)
        np.testing.assert_array_equal(probs_base_before, probs_base_after)
        self.assertGreater(np.max(np.abs(pol.forward_probs(x, s, active_lora=True) - probs_base_after)), 1e-3)

    def test_mixture_anchor_kl_bound_on_policy(self) -> None:
        pol = CompositionalLoRAPolicy(d_in=8, d_step=4, d_hidden=16, n_actions=6, rank=4, seed=2026)
        rng = np.random.default_rng(2026)
        pol.B1 = rng.normal(0.0, 1.5, size=pol.B1.shape)
        pol.B2 = rng.normal(0.0, 1.5, size=pol.B2.shape)
        x = rng.normal(size=(12, 8))
        s = rng.normal(size=(12, 4))
        pi_base = pol.forward_probs(x, s, active_lora=False)

        for eps in (0.05, 0.10, 0.25):
            pi_mix = pol.forward_probs(x, s, active_lora=True, eps_anchor=eps)
            bound = mixture_anchor_kl_bound(eps)
            for row in range(12):
                self.assertLessEqual(_discrete_kl(pi_base[row], pi_mix[row]), bound + 1e-12)

    def test_verify_policy_gradients_fd_anchored_and_unanchored(self) -> None:
        report = verify_policy_gradients_fd(policy=None, eps_anchor=0.10, fd_eps=1e-5, seed=2026)
        self.assertTrue(report["passed"])
        self.assertLess(report["tensor_l2_rel_err"], 1e-7)
        self.assertLess(report["max_rel_err"], 1e-5)
        self.assertLess(report["tensor_l2_rel_err_unanchored"], 1e-7)
        self.assertLess(report["max_rel_err_unanchored"], 1e-5)

    def test_contrastive_grad_and_loss_consistency(self) -> None:
        pol = CompositionalLoRAPolicy(d_in=6, d_step=3, d_hidden=10, n_actions=4, rank=2, seed=17)
        rng = np.random.default_rng(17)
        pol.B1 = rng.normal(0.0, 0.2, size=pol.B1.shape)
        pol.B2 = rng.normal(0.0, 0.2, size=pol.B2.shape)
        x_p, s_p, a_p = rng.normal(size=(3, 6)), rng.normal(size=(3, 3)), np.array([0, 2, 1])
        x_n, s_n, a_n = rng.normal(size=(4, 6)), rng.normal(size=(4, 3)), np.array([1, 3, 0, 2])

        grads, obj = pol.compute_contrastive_grad_and_loss(x_p, s_p, a_p, x_n, s_n, a_n, eps_anchor=0.12)
        pi_p = pol.forward_probs(x_p, s_p, active_lora=True, eps_anchor=0.12)
        pi_n = pol.forward_probs(x_n, s_n, active_lora=True, eps_anchor=0.12)
        expected_obj = float(np.mean(np.log(pi_p[np.arange(3), a_p])) - np.mean(np.log(pi_n[np.arange(4), a_n])))
        self.assertAlmostEqual(obj, expected_obj, places=13)

        sg_p = pol.score_log_grad(x_p, s_p, a_p, eps_anchor=0.12)
        sg_n = pol.score_log_grad(x_n, s_n, a_n, eps_anchor=0.12)
        for k in ("B1", "A1", "B2", "A2"):
            np.testing.assert_allclose(grads[k], np.mean(sg_p[k], axis=0) - np.mean(sg_n[k], axis=0), atol=1e-14)

    def test_controller_sos_bang_per_flop_bridge_and_stopping(self) -> None:
        pol = CompositionalLoRAPolicy(d_in=8, d_step=6, d_hidden=16, n_actions=4, rank=4, seed=55)
        rng = np.random.default_rng(55)
        tasks = [
            TaskSpec(0, "easy", 1, rng.normal(size=8), np.eye(1, 6), np.array([0])),
            TaskSpec(1, "comp", 6, rng.normal(size=8), np.eye(6), np.array([0, 1, 2, 3, 0, 1])),
        ]
        ctrl = COSTARSIController(
            pol,
            tasks,
            eps_anchor=0.10,
            g_max=16,
            bridge_chunk_size=2,
            kappa_tr=5.0,
            n_queries_q=20000,
            seed=55,
        )
        # 1 unit from L=1 task + 3 bridge units (k=2) from L=6 task = 4 units
        self.assertEqual(len(ctrl.units), 4)
        selected = ctrl.select_next_units(4)
        indices = [bang_per_flop_index(u.p_hat, cost=u.unit_cost) for u in selected]
        self.assertEqual(indices, sorted(indices, reverse=True))

        sos = ctrl.stop_on_signal_rollout(ctrl.units[0])
        self.assertGreaterEqual(sos["tau"], 1)
        self.assertLessEqual(sos["tau"], 16)
        self.assertGreater(ctrl.cumulative_train_compute, 0.0)

        step_info = ctrl.step_round(units_per_round=4)
        self.assertGreaterEqual(step_info["round_compute"], 0.0)

    def test_end_to_end_costar_si_benchmark_dominance(self) -> None:
        bench = self.bench
        self.assertLess(self.bench_elapsed, 45.0)

        methods = bench["methods"]
        audits = bench["audits"]
        self.assertEqual(
            set(methods.keys()),
            {"static_small_1x", "static_large_10x", "naive_uniform_grpo", "monolithic_sos", "costar_si"},
        )

        # Gradient and KL audits
        self.assertTrue(audits["gradcheck_passed"])
        self.assertLess(audits["gradcheck_tensor_l2_rel_err"], 1e-7)
        self.assertLess(audits["gradcheck_max_rel_err"], 1e-5)
        self.assertLessEqual(audits["costar_empirical_max_kl"], audits["anchor_kl_bound"] + 1e-9)

        # COSTAR-SI dominates all 4 baselines on total lifecycle compute (Q=50,000)
        costar_tot = methods["costar_si"]["total_lifecycle_compute_q50k"]
        for baseline in ("static_small_1x", "static_large_10x", "naive_uniform_grpo", "monolithic_sos"):
            self.assertLess(costar_tot, methods[baseline]["total_lifecycle_compute_q50k"])

        # Genuine pass@K inversion on naive_uniform_grpo vs zero extinction on costar_si
        self.assertLess(methods["naive_uniform_grpo"]["hard_pass32"], methods["static_small_1x"]["hard_pass32"])
        self.assertGreaterEqual(methods["costar_si"]["hard_pass32"], methods["static_small_1x"]["hard_pass32"])

        # Compositional L=6 bridge advantage over monolithic SOS
        self.assertGreater(methods["costar_si"]["comp_pass1"], methods["monolithic_sos"]["comp_pass1"] + 0.30)

    def test_benchmark_determinism_and_trajectories(self) -> None:
        # Verify trajectory monotonicity on the benchmark
        for key in ("naive_uniform_grpo", "monolithic_sos", "costar_si"):
            traj = self.bench["round_trajectories"][key]
            self.assertGreaterEqual(len(traj), 2)
            computes = [pt["cumulative_train_compute"] for pt in traj]
            self.assertTrue(all(b >= a for a, b in zip(computes, computes[1:])))

        # Verify controller determinism across two identically seeded runs
        def _run_mini(seed: int) -> tuple[float, dict[str, np.ndarray]]:
            pol = CompositionalLoRAPolicy(d_in=8, d_step=6, d_hidden=12, n_actions=4, rank=3, seed=seed)
            rng = np.random.default_rng(seed)
            tasks = [
                TaskSpec(0, "easy", 1, rng.normal(size=8), np.eye(1, 6), np.array([0])),
                TaskSpec(1, "comp", 6, rng.normal(size=8), np.eye(6), np.array([0, 1, 2, 3, 0, 1])),
            ]
            ctrl = COSTARSIController(pol, tasks, g_max=16, bridge_chunk_size=2, seed=seed)
            for _ in range(3):
                ctrl.step_round(units_per_round=4)
            return ctrl.cumulative_train_compute, pol.get_params()

        c1, p1 = _run_mini(2026)
        c2, p2 = _run_mini(2026)
        self.assertEqual(c1, c2)
        for k in ("B1", "A1", "B2", "A2"):
            np.testing.assert_array_equal(p1[k], p2[k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
