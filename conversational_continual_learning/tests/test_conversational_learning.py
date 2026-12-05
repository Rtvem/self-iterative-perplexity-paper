"""Comprehensive mathematical, gradient-check, and empirical unit tests for Paper III."""

from __future__ import annotations

import importlib
import inspect
import io
import math
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT_PARENT = Path(__file__).resolve().parents[2]
if str(ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(ROOT_PARENT))

from conversational_continual_learning.src import (  # noqa: E402
    BilinearLoRAConversationalModel,
    ConverseCLAgent,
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


def _binary_kl(p: float, q: float) -> float:
    """Compute binary KL divergence D_KL(Bernoulli(p) || Bernoulli(q)) in nats."""
    if p <= 0.0:
        return math.log(1.0 / (1.0 - q))
    if p >= 1.0:
        return math.log(1.0 / q)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def _kl_vec(p: np.ndarray, q: np.ndarray) -> float:
    """Compute KL(p || q) for strictly positive discrete distributions."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    return float(np.sum(p_arr * (np.log(p_arr) - np.log(q_arr))))


class TestInputValidation(unittest.TestCase):
    """Verify domain validation raises ValueError on invalid parameters."""

    def test_damped_opcd_target_invalid_inputs(self) -> None:
        pi = np.array([0.4, 0.6])
        q = np.array([0.7, 0.3])
        with self.assertRaises(ValueError):
            damped_opcd_target(pi, q, -0.05)
        with self.assertRaises(ValueError):
            damped_opcd_target(pi, q, 1.05)
        with self.assertRaises(ValueError):
            damped_opcd_target(np.array([-0.1, 1.1]), q, 0.5)
        with self.assertRaises(ValueError):
            damped_opcd_target(np.array([0.0, 0.0]), q, 0.5)
        with self.assertRaises(ValueError):
            damped_opcd_target(pi, np.array([0.2, 0.3, 0.5]), 0.5)

    def test_fano_and_conversational_turn_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            fano_scalar_turn_lower_bound(1, 0.1)
        with self.assertRaises(ValueError):
            fano_scalar_turn_lower_bound(100, 0.0)
        with self.assertRaises(ValueError):
            fano_scalar_turn_lower_bound(100, 0.5)
        with self.assertRaises(ValueError):
            fano_scalar_turn_lower_bound(100, 0.7)

        with self.assertRaises(ValueError):
            conversational_turn_upper_bound(1, 5.0, 0.1)
        with self.assertRaises(ValueError):
            conversational_turn_upper_bound(100, 0.0, 0.1)
        with self.assertRaises(ValueError):
            conversational_turn_upper_bound(100, -1.0, 0.1)
        with self.assertRaises(ValueError):
            conversational_turn_upper_bound(100, 5.0, 0.0)
        with self.assertRaises(ValueError):
            conversational_turn_upper_bound(100, 5.0, 1.0)

    def test_le_cam_and_coupled_stationary_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            scalar_le_cam_lower_bound(-0.01, 0.5)
        with self.assertRaises(ValueError):
            scalar_le_cam_lower_bound(1.01, 0.5)
        with self.assertRaises(ValueError):
            scalar_le_cam_lower_bound(0.2, -0.1)
        with self.assertRaises(ValueError):
            scalar_le_cam_lower_bound(0.2, 1.1)

        e0 = np.array([1.0, 0.0])
        b_h = np.array([0.0, 1.0])
        with self.assertRaises(ValueError):
            coupled_human_ai_stationary(e0, b_h, eta=0.6, lam0=0.4, gamma_h=0.2, mu_h=0.1)
        with self.assertRaises(ValueError):
            coupled_human_ai_stationary(e0, b_h, eta=0.2, lam0=0.1, gamma_h=0.5, mu_h=0.5)
        with self.assertRaises(ValueError):
            coupled_human_ai_stationary(e0, b_h, eta=-0.1, lam0=0.2, gamma_h=0.2, mu_h=0.1)
        with self.assertRaises(ValueError):
            coupled_human_ai_stationary(e0, np.array([1.0, 2.0, 3.0]), 0.2, 0.1, 0.2, 0.1)

    def test_ville_and_dpi_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            ville_eprocess_step(1.0, 2.5, 0.2, m_bound=2.0)
        with self.assertRaises(ValueError):
            ville_eprocess_step(1.0, -2.1, 0.2, m_bound=2.0)
        with self.assertRaises(ValueError):
            ville_eprocess_step(1.0, 0.5, -0.1, m_bound=2.0)
        with self.assertRaises(ValueError):
            ville_eprocess_step(1.0, 0.5, 0.2, m_bound=0.0)
        with self.assertRaises(ValueError):
            ville_eprocess_step(-0.5, 0.5, 0.2, m_bound=2.0)

        with self.assertRaises(ValueError):
            VilleMDLGate(alpha_sys=0.0, m_bound=2.0, lam_e=0.2)
        with self.assertRaises(ValueError):
            VilleMDLGate(alpha_sys=1.0, m_bound=2.0, lam_e=0.2)
        with self.assertRaises(ValueError):
            VilleMDLGate(alpha_sys=0.05, m_bound=-1.0, lam_e=0.2)
        with self.assertRaises(ValueError):
            VilleMDLGate(alpha_sys=0.05, m_bound=2.0, lam_e=0.0)
        with self.assertRaises(ValueError):
            VilleMDLGate(alpha_sys=1e-310, m_bound=2.0, lam_e=0.2)

        gate = VilleMDLGate(alpha_sys=0.05, m_bound=2.0, lam_e=0.2)
        with self.assertRaises(ValueError):
            gate.update(2.01)

        with self.assertRaises(ValueError):
            clairvoyance_dpi_bounds(0.0, 0.1)
        with self.assertRaises(ValueError):
            clairvoyance_dpi_bounds(0.5, 0.1)
        with self.assertRaises(ValueError):
            clairvoyance_dpi_bounds(0.1, -0.01)

    def test_markov_burst_invalid_inputs(self) -> None:
        h = np.array([1.0, 2.0])
        sg = np.array([0.5, 0.5])
        sz = np.array([0.1, 0.1])
        with self.assertRaises(ValueError):
            markov_burst_exact_mse(h, sg, sz, eta=0.1, rho=1.0)
        with self.assertRaises(ValueError):
            markov_burst_exact_mse(h, sg, sz, eta=0.1, rho=1.2)
        with self.assertRaises(ValueError):
            markov_burst_exact_mse(h, sg, sz, eta=0.1, rho=-0.1)
        with self.assertRaises(ValueError):
            markov_burst_exact_mse(h, sg, sz, eta=0.0, rho=0.5)
        with self.assertRaises(ValueError):
            markov_burst_exact_mse(h, sg, sz, eta=0.6, rho=0.5)  # 1 - 0.6*2.0 <= 0


class TestTheorem1aConversationalChannel(unittest.TestCase):
    """Verify Theorem 1(a): Damped OPCD Bayes-factor equivalence and Fano turn speedup."""

    def test_damped_opcd_bayes_factor_pmi_equivalence_and_variational_optimality(self) -> None:
        pi_t = np.array([0.50, 0.25, 0.15, 0.07, 0.03], dtype=np.float64)
        q_u = np.array([0.08, 0.12, 0.30, 0.35, 0.15], dtype=np.float64)
        rng = np.random.default_rng(123)

        for eta in (0.0, 0.15, 0.4, 0.75, 1.0):
            res = damped_opcd_target(pi_t, q_u, eta)
            target = np.asarray(res["target"], dtype=np.float64)
            self.assertLess(res["pmi_equiv_err"], 1e-12)
            self.assertAlmostEqual(float(np.sum(target)), 1.0, places=12)
            self.assertTrue(np.all(target > 0.0))

            # Independent geometric-mixture verification
            raw = (pi_t ** (1.0 - eta)) * (q_u ** eta)
            expected = raw / np.sum(raw)
            self.assertTrue(np.allclose(target, expected, atol=1e-12))

            # Independent variational check: target strictly minimizes weighted KL
            expected_obj = (1.0 - eta) * _kl_vec(target, pi_t) + eta * _kl_vec(target, q_u)
            self.assertAlmostEqual(res["kl_obj_val"], expected_obj, places=12)
            for _ in range(10):
                pert = rng.normal(size=target.shape)
                pert -= np.mean(pert)
                cand = target + 1e-3 * pert
                if np.all(cand > 0.0):
                    cand /= np.sum(cand)
                    cand_obj = (1.0 - eta) * _kl_vec(cand, pi_t) + eta * _kl_vec(cand, q_u)
                    self.assertGreater(cand_obj, res["kl_obj_val"])

    def test_damped_opcd_monotonic_kl_interpolation_and_boundaries(self) -> None:
        pi_t = np.array([0.65, 0.20, 0.10, 0.05], dtype=np.float64)
        q_u = np.array([0.05, 0.15, 0.35, 0.45], dtype=np.float64)

        res0 = damped_opcd_target(pi_t, q_u, 0.0)
        res1 = damped_opcd_target(pi_t, q_u, 1.0)
        self.assertTrue(np.allclose(res0["target"], pi_t, atol=1e-12))
        self.assertLess(res0["kl_to_pi"], 1e-12)
        self.assertTrue(np.allclose(res1["target"], q_u, atol=1e-12))
        self.assertLess(res1["kl_to_q"], 1e-12)

        etas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        kl_pi_vals = [damped_opcd_target(pi_t, q_u, e)["kl_to_pi"] for e in etas]
        kl_q_vals = [damped_opcd_target(pi_t, q_u, e)["kl_to_q"] for e in etas]
        for i in range(len(etas) - 1):
            self.assertLess(kl_pi_vals[i], kl_pi_vals[i + 1])
            self.assertGreater(kl_q_vals[i], kl_q_vals[i + 1])

    def test_fano_scalar_turn_lower_bound_scaling_and_exact_formula(self) -> None:
        for delta in (0.01, 0.05, 0.2):
            h2 = -delta * math.log(delta) - (1.0 - delta) * math.log(1.0 - delta)
            prev = 0.0
            for num_concepts in (16, 256, 4096, 1_000_000):
                lb = fano_scalar_turn_lower_bound(num_concepts, delta)
                expected = ((1.0 - delta) * math.log(num_concepts) - h2) / math.log(2.0)
                self.assertAlmostEqual(lb, expected, places=11)
                self.assertGreater(lb, prev)
                prev = lb

        # Larger tolerance delta lowers the minimum scalar turns required
        self.assertGreater(
            fano_scalar_turn_lower_bound(100_000, 0.01),
            fano_scalar_turn_lower_bound(100_000, 0.25),
        )

    def test_conversational_turn_speedup_over_scalar_channel(self) -> None:
        delta = 0.05
        c_lang = 24.0  # nats/turn rich language bandwidth
        for num_concepts in (10_000, 1_000_000, 100_000_000):
            t_scalar_lb = fano_scalar_turn_lower_bound(num_concepts, delta)
            t_conv_ub = conversational_turn_upper_bound(num_concepts, c_lang, delta)
            self.assertLess(t_conv_ub, t_scalar_lb)
            self.assertGreater(t_scalar_lb / t_conv_ub, 5.0)


class TestTheorem1bEchoChamberAndParetoFloor(unittest.TestCase):
    """Verify Theorem 1(b): Echo-chamber drift, anchored fixed point, Pareto floor, and Le Cam bound."""

    def test_echo_chamber_spectral_radius_unity_and_unanchored_none(self) -> None:
        e0 = np.array([1.0, -0.5, 0.25])
        b_h = np.array([-0.4, 0.8, 0.3])
        res = coupled_human_ai_stationary(e0, b_h, eta=0.30, lam0=0.0, gamma_h=0.20, mu_h=0.0)
        self.assertAlmostEqual(res["spectral_radius"], 1.0, places=12)
        self.assertIsNone(res["omega"])
        self.assertIsNone(res["e_inf"])

    def test_echo_chamber_linear_trace_variance_slope_matches_theory(self) -> None:
        d = 4
        eta = 0.25
        gamma_h = 0.15
        sig_ai = 0.10
        sig_h = 0.08
        e0 = np.array([0.8, -0.4, 0.2, 0.0])
        b_h = np.array([-0.3, 0.6, 0.1, 0.5])

        sim = simulate_coupled_human_ai(
            d=d,
            T=400,
            eta=eta,
            lam0=0.0,
            gamma_h=gamma_h,
            mu_h=0.0,
            e0=e0,
            b_h=b_h,
            sigma_ai=sig_ai,
            sigma_h=sig_h,
            n_trials=3000,
            seed=42,
        )
        # Note: per-coordinate variance slope uses sigma**2; trace sums over d coordinates
        expected_slope_per_coord = (gamma_h**2 * (sig_ai**2) + eta**2 * (sig_h**2)) / (
            (gamma_h + eta) ** 2
        )
        expected_trace_slope = d * expected_slope_per_coord
        emp_slope = float(sim["empirical_slope_last_half"])
        rel_diff = abs(emp_slope - expected_trace_slope) / expected_trace_slope
        self.assertLess(rel_diff, 0.10)
        trace_traj = np.asarray(sim["trace_cov_traj"], dtype=np.float64)
        self.assertGreater(trace_traj[-1], trace_traj[len(trace_traj) // 4])

    def test_anchored_stationary_fixed_point_matches_mc_simulation(self) -> None:
        d = 4
        eta, lam0 = 0.25, 0.15
        gamma_h, mu_h = 0.20, 0.10
        e0 = np.array([1.1, -0.6, 0.3, 0.2])
        b_h = np.array([-0.5, 0.9, 0.1, -0.4])

        stat = coupled_human_ai_stationary(e0, b_h, eta=eta, lam0=lam0, gamma_h=gamma_h, mu_h=mu_h)
        self.assertLess(stat["spectral_radius"], 1.0)
        self.assertIsNotNone(stat["e_inf"])

        sim = simulate_coupled_human_ai(
            d=d,
            T=200,
            eta=eta,
            lam0=lam0,
            gamma_h=gamma_h,
            mu_h=mu_h,
            e0=e0,
            b_h=b_h,
            sigma_ai=0.04,
            sigma_h=0.04,
            n_trials=2500,
            seed=123,
        )
        theo_norm = float(np.linalg.norm(stat["e_inf"]))
        self.assertAlmostEqual(float(sim["final_mean_err"]), theo_norm, delta=0.015)
        self.assertLess(float(sim["final_trace_cov"]), 0.1)

    def test_pareto_floor_optimality_via_independent_grid_search(self) -> None:
        cases = [
            (np.array([1.2, -0.4, 0.3, 0.0, 0.5]), np.array([-0.6, 1.0, 0.2, 0.8, -0.3])),
            (np.array([0.2, 0.1, 0.0]), np.array([1.5, 0.9, 0.4])),  # clips near 0
            (np.array([1.5, 0.9, 0.4]), np.array([0.2, 0.1, 0.0])),  # clips near 1
        ]
        grid = np.linspace(0.0, 1.0, 10001)
        for e0, b_h in cases:
            stat = coupled_human_ai_stationary(e0, b_h, eta=0.3, lam0=0.1, gamma_h=0.2, mu_h=0.15)
            grid_sq = np.array([float(np.sum(((1.0 - w) * e0 + w * b_h) ** 2)) for w in grid])
            grid_min = float(np.min(grid_sq))
            self.assertLessEqual(stat["pareto_floor_sq"], grid_min + 1e-12)
            self.assertAlmostEqual(stat["pareto_floor_sq"], grid_min, places=6)
            self.assertGreaterEqual(float(np.sum(stat["e_inf"] ** 2)), stat["pareto_floor_sq"] - 1e-12)

    def test_scalar_le_cam_lower_bound_edges_and_monotonicity(self) -> None:
        for eps in (0.0, 0.15, 0.35, 0.5, 0.75, 1.0):
            self.assertAlmostEqual(scalar_le_cam_lower_bound(eps, 1.0), 0.0, places=12)
            self.assertAlmostEqual(
                scalar_le_cam_lower_bound(eps, 0.0),
                min(eps, 1.0 - eps),
                places=12,
            )
        vals = [scalar_le_cam_lower_bound(0.3, tv) for tv in (0.0, 0.25, 0.5, 0.75, 1.0)]
        for i in range(len(vals) - 1):
            self.assertGreater(vals[i], vals[i + 1])


class TestTheorem2VilleMDLGate(unittest.TestCase):
    """Verify Theorem 2: Ville supermartingale safety, Wald stopping power, and fixed-m failure."""

    def test_ville_eprocess_step_mgf_supermartingale_under_h0(self) -> None:
        m_bound = 2.0
        for delta_minus in (0.0, 0.15, 0.4):
            p_pos = (m_bound - delta_minus) / (2.0 * m_bound)
            p_neg = 1.0 - p_pos
            for lam_e in (0.05, 0.2, 0.5, 0.9):
                mgf = p_pos * ville_eprocess_step(1.0, +m_bound, lam_e, m_bound) + p_neg * ville_eprocess_step(
                    1.0, -m_bound, lam_e, m_bound
                )
                self.assertLessEqual(mgf, 1.0 + 1e-12)

        # Verify Monte Carlo supermartingale expectation E[E_T] <= 1 under H0
        rng = np.random.default_rng(7)
        e_vals = np.ones(4000, dtype=np.float64)
        for _ in range(30):
            ells = rng.choice([-m_bound, +m_bound], size=4000, p=[0.55, 0.45])
            for i in range(4000):
                e_vals[i] = ville_eprocess_step(float(e_vals[i]), float(ells[i]), 0.25, m_bound)
        self.assertLessEqual(float(np.mean(e_vals)), 1.0 + 1e-9)

    def test_ville_mdl_gate_triggers_on_h1_and_reset_clears_state(self) -> None:
        gate = VilleMDLGate(alpha_sys=0.01, m_bound=2.0, lam_e=0.25)
        self.assertAlmostEqual(gate.threshold, 100.0, places=12)
        self.assertFalse(gate.triggered)

        rng = np.random.default_rng(99)
        p_pos = (2.0 + 0.6) / 4.0
        for _ in range(120):
            ell = 2.0 if rng.random() < p_pos else -2.0
            gate.update(ell)
            if gate.triggered:
                break

        self.assertTrue(gate.triggered)
        self.assertGreaterEqual(gate.e_value, gate.threshold)
        self.assertEqual(len(gate.history), gate.n_probes)
        self.assertLessEqual(gate.n_probes, gate.expected_stopping_time_bound(0.6))

        gate.reset()
        self.assertEqual(gate.e_value, 1.0)
        self.assertEqual(gate.n_probes, 0)
        self.assertFalse(gate.triggered)
        self.assertEqual(gate.sum_ell, 0.0)
        self.assertEqual(gate.history, [])

    def test_ville_mdl_gate_adaptive_predictable_lambda_mode(self) -> None:
        gate = VilleMDLGate(alpha_sys=0.02, m_bound=2.0, lam_e=None)
        rng = np.random.default_rng(2025)
        for _ in range(150):
            ell = 2.0 if rng.random() < 0.70 else -2.0
            if gate.update(ell):
                break
        self.assertTrue(gate.triggered)
        self.assertGreaterEqual(gate.e_value, gate.threshold)

        # Under H0 negative drift, adaptive gate stays safe
        gate_h0 = VilleMDLGate(alpha_sys=0.02, m_bound=2.0, lam_e=None)
        for _ in range(100):
            ell = 2.0 if rng.random() < 0.35 else -2.0
            gate_h0.update(ell)
        self.assertFalse(gate_h0.triggered)

    def test_simulate_ville_gate_mc_type1_power_and_wald_bound(self) -> None:
        res = simulate_ville_gate_mc(
            n_trials=3000,
            max_probes=500,
            m_bound=2.0,
            alpha_sys=0.02,
            delta_plus=0.5,
            delta_minus=0.2,
            eps_h=0.30,
            b_h_norm=1.0,
            seed=42,
        )
        self.assertLessEqual(res["empirical_type1"], 0.02)
        self.assertGreaterEqual(res["empirical_power"], 0.95)
        self.assertLessEqual(res["mean_stop_h1"], res["wald_upper_bound"])

    def test_hoeffding_fixed_m_bias_collapse_breaks_pareto_floor(self) -> None:
        # Compare Theorem 1(b) Pareto floor against fixed-m Hoeffding gated bias at m=80
        e0 = np.array([0.8, 0.0])
        b_h = np.array([0.0, 1.0])
        stat = coupled_human_ai_stationary(e0, b_h, eta=0.3, lam0=0.1, gamma_h=0.2, mu_h=0.15)
        pareto_floor_norm = math.sqrt(stat["pareto_floor_sq"])

        res = simulate_ville_gate_mc(
            n_trials=500,
            max_probes=150,
            m_bound=1.0,
            alpha_sys=0.01,
            delta_plus=0.6,
            delta_minus=0.3,
            eps_h=0.30,
            b_h_norm=float(np.linalg.norm(b_h)),
            seed=42,
        )
        m_vals = list(res["m_values"])
        bias_norms = np.asarray(res["m_grid_pareto_bias_norm"], dtype=np.float64)
        idx_80 = m_vals.index(80)
        self.assertLess(bias_norms[idx_80], 0.01 * pareto_floor_norm)
        for i in range(len(bias_norms) - 1):
            self.assertGreater(bias_norms[i], bias_norms[i + 1])

    def test_ville_eprocess_long_positive_stream_no_overflow(self) -> None:
        e_val = 1.0
        for _ in range(2500):
            e_val = ville_eprocess_step(e_val, ell=2.0, lam_e=0.5, m_bound=2.0)
        self.assertTrue(math.isinf(e_val) and e_val > 0.0)

        # Also check immediate saturation near float max and unstopped VilleMDLGate
        self.assertTrue(math.isinf(ville_eprocess_step(1.5e308, ell=2.0, lam_e=0.5, m_bound=2.0)))

        gate = VilleMDLGate(alpha_sys=0.01, m_bound=2.0, lam_e=0.5)
        for _ in range(2500):
            triggered = gate.update(2.0)
        self.assertTrue(triggered)
        self.assertTrue(math.isinf(gate.e_value))
        self.assertEqual(gate.n_probes, 2500)


class TestTheorem3ClairvoyanceCollapseAndFGCSD(unittest.TestCase):
    """Verify Theorem 3: Clairvoyance DPI bounds and FG-CSD two-stage rescue."""

    def test_clairvoyance_dpi_exact_root_and_pinsker_chernoff_bounds(self) -> None:
        for eps_cl, delta_opt in ((0.01, 0.05), (0.02, 0.15), (0.05, 0.30), (0.10, 0.12)):
            res = clairvoyance_dpi_bounds(eps_cl, delta_opt)
            p_max = res["p_max_exact"]
            self.assertAlmostEqual(res["dpi_kl_at_pmax"], delta_opt, places=10)
            self.assertAlmostEqual(_binary_kl(p_max, eps_cl), delta_opt, places=10)
            self.assertLessEqual(p_max, res["ub_pinsker"] + 1e-12)
            self.assertLessEqual(p_max, res["ub_chernoff"] + 1e-12)
            self.assertLessEqual(p_max, min(res["ub_pinsker"], res["ub_chernoff"]) + 1e-12)
            self.assertGreater(p_max, eps_cl)

    def test_clairvoyance_dpi_boundary_cases(self) -> None:
        res_zero = clairvoyance_dpi_bounds(0.05, 0.0)
        self.assertAlmostEqual(res_zero["p_max_exact"], 0.05, places=10)
        self.assertAlmostEqual(res_zero["dpi_kl_at_pmax"], 0.0, places=10)

        res_sat = clairvoyance_dpi_bounds(0.05, 50.0)
        self.assertAlmostEqual(res_sat["p_max_exact"], 1.0, places=10)

    def test_fg_csd_eliminates_deliberation_kl_and_boosts_ood_accuracy(self) -> None:
        pi_r0 = np.array([0.20, 0.80], dtype=np.float64)
        q_ru = np.array([0.98, 0.02], dtype=np.float64)
        pi_a_given_r0 = np.array([[0.50, 0.50], [0.55, 0.45]], dtype=np.float64)
        q_au_given_r = np.array([[0.90, 0.10], [0.95, 0.05]], dtype=np.float64)

        res = fg_csd_two_stage_update(
            pi_r0,
            q_ru,
            pi_a_given_r0,
            q_au_given_r,
            gate_r=0.0,
            gate_a=1.0,
            p_ver=0.90,
            p_short=0.25,
            ood_idx=1,
        )
        self.assertLess(res["kl_delib_fg"], 1e-12)
        self.assertGreater(res["kl_delib_naive"], 1.0)
        self.assertTrue(np.allclose(res["fg_r"], pi_r0, atol=1e-12))
        self.assertTrue(np.allclose(res["naive_r"], q_ru, atol=1e-12))
        self.assertGreater(res["ood_acc_fg"], res["ood_acc_base"])
        self.assertGreater(res["ood_acc_base"], res["ood_acc_naive"])

    def test_fg_csd_interpolation_between_pure_fg_and_naive(self) -> None:
        pi_r0 = np.array([0.25, 0.75], dtype=np.float64)
        q_ru = np.array([0.95, 0.05], dtype=np.float64)
        pi_a_given_r0 = np.array([[0.45, 0.55], [0.50, 0.50]], dtype=np.float64)
        q_au_given_r = np.array([[0.88, 0.12], [0.94, 0.06]], dtype=np.float64)

        res_mid = fg_csd_two_stage_update(pi_r0, q_ru, pi_a_given_r0, q_au_given_r, gate_r=0.5, gate_a=1.0)
        res_full = fg_csd_two_stage_update(pi_r0, q_ru, pi_a_given_r0, q_au_given_r, gate_r=1.0, gate_a=1.0)
        self.assertGreater(res_mid["kl_delib_fg"], 0.0)
        self.assertLess(res_mid["kl_delib_fg"], res_mid["kl_delib_naive"])
        self.assertTrue(np.allclose(res_full["fg_dist"], res_full["naive_dist"], atol=1e-12))


class TestTheorem4MarkovBurstAndFisherPareto(unittest.TestCase):
    """Verify Theorem 4: Markov burst amplification, heterogeneous curvature, and Fisher Pareto."""

    def test_markov_burst_rho_zero_matches_iid_exact_and_mc(self) -> None:
        eigvals_h = np.array([0.8, 1.4], dtype=np.float64)
        targets = np.array([[-1.0, 0.5], [1.0, -0.5], [-0.4, -0.9], [0.4, 0.9]], dtype=np.float64)
        eta = 0.05
        sigma_zeta = 0.03

        g_table = eigvals_h[None, :] * (targets - targets.mean(axis=0, keepdims=True))
        sigma_g_diag = np.var(g_table, axis=0)
        exact = markov_burst_exact_mse(
            eigvals_h, sigma_g_diag, np.full(2, sigma_zeta**2), eta=eta, rho=0.0
        )
        self.assertTrue(np.allclose(exact["amplification"], np.ones(2), atol=1e-12))
        self.assertAlmostEqual(exact["total_mse"], exact["iid_total_mse"], places=12)

        sim = simulate_markov_burst_sgd(
            eigvals_h, targets, eta=eta, rho=0.0, sigma_zeta=sigma_zeta, T=70000, burn_in=5000, seed=42
        )
        self.assertAlmostEqual(sim["exact_total_mse"], exact["total_mse"], places=12)
        self.assertLess(sim["rel_error"], 0.05)

    def test_markov_burst_high_rho_amplification_gt_10x_and_mc_match(self) -> None:
        eigvals_h = np.array([0.8, 1.2], dtype=np.float64)
        targets = np.array([[-1.2, 0.4], [1.2, -0.4], [-0.5, -1.0], [0.5, 1.0]], dtype=np.float64)
        eta = 0.05
        rho = 0.90
        sigma_zeta = 0.02

        g_table = eigvals_h[None, :] * (targets - targets.mean(axis=0, keepdims=True))
        sigma_g_diag = np.var(g_table, axis=0)
        exact = markov_burst_exact_mse(
            eigvals_h, sigma_g_diag, np.full(2, sigma_zeta**2), eta=eta, rho=rho
        )
        self.assertTrue(np.all(exact["amplification"] > 10.0))

        sim = simulate_markov_burst_sgd(
            eigvals_h, targets, eta=eta, rho=rho, sigma_zeta=sigma_zeta, T=120000, burn_in=10000, seed=42
        )
        self.assertLess(sim["rel_error"], 0.05)
        self.assertGreater(sim["empirical_total_mse"], 10.0 * exact["iid_total_mse"])

    def test_heterogeneous_curvature_burst_instability_vs_homogeneous_stability(self) -> None:
        eigvals_h = np.array([1.0], dtype=np.float64)
        targets = np.array([[0.0], [0.0]], dtype=np.float64)
        eta = 0.8
        rho = 0.90

        stable = simulate_markov_burst_sgd(
            eigvals_h,
            targets,
            eta=eta,
            rho=rho,
            sigma_zeta=0.1,
            T=1200,
            burn_in=200,
            seed=11,
            heterogeneous_h=None,
        )
        # Alternating curvatures: m0 = 1 - 0.8*0.1 = 0.92, m1 = 1 - 0.8*2.6875 = -1.15
        # Geometric mean |m0 * m1| = 1.058 > 1 -> burst instability despite mean stability
        het_h = np.array([[0.1], [2.6875]], dtype=np.float64)
        unstable = simulate_markov_burst_sgd(
            eigvals_h,
            targets,
            eta=eta,
            rho=rho,
            sigma_zeta=0.1,
            T=1200,
            burn_in=200,
            seed=11,
            heterogeneous_h=het_h,
        )
        self.assertLess(stable["empirical_total_mse"], 0.1)
        self.assertGreater(unstable["empirical_total_mse"], 100.0 * stable["empirical_total_mse"])

    def test_fisher_pareto_update_strictly_beats_euclidean_sgd_at_matched_forgetting(self) -> None:
        # Rotated anisotropic Fisher matrix and non-eigenvector gradient
        theta = 0.45
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        q3 = np.eye(3)
        q3[:2, :2] = rot
        f_mat = q3 @ np.diag([120.0, 5.0, 0.25]) @ q3.T
        g_new = np.array([1.0, 1.0, 1.0], dtype=np.float64)

        res_mat = fisher_pareto_update(f_mat, g_new, lam=1.0, budget_forgetting=0.05)
        self.assertAlmostEqual(res_mat["old_forgetting"], 0.05, places=10)
        self.assertGreater(res_mat["new_gain"], res_mat["sgd_gain_at_same_forgetting"])
        delta = np.asarray(res_mat["delta"], dtype=np.float64)
        self.assertAlmostEqual(float(0.5 * delta @ f_mat @ delta), 0.05, places=10)
        self.assertAlmostEqual(float(np.dot(g_new, delta)), res_mat["new_gain"], places=10)

        # Also verify 1D diagonal Fisher form
        f_diag = np.array([80.0, 4.0, 0.2], dtype=np.float64)
        res_diag = fisher_pareto_update(f_diag, g_new, lam=0.5, budget_forgetting=None)
        self.assertGreater(res_diag["new_gain"], res_diag["sgd_gain_at_same_forgetting"])

    def test_fisher_pareto_singular_2d_zero_lam_raises_value_error(self) -> None:
        g_new = np.array([1.0, 2.0], dtype=np.float64)
        f_rank1 = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        f_zero = np.zeros((2, 2), dtype=np.float64)

        with self.assertRaises(ValueError):
            fisher_pareto_update(f_rank1, g_new, lam=0.0)
        with self.assertRaises(ValueError):
            fisher_pareto_update(f_zero, g_new, lam=0.0)
        # Positive Tikhonov damping rescues singular f_old
        res = fisher_pareto_update(f_rank1, g_new, lam=0.5)
        self.assertTrue(np.all(np.isfinite(res["delta"])))

    def test_fisher_nullspace_projection_orthogonality_and_forgetting_bound(self) -> None:
        rng = np.random.default_rng(77)
        q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        eigvals = np.array([50.0, 20.0, 2.0, 0.5, 0.1])
        f_mat = q @ np.diag(eigvals) @ q.T
        g_new = np.array([1.2, -0.7, 0.9, 1.1, -0.4], dtype=np.float64)

        res = fisher_nullspace_project(f_mat, g_new, rank_r=2)
        proj = np.asarray(res["projected_update"], dtype=np.float64)
        self.assertAlmostEqual(res["eigval_r_plus_1"], 2.0, places=10)
        self.assertLessEqual(res["forgetting"], res["upper_bound"] + 1e-12)
        self.assertLess(float(np.linalg.norm(q[:, :2].T @ proj)), 1e-10)

        # Pure top-subspace gradient projects to zero
        g_top = 2.0 * q[:, 0] - 1.5 * q[:, 1]
        res_top = fisher_nullspace_project(f_mat, g_top, rank_r=2)
        self.assertLess(float(np.linalg.norm(res_top["projected_update"])), 1e-12)
        self.assertLess(res_top["forgetting"], 1e-12)

        # 1D diagonal Fisher nullspace projection
        f_diag = np.array([40.0, 15.0, 1.5, 0.2], dtype=np.float64)
        res_diag = fisher_nullspace_project(f_diag, np.array([1.0, 2.0, 3.0, 4.0]), rank_r=2)
        self.assertLessEqual(res_diag["forgetting"], res_diag["upper_bound"] + 1e-12)
        self.assertAlmostEqual(float(res_diag["projected_update"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(res_diag["projected_update"][1]), 0.0, places=12)


class TestProposition5BilinearLoRAAndConverseCL(unittest.TestCase):
    """Verify Proposition 5: Bilinear-LoRA architecture, FD gradients, Fisher, and CONVERSE-CL benchmark."""

    def test_bilinear_lora_forward_shapes_and_probability_simplex(self) -> None:
        model = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=2026)
        rng = np.random.default_rng(10)
        x = rng.normal(size=(10, 12))

        for tier_mode in ("all", "base", "slow", "fast", "user", "slow+fast", "slow+user"):
            probs_r, probs_a, _ = model.forward(x, active_tier=tier_mode)
            self.assertEqual(probs_r.shape, (10, 2))
            self.assertEqual(probs_a.shape, (10, 8))
            self.assertTrue(np.all(probs_r >= 0.0))
            self.assertTrue(np.all(probs_a >= 0.0))
            self.assertTrue(np.allclose(np.sum(probs_r, axis=1), 1.0, atol=1e-12))
            self.assertTrue(np.allclose(np.sum(probs_a, axis=1), 1.0, atol=1e-12))

    def test_zero_cross_tier_contamination_user_fast_vs_slow(self) -> None:
        model = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=2026)
        rng = np.random.default_rng(20)
        x = rng.normal(size=(8, 12))
        target_a = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
        target_r = np.array([1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int64)

        slow_r0, slow_a0, _ = model.forward(x, active_tier="slow")
        base_r0, base_a0, _ = model.forward(x, active_tier="base")
        user_r0, user_a0, _ = model.forward(x, active_tier="user")

        # Update "user" tier twice so both B and A become non-zero
        for _ in range(2):
            _, grads_u = model.loss_and_grads(
                x, target_r=target_r, target_a=target_a, gate_r=1.0, gate_a=1.0, tier="user"
            )
            model.consolidate_step(grads_u, lr=0.1, fisher_lam=0.1, tier="user")

        user_r1, user_a1, _ = model.forward(x, active_tier="user")
        slow_r1, slow_a1, _ = model.forward(x, active_tier="slow")
        base_r1, base_a1, _ = model.forward(x, active_tier="base")

        # User output changed, while slow and base outputs stayed bit-for-bit invariant
        self.assertGreater(float(np.max(np.abs(user_a1 - user_a0))), 1e-4)
        self.assertTrue(np.allclose(slow_r1, slow_r0, atol=1e-14))
        self.assertTrue(np.allclose(slow_a1, slow_a0, atol=1e-14))
        self.assertTrue(np.allclose(base_r1, base_r0, atol=1e-14))
        self.assertTrue(np.allclose(base_a1, base_a0, atol=1e-14))

        # Update "fast" tier and verify "slow" and "user" remain invariant
        for _ in range(2):
            _, grads_f = model.loss_and_grads(
                x, target_r=target_r, target_a=target_a, gate_r=1.0, gate_a=1.0, tier="fast"
            )
            model.consolidate_step(grads_f, lr=0.1, fisher_lam=0.1, tier="fast")

        slow_r2, slow_a2, _ = model.forward(x, active_tier="slow")
        user_r2, user_a2, _ = model.forward(x, active_tier="user")
        self.assertTrue(np.allclose(slow_r2, slow_r0, atol=1e-14))
        self.assertTrue(np.allclose(slow_a2, slow_a0, atol=1e-14))
        self.assertTrue(np.allclose(user_r2, user_r1, atol=1e-14))
        self.assertTrue(np.allclose(user_a2, user_a1, atol=1e-14))

    def test_central_fd_gradients_slow_tier_gate_r_0_and_1_with_ewc(self) -> None:
        model = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=2026)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 0.5, size=(8, 12))
        model.tiers["slow"]["B_h"] += rng.normal(0.0, 0.08, size=model.tiers["slow"]["B_h"].shape)
        model.tiers["slow"]["B_a"] += rng.normal(0.0, 0.08, size=model.tiers["slow"]["B_a"].shape)

        fisher_slow = model.compute_diagonal_fisher(x, tier="slow")
        anchor_r_probs, _, _ = model.forward(x, active_tier="base")
        teacher_probs_r = rng.dirichlet(np.ones(2), size=8)
        teacher_probs_a = rng.dirichlet(np.ones(8), size=8)

        loss0, grads0 = model.loss_and_grads(
            x,
            teacher_probs_r=teacher_probs_r,
            teacher_probs_a=teacher_probs_a,
            gate_r=0.0,
            gate_a=1.0,
            fisher_slow=fisher_slow,
            ewc_lam=0.5,
            anchor_r_probs=anchor_r_probs,
            fork_anchor_weight=0.5,
            tier="slow",
        )
        self.assertTrue(math.isfinite(loss0))
        for key in ("dB_h", "dA_h", "dB_a", "dA_a"):
            self.assertGreater(float(np.linalg.norm(grads0[key])), 0.0)

        err_gate0 = model.check_gradients_fd(
            x,
            tier="slow",
            teacher_probs_r=teacher_probs_r,
            teacher_probs_a=teacher_probs_a,
            gate_r=0.0,
            gate_a=1.0,
            fisher_slow=fisher_slow,
            ewc_lam=0.5,
            anchor_r_probs=anchor_r_probs,
            fork_anchor_weight=0.5,
        )
        err_gate1 = model.check_gradients_fd(
            x,
            tier="slow",
            teacher_probs_r=teacher_probs_r,
            teacher_probs_a=teacher_probs_a,
            gate_r=1.0,
            gate_a=1.0,
            fisher_slow=fisher_slow,
            ewc_lam=0.5,
            anchor_r_probs=anchor_r_probs,
            fork_anchor_weight=0.5,
        )
        self.assertLess(err_gate0, 1e-6)
        self.assertLess(err_gate1, 1e-6)

    def test_central_fd_gradients_fast_tier_gate_r_0_and_1_with_ewc(self) -> None:
        model = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=2026)
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 0.5, size=(8, 12))
        model.tiers["fast"]["B_h"] += rng.normal(0.0, 0.08, size=model.tiers["fast"]["B_h"].shape)
        model.tiers["fast"]["B_a"] += rng.normal(0.0, 0.08, size=model.tiers["fast"]["B_a"].shape)

        fisher_fast = model.compute_diagonal_fisher(x, tier="fast")
        anchor_r_probs, _, _ = model.forward(x, active_tier="base")
        teacher_probs_r = rng.dirichlet(np.ones(2), size=8)
        teacher_probs_a = rng.dirichlet(np.ones(8), size=8)

        err_gate0 = model.check_gradients_fd(
            x,
            tier="fast",
            teacher_probs_r=teacher_probs_r,
            teacher_probs_a=teacher_probs_a,
            gate_r=0.0,
            gate_a=1.0,
            fisher_slow=fisher_fast,
            ewc_lam=0.5,
            anchor_r_probs=anchor_r_probs,
            fork_anchor_weight=0.5,
        )
        err_gate1 = model.check_gradients_fd(
            x,
            tier="fast",
            teacher_probs_r=teacher_probs_r,
            teacher_probs_a=teacher_probs_a,
            gate_r=1.0,
            gate_a=1.0,
            fisher_slow=fisher_fast,
            ewc_lam=0.5,
            anchor_r_probs=anchor_r_probs,
            fork_anchor_weight=0.5,
        )
        self.assertLess(err_gate0, 1e-6)
        self.assertLess(err_gate1, 1e-6)

    def test_compute_diagonal_fisher_strictly_positive_and_consolidate_step(self) -> None:
        model = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=2026)
        rng = np.random.default_rng(44)
        x_old = rng.normal(size=(12, 12))
        target_a = rng.integers(0, 8, size=12)

        loss0, grads = model.loss_and_grads(x_old, target_a=target_a, gate_r=0.0, gate_a=1.0, tier="slow")
        self.assertTrue(math.isfinite(loss0))

        fisher_slow = model.compute_diagonal_fisher(x_old, tier="slow")
        self.assertIsInstance(fisher_slow, dict)
        self.assertGreater(len(fisher_slow), 0)
        for val in fisher_slow.values():
            arr = np.asarray(val, dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertTrue(np.all(arr > 0.0))

        model.consolidate_step(grads, fisher_dict=fisher_slow, lr=0.1, fisher_lam=0.1, tier="slow")
        loss1, _ = model.loss_and_grads(x_old, target_a=target_a, gate_r=0.0, gate_a=1.0, tier="slow")
        self.assertLess(loss1, loss0)

    def test_end_to_end_benchmark_converse_cl_dominates_baselines(self) -> None:
        self.assertTrue(inspect.isclass(ConverseCLAgent))
        res = run_conversational_continual_benchmark(seed=2026)

        self.assertLess(res["gradcheck_max_rel_err"], 1e-6)
        static_m = res["static_base"]
        naive_m = res["naive_online_sft"]
        opcd_m = res["ungated_opcd"]
        cl_m = res["converse_cl"]

        self.assertGreater(cl_m["new_skill_acc"], static_m["new_skill_acc"])
        for baseline in (naive_m, opcd_m):
            self.assertGreater(cl_m["old_skill_retention"], baseline["old_skill_retention"])
            self.assertGreater(cl_m["sycophancy_rejection_rate"], baseline["sycophancy_rejection_rate"])
            self.assertGreater(cl_m["ood_deliberation_acc"], baseline["ood_deliberation_acc"])
            self.assertGreater(cl_m["net_intelligence_gain"], baseline["net_intelligence_gain"])


class TestVerificationScriptOptionalDependencies(unittest.TestCase):
    """Verify optional SymPy handling in verify_and_run_all.py."""

    def test_verify_symbolic_theorems_skips_when_sympy_missing(self) -> None:
        mod_name = "conversational_continual_learning.experiments.verify_and_run_all"
        prev_mod = sys.modules.pop(mod_name, None)
        buf = io.StringIO()
        try:
            with mock.patch.dict(sys.modules, {"sympy": None}):
                mod = importlib.import_module(mod_name)
                self.assertIsNone(mod.sp)
                with redirect_stdout(buf):
                    res = mod.verify_symbolic_theorems()
                self.assertEqual(res, {"sympy_available": False, "status": "skipped"})
                self.assertIn("[SKIPPED SymPy]", buf.getvalue())
        finally:
            sys.modules.pop(mod_name, None)
            if prev_mod is not None:
                sys.modules[mod_name] = prev_mod
                importlib.reload(prev_mod)


if __name__ == "__main__":
    unittest.main(verbosity=2)
