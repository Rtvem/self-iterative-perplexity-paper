#!/usr/bin/env python3
"""Comprehensive unit & integration tests for the CLRA-32B engineering toolkit."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toolkit.tsvm_lora_merge import (
    _fast_lora_svd,
    compute_kl_optimal_scales,
    load_safetensors_as_numpy,
    merge_lora_fisher_tsvm,
    merge_lora_matrices,
    merge_peft_adapters,
    save_numpy_as_safetensors,
)
from toolkit.fixed_anchor_kl import (
    FixedAnchorKLConfig,
    FixedAnchorKLMonitor,
    compute_token_kl_np,
    estimate_cot_length_kl_tax,
)
from toolkit.cascaded_verifier import (
    CascadedTestTimeEngine,
    DeterministicCodeSandbox,
    NeuralPRMVerifier,
    SandboxResult,
    frechet_hoeffding_safe,
    soundness_barrier_report,
)
from toolkit.clra_calibrator import (
    audit_quantization_and_truncation,
    calibrate_jsonl,
    certify_soundness_barrier,
    clopper_pearson_ci,
    estimate_unbiased_rho,
    main as calibrator_main,
    predict_pass_k_crossover,
)
from toolkit.adaptive_ttc_scheduler import (
    GittinsTTCScheduler,
    TaskPrior,
    bayesian_hazard,
    expected_compute_closed_form,
    main as scheduler_main,
    optimal_cascade_order,
    speculative_escalation_check,
    u_k_beta,
)


class TestTSVMLoRAMerge(unittest.TestCase):
    def test_fast_qr_svd_matches_dense(self) -> None:
        rng = np.random.default_rng(1)
        B = rng.normal(size=(96, 8)).astype(np.float32)
        A = rng.normal(size=(8, 64)).astype(np.float32)
        scaling = 2.0
        U, s, Vt = _fast_lora_svd(B, A, scaling=scaling)
        reconstructed = (U * s[None, :]) @ Vt
        dense = scaling * (B.astype(np.float64) @ A.astype(np.float64))
        self.assertLess(np.linalg.norm(reconstructed - dense, ord="fro"), 1e-10)

    def test_polar_orthogonality_and_norm_equalization(self) -> None:
        rng = np.random.default_rng(2)
        # Branch 1 norm = 1x, Branch 2 norm = 3x => 10/90 raw energy skew
        B1 = rng.normal(scale=0.05, size=(128, 8))
        A1 = rng.normal(scale=0.05, size=(8, 128))
        B2 = rng.normal(scale=0.15, size=(128, 8))
        A2 = rng.normal(scale=0.05, size=(8, 128))

        Bm, Am, rep = merge_lora_matrices(
            [(B1, A1), (B2, A2)],
            scalings=[2.0, 2.0],
            equalize_norm=True,
            scale=0.65,
        )
        self.assertEqual(Bm.shape, (128, 16))
        self.assertEqual(Am.shape, (16, 128))
        self.assertGreater(rep.cross_before_fro, 0.05)
        self.assertLess(rep.cross_after_fro, 1e-10)
        self.assertLessEqual(rep.distortion_actual_max, rep.distortion_bound + 1e-6)
        self.assertAlmostEqual(rep.energy_shares_after[0], 0.5, places=5)
        self.assertAlmostEqual(rep.energy_shares_after[1], 0.5, places=5)

    def test_safetensors_bf16_and_peft_directory_merge(self) -> None:
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Test BF16 safetensors decoding
            f32_arr = np.array([[1.5, -2.25], [0.5, 4.0]], dtype=np.float32)
            u32 = f32_arr.view(np.uint32)
            bf16_raw = (u32 >> 16).astype(np.uint16).tobytes()
            hdr = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, len(bf16_raw)]}}).encode("utf-8")
            hdr += b" " * ((-len(hdr)) % 8)
            bf_path = root / "bf16.safetensors"
            bf_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bf16_raw)
            loaded, _ = load_safetensors_as_numpy(bf_path)
            np.testing.assert_allclose(loaded["w"], f32_arr, atol=1e-3)

            # Test full PEFT directory round-trip
            for idx, mult in enumerate([1.0, 4.0], start=1):
                d = root / f"adapter_{idx}"
                d.mkdir()
                save_numpy_as_safetensors(
                    {
                        "base_model.model.layers.0.mlp.down_proj.lora_B.weight": rng.normal(scale=0.05 * mult, size=(64, 4)).astype(np.float32),
                        "base_model.model.layers.0.mlp.down_proj.lora_A.weight": rng.normal(scale=0.05, size=(4, 64)).astype(np.float32),
                    },
                    d / "adapter_model.safetensors",
                )
                (d / "adapter_config.json").write_text(
                    json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8}), encoding="utf-8"
                )

            out_dir = root / "merged"
            summary = merge_peft_adapters(
                [root / "adapter_1", root / "adapter_2"],
                out_dir,
                equalize_norm=True,
                scale=0.5,
            )
            self.assertEqual(summary["n_modules_merged"], 1)
            self.assertLess(summary["max_cross_after_fro"], 1e-10)
            self.assertAlmostEqual(summary["mean_energy_shares_after"][0], 0.5, places=4)
            merged_w, _ = load_safetensors_as_numpy(out_dir / "adapter_model.safetensors")
            cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["r"], 8)
            self.assertEqual(cfg["lora_alpha"], 8)
            self.assertEqual(
                merged_w["base_model.model.layers.0.mlp.down_proj.lora_B.weight"].shape, (64, 8)
            )


class TestFixedAnchorKL(unittest.TestCase):
    def test_schulman_k3_properties_and_early_stop(self) -> None:
        rng = np.random.default_rng(10)
        anchor = rng.normal(size=(3, 12, 16))
        targets = np.argmax(anchor, axis=-1)
        think_mask = np.ones((3, 12), dtype=bool)

        # Identical distributions => exact zero KL
        self.assertAlmostEqual(
            compute_token_kl_np(anchor, anchor, estimator="schulman_k3", sampled_token_ids=targets),
            0.0,
            places=12,
        )
        # Random shift => nonnegative k3
        shifted = anchor + 0.8 * rng.normal(size=(3, 12, 16))
        k3 = compute_token_kl_np(shifted, anchor, estimator="schulman_k3", sampled_token_ids=targets)
        self.assertGreater(k3, 0.0)

        mon = FixedAnchorKLMonitor(FixedAnchorKLConfig(lam=0.08, max_abs_tok_kl=0.06, patience=1))
        m_safe = mon.step_np(1, anchor + 0.02 * rng.normal(size=(3, 12, 16)), anchor, targets, think_mask, mean_cot_tokens=5400.0)
        self.assertFalse(m_safe.should_stop)
        m_breach = mon.step_np(2, anchor + 1.5 * rng.normal(size=(3, 12, 16)), anchor, targets, think_mask, mean_cot_tokens=4568.0)
        self.assertTrue(m_breach.should_stop)
        self.assertIn("ceiling", m_breach.reason)
        self.assertIn("CoT length tax", m_breach.reason)

    def test_donsker_varadhan_cot_tax_matches_paper(self) -> None:
        tax = estimate_cot_length_kl_tax(mu_policy=4568.0, mu_anchor=5487.5, sigma_anchor=1800.0)
        self.assertAlmostEqual(tax, 0.1305, places=3)


class TestCascadedVerifier(unittest.TestCase):
    def test_sandbox_rejects_bugs_timeouts_and_banned_imports(self) -> None:
        sb = DeterministicCodeSandbox(timeout_s=0.4)
        self.assertFalse(sb.verify("import os\ndef f(): return 1", "assert f()==1").passed)
        self.assertFalse(sb.verify("def f(:\n pass", "assert True").passed)
        res_to = sb.verify("def f():\n while True: pass", "assert f()==1")
        self.assertFalse(res_to.passed)
        self.assertIn("Timeout", res_to.reason)
        self.assertTrue(sb.verify("```python\ndef add(a,b): return a+b\n```", "assert add(2,3)==5").passed)

    def test_cascade_overrides_noisy_prm_false_positive(self) -> None:
        wrong = "def sq(x): return x * 2"
        right = "def sq(x): return x * x"
        scores = {wrong: 0.99, right: 0.72}
        engine = CascadedTestTimeEngine(
            sandbox=DeterministicCodeSandbox(timeout_s=1.0),
            prm=NeuralPRMVerifier(score_fn=lambda _p, c: scores[c], threshold=0.5),
        )
        out = engine.solve_best_of_k("square x", [wrong, right], "assert sq(3) == 9")
        self.assertEqual(out["status"], "CASCADE_VERIFIED")
        self.assertEqual(out["selected_index"], 1)
        self.assertEqual(out["tier1_survivors"], 1)

    def test_stepwise_search_and_barriers(self) -> None:
        b_fail = soundness_barrier_report(p_L=0.22, p_F=0.699, eta_fp=0.15, eta_fn=0.15)
        self.assertFalse(b_fail["passes_soundness_barrier"])
        b_pass = soundness_barrier_report(p_L=0.22, p_F=0.699, eta_fp=0.01, eta_fn=0.18)
        self.assertTrue(b_pass["passes_soundness_barrier"])
        self.assertEqual(b_pass["K_star"], 7)

        fh = frechet_hoeffding_safe(0.22, 0.699, 0.03, 0.05, 0.15, 0.12)
        self.assertTrue(fh["unconditionally_correlation_immune"])

        engine = CascadedTestTimeEngine()
        res = engine.solve_stepwise_horizon(
            initial_state="",
            step_proposer=lambda _p, h, k: [f"bad_{h}", f"good_{h}"] if k >= 2 else [f"good_{h}"],
            step_verifiers=[
                lambda _p, c: SandboxResult(c == "good_0", "ok" if c == "good_0" else "bad", 0.1),
                lambda _p, c: SandboxResult(c == "good_1", "ok" if c == "good_1" else "bad", 0.1),
            ],
            k_branch=2,
        )
        self.assertTrue(res["solved_horizon"])
        self.assertEqual(res["completed_steps"], 2)


class TestPracticalCalibrator(unittest.TestCase):
    def test_unbiased_rho_eliminates_small_k_bias(self) -> None:
        rng = np.random.default_rng(77)
        # True Beta-Bernoulli: p=0.22, rho=0.12 => sigma_p2 = 0.020592
        p_t, rho_t = 0.22, 0.12
        a = p_t * (1.0 - rho_t) / rho_t
        b = (1.0 - p_t) * (1.0 - rho_t) / rho_t
        # Average across 500 independent K=4 trials of M=60 prompts
        rhos_u = []
        rhos_naive = []
        for idx in range(500):
            thetas = rng.beta(a, b, size=(60, 1))
            Y = rng.binomial(1, thetas, size=(60, 4))
            res = estimate_unbiased_rho(Y, n_bootstrap=0, seed=idx)
            rhos_u.append(res["rho_unbiased"])
            rhos_naive.append(res["rho_naive_biased"])
            # Exact algebraic equality between U-statistic and balanced ANOVA ICC(1)
            self.assertAlmostEqual(res["rho_unbiased"], res["rho_anova_check"], places=5)
        self.assertAlmostEqual(float(np.mean(rhos_u)), rho_t, delta=0.02)
        # Naive sample variance inflates by ~ (1-rho)/K = 0.22 -> ~0.34
        self.assertGreater(float(np.mean(rhos_naive)), 0.30)

    def test_clopper_pearson_go_nogo_gate(self) -> None:
        # Pure-Python fallback matches SciPy Clopper-Pearson accurately
        lo_sc, hi_sc = clopper_pearson_ci(2, 60, alpha_one_sided=0.05 / 3.0)
        self.assertGreater(hi_sc, 2.0 / 60.0)
        self.assertLess(lo_sc, 2.0 / 60.0)

        # Noisy PRM gets NO_GO
        noisy = certify_soundness_barrier(44, 200, 30, 156, 6, 44, p_F=0.699)
        self.assertEqual(noisy["decision"], "NO_GO")

        # Underpowered zero-FP cascade (N0=10 < zero-FP min ~38) gets NO_GO
        underpowered = certify_soundness_barrier(44, 200, 0, 10, 6, 44, p_F=0.699)
        self.assertEqual(underpowered["decision"], "NO_GO")

        # Properly audited zero-FP cascade (N0=80 >= 38, p_L >= 0.22 well estimated on Np=400) gets GO
        good = certify_soundness_barrier(96, 400, 0, 80, 10, 120, p_F=0.699)
        self.assertEqual(good["decision"], "GO")
        self.assertIsNotNone(good["certified_bounds"]["K_star_certified"])

    def test_quantization_and_top_p_bounds(self) -> None:
        # Check Theorem 4.11a-b exact numbers matching verify_theorems.py
        q = audit_quantization_and_truncation(eps_q=0.020, cot_tokens=1024, top_p_tail_eps=0.05, valid_tail_eps=0.002)
        self.assertAlmostEqual(q["trajectory_kl_ub_nats"], 0.2048, places=4)
        self.assertAlmostEqual(q["pinsker_pass1_drift_ub"], 0.32, places=4)
        self.assertAlmostEqual(q["compounded_valid_support_loss_zeta_eff"], 1.0 - (1.0 - 0.002) ** 1024, places=4)
        q_1000 = audit_quantization_and_truncation(eps_q=0.020, cot_tokens=1000, top_p_tail_eps=0.05, valid_tail_eps=0.002)
        self.assertAlmostEqual(q_1000["compounded_valid_support_loss_zeta_eff"], 0.8649, places=4)
        self.assertTrue(q["exceeds_darwin_kl_gate_006"])
        self.assertTrue(q["recommend_min_p_decoding"])

        # Popoviciu numerical spot check: KL(P_{l+delta} || P_l) <= eps_q^2 / 2
        rng = np.random.default_rng(19)
        ell = rng.normal(scale=1.5, size=100)
        delta = rng.uniform(-0.1, 0.1, size=100)
        p0 = np.exp(ell - np.max(ell))
        p0 /= np.sum(p0)
        p1 = np.exp((ell + delta) - np.max(ell + delta))
        p1 /= np.sum(p1)
        kl = float(np.sum(p1 * np.log(p1 / p0)))
        self.assertLessEqual(kl, 0.5 * (0.1 ** 2) + 1e-12)

    def test_crossover_diagnosis(self) -> None:
        base = {"p_hat": 0.22, "rho_unbiased": 0.12, "a_power_law": 1.6133, "b_beta": 5.72}
        sharp = {"p_hat": 0.38, "rho_unbiased": 0.38, "a_power_law": 0.62, "b_beta": 1.0116}
        diag_sharp = predict_pass_k_crossover(base, sharp)
        self.assertEqual(diag_sharp["regime"], "SHARPENED_INVERSION_RISK")
        self.assertEqual(diag_sharp["K_cross"], 10)
        self.assertIn("DAPO", diag_sharp["recommendation"])

        anch = {"p_hat": 0.36, "rho_unbiased": 0.14, "a_power_law": 2.2114, "b_beta": 3.9314}
        diag_anch = predict_pass_k_crossover(base, anch)
        self.assertEqual(diag_anch["regime"], "UNIFORM_DOMINANCE")
        self.assertIsNone(diag_anch["K_cross"])

    def test_jsonl_cli_calibration_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "base.jsonl"
            rlvr_path = root / "rlvr.jsonl"

            def _write_log(p_out: Path, p_true: float, rho_true: float, fp_rate: float) -> None:
                a = p_true * (1.0 - rho_true) / rho_true
                b = (1.0 - p_true) * (1.0 - rho_true) / rho_true
                lines = []
                for m in range(60):
                    th = float(rng.beta(a, b))
                    for k in range(8):
                        truth = int(rng.random() < th)
                        v_hat = 1 if (truth == 1 and rng.random() > 0.08) or (truth == 0 and rng.random() < fp_rate) else 0
                        lines.append(json.dumps({
                            "prompt_id": f"task_{m}",
                            "passed": truth,
                            "verifier_passed": v_hat,
                            "think_tokens": 900 if truth else 1200,
                            "logit_span": 0.04,
                        }))
                p_out.write_text("\n".join(lines), encoding="utf-8")

            _write_log(base_path, 0.22, 0.12, 0.005)
            _write_log(rlvr_path, 0.38, 0.40, 0.005)
            rep = calibrate_jsonl(base_path, rlvr_rollouts_path=rlvr_path, target_pf=0.699, anchor_cot_mean=1500.0)
            self.assertIn("base_correlation", rep)
            self.assertIn("soundness_gate", rep)
            self.assertIn("crossover_diagnosis", rep)
            self.assertEqual(rep["crossover_diagnosis"]["regime"], "SHARPENED_INVERSION_RISK")
            self.assertGreater(rep["cot_length_dv_tax_nats"], 0.0)

            out_json = root / "report.json"
            rc = calibrator_main(["--demo", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())


class TestAdaptiveTTCScheduler(unittest.TestCase):
    def test_closed_form_expected_compute_tricritical(self) -> None:
        # Compare closed form across a<1, a=1, a>1 against brute-force sum
        for (a, b) in [(0.62, 1.011579), (1.0, 4.0), (1.613333, 5.72), (2.211429, 3.931429)]:
            for zt in (0.0, 0.2):
                for K in (1, 8, 32):
                    brute = sum(zt + (1.0 - zt) * u_k_beta(k, a, b) for k in range(K))
                    cf = expected_compute_closed_form(K, a, b, zeta=zt)
                    self.assertAlmostEqual(brute, cf, places=10)
        # Finite ceiling check for a > 1, zeta = 0 (at K = 10^9)
        c_inf = expected_compute_closed_form(10**9, 1.613333, 5.72, zeta=0.0)
        self.assertAlmostEqual(c_inf, (1.613333 + 5.72 - 1.0) / 0.613333, places=3)
        # Bayesian hazard strictly decreases
        hs = [bayesian_hazard(k, 1.6, 5.7, zeta=0.2) for k in range(25)]
        self.assertTrue(all(hs[k + 1] < hs[k] for k in range(24)))

    def test_gittins_scheduler_beats_fixed_and_naive(self) -> None:
        rng = np.random.default_rng(4130)
        strata = [(100, 3.0, 1.5, 0.04, 0.5), (100, 1.5, 3.5, 0.15, 1.0), (100, 0.7, 5.5, 0.45, 2.5)]
        priors = []
        outcomes = {}
        for idx_s, (cnt, a, b, zt, cc) in enumerate(strata):
            for i in range(cnt):
                tid = f"s{idx_s}_{i}"
                priors.append(TaskPrior(tid, a, b, zt, cc))
                outcomes[tid] = (
                    np.zeros(32, dtype=int) if rng.random() < zt else rng.binomial(1, float(rng.beta(a, b)), size=32)
                )
        mean_c = float(np.mean([p.cost for p in priors]))
        budget = len(priors) * 6 * mean_c
        fixed_acc = sum(1 for arr in outcomes.values() if np.any(arr[:6] == 1)) / len(priors)

        # Compute Naive early-stop accuracy at matched cost budget via cap sweep
        naive_best = 0.0
        for cap in range(1, 20):
            cost_sum = 0.0
            sol_sum = 0
            for p in priors:
                w = np.flatnonzero(outcomes[p.task_id][:cap] == 1)
                if len(w) > 0:
                    sol_sum += 1
                    cost_sum += (int(w[0]) + 1) * p.cost
                else:
                    cost_sum += cap * p.cost
            if cost_sum <= budget:
                naive_best = max(naive_best, sol_sum / len(priors))

        sched = GittinsTTCScheduler(priors, max_k_per_task=32)
        res = sched.run_batch(lambda tid, k: bool(outcomes[tid][k]), total_budget=budget)
        self.assertGreater(res["solve_rate"], fixed_acc)
        self.assertGreaterEqual(res["solve_rate"], naive_best)

    def test_smith_rule_cascade_order_and_speculative_pareto(self) -> None:
        out = optimal_cascade_order([
            {"name": "ThinkPRM", "reject_prob": 0.4, "cost": 400.0},
            {"name": "AST", "reject_prob": 0.35, "cost": 0.1},
            {"name": "PRM-1.5B", "reject_prob": 0.45, "cost": 40.0},
            {"name": "Unit", "reject_prob": 0.55, "cost": 5.0},
        ])
        self.assertEqual(out["optimal_order"], ["AST", "Unit", "PRM-1.5B", "ThinkPRM"])
        self.assertGreater(out["speedup_vs_worst_order"], 5.0)
        sp_ok = speculative_escalation_check(p_draft=0.45, c_draft=1.0, p_big=0.70, c_big=8.0)
        self.assertTrue(sp_ok["pareto_dominant"])
        sp_bad = speculative_escalation_check(p_draft=0.10, c_draft=4.0, p_big=0.70, c_big=8.0)
        self.assertFalse(sp_bad["pareto_dominant"])

    def test_adaptive_scheduler_cli_demo(self) -> None:
        self.assertEqual(scheduler_main(["--demo"]), 0)


class TestFisherTSVM(unittest.TestCase):
    def test_fisher_tsvm_zero_kl_cross_and_optimal_scales(self) -> None:
        rng = np.random.default_rng(4140)
        d_out, d_in, r = 64, 64, 6
        act_rms = np.sqrt(np.geomspace(1000.0, 1.0, d_in))
        out_rms = np.sqrt(np.geomspace(500.0, 1.0, d_out))
        B1 = rng.normal(scale=0.04, size=(d_out, r))
        A1 = rng.normal(scale=0.04, size=(r, d_in))
        B2 = rng.normal(scale=0.04, size=(d_out, r))
        A2 = rng.normal(scale=0.04, size=(r, d_in))

        Bm, Am, rep = merge_lora_fisher_tsvm(
            [(B1, A1), (B2, A2)],
            activation_rms=act_rms,
            output_fisher_rms=out_rms,
            branch_gains=[2.5, 0.8],
            kl_budget=0.06,
        )
        self.assertEqual(Bm.shape, (d_out, 2 * r))
        self.assertLess(rep.kl_cross_fisher, 1e-10)
        self.assertGreater(rep.optimal_scales[0], rep.optimal_scales[1])

        # Verify Cauchy-Schwarz scales beat uniform scales at equal KL budget
        gains = [2.4, 1.0]
        nus = [0.6, 1.2]
        s_opt = compute_kl_optimal_scales(gains, nus, kl_budget=0.06)
        util_opt = sum(g * s for g, s in zip(gains, s_opt))
        s_unif = math.sqrt(2.0 * 0.06 / sum(nu * nu for nu in nus))
        util_unif = sum(gains) * s_unif
        self.assertGreater(util_opt, util_unif)

    def test_fisher_eckart_young_zero_latency_compression(self) -> None:
        # Canonical diagonal separation + PEFT directory Fisher zero-latency rank-r test
        act_2 = np.sqrt(np.array([4000.0, 1.0]))
        B1 = np.array([[1.0], [0.0]])
        A1 = np.array([[1.0, 0.0]])
        B2 = np.array([[0.0], [2.0]])
        A2 = np.array([[0.0, 1.0]])
        Bm, Am, rep = merge_lora_fisher_tsvm(
            [(B1, A1), (B2, A2)],
            activation_rms=act_2,
            equalize_kl_norm=False,
            scale=1.0,
            target_rank=1,
        )
        self.assertEqual(Bm.shape, (2, 1))
        self.assertEqual(Am.shape, (1, 2))
        self.assertGreater(rep.kl_compression_speedup, 100.0)


if __name__ == "__main__":
    unittest.main()
