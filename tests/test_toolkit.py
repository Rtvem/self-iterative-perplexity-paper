#!/usr/bin/env python3
"""Comprehensive unit & integration tests for the CLRA-32B engineering toolkit."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import warnings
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
from toolkit.extract_activation_rms import (
    RunningRMSAccumulator,
    compute_activation_rms_np,
    main as extract_rms_main,
)
from toolkit.clra_engine import (
    ASTRepoVirtualizer,
    CLRAEngine,
    CLRAEngineConfig,
    CLRATask,
    create_openai_proxy_server,
    main as clra_engine_main,
)
from toolkit.clra_calibrator import load_rollouts_jsonl
from toolkit.halo_async_rl_bridge import (
    audit_halo_metrics_jsonl,
    audit_k3_clamp_and_moe_replay,
    audit_score_centering,
    main as halo_bridge_main,
    optimal_breaker_threshold,
    optimal_geo_band,
)
from toolkit.multiskill_posttraining import (
    GoodhartPeakMonitor,
    anderson_duffin_parallel_sum,
    bhattacharyya_routing_coeff,
    closed_loop_sequential_hc_fmerge,
    compute_dop_grpo_advantages,
    compute_grpo_advantages,
    cross_ratio_refusal_audit,
    damped_anchor_schedule,
    goodhart_peak_analysis,
    harmonic_routing_overlap,
    hc_fmerge_lora,
    homogeneity_probability,
    main as multiskill_main,
    moe_routing_hc_fmerge,
    operator_covariance_laplacian,
)
from benchmarks.run_local_parity_bench import main as bench_main, run_benchmark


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

    def test_schulman_k3_full_vocab_exact_extreme_logits(self) -> None:
        lp = np.array([0.0, -50.0], dtype=np.float64)
        lp0 = np.array([-50.0, 0.0], dtype=np.float64)
        kl = compute_token_kl_np(lp, lp0, estimator="schulman_k3", sampled_token_ids=None)
        self.assertAlmostEqual(kl, 50.0, places=9)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kl_inf = compute_token_kl_np(
                np.array([0.0, -np.inf], dtype=np.float64),
                np.array([0.0, -np.inf], dtype=np.float64),
                estimator="schulman_k3",
                sampled_token_ids=None,
            )
        self.assertEqual(kl_inf, 0.0)
        self.assertFalse(any(issubclass(w.category, RuntimeWarning) for w in caught))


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
        # Check tab:excluded_known #10 (ex-Thm 4.11a-b) exact numbers matching verify_theorems.py
        q = audit_quantization_and_truncation(eps_q=0.020, cot_tokens=1024, top_p_tail_eps=0.05, valid_tail_eps=0.002)
        self.assertAlmostEqual(q["trajectory_kl_ub_nats"], 0.2048, places=4)
        self.assertAlmostEqual(q["pinsker_pass1_drift_ub"], 0.32, places=4)
        self.assertAlmostEqual(q["compounded_valid_support_loss_zeta_eff"], 1.0 - (1.0 - 0.002) ** 1024, places=4)
        q_1000 = audit_quantization_and_truncation(eps_q=0.020, cot_tokens=1000, top_p_tail_eps=0.05, valid_tail_eps=0.002)
        self.assertAlmostEqual(q_1000["compounded_valid_support_loss_zeta_eff"], 0.8649, places=4)
        self.assertTrue(q["exceeds_10pp_pinsker_traj_budget"])
        self.assertFalse(q["exceeds_parity_traj_kl_05215"])
        self.assertFalse(q["exceeds_per_token_kl_gate_006"])
        q_slop = audit_quantization_and_truncation(eps_q=0.060, cot_tokens=1024)
        self.assertTrue(q_slop["exceeds_parity_traj_kl_05215"])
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

    def test_expected_compute_closed_form_numerical_stability(self) -> None:
        self.assertAlmostEqual(
            expected_compute_closed_form(1000, 1.0 + 1.1e-10, 100.0),
            240.244899140800,
            places=9,
        )
        self.assertAlmostEqual(
            expected_compute_closed_form(10, 0.7, 1e16),
            10.0,
            places=11,
        )
        self.assertAlmostEqual(
            expected_compute_closed_form(10000, 1.0 + 1.1e-10, 100.0),
            462.007934,
            places=5,
        )
        self.assertAlmostEqual(
            expected_compute_closed_form(10000, 0.7, 1e16),
            9999.999999996500,
            places=10,
        )
        ref_1e9 = 1612.3092399820665
        got_1e9 = expected_compute_closed_form(1000000000, 1.0 + 9e-8, 100.0)
        self.assertLess(abs(got_1e9 - ref_1e9) / ref_1e9, 1e-10)
        self.assertAlmostEqual(
            expected_compute_closed_form(4097, 1.0 + 1.1e-7, 1e16),
            4096.999999999161,
            places=10,
        )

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


class TestActivationRMSExtractor(unittest.TestCase):
    def test_streaming_rms_and_fisher_peft_merge_roundtrip(self) -> None:
        rng = np.random.default_rng(77)
        d_out, d_in, r = 48, 48, 6
        mod_hf = "model.layers.0.self_attn.q_proj"
        true_rms = np.sqrt(np.geomspace(1600.0, 1.0, d_in))

        acc = RunningRMSAccumulator()
        batches = [rng.normal(size=(20, 8, d_in)) * true_rms[None, None, :] for _ in range(3)]
        full = np.concatenate([b.reshape(-1, d_in) for b in batches], axis=0)
        for b in batches:
            acc.update(mod_hf, b)

        expected_rms = np.sqrt(np.mean(full * full, axis=0))
        np.testing.assert_allclose(acc.rms_array(mod_hf), expected_rms, rtol=1e-6, atol=1e-6)
        self.assertGreater(acc.condition_numbers()[mod_hf], 500.0)

        one_shot = compute_activation_rms_np({mod_hf: full}, peft_prefix="")
        self.assertIn(mod_hf, one_shot)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            act_json = root / "act_rms.json"
            # Save WITHOUT `base_model.` prefix to verify _lookup_activation_rms resolves it cleanly
            stats = acc.save_json(act_json, peft_prefix="")
            self.assertEqual(stats["n_modules"], 1)
            rms_map = json.loads(act_json.read_text(encoding="utf-8"))

            for name, mult in [("exp_a", 1.0), ("exp_b", 2.5)]:
                d = root / name
                d.mkdir()
                B = rng.normal(scale=0.04 * mult, size=(d_out, r)).astype(np.float32)
                A = rng.normal(scale=0.04, size=(r, d_in)).astype(np.float32)
                save_numpy_as_safetensors(
                    {
                        f"base_model.{mod_hf}.lora_B.weight": B,
                        f"base_model.{mod_hf}.lora_A.weight": A,
                    },
                    d / "adapter_model.safetensors",
                )
                (d / "adapter_config.json").write_text(
                    json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 12}), encoding="utf-8"
                )

            out_dir = root / "merged"
            summary = merge_peft_adapters(
                [root / "exp_a", root / "exp_b"],
                out_dir,
                activation_rms_map=rms_map,
                branch_gains=[2.0, 1.0],
                kl_budget_per_layer=0.06,
                target_rank=r,
            )
            self.assertTrue(summary["fisher_whitened_used"])
            self.assertEqual(summary["target_rank"], r)
            self.assertLess(summary["layers"][0]["kl_cross_fisher"], 1e-10)
            merged_t, _ = load_safetensors_as_numpy(out_dir / "adapter_model.safetensors")
            self.assertEqual(merged_t[f"base_model.{mod_hf}.lora_B.weight"].shape, (d_out, r))

    def test_extract_activation_rms_cli_demo(self) -> None:
        self.assertEqual(extract_rms_main(["--demo"]), 0)


class TestCLRAEngine(unittest.TestCase):
    def test_ast_repo_virtualizer_bounds_and_retrieval(self) -> None:
        virt = ASTRepoVirtualizer(ROOT / "toolkit")
        self.assertGreater(len(virt.chunks), 20)
        res = virt.retrieve("GittinsTTCScheduler optimal_cascade_order merge_lora_fisher_tsvm", max_tokens=600, top_k=6)
        self.assertLessEqual(res["estimated_tokens"], 600)
        self.assertTrue(len(res["chunks"]) >= 1)
        self.assertTrue(len(res["context"]) > 0)

    def test_smith_short_circuit_speculation_and_batch_jsonl(self) -> None:
        prm_calls = [0]

        def _counting_prm(_p: str, _c: str) -> float:
            prm_calls[0] += 1
            return 0.9

        def _draft_gen(prompt: str, _k: int, _t: float) -> list[str]:
            if "double_x" in prompt:
                return ["```python\ndef double_x(x):\n    return 2 * x\n```"]
            return ["```python\ndef broken(\n    return 0\n```"]

        def _main_gen(prompt: str, _k: int, _t: float) -> list[str]:
            if "square_x" in prompt:
                return ["<think>Compute x * x.</think>\n```python\ndef square_x(x):\n    return x * x\n```"]
            return ["```python\ndef double_x(x):\n    return 2 * x\n```"]

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "rollouts.jsonl"
            engine = CLRAEngine(
                main_generator=_main_gen,
                draft_generator=_draft_gen,
                prm=NeuralPRMVerifier(score_fn=_counting_prm, threshold=0.5),
                repo_virtualizer=ASTRepoVirtualizer(ROOT / "toolkit"),
                config=CLRAEngineConfig(cost_main=4.0, cost_draft=1.0, jsonl_log_path=log_path),
            )
            self.assertEqual(
                engine.smith_plan["optimal_order"],
                ["AST_Syntax_Safety", "UnitTests_Subprocess", "Neural_PRM"],
            )

            # Verify AST stage short-circuits before subprocess or PRM
            prm_calls[0] = 0
            bad = engine.verify_candidate("p", "```python\ndef f(:\n    pass\n```", "assert f() == 1")
            self.assertFalse(bad["accepted"])
            self.assertEqual(bad["reject_stage"], "AST_Syntax_Safety")
            self.assertEqual(bad["stages_run"], ["AST_Syntax_Safety"])
            self.assertEqual(prm_calls[0], 0)

            # Solve single: draft fails AST -> main succeeds on attempt 1
            res = engine.solve_single(
                prompt="Implement square_x(x)",
                unit_tests="assert square_x(4) == 16\nassert square_x(-3) == 9\n",
                max_k=3,
                task_id="square_x_single",
            )
            self.assertTrue(res["accepted"])
            self.assertEqual(res["attempts"], 2)
            self.assertEqual(res["tiers_used"], ["draft", "main"])
            self.assertAlmostEqual(res["total_cost"], 5.0, places=4)

            tasks = [
                CLRATask("double_x", "Implement double_x(x)", "assert double_x(5) == 10\n", prior=TaskPrior("double_x", 3.0, 1.5, 0.05, 1.0)),
                CLRATask("square_x", "Implement square_x(x)", "assert square_x(5) == 25\n", prior=TaskPrior("square_x", 2.0, 2.0, 0.05, 1.5)),
            ]
            batch = engine.solve_batch(tasks, total_budget=16.0, max_k_per_task=4, run_calibration=True)
            self.assertEqual(batch["oracle_solved"], 2)
            self.assertEqual(batch["draft_rollouts"], 2)
            self.assertEqual(batch["main_rollouts"], 1)
            self.assertTrue(log_path.is_file())
            loaded = load_rollouts_jsonl(log_path)
            self.assertGreaterEqual(loaded["n_p_total"], 3)

    def test_openai_proxy_end_to_end(self) -> None:
        def _draft(_p: str, _k: int, _t: float) -> list[str]:
            return ["```python\ndef add1(x):\n    return x + 1\n```"]

        def _main(_p: str, _k: int, _t: float) -> list[str]:
            return ["Hello from CLRA-Local main model."]

        engine = CLRAEngine(
            main_generator=_main,
            draft_generator=_draft,
            repo_virtualizer=ASTRepoVirtualizer(ROOT / "toolkit"),
            config=CLRAEngineConfig(model_name="CLRA-Test-32B", draft_model_name="CLRA-Test-8B"),
        )
        srv = create_openai_proxy_server("127.0.0.1", 0, engine, quiet=True)
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["model"], "CLRA-Test-32B")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                models = json.loads(r.read().decode("utf-8"))
            self.assertEqual(models["data"][0]["id"], "CLRA-Test-32B")

            # Code request with unit tests routed via draft
            payload_code = json.dumps({
                "model": "CLRA-Test-32B",
                "messages": [{"role": "user", "content": "Write add1(x)"}],
                "clra": {"unit_tests": "assert add1(2) == 3\n", "max_k": 2},
            }).encode("utf-8")
            req1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload_code,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req1, timeout=10) as r:
                resp1 = json.loads(r.read().decode("utf-8"))
            self.assertTrue(resp1["clra_meta"]["accepted"])
            self.assertEqual(resp1["clra_meta"]["tiers_used"], ["draft"])

            # Plain chat fallback
            payload_chat = json.dumps({
                "messages": [{"role": "user", "content": "Say hello"}],
            }).encode("utf-8")
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload_chat,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=10) as r:
                resp2 = json.loads(r.read().decode("utf-8"))
            self.assertEqual(resp2["clra_meta"]["status"], "SINGLE_PASS_NO_TESTS")

            # Malformed request -> 400
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_clra_engine_cli_demo(self) -> None:
        self.assertEqual(clra_engine_main(["--demo"]), 0)


class TestLocalParityBenchmark(unittest.TestCase):
    def test_parity_benchmark_mock_and_cli(self) -> None:
        rep = run_benchmark(mode="mock", budget_per_task=10.0, repeats=1, seed=2026)
        self.assertEqual(rep["mode"], "mock")
        self.assertEqual(rep["n_tasks"], 12)
        fixed_r, naive_r, clra_r = rep["results"]
        self.assertGreater(clra_r["solve_rate"], fixed_r["solve_rate"])
        self.assertGreaterEqual(clra_r["solve_rate"], naive_r["solve_rate"])
        self.assertLess(clra_r["cost_per_solved"], fixed_r["cost_per_solved"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            md_out = root / "bench.md"
            json_out = root / "bench.json"
            roll_out = root / "rollouts.jsonl"
            rc = bench_main([
                "--mode", "mock",
                "--budget-per-task", "10.0",
                "--repeats", "1",
                "--md-out", str(md_out),
                "--json-out", str(json_out),
                "--rollouts-out", str(roll_out),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(md_out.is_file())
            self.assertTrue(json_out.is_file())
            self.assertTrue(roll_out.is_file())


class TestHaloAsyncRLBridge(unittest.TestCase):
    def test_geo_band_and_breaker_calibration(self) -> None:
        gb = optimal_geo_band(eps_num=0.05, turn_tokens=128, alpha_mask=0.05)
        self.assertLess(gb["expected_negative_logratio_floor"], 0.0)
        self.assertGreater(gb["delta_star_nats"], 0.01)
        self.assertFalse(gb["safe_for_halo_099_101"])
        self.assertTrue(gb["safe_for_halo_095_105"])
        self.assertLess(gb["recommended_isr_geo_band_min"], 1.0)
        self.assertGreater(gb["recommended_isr_geo_band_max"], 1.0)

        gb_lag = optimal_geo_band(eps_num=0.05, turn_tokens=128, alpha_mask=0.05, eps_lag=0.03)
        self.assertAlmostEqual(gb_lag["eps_tot"], 0.08, places=6)
        self.assertAlmostEqual(gb_lag["delta_star_nats"], 0.02241, places=5)
        self.assertGreater(gb_lag["delta_star_nats"], gb["delta_star_nats"])

        brk = optimal_breaker_threshold(sigma_d=0.015, delta=0.025, gamma=0.5, n_batch=64, snr=0.35)
        self.assertTrue(brk["within_halo_sane_range_03_05"])
        self.assertAlmostEqual(brk["optimal_skip_update_masked_frac"], 0.3974, places=3)

    def test_score_centering_k3_and_moe_replay(self) -> None:
        sc_ok = audit_score_centering(head_mass_p=0.80, head_mass_q=0.95, tv_tail=0.1, tis_clip=3.0)
        self.assertFalse(sc_ok["saturated"])
        self.assertEqual(sc_ok["regime"], "ACTIVE_TAIL_RESCALING")

        sc_sat = audit_score_centering(head_mass_p=0.70, head_mass_q=0.85, tv_tail=0.1, tis_clip=3.0)
        self.assertTrue(sc_sat["saturated"])
        self.assertEqual(sc_sat["regime"], "SATURATED_PLAIN_TIS_TAIL")
        self.assertTrue(sc_sat["recommend_increase_top_k"])

        k3m = audit_k3_clamp_and_moe_replay(
            kl_clamp_frac=0.01, clamp_c=5.0, replay_flip_rate=0.05, n_moe_layers=32, seq_len=512
        )
        self.assertTrue(k3m["exceeds_on_policy_ceiling"])
        self.assertLess(k3m["ess_multiplier_without_replay"], 0.35)
        self.assertTrue(k3m["recommend_routing_replay"])

    def test_halo_jsonl_audit_and_yaml_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_p = root / "halo_metrics.jsonl"
            yaml_p = root / "halo_calibrated.yaml"
            records = [
                {
                    "sampling/logratio_mean": -0.0025,
                    "sampling/is_masked_traj_frac": 0.12,
                    "sampling/is_ess_frac": 0.85,
                    "kl_clamp_frac": 0.002,
                    "routing/replay_flip_rate": 0.02,
                    "score_centering/sampler_head_mass_mean": 0.93,
                    "score_centering/tail_ratio_mean": 0.25,
                    "advantage/net_token_mass": -0.08,
                }
            ]
            log_p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            rep = audit_halo_metrics_jsonl(log_p, turn_tokens=256, n_moe_layers=32)
            self.assertIn("isr_geo_band_min:", rep["recommended_halo_yaml"])
            self.assertEqual(halo_bridge_main(["--logs", str(log_p), "--yaml-out", str(yaml_p)]), 0)
            self.assertTrue(yaml_p.is_file())
            self.assertEqual(halo_bridge_main(["--demo"]), 0)


class TestMultiskillPosttraining(unittest.TestCase):
    def test_dop_grpo_continuity_and_cross_ratio(self) -> None:
        self.assertLess(homogeneity_probability(0.10, 8, 0.0), homogeneity_probability(0.10, 8, 0.30))

        rng = np.random.default_rng(7)
        v = (rng.random((600, 8)) < 0.08).astype(np.float64)
        s = rng.normal(size=(600, 8)) - 0.5 * v
        g0 = compute_grpo_advantages(v, s, w_aux=0.0)
        gt = compute_grpo_advantages(v, s, w_aux=1e-6)
        cov0 = float(np.mean(np.sum(g0 * (s - s.mean(axis=1, keepdims=True)), axis=1) / 8.0))
        covt = float(np.mean(np.sum(gt * (s - s.mean(axis=1, keepdims=True)), axis=1) / 8.0))
        self.assertGreater(covt - cov0, 0.25)

        d0, _ = compute_dop_grpo_advantages(v, s, w_aux=0.0)
        dt, diag = compute_dop_grpo_advantages(v, s, w_aux=1e-6)
        self.assertLess(diag["max_inner_product_drift"], 1e-12)
        self.assertLess(float(np.max(np.abs(dt - d0))), 1e-4)

        # 1D input + all-fail vs all-pass gating + optional safety penalty
        all_fail = np.zeros(4)
        s1d = np.array([1.0, 2.0, 3.0, 4.0])
        a1d, _ = compute_dop_grpo_advantages(all_fail, s1d, w_aux=0.5, sigma_v_global=0.3, sigma_s_global=1.0)
        self.assertTrue(np.allclose(a1d, 0.0))

        sv = np.array([0.0, 0.0, 1.0, 0.0])
        a_safe, _ = compute_dop_grpo_advantages(np.ones(4), s1d, w_aux=0.0, sigma_v_global=0.3, sigma_s_global=1.0, safety_violation=sv, lambda_safe=2.0)
        self.assertLess(float(a_safe[2]), float(a_safe[0]))

        cr = cross_ratio_refusal_audit(0.08, 0.12, 0.35, 0.45, lam_s=3.0, beta=0.5)
        self.assertLess(cr["odds_cross_ratio"], 1.0)
        self.assertEqual(cr["covariance_sign_all_lambda"], -1)
        self.assertAlmostEqual(cr["accuracy_at_crit"], 0.20, places=11)
        self.assertTrue(cr["refusal_collapse_risk_if_unbalanced"])

    def test_hc_fmerge_anderson_duffin_and_moe(self) -> None:
        rng = np.random.default_rng(11)
        b1 = rng.normal(size=(6, 6))
        b2 = rng.normal(size=(6, 6))
        s1 = b1 @ b1.T + 0.2 * np.eye(6)
        s2 = b2 @ b2.T + 0.2 * np.eye(6)
        p12 = anderson_duffin_parallel_sum(s1, s2)
        p12_inv = np.linalg.inv(np.linalg.inv(s1) + np.linalg.inv(s2))
        self.assertLess(float(np.max(np.abs(p12 - p12_inv))), 1e-11)

        lap = operator_covariance_laplacian([s1, s2, b1 @ b1.T + 0.5 * np.eye(6)])
        self.assertGreater(float(np.min(np.linalg.eigvalsh(lap))), -1e-11)

        # Orthogonal RMS subspaces yield zero interference
        dws = [rng.normal(size=(8, 6)), rng.normal(size=(8, 6))]
        rms1 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        rms2 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        _, rep_orth = hc_fmerge_lora(dws, [rms1, rms2], ridge=1e-12)
        self.assertLess(rep_orth.loss_hc_unconstrained, 1e-10)
        self.assertGreater(rep_orth.loss_hom_average, 0.1)

        # Rank-r truncation matches exact L* + tail loss (with ridge=0 on well-conditioned PD covs)
        covs = [s1, s2]
        _, rep_r = hc_fmerge_lora([rng.normal(size=(8, 6)), rng.normal(size=(8, 6))], covs, target_rank=3, ridge=0.0)
        self.assertAlmostEqual(rep_r.loss_hc_rank_r, rep_r.loss_hc_unconstrained + rep_r.rank_tail_loss, places=10)

        # MoE routing harmonic ratio: exact H(pi1, pi2) when per-expert discrepancy is uniform, <= naive generally
        pis = [rng.dirichlet(np.full(12, 0.2)), rng.dirichlet(np.full(12, 0.2))]
        d_pair = rng.normal(size=(8, 6))
        exp_deltas_unif = [[d_pair.copy() for _ in range(12)], [-d_pair.copy() for _ in range(12)]]
        _, moe_unif = moe_routing_hc_fmerge(exp_deltas_unif, pis, ridge=0.0)
        self.assertAlmostEqual(moe_unif["loss_ratio_hc_over_naive"], moe_unif["harmonic_overlap"], places=9)
        self.assertLessEqual(moe_unif["harmonic_overlap"], moe_unif["bhattacharyya_coeff"] + 1e-12)
        exp_deltas = [[rng.normal(size=(8, 6)) for _ in range(12)] for _ in range(2)]
        _, moe_diag = moe_routing_hc_fmerge(exp_deltas, pis)
        self.assertLess(moe_diag["loss_moe_hc"], moe_diag["loss_moe_naive_unweighted"])
        self.assertLess(abs(harmonic_routing_overlap(pis[0], pis[0]) - 1.0), 1e-12)
        self.assertLess(abs(bhattacharyya_routing_coeff(pis[0], pis[0]) - 1.0), 1e-12)

    def test_closed_loop_residual_and_goodhart_monitor(self) -> None:
        rng = np.random.default_rng(19)
        ws = [rng.normal(scale=0.25 / 4.0, size=(16, 16)) for _ in range(5)]
        td = [[rng.normal(scale=0.35 / 4.0, size=(16, 4)) @ rng.normal(size=(4, 16)) for _ in range(5)] for _ in range(2)]
        q_orth, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        xs = []
        for m in range(2):
            eigs = np.full(16, 0.15)
            eigs[m * 7 : (m + 1) * 7] = 2.5
            xs.append(q_orth @ (np.sqrt(eigs)[:, None] * rng.normal(size=(16, 160))))
        w_lm = rng.normal(scale=0.25, size=(20, 16))
        merged, metrics = closed_loop_sequential_hc_fmerge(ws, td, xs, target_rank=4, lm_head=w_lm)
        self.assertEqual(len(merged), 5)
        self.assertLess(metrics["closed_loop"]["mean_kl"], metrics["open_loop"]["mean_kl"])
        self.assertLess(metrics["open_loop"]["mean_kl"], metrics["naive"]["mean_kl"])
        self.assertLessEqual(metrics["closed_loop"]["mean_kl"], metrics["closed_loop"]["kl_sharp_quarter_bound_duhamel"] + 1e-12)

        gp = goodhart_peak_analysis(p0=0.15, h0=0.002, r_a=0.90, r_h=1.00, r_b=0.05, beta=0.5)
        self.assertTrue(gp.first_step_feasible)
        self.assertAlmostEqual(gp.kl_star, math.log(gp.a_max / 0.15), places=12)
        sched = damped_anchor_schedule(beta=0.5, alpha=gp.alpha_star, num_stages=120)
        self.assertAlmostEqual(float(sched[-1]), gp.b_star, places=6)

        # Verify exact algebraic equivalence with Theorem 4.6(d) (ex-Thm 4.5(c) / tab:excluded_known #4):
        # tilde_beta = alpha * beta, tilde_lambda = (1 - alpha) * beta, rho = tilde_beta / (tilde_beta + tilde_lambda) = alpha
        beta_val = 0.5
        lam_tilde = (1.0 - gp.alpha_star) * beta_val
        beta_tilde = gp.alpha_star * beta_val
        rho_45 = beta_tilde / (beta_tilde + lam_tilde)
        b_45 = (1.0 - (rho_45 ** np.arange(1, 121, dtype=np.float64))) / lam_tilde
        self.assertLess(float(np.max(np.abs(sched - b_45))), 1e-14)

        mon = GoodhartPeakMonitor(r_a_valid=0.90, p0_base=0.15, beta=0.5)
        c1 = mon.step(mean_proxy_reward=0.60, kl_to_p0=0.80)
        self.assertEqual(c1["status"], "CLIMBING")
        self.assertIsNone(c1["first_step_feasible"])
        c2 = mon.step(mean_proxy_reward=0.9001, kl_to_p0=gp.kl_star, cumulative_B=gp.b_star)
        self.assertEqual(c2["status"], "GOODHART_PEAK_STOP")
        self.assertTrue(c2["first_step_feasible"])
        self.assertAlmostEqual(c2["recommended_damping_alpha"], gp.alpha_star, places=6)

        # Infeasible 1/beta > Lambda* flags first_step_feasible=False + warns while preserving alpha_star=0.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gp_infeas = goodhart_peak_analysis(p0=0.15, h0=0.20, r_a=0.90, r_h=1.00, r_b=0.05, beta=0.2)
            self.assertFalse(gp_infeas.first_step_feasible)
            self.assertEqual(gp_infeas.alpha_star, 0.0)
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))

        with warnings.catch_warnings(record=True) as caught_mon:
            warnings.simplefilter("always")
            mon_infeas = GoodhartPeakMonitor(r_a_valid=0.90, p0_base=0.15, beta=0.2)
            c_infeas = mon_infeas.step(mean_proxy_reward=0.60, kl_to_p0=0.5, cumulative_B=gp_infeas.b_star)
            self.assertFalse(c_infeas["first_step_feasible"])
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught_mon))

        with warnings.catch_warnings(record=True) as caught_sched:
            warnings.simplefilter("always")
            damped_anchor_schedule(beta=0.2, alpha=0.0, num_stages=5, max_pressure=gp_infeas.b_star)
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught_sched))

        # Feasible max_pressure=gp.b_star with large num_stages must not emit 1-ULP false-positive UserWarning
        with warnings.catch_warnings(record=True) as caught_feas:
            warnings.simplefilter("always")
            sched_feas = damped_anchor_schedule(0.5, gp.alpha_star, 10000, max_pressure=gp.b_star)
            self.assertFalse(any(issubclass(w.category, UserWarning) for w in caught_feas))
            self.assertAlmostEqual(float(sched_feas[-1]), gp.b_star, places=12)

        # Conservative r_a_uncertainty triggers early-stop before noisy overestimate crosses r_a_valid
        mon_cons = GoodhartPeakMonitor(r_a_valid=0.90, p0_base=0.15, beta=0.5, r_a_uncertainty=0.03)
        c3 = mon_cons.step(mean_proxy_reward=0.875, kl_to_p0=1.5)
        self.assertEqual(c3["status"], "GOODHART_PEAK_STOP")
        self.assertEqual(multiskill_main(["--demo"]), 0)


if __name__ == "__main__":
    unittest.main()
