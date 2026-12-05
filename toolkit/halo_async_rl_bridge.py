#!/usr/bin/env python3
"""Plug-and-Play Halo 1.3.0 Asynchronous Multi-Turn RL Calibration & Stability Bridge.

Implements Theorem 4.4(a-d) + tab:excluded_known #10 (ex-Thm 4.11c) on top of Halo's async-GRPO trainer knobs and
exact logged metric namespaces (`halo/trainers/grpo/objective/logratio.py`,
`score_centering.py`, `importance_sampling.py`, `routing_replay.py`, `monitoring.md`):
  1. Azuma-Hoeffding minimum safe geometric IS band `isr_geo_band_min / isr_geo_band_max`
     accounting for total pointwise logit perturbation eps_tot = eps_num + eps_lag
     (BF16/FP8 numerics + weight-sync lag) and negative `logratio_mean` floor.
  2. Truncated-normal selection-bias MSE calibration for Halo's trust-region breaker
     `skip_update_masked_frac` (`M*`) and exact Rényi-2 ESS decay `exp(-v)`.
  3. Top-K Score Centering tail-drift audit (`score_centering_top_k`) detecting saturation at
     `rho = (1 - M_q)/(1 - M_p) >= 1 / vllm_importance_sampling_clip_max`.
  4. Exact `KL_LOGRATIO_CLAMP = 5.0` Markov certificate (`kl_clamp_frac <= exp(-5) = 0.006738`),
     MoE `routing_replay` ESS collapse estimator (`routing/replay_flip_rate`), and
     `advantage/net_token_mass` -> `balance_token_mass` diagnosis.

Zero GPU, zero PyTorch, and zero external ML packages required (pure Python stdlib + NumPy).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _norm_pdf(x: float) -> float:
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * INV_SQRT_2))


def optimal_geo_band(
    eps_num: float,
    turn_tokens: int,
    alpha_mask: float = 0.05,
    eps_lag: float = 0.0,
) -> Dict[str, Any]:
    """Compute minimum non-collapsing geometric IS band [lo, hi] (Theorem 4.4(a)).

    Requires pointwise prefix-conditional logit bounds eps_num (numerics) and
    eps_lag (policy sync lag) so eps_tot = eps_num + eps_lag bounds both the
    expected floor and the Azuma-Hoeffding martingale increment range.
    """
    if eps_num < 0.0 or eps_lag < 0.0:
        raise ValueError("eps_num and eps_lag must be non-negative")
    if turn_tokens < 1:
        raise ValueError("turn_tokens must be >= 1")
    if not (0.0 < alpha_mask < 1.0):
        raise ValueError("alpha_mask must lie in (0, 1)")

    eps_tot = eps_num + eps_lag
    expected_floor = -0.5 * (eps_tot ** 2)
    delta_star = (
        0.5 * (eps_tot ** 2)
        + eps_tot * math.sqrt(2.0 * math.log(2.0 / alpha_mask) / float(turn_tokens))
    )
    band_min = math.exp(-delta_star)
    band_max = math.exp(+delta_star)
    return {
        "eps_num": round(eps_num, 6),
        "eps_lag": round(eps_lag, 6),
        "eps_tot": round(eps_tot, 6),
        "turn_tokens_T": int(turn_tokens),
        "alpha_mask": alpha_mask,
        "expected_negative_logratio_floor": round(expected_floor, 6),
        "delta_star_nats": round(delta_star, 5),
        "recommended_isr_geo_band_min": round(band_min, 4),
        "recommended_isr_geo_band_max": round(band_max, 4),
        "safe_for_halo_099_101": bool(delta_star < abs(math.log(0.99))),
        "safe_for_halo_095_105": bool(delta_star < abs(math.log(0.95))),
    }


def optimal_breaker_threshold(
    sigma_d: float = 0.015,
    delta: float = 0.025,
    gamma: float = 0.5,
    n_batch: int = 64,
    snr: float = 0.35,
) -> Dict[str, Any]:
    """Calibrate optimal `skip_update_masked_frac` M* by solving Bias^2 + Var = beta_0^2 (Theorem 4.4(b))."""
    if sigma_d <= 0.0 or delta <= 0.0 or n_batch < 1 or snr <= 0.0:
        raise ValueError("Expected positive sigma_d, delta, n_batch, snr")
    if not (0.0 <= abs(gamma) <= 1.0):
        raise ValueError("Correlation |gamma| must lie in [0, 1]")

    beta0 = snr
    skip_err = beta0 * beta0

    def _step_stats(mu_d: float) -> tuple[float, float, float]:
        ap = (delta + mu_d) / sigma_d
        am = (-delta + mu_d) / sigma_d
        surv = _norm_cdf(ap) - _norm_cdf(am)
        if surv < 1e-6:
            return float("inf"), 1.0 - 1e-6, 0.0
        masked = 1.0 - surv
        mills = (_norm_pdf(am) - _norm_pdf(ap)) / surv
        tau_z2 = max(0.0, 1.0 + (am * _norm_pdf(am) - ap * _norm_pdf(ap)) / surv - mills * mills)
        bias = gamma * mills
        var = (1.0 - gamma * gamma * (1.0 - tau_z2)) / (float(n_batch) * surv)
        return bias * bias + var, masked, bias

    mu_star: Optional[float] = None
    best_m: Optional[float] = None
    best_bias = 0.0
    max_checked_m = 0.0
    prev_mu = 0.0
    prev_mse, prev_m, prev_bias = _step_stats(0.0)
    if prev_mse > skip_err:
        mu_star, best_m, best_bias = 0.0, prev_m, prev_bias
    else:
        for step_idx in range(1, 200):
            mu_d = 0.001 * step_idx
            step_mse, masked, bias = _step_stats(mu_d)
            max_checked_m = masked
            if step_mse > skip_err:
                lo, hi = prev_mu, mu_d
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    mid_mse, _, _ = _step_stats(mid)
                    if mid_mse < skip_err:
                        lo = mid
                    else:
                        hi = mid
                mu_star = 0.5 * (lo + hi)
                _, best_m, best_bias = _step_stats(mu_star)
                break
            prev_mu = mu_d

    m_star = best_m if best_m is not None else min(0.5, max_checked_m)
    m_clamped = float(min(0.55, max(0.25, m_star)))
    renyi2_ess = math.exp(-sigma_d * sigma_d)
    return {
        "beta0_hold_sync": beta0,
        "optimal_mu_d_star": round(mu_star, 6) if mu_star is not None else None,
        "optimal_skip_update_masked_frac": round(m_star, 4),
        "recommended_halo_breaker": round(m_clamped, 3),
        "mills_bias_std_at_m_star": round(abs(best_bias), 4),
        "renyi2_ess_frac_at_zero_drift": round(renyi2_ess, 5),
        "within_halo_sane_range_03_05": bool(0.30 <= m_star <= 0.50),
    }


def audit_score_centering(
    head_mass_p: float,
    head_mass_q: float,
    tv_tail: float = 0.15,
    tis_clip: float = 3.0,
) -> Dict[str, Any]:
    """Audit Halo `score_centering_top_k` tail saturation & drift bound (Theorem 4.4(c))."""
    if not (0.0 <= head_mass_p < 1.0 and 0.0 <= head_mass_q < 1.0):
        raise ValueError("Head probability masses must lie in [0, 1)")
    if tis_clip <= 0.0 or not (0.0 <= tv_tail <= 1.0):
        raise ValueError("Expected positive tis_clip and tv_tail in [0, 1]")

    tail_p = 1.0 - head_mass_p
    tail_q = 1.0 - head_mass_q
    rho = tail_q / max(tail_p, 1e-12)
    alpha = min(1.0, tis_clip * rho)
    saturated = bool(rho >= (1.0 / tis_clip))
    if not saturated:
        drift_ub = 2.0 * tis_clip * tail_q * tv_tail
        regime = "ACTIVE_TAIL_RESCALING"
    else:
        drift_ub = tail_p * tv_tail
        regime = "SATURATED_PLAIN_TIS_TAIL"

    return {
        "sampler_head_mass_Mq": round(head_mass_q, 4),
        "trainer_head_mass_Mp": round(head_mass_p, 4),
        "tail_ratio_rho": round(rho, 4),
        "saturation_threshold_1_over_c": round(1.0 / tis_clip, 4),
        "effective_alpha": round(alpha, 4),
        "regime": regime,
        "saturated": saturated,
        "residual_drift_ub_per_gmax": round(drift_ub, 5),
        "recommend_increase_top_k": bool(saturated or head_mass_q < 0.90),
    }


def audit_k3_clamp_and_moe_replay(
    kl_clamp_frac: float,
    clamp_c: float = 5.0,
    replay_flip_rate: float = 0.0,
    n_moe_layers: int = 32,
    seq_len: int = 512,
    sigma_route: float = 0.04,
) -> Dict[str, Any]:
    """Check `KL_LOGRATIO_CLAMP = 5.0` Markov ceiling & MoE routing-flip ESS (Theorem 4.4(d))."""
    if not (0.0 <= kl_clamp_frac <= 1.0) or not (0.0 <= replay_flip_rate <= 1.0):
        raise ValueError("Fractions must lie in [0, 1]")
    if clamp_c <= 0.0 or n_moe_layers < 0 or seq_len < 1:
        raise ValueError("Invalid clamp_c / n_moe_layers / seq_len")

    markov_ceiling = math.exp(-clamp_c)
    exponent = float(seq_len) * float(n_moe_layers) * replay_flip_rate * (sigma_route ** 2)
    ess_no_replay = math.exp(-exponent)
    return {
        "observed_kl_clamp_frac": round(kl_clamp_frac, 6),
        "markov_clamp_ceiling_exp_minus_C": round(markov_ceiling, 6),
        "exceeds_on_policy_ceiling": bool(kl_clamp_frac > markov_ceiling),
        "replay_flip_rate": round(replay_flip_rate, 5),
        "ess_multiplier_without_replay": round(ess_no_replay, 4),
        "recommend_routing_replay": bool(n_moe_layers > 0 and (replay_flip_rate > 0.005 or ess_no_replay < 0.75)),
    }


def audit_halo_metrics(
    records: Sequence[Dict[str, Any]],
    turn_tokens: int = 256,
    n_moe_layers: int = 32,
    tis_clip: float = 3.0,
) -> Dict[str, Any]:
    """Diagnose Halo async-GRPO training logs and emit optimal stability knobs."""
    if not records:
        raise ValueError("Need at least one Halo metric log record")

    def _mean(key: str, default: float) -> float:
        vals = [float(r[key]) for r in records if key in r and r[key] is not None]
        return float(np.mean(vals)) if vals else default

    lr_mean = _mean("sampling/logratio_mean", -0.003)
    lr_std = float(np.std([float(r["sampling/logratio_mean"]) for r in records if "sampling/logratio_mean" in r])) if any("sampling/logratio_mean" in r for r in records) else 0.015
    masked_traj = _mean("sampling/is_masked_traj_frac", _mean("sampling/is_masked_frac", 0.05))
    ess_frac = _mean("sampling/is_ess_frac", 0.90)
    kl_clamp = _mean("kl_clamp_frac", 0.001)
    flip_rate = _mean("routing/replay_flip_rate", 0.0)
    head_q = _mean("score_centering/sampler_head_mass_mean", 0.96)
    tail_rho = _mean("score_centering/tail_ratio_mean", 0.25)
    head_p = max(0.0, 1.0 - (1.0 - head_q) / max(tail_rho, 1e-6))
    net_mass = _mean("advantage/net_token_mass", 0.0)
    forced_close = _mean("sampling/forced_close_frac", 0.0)

    # Infer effective per-token numerical logit bound from negative logratio_mean (~ 0.5 * eps^2)
    eps_inferred = math.sqrt(max(0.0, 2.0 * abs(lr_mean)))
    geo = optimal_geo_band(eps_num=max(eps_inferred, 0.02), turn_tokens=turn_tokens)
    brk = optimal_breaker_threshold(sigma_d=max(lr_std, 0.015), delta=geo["delta_star_nats"])
    sc = audit_score_centering(head_mass_p=min(0.999, head_p), head_mass_q=min(0.999, head_q), tis_clip=tis_clip)
    k3m = audit_k3_clamp_and_moe_replay(
        kl_clamp_frac=kl_clamp,
        replay_flip_rate=flip_rate,
        n_moe_layers=n_moe_layers,
        seq_len=turn_tokens,
    )

    # Verdict & recommendations
    alerts: List[str] = []
    if abs(lr_mean) > geo["delta_star_nats"]:
        alerts.append("ASYNC_DRIFT_ABOVE_NUMERICS_FLOOR: widen band or lower sync_weights_every_n_steps")
    if masked_traj >= brk["recommended_halo_breaker"]:
        alerts.append("BREAKER_TRIP_ZONE: pause/skip update and wait for weight sync")
    if sc["recommend_increase_top_k"]:
        alerts.append("SCORE_CENTERING_TAIL_SATURATION: increase score_centering_top_k")
    if k3m["exceeds_on_policy_ceiling"]:
        alerts.append("K3_CLAMP_OFF_POLICY_WARNING: reduce lr / check weight sync")
    if k3m["recommend_routing_replay"]:
        alerts.append("MOE_ROUTING_DRIFT: keep routing_replay=rollout or recompute")
    if forced_close > 0.0:
        alerts.append("FORCED_CLOSE_ACTIVE: ensure train_on_sampled_tokens=true so forced </think> gets ratio 0")
    if ess_frac < 0.50:
        alerts.append("LOW_IS_ESS: effective sample size below 50%, verify rollout_top_p=1.0")

    status = "HEALTHY" if not alerts else "ACTION_REQUIRED"
    report = {
        "status": status,
        "n_records": len(records),
        "observed_summary": {
            "logratio_mean": round(lr_mean, 6),
            "inferred_eps_num": round(eps_inferred, 5),
            "is_masked_traj_frac": round(masked_traj, 4),
            "is_ess_frac": round(ess_frac, 4),
            "kl_clamp_frac": round(kl_clamp, 6),
            "routing_replay_flip_rate": round(flip_rate, 5),
            "net_token_mass": round(net_mass, 4),
            "entropy_drift_sign": "RISING_RISK" if net_mass < -0.05 else ("SHARPENING_RISK" if net_mass > 0.05 else "BALANCED"),
        },
        "geo_band_calibration": geo,
        "breaker_calibration": brk,
        "score_centering_audit": sc,
        "k3_and_moe_audit": k3m,
        "alerts": alerts,
    }
    report["recommended_halo_yaml"] = render_halo_grpo_yaml(report)
    return report


def render_halo_grpo_yaml(report: Dict[str, Any]) -> str:
    """Format calibrated Halo 1.3.0 async-GRPO YAML snippet."""
    geo = report["geo_band_calibration"]
    brk = report["breaker_calibration"]
    sc = report["score_centering_audit"]
    k3m = report["k3_and_moe_audit"]
    obs = report["observed_summary"]

    need_balance = abs(obs["net_token_mass"]) > 0.05
    rec_top_k = 32 if sc["recommend_increase_top_k"] else 16
    rec_replay = "rollout" if k3m["recommend_routing_replay"] else "none"
    return "\n".join([
        "# Auto-calibrated by CLRA toolkit/halo_async_rl_bridge.py (Theorem 4.4)",
        "train_on_sampled_tokens: true",
        "loss_type: dapo",
        "vllm_importance_sampling_correction: true",
        "vllm_importance_sampling_mode: token_truncate",
        "rollout_top_p: 1.0",
        "rollout_repetition_penalty: 1.0",
        f"isr_geo_band_min: {geo['recommended_isr_geo_band_min']}",
        f"isr_geo_band_max: {geo['recommended_isr_geo_band_max']}",
        "isr_veto_min: 1.0e-4",
        f"isr_opsm_delta: {round(max(0.03, geo['delta_star_nats']), 4)}",
        f"skip_update_masked_frac: {brk['recommended_halo_breaker']}",
        f"score_centering_top_k: {rec_top_k}",
        "score_centering_weights: tis",
        f"routing_replay: {rec_replay}",
        f"balance_token_mass: {str(need_balance).lower()}",
    ]) + "\n"


def audit_halo_metrics_jsonl(
    path: str | Path,
    turn_tokens: int = 256,
    n_moe_layers: int = 32,
    tis_clip: float = 3.0,
) -> Dict[str, Any]:
    """Load Halo metrics JSONL log and run full Theorem 4.4 calibration."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Halo metrics log not found: {p}")
    records = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return audit_halo_metrics(records, turn_tokens=turn_tokens, n_moe_layers=n_moe_layers, tis_clip=tis_clip)


def run_demo() -> Dict[str, Any]:
    """Demonstrate Theorem 4.4 calibration on synthetic Halo 1.3.0 async-GRPO trajectories."""
    records = [
        {
            "sampling/logratio_mean": -0.0021,
            "sampling/is_masked_traj_frac": 0.08,
            "sampling/is_ess_frac": 0.89,
            "kl_clamp_frac": 0.0014,
            "routing/replay_flip_rate": 0.018,
            "score_centering/sampler_head_mass_mean": 0.94,
            "score_centering/tail_ratio_mean": 0.28,
            "advantage/net_token_mass": -0.09,
        },
        {
            "sampling/logratio_mean": -0.0034,
            "sampling/is_masked_traj_frac": 0.12,
            "sampling/is_ess_frac": 0.84,
            "kl_clamp_frac": 0.0021,
            "routing/replay_flip_rate": 0.022,
            "score_centering/sampler_head_mass_mean": 0.92,
            "score_centering/tail_ratio_mean": 0.36,
            "advantage/net_token_mass": -0.11,
        },
    ]
    rep = audit_halo_metrics(records, turn_tokens=256, n_moe_layers=32)
    print(json.dumps({k: v for k, v in rep.items() if k != "recommended_halo_yaml"}, indent=2))
    print("\n--- Recommended Halo 1.3.0 YAML ---")
    print(rep["recommended_halo_yaml"])
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Halo 1.3.0 Async Multi-Turn RL Stability Bridge (Theorem 4.4)")
    parser.add_argument("--demo", action="store_true", help="Run CPU calibration demo on Halo async-GRPO metrics")
    parser.add_argument("--logs", type=Path, default=None, help="Path to Halo JSONL metrics file")
    parser.add_argument("--turn-tokens", type=int, default=256)
    parser.add_argument("--n-moe-layers", type=int, default=32)
    parser.add_argument("--yaml-out", type=Path, default=None, help="Optional path to write calibrated Halo YAML")
    args = parser.parse_args(argv)

    if args.demo or args.logs is None:
        rep = run_demo()
    else:
        rep = audit_halo_metrics_jsonl(args.logs, turn_tokens=args.turn_tokens, n_moe_layers=args.n_moe_layers)
        print(json.dumps({k: v for k, v in rep.items() if k != "recommended_halo_yaml"}, indent=2))
        print("\n--- Recommended Halo 1.3.0 YAML ---")
        print(rep["recommended_halo_yaml"])

    if args.yaml_out is not None:
        args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
        args.yaml_out.write_text(rep["recommended_halo_yaml"], encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
