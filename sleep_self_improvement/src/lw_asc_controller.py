"""Lambert-W Adaptive Sleep & Curriculum (LW-ASC) closed-loop controller (Proposition 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from scipy.stats import beta as beta_dist

from .lambertw_theory import (
    exact_finite_L_peak,
    exact_finite_L_wake_horizon,
    exact_finite_sample_N_crit,
    lambert_w_ceiling,
    optimal_block_size,
)


def clopper_pearson_interval(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Compute exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n < 1:
        raise ValueError(f"Sample size n must be >= 1; got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"Success count k must satisfy 0 <= k <= n; got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")

    half_alpha = alpha / 2.0
    lo = 0.0 if k == 0 else float(beta_dist.ppf(half_alpha, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - half_alpha, k + 1, n - k))
    return (lo, hi)


def estimate_verifier_snr_lcb(
    tp: int, n_pos: int, fp: int, n_neg: int, alpha: float = 0.05
) -> float:
    """Compute simultaneous (1 - alpha) lower confidence bound on verifier SNR w = TPR / FPR."""
    tpr_lcb, _ = clopper_pearson_interval(tp, n_pos, alpha=alpha / 2.0)
    _, fpr_ucb = clopper_pearson_interval(fp, n_neg, alpha=alpha / 2.0)
    return float(tpr_lcb / max(fpr_ucb, 1e-12))


@dataclass
class LWASCConfig:
    """Configuration for the Lambert-W Adaptive Sleep & Curriculum controller."""

    tau_margin: float = 0.15
    kappa_safe: float = 0.25
    alpha_ci: float = 0.05
    max_curriculum_step: int = 4
    curriculum_refine_delta: float = 0.12
    min_wake_steps_before_sleep: int = 1


@dataclass
class TelemetryRecord:
    """Structured diagnostic log produced at each controller step."""

    round_idx: int
    L: int
    eff_L: int
    delta_hat: float
    delta_ucb: float
    eps_hat: float
    eps_ucb: float
    w_lcb: float
    wake_steps: int
    current_Kr: int
    block_size: Optional[int]
    margin: float
    action: str
    recommended_Kr: int
    recommended_lambda: float
    recommended_next_L: int
    recommended_block_size: Optional[int]
    rollout_ratio: Optional[float] = None
    recommended_N_rollouts: Optional[int] = None


@dataclass
class LWASCController:
    """Closed-loop stability, Sleep-triggering, MoE expansion, and curriculum controller."""

    config: LWASCConfig = field(default_factory=LWASCConfig)
    history: List[TelemetryRecord] = field(default_factory=list)

    def _recommended_moe_kr(self, eff_L: int, w_lcb: float, B: float) -> int:
        if w_lcb <= 1.0 or B <= 0.0:
            return 1
        W0 = float(lambert_w_ceiling(w_lcb))
        if 2.0 * eff_L <= W0:
            return 1
        kr_cont = (eff_L / (B ** 2)) * (math.log((2.0 * eff_L) / W0) ** 2)
        return max(1, int(math.ceil(kr_cont)))

    def _recommended_lambda(self, eff_L: int, w_lcb: float, delta_ref: float) -> float:
        if w_lcb <= 1.0:
            return 0.0
        W0 = float(lambert_w_ceiling(w_lcb))
        if delta_ref <= 0.0:
            return 0.5
        lam = W0 / (4.0 * (W0 + eff_L * delta_ref))
        return float(min(0.5, max(1e-4, lam)))

    def step(
        self,
        L: int,
        delta_hat: float,
        eps_hat: float,
        w_lcb: float,
        wake_steps: int,
        gamma_f_hat: float,
        current_Kr: int,
        B: float,
        delta_ref: float,
        L_target: Optional[int] = None,
        block_size: Optional[int] = None,
        delta_ucb: Optional[float] = None,
        eps_ucb: Optional[float] = None,
        irreducible_eps: bool = False,
        d_eff: Optional[int] = None,
        N_rollouts: Optional[int] = None,
        alpha_lcb: Optional[float] = None,
        beta_fp_ucb: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Select optimal two-regime control action preserving Lambert-W & Youden-J stability."""
        d_ucb = float(delta_hat if delta_ucb is None else delta_ucb)
        e_ucb = float(eps_hat if eps_ucb is None else eps_ucb)
        eff_L = L if block_size is None else min(L, block_size)

        if w_lcb <= 1.0:
            decision = {
                "action": "ENABLE_BLOCK_CHECKPOINTS",
                "margin": -1.0,
                "recommended_Kr": current_Kr,
                "recommended_lambda": 0.0,
                "recommended_next_L": L,
                "recommended_block_size": 1,
                "wake_limit": 1,
                "rollout_ratio": 0.0 if N_rollouts is not None else None,
                "recommended_N_rollouts": None,
            }
            self.history.append(
                TelemetryRecord(
                    round_idx=len(self.history),
                    L=L,
                    eff_L=eff_L,
                    delta_hat=delta_hat,
                    delta_ucb=d_ucb,
                    eps_hat=eps_hat,
                    eps_ucb=e_ucb,
                    w_lcb=w_lcb,
                    wake_steps=wake_steps,
                    current_Kr=current_Kr,
                    block_size=block_size,
                    margin=-1.0,
                    action=decision["action"],
                    recommended_Kr=decision["recommended_Kr"],
                    recommended_lambda=decision["recommended_lambda"],
                    recommended_next_L=L,
                    recommended_block_size=1,
                    rollout_ratio=decision["rollout_ratio"],
                    recommended_N_rollouts=None,
                )
            )
            return decision

        if math.isnan(gamma_f_hat):
            raise ValueError(f"gamma_f_hat must not be NaN; got {gamma_f_hat}")
        c_L, delta_star, _, _ = exact_finite_L_peak(eff_L, w_lcb)
        margin = c_L - eff_L * e_ucb
        wake_limit = (
            exact_finite_L_wake_horizon(w_lcb, gamma_f_hat)
            if gamma_f_hat > 0.0
            else 10 ** 9
        )

        # Regime B finite-sample Youden-J rollout safety check when ROC stats are provided
        rollout_ratio: Optional[float] = None
        rec_N_rollouts: Optional[int] = None
        if d_eff is not None and N_rollouts is not None:
            a_val = 0.9 if alpha_lcb is None else float(alpha_lcb)
            b_val = min(a_val * 0.99, a_val / w_lcb) if beta_fp_ucb is None else float(beta_fp_ucb)
            N_crit_ex, _ = exact_finite_sample_N_crit(d_eff, eff_L, a_val, b_val)
            rollout_ratio = float(N_rollouts) / max(N_crit_ex, 1e-9)
            rec_N_rollouts = int(math.ceil((1.0 + self.config.kappa_safe) * N_crit_ex))

        rec_Kr = max(current_Kr, self._recommended_moe_kr(eff_L, w_lcb, B))
        rec_lam = self._recommended_lambda(eff_L, w_lcb, delta_ref)
        rec_b: Optional[int] = block_size
        rec_next_L = L
        action = "CONTINUE_DREAMING"

        safe_cap = (1.0 - self.config.kappa_safe) * c_L
        if irreducible_eps and e_ucb > 0.0 and eff_L * e_ucb >= safe_cap and (
            block_size is None or eff_L > 1
        ):
            rec_b_cand = optimal_block_size(e_ucb, w_lcb, safety=1.0 - self.config.kappa_safe)
            if block_size is None or rec_b_cand < block_size:
                action = "ENABLE_BLOCK_CHECKPOINTS"
                rec_b = min(eff_L, rec_b_cand)
        if action == "CONTINUE_DREAMING" and rollout_ratio is not None and rollout_ratio < (1.0 + self.config.kappa_safe):
            action = "INCREASE_ROLLOUT_BUDGET_OR_OPTIMIZE_TAU"
        elif action == "CONTINUE_DREAMING" and (
            margin <= self.config.tau_margin
            or (wake_steps >= wake_limit and wake_steps >= self.config.min_wake_steps_before_sleep)
            or current_Kr < self._recommended_moe_kr(eff_L, w_lcb, B)
        ):
            action = "TRIGGER_SLEEP_AND_EXPAND_MOE"
        elif action == "CONTINUE_DREAMING" and (L_target is None or L < L_target):
            max_try = (
                L + self.config.max_curriculum_step
                if L_target is None
                else min(L_target, L + self.config.max_curriculum_step)
            )
            best_next = L
            for L_cand in range(L + 1, max_try + 1):
                eff_cand = L_cand if block_size is None else min(L_cand, block_size)
                c_cand, d_star_cand, _, _ = exact_finite_L_peak(eff_cand, w_lcb)
                if d_ucb <= (1.0 - self.config.kappa_safe) * d_star_cand and (
                    eff_cand * e_ucb <= (1.0 - self.config.kappa_safe) * c_cand
                ):
                    best_next = L_cand
                else:
                    break
            if best_next > L and d_ucb <= max(
                self.config.curriculum_refine_delta,
                (1.0 - self.config.kappa_safe) * delta_star,
            ):
                action = "ADVANCE_CURRICULUM_HORIZON"
                rec_next_L = best_next
                eff_next = best_next if block_size is None else min(best_next, block_size)
                rec_Kr = max(current_Kr, self._recommended_moe_kr(eff_next, w_lcb, B))
                if d_eff is not None and N_rollouts is not None:
                    a_val = 0.9 if alpha_lcb is None else float(alpha_lcb)
                    b_val = min(a_val * 0.99, a_val / w_lcb) if beta_fp_ucb is None else float(beta_fp_ucb)
                    N_crit_nx, _ = exact_finite_sample_N_crit(d_eff, eff_next, a_val, b_val)
                    rec_N_rollouts = int(math.ceil((1.0 + self.config.kappa_safe) * N_crit_nx))

        self.history.append(
            TelemetryRecord(
                round_idx=len(self.history),
                L=L,
                eff_L=eff_L,
                delta_hat=delta_hat,
                delta_ucb=d_ucb,
                eps_hat=eps_hat,
                eps_ucb=e_ucb,
                w_lcb=w_lcb,
                wake_steps=wake_steps,
                current_Kr=current_Kr,
                block_size=block_size,
                margin=margin,
                action=action,
                recommended_Kr=rec_Kr,
                recommended_lambda=rec_lam,
                recommended_next_L=rec_next_L,
                recommended_block_size=rec_b,
                rollout_ratio=rollout_ratio,
                recommended_N_rollouts=rec_N_rollouts,
            )
        )
        return {
            "action": action,
            "margin": margin,
            "recommended_Kr": rec_Kr,
            "recommended_lambda": rec_lam,
            "recommended_next_L": rec_next_L,
            "recommended_block_size": rec_b,
            "wake_limit": wake_limit,
            "rollout_ratio": rollout_ratio,
            "recommended_N_rollouts": rec_N_rollouts,
        }
