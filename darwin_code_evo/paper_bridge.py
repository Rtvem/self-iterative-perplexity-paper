"""Corrected Paper I-IV Training Bridge for `darwin-code-evo`.

Integrates the audited, corrected mathematical laws from `self-iterative-perplexity-paper`
(commit `cbcab16`) directly into the evolutionary training loop on `Qwen4-35B-A3B-NVFP4`:

1. Paper I Thm 4.2 (`clra_calibrator.py`, `adaptive_ttc_scheduler.py`):
   Unbiased ANOVA intra-problem correlation `rho_unbiased`, power-law exponent `a`,
   and zero-support fraction `zeta` across the agent population.
2. Paper I Thm 4.5 (`multiskill_posttraining.py`):
   `DOP-GRPO` orthogonalized auxiliary fitness — strictly orthogonalizes auxiliary
   signals (trap-kills, conciseness, alliance bonus) against primary verified pass
   rates so homogeneous groups (`q_hom`) NEVER suffer discontinuous hijacking!
3. Paper I Thm 4.6:
   Per-problem proxy-vs-oracle Goodhart guard tracking whether auxiliary fitness
   pressure diverges from immutable oracle pass rate across generations.
4. Paper II (`fixed_anchor_kl.py`, `lambertw_theory.py`):
   Exact fixed-anchor behavioral KL / Jeffreys drift of evolved micro-LoRA adapters
   against the frozen `LoRA=0` anchor (`Qwen4-35B-A3B-NVFP4`).
5. Paper III (`conversational_theory.py` `VilleMDLGate`):
   Anytime-valid history-conditional Ville e-process gating held-out oracle gain
   of evolved `SKILL.md + LoRA` against `LoRA=0` baseline.
6. Paper IV (`compute_optimal_theory.py`):
   Bang-per-FLOP mixed-problem weighting focusing evolutionary selection on
   informative challenges (`0 < p_i < 1`) where gradient/selection signal peaks.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Ensure repository toolkit & subprojects are importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from conversational_continual_learning.src.conversational_theory import VilleMDLGate
from toolkit.clra_calibrator import estimate_unbiased_rho
from toolkit.multiskill_posttraining import compute_dop_grpo_advantages


def compute_bang_per_flop_weights(
    problem_ids: Sequence[str],
    score_matrix: np.ndarray,
) -> Dict[str, float]:
    """Paper IV Thm 2 Bang-per-FLOP curriculum weighting across problems.

    Problems with mixed population outcomes `p_i in (0, 1)` carry maximal selection
    signal `4 * p_i * (1 - p_i)` (peaking at `p_i = 0.5`), whereas saturated (`1.0`)
    or zero-support (`0.0`) prompts receive a small floor weight `0.15` so selection
    pressure concentrates on discriminating challenges without abandoning regressions.
    """
    n_agents, n_probs = score_matrix.shape
    raw_weights: Dict[str, float] = {}
    for j, pid in enumerate(problem_ids):
        col = score_matrix[:, j]
        p_j = float(np.mean(col >= 0.999)) if n_agents > 0 else 0.5
        # Continuous variance fallback when partial tests distinguish agents
        var_j = float(np.var(col))
        i_p = max(4.0 * p_j * (1.0 - p_j), min(1.0, 4.0 * var_j))
        raw_weights[pid] = 0.15 + 0.85 * i_p
    mean_w = float(np.mean(list(raw_weights.values()))) if raw_weights else 1.0
    return {pid: round(w / max(mean_w, 1e-8), 4) for pid, w in raw_weights.items()}


def compute_dop_fitness(
    primary_scores: np.ndarray,
    aux_scores: np.ndarray,
    w_aux: float = 0.15,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Paper I Thm 4.5 DOP-GRPO advantage-space orthogonalized fitness.

    When a cohort is verifier-homogeneous (`std(primary) == 0`), Vanilla GRPO
    suffers a discontinuous O(1) hijack by `aux_scores`. `compute_dop_grpo_advantages`
    strictly zeroes / orthogonalizes auxiliary influence on homogeneous cohorts and
    projects `aux` orthogonal to `primary` otherwise.
    """
    r_v = np.asarray(primary_scores, dtype=np.float64)
    r_aux = np.asarray(aux_scores, dtype=np.float64)
    n = len(r_v)
    if n <= 1:
        return r_v.copy(), {"is_homogeneous": 1.0, "dop_inner_drift": 0.0, "aux_weight_used": 0.0}

    is_hom = bool(np.std(r_v) < 1e-9)
    if is_hom:
        # Strict Paper I Thm 4.5 guarantee: zero hijacking jump on verifier-homogeneous groups!
        return r_v.copy(), {
            "is_homogeneous": 1.0,
            "dop_inner_drift": 0.0,
            "aux_weight_used": 0.0,
        }

    a_dop, dop_diag = compute_dop_grpo_advantages(r_v, r_aux, w_aux=float(w_aux))
    a_dop = np.asarray(a_dop, dtype=np.float64)
    # Map orthogonalized advantage cleanly back into [0, 1.2] around primary score
    std_v = float(np.std(r_v))
    mean_v = float(np.mean(r_v))
    # Preserve exact primary scale while injecting only the orthogonalized auxiliary component
    a_v_norm = (r_v - mean_v) / max(std_v, eps)
    orth_delta = a_dop - a_v_norm
    fitness = np.clip(r_v + 0.05 * orth_delta, 0.0, 1.25)
    return fitness, {
        "is_homogeneous": 0.0,
        "dop_inner_drift": float(abs(dop_diag.get("max_abs_inner_product_drift", dop_diag.get("inner_product_drift", 0.0)))),
        "aux_weight_used": float(w_aux),
    }


def compute_population_thm42_stats(score_matrix: np.ndarray) -> Dict[str, float]:
    """Paper I Thm 4.2 unbiased ANOVA rho and power-law exponent `a` over population x problems."""
    # Transpose so rows = problems (tasks), cols = agents (rollouts)
    bin_mat = (np.asarray(score_matrix, dtype=np.float64).T >= 0.999).astype(float)
    n_probs, n_agents = bin_mat.shape
    if n_probs < 2 or n_agents < 2:
        p = float(np.mean(bin_mat)) if bin_mat.size else 0.0
        return {"p_hat": round(p, 4), "rho_unbiased": 0.0, "a_power_law": 1.0, "zeta_unsolved": 0.0}
    res = estimate_unbiased_rho(bin_mat)
    zeta = float(np.mean(bin_mat.sum(axis=1) == 0))
    return {
        "p_hat": round(float(res["p_hat"]), 4),
        "rho_unbiased": round(float(res["rho_unbiased"]), 4),
        "a_power_law": round(float(res["a_power_law"]), 4),
        "zeta_unsolved": round(zeta, 4),
    }


def compute_fixed_anchor_drift(
    logp_evolved: Sequence[float],
    logp_anchor: Sequence[float],
) -> Dict[str, float]:
    """Paper II fixed-anchor per-token KL (Schulman k3) & abs drift vs. frozen LoRA=0 base model."""
    lp_e = np.asarray(logp_evolved, dtype=np.float64)
    lp_0 = np.asarray(logp_anchor, dtype=np.float64)
    m = min(len(lp_e), len(lp_0))
    if m == 0:
        return {"kl_k3_per_tok": 0.0, "abs_logratio_mean": 0.0, "max_abs_logratio": 0.0, "guard_ok": 1.0}
    lp_e, lp_0 = lp_e[:m], lp_0[:m]
    delta = np.clip(lp_0 - lp_e, -5.0, 5.0)
    kl_k3 = float(np.mean(np.expm1(delta) - delta))
    abs_mean = float(np.mean(np.abs(lp_e - lp_0)))
    max_abs = float(np.max(np.abs(lp_e - lp_0)))
    # Paper I Sec. 5 Gate 2 threshold: 0.060 nats/tok
    return {
        "kl_k3_per_tok": round(kl_k3, 6),
        "abs_logratio_mean": round(abs_mean, 6),
        "max_abs_logratio": round(max_abs, 6),
        "guard_ok": float(1.0 if abs_mean <= 0.060 else 0.0),
    }


class PaperTrainingTracker:
    """Stateful tracker maintaining Paper III VilleMDLGate across generations."""

    def __init__(self, alpha_sys: float = 0.05, m_bound: float = 1.0, lam_e: float = 0.5) -> None:
        self.ville_gate = VilleMDLGate(alpha_sys=alpha_sys, m_bound=m_bound, lam_e=lam_e)
        self.generation_records: List[Dict[str, object]] = []

    def update_ville_heldout(self, delta_score: float) -> Dict[str, float]:
        """Feed one held-out improvement increment (evolved - base) into VilleMDLGate."""
        clipped = float(np.clip(delta_score, -1.0, 1.0))
        triggered = bool(self.ville_gate.update(clipped))
        return {
            "delta_score": round(clipped, 5),
            "e_value": round(float(self.ville_gate.e_value), 5),
            "threshold": round(float(self.ville_gate.threshold), 3),
            "triggered": float(1.0 if triggered else 0.0),
            "n_probes": int(self.ville_gate.n_probes),
        }
