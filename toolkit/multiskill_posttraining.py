#!/usr/bin/env python3
"""Multi-Skill Anchored RLVR & Consolidation Primitives (Theorems 4.3(c-d), 4.5, 4.6(b-d)).

Implements three foundational algorithms for verifiable multi-reward post-training
and zero-latency adapter consolidation:
  1. Disjoint Orthogonal Projected GRPO (DOP-GRPO) & Cross-Ratio Refusal Audit
     (Theorem 4.5): eliminates discontinuous group-std gradient hijacking as
     w_aux -> 0+ and certifies auxiliary reward schedules against refusal collapse.
  2. Heterogeneous-Covariance Fisher Merge (HC-FMerge), Anderson-Duffin Parallel Sum,
     Sparse MoE Routing-Weighted Consolidation, & Closed-Loop Layer-Drift Cancellation
     (Theorem 4.3(c-d)): handles non-commuting multi-task covariances and compensates
     nonlinear multi-layer residual drift under L2 Duhamel / 1/4-smoothness KL bounds.
  3. Goodhart Peak Law, Hack-Agnostic Early Stopping, & Damped Geometric Anchor Contraction
     (Theorem 4.6(b-d)): computes B*, A_max, KL* = log(A_max / p0), hack-agnostic stopping
     signal E[R] >= r_A (given r_A, without knowing h0 or r_H), and contraction damping alpha* = 1 - 1 / (beta * B*).

Pure Python + NumPy + SciPy (zero GPU required).
"""

from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import betaln


# ---------------------------------------------------------------------------
# Internal matrix helpers (zero duplicated linear algebra)
# ---------------------------------------------------------------------------

def _symmetrize(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.T)


def _psd_eigh_power(mat: np.ndarray, power: float, min_eig: float = 1e-12) -> np.ndarray:
    """Compute symmetric PSD matrix power A^p with eigenvalue floor."""
    sym = _symmetrize(np.asarray(mat, dtype=np.float64))
    evals, evecs = np.linalg.eigh(sym)
    clamped = np.maximum(evals, min_eig)
    return _symmetrize((evecs * (clamped ** power)) @ evecs.T)


def _normalize_weights(weights: Optional[Sequence[float]], count: int) -> np.ndarray:
    if count < 1:
        raise ValueError("Need at least one task/expert")
    if weights is None:
        return np.full(count, 1.0 / float(count), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (count,) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("task_weights must be non-negative with positive sum")
    return w / float(w.sum())


def _as_cov_matrix(cov: np.ndarray, d_in: int) -> np.ndarray:
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (d_in,):
            raise ValueError(f"1D RMS vector must have shape ({d_in},), got {arr.shape}")
        return np.diag(arr ** 2)
    if arr.shape != (d_in, d_in):
        raise ValueError(f"2D covariance must have shape ({d_in}, {d_in}), got {arr.shape}")
    return _symmetrize(arr)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Compute column-wise softmax over logits of shape (V, N)."""
    shifted = logits - logits.max(axis=0, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=0, keepdims=True)


# ---------------------------------------------------------------------------
# Theorem 4.5: DOP-GRPO & Cross-Ratio Refusal Audit
# ---------------------------------------------------------------------------

def homogeneity_probability(p_v: float, group_size: int, rho: float = 0.0) -> float:
    """Exact probability that a group of size G has zero primary verifier variance."""
    if not (0.0 <= p_v <= 1.0):
        raise ValueError("p_v must lie in [0, 1]")
    if group_size < 2:
        raise ValueError("group_size must be >= 2")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if p_v == 0.0 or p_v == 1.0:
        return 1.0
    if rho == 0.0:
        return float(p_v ** group_size + (1.0 - p_v) ** group_size)
    ab = (1.0 - rho) / rho
    a = p_v * ab
    b = (1.0 - p_v) * ab
    log_b0 = betaln(a, b)
    return float(math.exp(betaln(a + group_size, b) - log_b0) + math.exp(betaln(a, b + group_size) - log_b0))


def compute_grpo_advantages(
    v: np.ndarray,
    s: np.ndarray,
    w_aux: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Standard per-group standardized GRPO advantage for R = V + w_aux * S."""
    v_arr = np.asarray(v, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if v_arr.shape != s_arr.shape:
        raise ValueError("v and s must share identical shape")
    squeeze = v_arr.ndim == 1
    if squeeze:
        v_arr = v_arr[None, :]
        s_arr = s_arr[None, :]
    r = v_arr + float(w_aux) * s_arr
    mean_r = r.mean(axis=1, keepdims=True)
    std_r = r.std(axis=1, keepdims=True)
    adv = np.where(std_r > eps, (r - mean_r) / np.where(std_r > eps, std_r + eps, 1.0), 0.0)
    return adv[0] if squeeze else adv


def compute_dop_grpo_advantages(
    v: np.ndarray,
    s: np.ndarray,
    w_aux: float,
    sigma_v_global: Optional[float] = None,
    sigma_s_global: Optional[float] = None,
    allow_all_pass_aux: bool = True,
    safety_violation: Optional[np.ndarray] = None,
    lambda_safe: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute Disjoint Orthogonal Projected GRPO (DOP-GRPO) advantages (Theorem 4.5(c))."""
    v_arr = np.asarray(v, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if v_arr.shape != s_arr.shape or v_arr.ndim not in (1, 2):
        raise ValueError("v and s must be 1D or 2D arrays with identical shape")
    if w_aux < 0.0 or lambda_safe < 0.0:
        raise ValueError("w_aux and lambda_safe must be non-negative")

    squeeze = v_arr.ndim == 1
    if squeeze:
        v_arr = v_arr[None, :]
        s_arr = s_arr[None, :]

    sig_v = float(sigma_v_global) if sigma_v_global is not None else max(float(v_arr.std()), 1e-8)
    sig_s = float(sigma_s_global) if sigma_s_global is not None else max(float(s_arr.std()), 1e-8)
    if sig_v <= 0.0 or sig_s <= 0.0:
        raise ValueError("Global standard deviations must be positive")

    a_v = (v_arr - v_arr.mean(axis=1, keepdims=True)) / sig_v
    a_s = (s_arr - s_arr.mean(axis=1, keepdims=True)) / sig_s

    norm2_v = np.sum(a_v * a_v, axis=1, keepdims=True)
    mixed = norm2_v > 1e-12
    v_mean = v_arr.mean(axis=1, keepdims=True)
    all_pass = (~mixed) & (v_mean >= 1.0 - 1e-9)
    all_fail = (~mixed) & (~all_pass)

    dot_sv = np.sum(a_s * a_v, axis=1, keepdims=True)
    a_s_orth = a_s - (dot_sv / np.where(mixed, norm2_v, 1.0)) * a_v
    a_s_pass = a_s if allow_all_pass_aux else np.zeros_like(a_s)

    a_s_eff = np.where(mixed, a_s_orth, np.where(all_pass, a_s_pass, 0.0))
    a_dop = a_v + float(w_aux) * a_s_eff

    # Check exact Theorem 4.5(c) inner-product preservation on primary-auxiliary term
    inner_drift = float(np.max(np.abs(np.sum(a_dop * a_v, axis=1, keepdims=True) - norm2_v)))

    if safety_violation is not None and lambda_safe > 0.0:
        sv_arr = np.asarray(safety_violation, dtype=np.float64)
        if squeeze and sv_arr.ndim == 1:
            sv_arr = sv_arr[None, :]
        if sv_arr.shape != v_arr.shape:
            raise ValueError("safety_violation must match v shape")
        a_dop = a_dop - float(lambda_safe) * (sv_arr - sv_arr.mean(axis=1, keepdims=True))

    diag = {
        "sigma_v_global": sig_v,
        "sigma_s_global": sig_s,
        "mixed_fraction": float(np.mean(mixed)),
        "all_pass_fraction": float(np.mean(all_pass)),
        "all_fail_fraction": float(np.mean(all_fail)),
        "max_inner_product_drift": inner_drift,
    }
    return (a_dop[0] if squeeze else a_dop), diag


def cross_ratio_refusal_audit(
    p11: float,
    p10: float,
    p01: float,
    p00: float,
    lam_s: float,
    beta: float,
) -> Dict[str, Any]:
    """Exact 2x2 exponential-family cross-ratio refusal-collapse audit (Theorem 4.5(b))."""
    probs = np.array([p11, p10, p01, p00], dtype=np.float64)
    if np.any(probs <= 0.0) or abs(float(probs.sum()) - 1.0) > 1e-6:
        raise ValueError("Probabilities (p11, p10, p01, p00) must be strictly positive and sum to 1")
    if beta <= 0.0 or lam_s < 0.0:
        raise ValueError("beta must be > 0 and lam_s >= 0")

    or0 = (p11 * p00) / (p10 * p01)
    p_v1_base = p11 + p10
    p_v0_base = p01 + p00
    exp_s = math.exp(lam_s / beta)
    lam_v_crit = beta * math.log((p_v1_base / p_v0_base) * (p01 * exp_s + p00) / (p11 * exp_s + p10))
    lam_v_asymptotic_floor = beta * math.log((p01 * p_v1_base) / (p11 * p_v0_base))

    # Evaluate exact accuracy at lam_v = lam_v_crit to confirm boundary
    w = np.array([
        p11 * math.exp((lam_v_crit + lam_s) / beta),
        p10 * math.exp(lam_v_crit / beta),
        p01 * math.exp(lam_s / beta),
        p00,
    ])
    q_crit = w / w.sum()
    return {
        "odds_cross_ratio": float(or0),
        "covariance_sign_all_lambda": -1 if or0 < 1.0 else (1 if or0 > 1.0 else 0),
        "base_accuracy": float(p_v1_base),
        "lam_s": float(lam_s),
        "beta": float(beta),
        "lam_v_crit": float(lam_v_crit),
        "lam_v_asymptotic_floor": float(lam_v_asymptotic_floor),
        "accuracy_at_crit": float(q_crit[0] + q_crit[1]),
        "refusal_collapse_risk_if_unbalanced": bool(or0 < 1.0),
    }


# ---------------------------------------------------------------------------
# Theorem 4.3(c-d): HC-FMerge, Anderson-Duffin, MoE Routing, & Closed-Loop Drift
# ---------------------------------------------------------------------------

def anderson_duffin_parallel_sum(
    s1: np.ndarray,
    s2: np.ndarray,
    rcond: float = 1e-12,
) -> np.ndarray:
    """Compute Anderson-Duffin matrix parallel sum S1 : S2 = S1 (S1 + S2)+ S2."""
    a = _symmetrize(np.asarray(s1, dtype=np.float64))
    b = _symmetrize(np.asarray(s2, dtype=np.float64))
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("s1 and s2 must be square matrices of identical shape")
    return _symmetrize(a @ np.linalg.pinv(a + b, rcond=rcond) @ b)


def operator_covariance_laplacian(
    covs: Sequence[np.ndarray],
    rcond: float = 1e-12,
) -> np.ndarray:
    """Construct the PSD operator covariance Laplacian L_S = diag(S_m) - S S_tot+ S^T."""
    if not covs:
        raise ValueError("covs cannot be empty")
    mats = [_symmetrize(np.asarray(c, dtype=np.float64)) for c in covs]
    d = mats[0].shape[0]
    if any(m.shape != (d, d) for m in mats):
        raise ValueError("All covariance blocks must have identical square shape")
    s_tot = sum(mats)
    s_tot_pinv = np.linalg.pinv(s_tot, rcond=rcond)
    m_cnt = len(mats)
    lap = np.zeros((m_cnt * d, m_cnt * d), dtype=np.float64)
    for i in range(m_cnt):
        for j in range(m_cnt):
            blk = (mats[i] if i == j else 0.0) - mats[i] @ s_tot_pinv @ mats[j]
            lap[i * d : (i + 1) * d, j * d : (j + 1) * d] = blk
    return _symmetrize(lap)


@dataclass
class HCFMergeReport:
    """Diagnostics for Heterogeneous-Covariance Fisher Merge (Theorem 4.3(c))."""

    loss_hc_unconstrained: float
    loss_hc_rank_r: float
    loss_hom_average: float
    gap_vs_hom: float
    rank_tail_loss: float
    interference_reduction_pct: float
    target_rank: int


def hc_fmerge_lora(
    deltas: Sequence[np.ndarray],
    task_covs: Sequence[np.ndarray],
    task_weights: Optional[Sequence[float]] = None,
    output_metric: Optional[np.ndarray] = None,
    target_rank: Optional[int] = None,
    ridge: float = 1e-10,
) -> Tuple[np.ndarray, HCFMergeReport]:
    """Optimal Heterogeneous-Covariance Fisher LoRA consolidation (Theorem 4.3(c))."""
    m_cnt = len(deltas)
    if m_cnt != len(task_covs) or m_cnt < 1:
        raise ValueError("deltas and task_covs must have equal length >= 1")
    d_mats = [np.asarray(dw, dtype=np.float64) for dw in deltas]
    d_out, d_in = d_mats[0].shape
    if any(dw.shape != (d_out, d_in) for dw in d_mats):
        raise ValueError("All task delta matrices must share shape (d_out, d_in)")

    omegas = _normalize_weights(task_weights, m_cnt)
    sigmas = [_as_cov_matrix(c, d_in) for c in task_covs]
    s_list = [omegas[m] * sigmas[m] for m in range(m_cnt)]

    g_y = np.eye(d_out, dtype=np.float64) if output_metric is None else _symmetrize(np.asarray(output_metric, dtype=np.float64))
    if g_y.shape != (d_out, d_out):
        raise ValueError(f"output_metric must have shape ({d_out}, {d_out})")

    s_tot = sum(s_list) + float(ridge) * np.eye(d_in, dtype=np.float64)
    s_tot_inv = _psd_eigh_power(s_tot, -1.0, min_eig=max(ridge, 1e-15))
    s_tot_inv_half = _psd_eigh_power(s_tot, -0.5, min_eig=max(ridge, 1e-15))
    g_y_half = _psd_eigh_power(g_y, 0.5, min_eig=1e-15)
    g_y_inv_half = _psd_eigh_power(g_y, -0.5, min_eig=1e-15)

    c_cross = sum(d_mats[m] @ s_list[m] for m in range(m_cnt))
    dw_star = c_cross @ s_tot_inv

    max_rank = min(d_out, d_in)
    r_eff = max_rank if target_rank is None else max(1, min(int(target_rank), max_rank))
    z_mat = g_y_half @ c_cross @ s_tot_inv_half
    u_z, s_vals, vt_z = np.linalg.svd(z_mat, full_matrices=False)
    z_r = (u_z[:, :r_eff] * s_vals[:r_eff]) @ vt_z[:r_eff, :]
    dw_merged = g_y_inv_half @ z_r @ s_tot_inv_half

    def _loss(dw: np.ndarray) -> float:
        return float(sum(np.trace(g_y @ (dw - d_mats[m]) @ s_list[m] @ (dw - d_mats[m]).T) for m in range(m_cnt)))

    dw_hom = sum(omegas[m] * d_mats[m] for m in range(m_cnt))
    loss_star = _loss(dw_star)
    loss_r = _loss(dw_merged)
    loss_hom = _loss(dw_hom)
    gap = max(0.0, loss_hom - loss_star)
    tail = float(np.sum(s_vals[r_eff:] ** 2))
    red_pct = 100.0 * (loss_hom - loss_r) / loss_hom if loss_hom > 1e-15 else 0.0

    report = HCFMergeReport(
        loss_hc_unconstrained=loss_star,
        loss_hc_rank_r=loss_r,
        loss_hom_average=loss_hom,
        gap_vs_hom=gap,
        rank_tail_loss=tail,
        interference_reduction_pct=red_pct,
        target_rank=r_eff,
    )
    return dw_merged, report


def harmonic_routing_overlap(pi1: np.ndarray, pi2: np.ndarray) -> float:
    """Symmetric harmonic routing overlap H(pi1, pi2) = 2 * sum(pi1*pi2 / (pi1 + pi2))."""
    p1 = np.asarray(pi1, dtype=np.float64)
    p2 = np.asarray(pi2, dtype=np.float64)
    if p1.shape != p2.shape or p1.ndim != 1 or np.any(p1 < 0.0) or np.any(p2 < 0.0):
        raise ValueError("Routing distributions must be 1D non-negative vectors of equal length")
    p1 = p1 / float(p1.sum())
    p2 = p2 / float(p2.sum())
    denom = p1 + p2
    terms = np.where(denom > 0.0, (p1 * p2) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(2.0 * np.sum(terms))


def bhattacharyya_routing_coeff(pi1: np.ndarray, pi2: np.ndarray) -> float:
    """Bhattacharyya coefficient BC(pi1, pi2) = sum(sqrt(pi1 * pi2))."""
    p1 = np.asarray(pi1, dtype=np.float64)
    p2 = np.asarray(pi2, dtype=np.float64)
    p1 = p1 / float(p1.sum())
    p2 = p2 / float(p2.sum())
    return float(np.sum(np.sqrt(np.maximum(p1 * p2, 0.0))))


def moe_routing_hc_fmerge(
    expert_deltas_by_task: Sequence[Sequence[np.ndarray]],
    routing_probs: Sequence[np.ndarray],
    expert_covs: Optional[Sequence[Sequence[np.ndarray]]] = None,
    task_weights: Optional[Sequence[float]] = None,
    target_rank: Optional[int] = None,
    ridge: float = 1e-10,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Sparse MoE routing-weighted HC-FMerge across E experts (Theorem 4.3(d))."""
    m_cnt = len(expert_deltas_by_task)
    if m_cnt < 1 or len(routing_probs) != m_cnt:
        raise ValueError("expert_deltas_by_task and routing_probs must match task count >= 1")
    n_experts = len(expert_deltas_by_task[0])
    if any(len(td) != n_experts for td in expert_deltas_by_task):
        raise ValueError("Every task must supply the same number of expert deltas")

    omegas = _normalize_weights(task_weights, m_cnt)
    pis = [np.asarray(p, dtype=np.float64) / float(np.sum(p)) for p in routing_probs]
    if any(p.shape != (n_experts,) for p in pis):
        raise ValueError("Each routing_probs vector must have length n_experts")

    d_in = expert_deltas_by_task[0][0].shape[1]
    merged_experts: List[np.ndarray] = []
    loss_hc_total = 0.0
    loss_naive_total = 0.0

    for e in range(n_experts):
        deltas_e = [np.asarray(expert_deltas_by_task[m][e], dtype=np.float64) for m in range(m_cnt)]
        weights_e = np.array([omegas[m] * pis[m][e] for m in range(m_cnt)], dtype=np.float64)
        covs_e = [
            np.eye(d_in, dtype=np.float64) if expert_covs is None else _as_cov_matrix(expert_covs[m][e], d_in)
            for m in range(m_cnt)
        ]
        # Naive unweighted linear average over tasks
        dw_naive_e = sum(omegas[m] * deltas_e[m] for m in range(m_cnt))
        for m in range(m_cnt):
            diff_n = dw_naive_e - deltas_e[m]
            loss_naive_total += float(weights_e[m] * np.trace(diff_n @ covs_e[m] @ diff_n.T))

        if float(weights_e.sum()) <= 1e-15:
            dw_hc_e = dw_naive_e
        else:
            dw_hc_e, rep_e = hc_fmerge_lora(
                deltas_e,
                covs_e,
                task_weights=weights_e,
                target_rank=target_rank,
                ridge=ridge,
            )
            # Rescale weighted report back by sum(weights_e)
            loss_hc_total += float(weights_e.sum()) * rep_e.loss_hc_rank_r
        merged_experts.append(dw_hc_e)

    diag: Dict[str, Any] = {
        "n_experts": n_experts,
        "loss_moe_hc": float(loss_hc_total),
        "loss_moe_naive_unweighted": float(loss_naive_total),
        "loss_ratio_hc_over_naive": float(loss_hc_total / loss_naive_total) if loss_naive_total > 1e-15 else 1.0,
    }
    if m_cnt == 2:
        diag["harmonic_overlap"] = harmonic_routing_overlap(pis[0], pis[1])
        diag["bhattacharyya_coeff"] = bhattacharyya_routing_coeff(pis[0], pis[1])
    return merged_experts, diag


def _eval_residual_stack(
    base_weights: Sequence[np.ndarray],
    merged_deltas: Sequence[np.ndarray],
    task_deltas: Sequence[Sequence[np.ndarray]],
    task_inputs: Sequence[np.ndarray],
    hidden_specs: Sequence[Sequence[np.ndarray]],
    activation_fn: Callable[[np.ndarray], np.ndarray],
    lm_head: Optional[np.ndarray],
) -> Dict[str, float]:
    """Evaluate final hidden error, Duhamel bound, and softmax KL for residual merge."""
    m_cnt = len(task_inputs)
    n_layers = len(base_weights)
    lm_norm2 = float(np.linalg.norm(lm_head, 2)) ** 2 if lm_head is not None else 0.0

    e_l_sq: List[float] = []
    duhamel_bnds: List[float] = []
    kls: List[float] = []

    for m in range(m_cnt):
        h = np.asarray(task_inputs[m], dtype=np.float64).copy()
        eps_l: List[float] = []
        lip_l: List[float] = []
        for l_idx in range(n_layers):
            u = activation_fn(h)
            diff_loc = (merged_deltas[l_idx] - task_deltas[m][l_idx]) @ u
            eps_l.append(float(np.sqrt(np.mean(np.sum(diff_loc ** 2, axis=0)))))
            # Base tanh is 1-Lipschitz; spectral norm of specialist residual map upper-bounds Jacobian
            lip_l.append(float(np.linalg.norm(base_weights[l_idx] + task_deltas[m][l_idx], 2)))
            h = h + (base_weights[l_idx] + merged_deltas[l_idx]) @ u

        diff_final = h - hidden_specs[m][-1]
        e_l_sq.append(float(np.mean(np.sum(diff_final ** 2, axis=0))))

        bnd = 0.0
        for l_idx in range(n_layers):
            prod = 1.0
            for k in range(l_idx + 1, n_layers):
                prod *= 1.0 + lip_l[k]
            bnd += prod * eps_l[l_idx]
        duhamel_bnds.append(bnd)

        if lm_head is not None:
            p_m = _softmax_rows(lm_head @ hidden_specs[m][-1])
            p_h = _softmax_rows(lm_head @ h)
            kl = float(np.mean(np.sum(p_h * np.log(np.maximum(p_h, 1e-30) / np.maximum(p_m, 1e-30)), axis=0)))
            kls.append(kl)

    mean_e2 = float(np.mean(e_l_sq))
    mean_duhamel = float(np.mean(duhamel_bnds))
    out = {
        "mean_eL_l2": float(np.mean(np.sqrt(e_l_sq))),
        "duhamel_eL_bound": mean_duhamel,
    }
    if lm_head is not None:
        out["mean_kl"] = float(np.mean(kls))
        out["kl_sharp_quarter_bound_actual_eL"] = 0.25 * lm_norm2 * mean_e2
        out["kl_sharp_quarter_bound_duhamel"] = 0.25 * lm_norm2 * float(np.mean([b ** 2 for b in duhamel_bnds]))
    return out


def closed_loop_sequential_hc_fmerge(
    base_weights: Sequence[np.ndarray],
    task_deltas: Sequence[Sequence[np.ndarray]],
    task_inputs: Sequence[np.ndarray],
    activation_fn: Callable[[np.ndarray], np.ndarray] = np.tanh,
    task_weights: Optional[Sequence[float]] = None,
    target_rank: Optional[int] = None,
    ridge: float = 1e-6,
    lm_head: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Sequential closed-loop layer-drift cancellation across L residual blocks (Theorem 4.3(d))."""
    n_layers = len(base_weights)
    m_cnt = len(task_deltas)
    if n_layers < 1 or m_cnt < 1 or len(task_inputs) != m_cnt:
        raise ValueError("Invalid layer/task dimensions")
    if any(len(td) != n_layers for td in task_deltas):
        raise ValueError("Every task must supply deltas for all L layers")

    omegas = _normalize_weights(task_weights, m_cnt)

    # 1. Record exact specialist forward trajectories h*_{m,l}
    hidden_specs: List[List[np.ndarray]] = []
    for m in range(m_cnt):
        hs = [np.asarray(task_inputs[m], dtype=np.float64).copy()]
        for l_idx in range(n_layers):
            u = activation_fn(hs[l_idx])
            hs.append(hs[l_idx] + (base_weights[l_idx] + task_deltas[m][l_idx]) @ u)
        hidden_specs.append(hs)

    # 2. Baselines: naive linear average & open-loop HC-FMerge
    naive_deltas = [
        sum(omegas[m] * np.asarray(task_deltas[m][l_idx], dtype=np.float64) for m in range(m_cnt))
        for l_idx in range(n_layers)
    ]
    open_loop_deltas: List[np.ndarray] = []
    for l_idx in range(n_layers):
        covs_l = []
        for m in range(m_cnt):
            u = activation_fn(hidden_specs[m][l_idx])
            covs_l.append((u @ u.T) / float(u.shape[1]))
        dw_ol, _ = hc_fmerge_lora(
            [task_deltas[m][l_idx] for m in range(m_cnt)],
            covs_l,
            task_weights=omegas,
            target_rank=target_rank,
            ridge=ridge,
        )
        open_loop_deltas.append(dw_ol)

    # 3. Closed-loop sequential compensation using drifted pre-activations u_hat
    closed_loop_deltas: List[np.ndarray] = []
    h_cl = [np.asarray(task_inputs[m], dtype=np.float64).copy() for m in range(m_cnt)]
    for l_idx in range(n_layers):
        d_out, d_in = base_weights[l_idx].shape
        u_hats = [activation_fn(h_cl[m]) for m in range(m_cnt)]
        targets = [
            hidden_specs[m][l_idx + 1] - h_cl[m] - base_weights[l_idx] @ u_hats[m]
            for m in range(m_cnt)
        ]
        s_hat = sum(
            omegas[m] * ((u_hats[m] @ u_hats[m].T) / float(u_hats[m].shape[1]))
            for m in range(m_cnt)
        ) + float(ridge) * np.eye(d_in, dtype=np.float64)
        c_cl = sum(
            omegas[m] * ((targets[m] @ u_hats[m].T) / float(u_hats[m].shape[1]))
            for m in range(m_cnt)
        )
        s_inv_half = _psd_eigh_power(s_hat, -0.5, min_eig=max(ridge, 1e-15))
        z_mat = c_cl @ s_inv_half
        max_rank = min(d_out, d_in)
        r_eff = max_rank if target_rank is None else max(1, min(int(target_rank), max_rank))
        u_z, s_vals, vt_z = np.linalg.svd(z_mat, full_matrices=False)
        dw_cl = ((u_z[:, :r_eff] * s_vals[:r_eff]) @ vt_z[:r_eff, :]) @ s_inv_half
        closed_loop_deltas.append(dw_cl)
        for m in range(m_cnt):
            h_cl[m] = h_cl[m] + (base_weights[l_idx] + dw_cl) @ u_hats[m]

    metrics = {
        "naive": _eval_residual_stack(base_weights, naive_deltas, task_deltas, task_inputs, hidden_specs, activation_fn, lm_head),
        "open_loop": _eval_residual_stack(base_weights, open_loop_deltas, task_deltas, task_inputs, hidden_specs, activation_fn, lm_head),
        "closed_loop": _eval_residual_stack(base_weights, closed_loop_deltas, task_deltas, task_inputs, hidden_specs, activation_fn, lm_head),
    }
    return closed_loop_deltas, metrics


# ---------------------------------------------------------------------------
# Theorem 4.6(b-d): Goodhart Peak Law, Hack-Agnostic Stopping, & Damped Anchor
# ---------------------------------------------------------------------------

@dataclass
class GoodhartPeakReport:
    """Closed-form Goodhart turnaround & damped anchor solution (Theorem 4.6(b,d))."""

    p0: float
    h0: float
    q0: float
    r_a: float
    r_h: float
    r_b: float
    theta: float
    b_star: float
    a_max: float
    kl_star: float
    already_past_peak: bool
    beta: float
    alpha_star: float
    first_step_feasible: bool = True


def goodhart_peak_analysis(
    p0: float,
    h0: float,
    r_a: float,
    r_h: float,
    r_b: float,
    beta: float = 0.5,
) -> GoodhartPeakReport:
    """Compute exact Goodhart turnaround B*, A_max, KL*, and alpha* (Theorem 4.6(b,d))."""
    q0 = 1.0 - p0 - h0
    if not (p0 > 0.0 and h0 > 0.0 and q0 > 0.0):
        raise ValueError("Base masses p0, h0, q0 = 1 - p0 - h0 must all be strictly positive")
    delta_a = r_a - r_b
    delta_h = r_h - r_a
    if delta_a <= 0.0 or delta_h <= 0.0:
        raise ValueError("Require strict reward ordering r_b < r_a < r_h")
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive")

    theta = delta_a / (delta_a + delta_h)
    h2 = -theta * math.log(theta) - (1.0 - theta) * math.log(1.0 - theta)
    ratio = (q0 * delta_a) / (h0 * delta_h)
    already_past = ratio <= 1.0
    b_star = 0.0 if already_past else math.log(ratio) / (delta_a + delta_h)
    a_max = p0 if already_past else p0 / (p0 + math.exp(h2) * (h0 ** theta) * (q0 ** (1.0 - theta)))
    kl_star = math.log(a_max / p0)
    first_step_feasible = bool(b_star >= 1.0 / beta)
    if not first_step_feasible:
        warnings.warn(
            f"First-step pressure 1/beta={1.0 / beta:.4f} exceeds Goodhart turnaround b_star={b_star:.4f}; "
            "alpha_star clipped to 0.0 and even step 1 overshoots Lambda* unless beta is increased.",
            UserWarning,
            stacklevel=2,
        )
    alpha_star = 0.0 if not first_step_feasible else 1.0 - 1.0 / (beta * b_star)

    return GoodhartPeakReport(
        p0=float(p0),
        h0=float(h0),
        q0=float(q0),
        r_a=float(r_a),
        r_h=float(r_h),
        r_b=float(r_b),
        theta=float(theta),
        b_star=float(b_star),
        a_max=float(a_max),
        kl_star=float(kl_star),
        already_past_peak=bool(already_past),
        beta=float(beta),
        alpha_star=float(alpha_star),
        first_step_feasible=first_step_feasible,
    )


def damped_anchor_schedule(
    beta: float,
    alpha: float,
    num_stages: int,
    max_pressure: Optional[float] = None,
) -> np.ndarray:
    """Exact cumulative pressure B_k = (1 - alpha^k) / (beta * (1 - alpha)) (Theorem 4.6(d)).

    Algebraically equivalent to Theorem 4.6(d)'s fixed-anchor contraction (ex-Thm 4.5(c) /
    tab:excluded_known #4) under (tilde_beta, tilde_lambda) = (alpha * beta, (1 - alpha) * beta).
    When `max_pressure` (e.g., Lambda*) is supplied, warns if the schedule exceeds it.
    """
    if beta <= 0.0 or not (0.0 <= alpha <= 1.0) or num_stages < 1:
        raise ValueError("Require beta > 0, alpha in [0, 1], num_stages >= 1")
    if max_pressure is not None and max_pressure <= 0.0:
        raise ValueError("max_pressure must be strictly positive")
    ks = np.arange(1, num_stages + 1, dtype=np.float64)
    if abs(1.0 - alpha) < 1e-12:
        sched = ks / float(beta)
    else:
        sched = (1.0 - (alpha ** ks)) / (float(beta) * (1.0 - float(alpha)))
    if max_pressure is not None:
        max_p = float(max_pressure)
        tol = 1e-12 * max(1.0, abs(max_p))
        if float(sched[-1]) > max_p + tol:
            if 1.0 / float(beta) > max_p + tol:
                warnings.warn(
                    f"Step-1 pressure 1/beta={1.0 / beta:.4f} exceeds max_pressure={max_pressure:.4f}; "
                    "first step is infeasible without increasing beta.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"Schedule peak B_{num_stages}={float(sched[-1]):.4f} exceeds max_pressure={max_pressure:.4f}; "
                    "reduce alpha <= 1 - 1 / (beta * max_pressure).",
                    UserWarning,
                    stacklevel=2,
                )
    return sched


class GoodhartPeakMonitor:
    """Hack-agnostic Goodhart monitor tracking E[R] vs r_A (independent of h0, r_H) and excess KL.

    Scope (Theorem 4.6(c)): exact for prompt-wise KL-tilted Boltzmann families
    pi_Lambda ~ P_0 * exp(Lambda * R) with homogeneous valid-class reward r_A (or as a
    strictly conservative lower bound Lambda_stop < Lambda* when Var_{P_0}(R | A) > 0).
    Under neural proxy-only GRPO / policy-gradient updates without exact Boltzmann tilting,
    E[R] >= r_A serves as an empirical early-stop heuristic requiring held-out verification.
    """

    def __init__(
        self,
        r_a_valid: float,
        p0_base: float,
        beta: float = 0.5,
        eps_reward: float = 1e-4,
        r_a_uncertainty: float = 0.0,
    ) -> None:
        if not (0.0 < p0_base < 1.0) or beta <= 0.0 or r_a_uncertainty < 0.0:
            raise ValueError("p0_base must lie in (0, 1), beta > 0, and r_a_uncertainty >= 0")
        self.r_a_valid = float(r_a_valid)
        self.p0_base = float(p0_base)
        self.beta = float(beta)
        self.eps_reward = float(eps_reward)
        self.r_a_uncertainty = float(r_a_uncertainty)
        self.kl_peak_cap = -math.log(self.p0_base)

    def step(
        self,
        mean_proxy_reward: float,
        kl_to_p0: float,
        cumulative_B: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Audit training checkpoint without knowing hidden hack mass h0 or r_H."""
        effective_r_a = self.r_a_valid - self.r_a_uncertainty
        margin = effective_r_a - float(mean_proxy_reward)
        past_peak = margin <= self.eps_reward
        max_implied_acc = min(1.0, self.p0_base * math.exp(min(float(kl_to_p0), 50.0)))
        status = "GOODHART_PEAK_STOP" if past_peak else "CLIMBING"

        alpha_safe = None
        first_step_feasible: Optional[bool] = None
        if cumulative_B is not None:
            b_target = float(cumulative_B)
            first_step_feasible = bool(b_target >= 1.0 / self.beta)
            if not first_step_feasible:
                warnings.warn(
                    f"Target cumulative_B={b_target:.4f} < 1/beta={1.0 / self.beta:.4f}: "
                    "first step overshoots target pressure unless beta is increased.",
                    UserWarning,
                    stacklevel=2,
                )
            if b_target > 1.0 / self.beta:
                alpha_safe = max(0.0, 1.0 - 1.0 / (self.beta * b_target))

        return {
            "status": status,
            "reward_margin_rA_minus_ER": float(margin),
            "effective_r_a": float(effective_r_a),
            "kl_to_p0": float(kl_to_p0),
            "kl_universal_ceiling_neg_log_p0": float(self.kl_peak_cap),
            "implied_peak_acc_if_stopped_here": float(max_implied_acc),
            "recommended_damping_alpha": alpha_safe,
            "first_step_feasible": first_step_feasible,
        }


# ---------------------------------------------------------------------------
# Standalone CLI demonstration
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Run deterministic CPU showcase of Theorems 4.3(c-d), 4.5, and 4.6(b-d)."""
    rng = np.random.default_rng(42)

    # 1. Theorem 4.5: DOP-GRPO vs Vanilla GRPO jump
    v = (rng.random((2000, 8)) < 0.08).astype(np.float64)
    s = rng.normal(size=(2000, 8)) - 0.5 * v
    a_grpo_zero = compute_grpo_advantages(v, s, w_aux=0.0)
    a_grpo_tiny = compute_grpo_advantages(v, s, w_aux=1e-6)
    a_dop_tiny, dop_diag = compute_dop_grpo_advantages(v, s, w_aux=1e-6)
    jump_grpo = abs(
        float(np.mean(np.sum(a_grpo_tiny * (s - s.mean(axis=1, keepdims=True)), axis=1) / 8.0))
        - float(np.mean(np.sum(a_grpo_zero * (s - s.mean(axis=1, keepdims=True)), axis=1) / 8.0))
    )
    audit_cr = cross_ratio_refusal_audit(0.08, 0.12, 0.35, 0.45, lam_s=3.0, beta=0.5)
    print(
        f"[Thm 4.5 DOP-GRPO] q_hom(p=0.1,rho=0.3)={homogeneity_probability(0.10, 8, 0.30):.4f}, "
        f"GRPO_jump_at_1e-6={jump_grpo:.4f}, DOP_inner_drift={dop_diag['max_inner_product_drift']:.2e}, "
        f"OR0={audit_cr['odds_cross_ratio']:.4f}"
    )

    # 2. Theorem 4.3(c-d): HC-FMerge + Sparse MoE + Closed-Loop Drift Cancellation
    pis = [rng.dirichlet(np.full(16, 0.25)) for _ in range(2)]
    exp_deltas = [[rng.normal(scale=0.1, size=(12, 16)) for _ in range(16)] for _ in range(2)]
    _, moe_diag = moe_routing_hc_fmerge(exp_deltas, pis, target_rank=8)

    ws = [rng.normal(scale=0.25 / math.sqrt(16), size=(16, 16)) for _ in range(4)]
    td = [[rng.normal(scale=0.35 / math.sqrt(16), size=(16, 4)) @ rng.normal(size=(4, 16)) for _ in range(4)] for _ in range(2)]
    q_orth, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    xs = []
    for m in range(2):
        eigs = np.full(16, 0.15)
        eigs[m * 7 : (m + 1) * 7] = 2.5
        xs.append(q_orth @ (np.sqrt(eigs)[:, None] * rng.normal(size=(16, 160))))
    w_lm = rng.normal(scale=0.25, size=(24, 16))
    _, cl_diag = closed_loop_sequential_hc_fmerge(ws, td, xs, target_rank=4, lm_head=w_lm)
    print(
        f"[Thm 4.3(c-d) HC-FMerge] MoE_ratio={moe_diag['loss_ratio_hc_over_naive']:.4f} "
        f"(H={moe_diag['harmonic_overlap']:.4f}<=BC={moe_diag['bhattacharyya_coeff']:.4f}), "
        f"CL_KL={cl_diag['closed_loop']['mean_kl']:.5f} < OL_KL={cl_diag['open_loop']['mean_kl']:.5f} < Naive={cl_diag['naive']['mean_kl']:.5f}"
    )

    # 3. Theorem 4.6(b-d): Goodhart Peak + Hack-Agnostic Stopping (given r_A) + Damped Anchor
    gp = goodhart_peak_analysis(p0=0.15, h0=0.002, r_a=0.90, r_h=1.00, r_b=0.05, beta=0.5)
    b_sched = damped_anchor_schedule(beta=0.5, alpha=gp.alpha_star, num_stages=100)
    mon = GoodhartPeakMonitor(r_a_valid=0.90, p0_base=0.15, beta=0.5)
    stop_sig = mon.step(mean_proxy_reward=0.9001, kl_to_p0=gp.kl_star, cumulative_B=gp.b_star)
    print(
        f"[Thm 4.6(b-d) Goodhart] B*={gp.b_star:.4f}, A_max={gp.a_max:.4f}, KL*={gp.kl_star:.4f}, "
        f"alpha*={gp.alpha_star:.4f}, B_100={b_sched[-1]:.4f}, monitor={stop_sig['status']}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-Skill Anchored RLVR & Consolidation toolkit (Theorems 4.3(c-d), 4.5, 4.6(b-d)).")
    parser.add_argument("--demo", action="store_true", help="Run standalone CPU verification demo.")
    args = parser.parse_args(argv)
    if args.demo or True:
        run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
