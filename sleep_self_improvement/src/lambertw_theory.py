"""Exact non-asymptotic Lambert-W bifurcation, Wake-Sleep forgetting, MoE capacity, and Le Cam bounds."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw
from scipy.stats import norm

ArrayLike = Union[float, np.ndarray]


def lambert_w_ceiling(w: ArrayLike) -> ArrayLike:
    """Return the universal Lambert-W bifurcation ceiling W_0((w - 1) / e).

    Parameters
    ----------
    w : float or ndarray
        Verifier signal-to-noise ratio w = (1 - eta_FN) / eta_FP > 1.
    """
    arr = np.asarray(w, dtype=float)
    if np.any(arr <= 1.0):
        raise ValueError(f"Verifier SNR w must satisfy w > 1; got min={arr.min()}")
    res = np.real(lambertw((arr - 1.0) / np.e))
    if np.ndim(w) == 0:
        return float(res)
    return res


def exact_finite_L_peak(L: int, w: float) -> Tuple[float, float, float, float]:
    """Compute exact finite-L bifurcation constant c_L(w), optimizer, sandwich lower bound, and W0.

    Returns
    -------
    c_L : float
        Exact supremum L * max_{delta in (0,1)} (delta - F_L^{par}(delta)) = (L + 1) * delta_star - 1.
    delta_star : float
        Unique maximizer of g_L(delta) = delta - F_L^{par}(delta) in (0, 1).
    lower_sandwich : float
        Closed-form lower bound on c_L(w): W0*(1+W0)/(W0 + exp((1+W0)^2/(L - 1 - W0))) when
        L > 1 + W0, or exact c_1(w) = (sqrt(w) - 1)/(sqrt(w) + 1) otherwise.
    W0 : float
        Asymptotic ceiling W_0((w - 1) / e).
    """
    if L < 1:
        raise ValueError(f"Horizon L must be >= 1; got {L}")
    if w <= 1.0:
        raise ValueError(f"Verifier SNR w must satisfy w > 1; got {w}")

    W0 = float(lambert_w_ceiling(w))
    c1 = (math.sqrt(w) - 1.0) / (math.sqrt(w) + 1.0)

    if L == 1:
        delta_star = math.sqrt(w) / (math.sqrt(w) + 1.0)
        return c1, delta_star, c1, W0

    # Unique zero of strictly decreasing phi_L(d) = 1 + (w - 1) * (1 - d)^L - L * d / (1 - d)
    def phi(d: float) -> float:
        return 1.0 + (w - 1.0) * ((1.0 - d) ** L) - (L * d) / (1.0 - d)

    # Lower bracket: for all L >= 2, phi(0) = w > 0; as d -> 1-, phi(d) -> -inf
    lo = 1e-15
    hi = 1.0 - 1e-15
    delta_star = float(brentq(phi, lo, hi, xtol=1e-14, rtol=1e-14))
    c_L = (L + 1.0) * delta_star - 1.0

    u_inf = 1.0 + W0
    if L > u_inf:
        lower_sandwich = (W0 * u_inf) / (W0 + math.exp((u_inf ** 2) / (L - u_inf)))
    else:
        lower_sandwich = c1
    return c_L, delta_star, lower_sandwich, W0


def contraction_par(delta: ArrayLike, L: int, w: float) -> ArrayLike:
    """Exact outcome-verified per-step error contraction F_L^{par}(delta) = delta / (1 + (w-1)(1-delta)^L)."""
    if L < 1:
        raise ValueError(f"Horizon L must be >= 1; got {L}")
    d = np.asarray(delta, dtype=float)
    res = d / (1.0 + (w - 1.0) * np.power(1.0 - d, L))
    return float(res) if np.ndim(delta) == 0 else res


def contraction_auto(delta: ArrayLike, L: int, w: float) -> ArrayLike:
    """Clean-prefix autoregressive outcome-verified contraction F_L^{auto}(delta)."""
    if L < 1:
        raise ValueError(f"Horizon L must be >= 1; got {L}")
    d = np.asarray(delta, dtype=float)
    scalar = np.ndim(delta) == 0
    d_arr = np.atleast_1d(d).astype(float)
    out = np.empty_like(d_arr)

    small = d_arr < 1e-9
    one = d_arr >= 1.0 - 1e-15
    mid = (~small) & (~one)

    if np.any(small):
        # Limit as delta -> 0+: (L * delta * (1-delta)^L) / (1 - (1-delta)^L) -> 1
        out[small] = d_arr[small] / w
    if np.any(one):
        out[one] = d_arr[one]
    if np.any(mid):
        dm = d_arr[mid]
        pC = np.power(1.0 - dm, L)
        ratio = (w - 1.0) * L * dm * pC / (1.0 - pC)
        out[mid] = dm / (1.0 + ratio)

    return float(out[0]) if scalar else out


def contraction_cascade(delta: ArrayLike, L: int, w: float) -> ArrayLike:
    """Cascading CoT contraction F_L^{cascade}(delta) where all suffix tokens after an error fail."""
    if L < 1:
        raise ValueError(f"Horizon L must be >= 1; got {L}")
    d = np.asarray(delta, dtype=float)
    scalar = np.ndim(delta) == 0
    d_arr = np.atleast_1d(d).astype(float)
    out = np.empty_like(d_arr)

    small = d_arr < 1e-7
    mid = ~small

    if np.any(small):
        # Exact first-order Taylor limit: F_cascade'(0) = (L + 1) / (2 * w)
        out[small] = d_arr[small] * ((L + 1.0) / (2.0 * w))
    if np.any(mid):
        dm = d_arr[mid]
        pC = np.power(1.0 - dm, L)
        expected_err_neg = (L + 1.0) * (1.0 - pC) - ((1.0 - pC) / dm - L * pC)
        out[mid] = (expected_err_neg / L) / (1.0 + (w - 1.0) * pC)

    return float(out[0]) if scalar else out


def fixed_points_par(L: int, w: float, eps: float) -> Optional[Tuple[float, float]]:
    """Return (delta_low, delta_crit) interior fixed points of delta_{t+1} = min(1, F_L^{par}(delta_t) + eps).

    Returns None when L * eps > c_L(w) (post-bifurcation collapse regime).
    """
    if eps < 0.0:
        raise ValueError(f"Residual error floor eps must be >= 0; got {eps}")
    if eps == 0.0:
        return (0.0, 1.0)

    c_L, delta_star, _, _ = exact_finite_L_peak(L, w)
    g_max = c_L / L
    if eps > g_max + 1e-13:
        return None
    if abs(eps - g_max) <= 1e-13:
        return (delta_star, delta_star)

    def h(d: float) -> float:
        return float(d - contraction_par(d, L, w) - eps)

    # h(0) = -eps < 0, h(delta_star) > 0, h(1) = -eps < 0
    delta_low = float(brentq(h, 0.0, delta_star, xtol=1e-13, rtol=1e-13))
    delta_crit = float(brentq(h, delta_star, 1.0, xtol=1e-13, rtol=1e-13))
    return (delta_low, delta_crit)


def finite_time_collapse_steps(
    L: int, w: float, eps: float, delta_fail: float = 0.5
) -> Union[int, float]:
    """Exact upper bound ceil(delta_fail / (eps - c_L(w)/L)) on steps to collapse from oracle delta_0=0."""
    c_L, _, _, _ = exact_finite_L_peak(L, w)
    gap = eps - (c_L / L)
    if gap <= 0.0:
        return float("inf")
    return int(math.ceil(delta_fail / gap))


def kl_anchor_max_lambda(L: int, w: float, delta_ref: float, kappa: float) -> float:
    """Universal upper bound lambda_max = W0 / (W0 + kappa * L * delta_ref) for forward-KL anchor."""
    if not (0.0 < kappa < 1.0):
        raise ValueError(f"Improvement fraction kappa must lie in (0, 1); got {kappa}")
    if delta_ref <= 0.0 or L < 1:
        raise ValueError("Require delta_ref > 0 and L >= 1")
    W0 = float(lambert_w_ceiling(w))
    return W0 / (W0 + kappa * L * delta_ref)


def kl_anchor_fixed_points(
    L: int, w: float, lam: float, delta_ref: float, grid_size: int = 2000
) -> List[float]:
    """Find all fixed points of delta_{t+1} = (1 - lam) * F_L^{par}(delta_t) + lam * delta_ref on [0, 1]."""
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"Anchor weight lam must lie in [0, 1]; got {lam}")
    if lam == 0.0:
        return [0.0, 1.0]
    if lam == 1.0:
        return [delta_ref]

    def residual(d: float) -> float:
        return (1.0 - lam) * float(contraction_par(d, L, w)) + lam * delta_ref - d

    grid = np.linspace(0.0, 1.0, grid_size + 1)
    vals = np.array([residual(float(x)) for x in grid])
    roots: List[float] = []
    for i in range(grid_size):
        v0, v1 = vals[i], vals[i + 1]
        if abs(v0) < 1e-13:
            r = float(grid[i])
            if not roots or abs(r - roots[-1]) > 1e-7:
                roots.append(r)
        elif v0 * v1 < 0.0:
            r = float(brentq(residual, float(grid[i]), float(grid[i + 1]), xtol=1e-12))
            if not roots or abs(r - roots[-1]) > 1e-7:
                roots.append(r)
    if abs(vals[-1]) < 1e-13 and (not roots or abs(1.0 - roots[-1]) > 1e-7):
        roots.append(1.0)
    return roots


def moe_capacity_floor(
    L: int, K: int, r: int, B: float, M: int = 2, high_acc: bool = False
) -> ArrayLike:
    """Compute exact Bessel-Jensen MoE capacity error floor eps_MoE(L; K, r, B).

    Parameters
    ----------
    L : int
        Compositional horizon / number of orthonormal skills.
    K : int
        Number of MoE experts.
    r : int
        Per-expert low-rank budget.
    B : float
        Spectral norm bound per expert (||M_k||_F^2 <= r * B^2).
    M : int
        Action vocabulary size per step (default 2).
    high_acc : bool
        If True and delta_ell <= 1/2 holds across skills, returns the tighter (M-1)-aware floor
        (M - 1) / (M - 1 + exp(B * sqrt(K * r / L))). Otherwise returns the unconditional
        1 / (1 + exp(B * sqrt(K * r / L))) floor valid for any M >= 2.
    """
    if L < 1 or K < 1 or r < 1 or B < 0.0 or M < 2:
        raise ValueError("Require L >= 1, K >= 1, r >= 1, B >= 0, M >= 2")
    exponent = B * np.sqrt((np.asarray(K, dtype=float) * r) / L)
    if high_acc:
        res = (M - 1.0) / ((M - 1.0) + np.exp(exponent))
    else:
        res = 1.0 / (1.0 + np.exp(exponent))
    return float(res) if np.ndim(exponent) == 0 else res


def min_moe_capacity(L: int, w: float, B: float) -> float:
    """Compute minimum total MoE rank K*r required to avoid Lambert-W capacity collapse at horizon L."""
    if L < 1 or B <= 0.0:
        raise ValueError("Require L >= 1 and B > 0")
    W0 = float(lambert_w_ceiling(w))
    if L <= 2.0 * W0:
        return 0.0
    return float((L / (B ** 2)) * (math.log((L / W0) - 1.0) ** 2))


def max_wake_horizon(w: float, gamma_f: float) -> float:
    """Return the asymptotic (L -> inf, W_0) upper bound 0.5 + sqrt(2*W0/gamma_f + 0.25) on Wake horizon.

    For finite L, use ``exact_finite_L_wake_horizon`` which enforces 0.5 * gamma_f * L * (L - 1) <= c_L(w).
    """
    if gamma_f <= 0.0:
        return float("inf")
    W0 = float(lambert_w_ceiling(w))
    return 0.5 + math.sqrt((2.0 * W0) / gamma_f + 0.25)


def exact_finite_L_wake_horizon(w: float, gamma_f: float, max_L: int = 10000) -> int:
    """Return largest integer L >= 1 (up to max_L) with 0.5 * gamma_f * L * (L - 1) <= c_L(w)."""
    if max_L < 1:
        raise ValueError(f"max_L must be >= 1; got {max_L}")
    _ = lambert_w_ceiling(w)
    if gamma_f <= 0.0:
        return int(max_L)
    hi = min(max_L, max(1, int(math.floor(max_wake_horizon(w, gamma_f))) + 1))
    for L in range(hi, 0, -1):
        c_L, _, _, _ = exact_finite_L_peak(L, w)
        if 0.5 * gamma_f * L * (L - 1) <= c_L:
            return L
    return 1


def jeffreys_divergence(alpha: float, beta_fp: float) -> float:
    """Exact binary symmetric KL (Jeffreys) divergence D_SKL(alpha, beta_fp)."""
    if not (0.0 < beta_fp < alpha < 1.0):
        raise ValueError(f"Require 0 < beta_fp < alpha < 1; got alpha={alpha}, beta_fp={beta_fp}")
    return (alpha - beta_fp) * math.log((alpha * (1.0 - beta_fp)) / (beta_fp * (1.0 - alpha)))


def le_cam_lower_bound(
    L: int, delta_0: float, eta_fn: float, eta_fp: float, zeta: float = 0.1
) -> float:
    """Algorithm-independent Le Cam / Bretagnolle-Huber exponential rollout lower bound for monolithic RLVR."""
    if L < 1 or not (0.0 < delta_0 < 1.0) or not (0.0 < zeta < 0.25):
        raise ValueError("Invalid L, delta_0, or zeta in le_cam_lower_bound")
    alpha = 1.0 - eta_fn
    d_skl = jeffreys_divergence(alpha, eta_fp)
    return (math.log(1.0 / (4.0 * zeta)) / d_skl) * ((1.0 - delta_0) ** (-L))


def optimal_block_size(eps: float, w_blk: float, safety: float = 1.0) -> int:
    """Maximum block length b <= floor(safety * W0((w_blk - 1)/e) / eps) unlocking L -> infinity."""
    if eps <= 0.0:
        raise ValueError(f"Floor eps must be > 0; got {eps}")
    if not (0.0 < safety <= 1.0):
        raise ValueError(f"safety must lie in (0, 1]; got {safety}")
    W0 = float(lambert_w_ceiling(w_blk))
    return max(1, int(math.floor(safety * W0 / eps)))


def youden_j(alpha: float, beta_fp: float) -> float:
    """Compute Youden's J-statistic J = alpha - beta_FP = (1 - eta_FN) - eta_FP."""
    if not (0.0 <= beta_fp < alpha <= 1.0):
        raise ValueError(f"Require 0 <= beta_fp < alpha <= 1; got alpha={alpha}, beta_fp={beta_fp}")
    return float(alpha - beta_fp)


def gaussian_verifier_roc(tau: float, mu: float) -> Tuple[float, float, float, float]:
    """Return (alpha, beta_fp, w, J) for continuous Gaussian score S|C=1 ~ N(mu,1), S|C=0 ~ N(0,1)."""
    if mu <= 0.0:
        raise ValueError(f"Separation mu must be > 0; got {mu}")
    alpha = float(norm.sf(tau - mu))
    beta_fp = float(norm.sf(tau))
    w = alpha / max(beta_fp, 1e-300)
    J = alpha - beta_fp
    return alpha, beta_fp, w, J


def exact_jeffreys_next_error(
    delta: ArrayLike, d_eff: int, L: int, N: Union[int, float], alpha: float, beta_fp: float
) -> ArrayLike:
    """Exact one-step conditional expected error Phi_{N, d_eff, L}(delta) for Jeffreys Filtered MLE."""
    if d_eff < 1 or L < 1 or not math.isfinite(N) or N < 0:
        raise ValueError("Require d_eff >= 1, L >= 1, and finite N >= 0")
    if not (0.0 < beta_fp < alpha <= 1.0):
        raise ValueError(f"Require 0 < beta_fp < alpha <= 1; got alpha={alpha}, beta_fp={beta_fp}")

    scalar = np.ndim(delta) == 0
    d = np.asarray(delta, dtype=float)
    if not np.all(np.isfinite(d)) or np.any((d < 0.0) | (d > 1.0)):
        raise ValueError("Require 0 <= delta <= 1")

    if N == 0:
        return 0.5 if scalar else np.full_like(d, 0.5, dtype=float)

    w = alpha / beta_fp
    pC = np.power(1.0 - d, L)
    F = d / (1.0 + (w - 1.0) * pC)
    p_acc = alpha * pC + beta_fp * (1.0 - pC)
    q_arr = np.atleast_1d(p_acc / float(d_eff)).astype(float)

    n1 = float(N) + 1.0
    inv_n1 = np.empty_like(q_arr)
    mask_zero = q_arr <= 0.0
    mask_one = q_arr >= 1.0
    mask_taylor = (~mask_zero) & (~mask_one) & ((n1 * q_arr) < 1e-6)
    mask_mid = (~mask_zero) & (~mask_one) & (~mask_taylor)

    if np.any(mask_zero):
        inv_n1[mask_zero] = 1.0
    if np.any(mask_one):
        inv_n1[mask_one] = 1.0 / n1
    if np.any(mask_taylor):
        qt = q_arr[mask_taylor]
        inv_n1[mask_taylor] = 1.0 - 0.5 * N * qt + (N * (N - 1.0) * qt * qt) / 6.0
    if np.any(mask_mid):
        qm = q_arr[mask_mid]
        inv_n1[mask_mid] = -np.expm1(n1 * np.log1p(-qm)) / (n1 * qm)

    inv_n1_out = inv_n1[0] if scalar else inv_n1.reshape(d.shape)
    res = F + (0.5 - F) * inv_n1_out
    return float(res) if scalar else res


def exact_finite_sample_N_crit(
    d_eff: int, L: int, alpha: float, beta_fp: float, grid_pts: int = 800
) -> Tuple[float, float]:
    """Compute exact Jeffreys Filtered-MLE rollout threshold N_crit^{exact} and asymptotic e*d_eff*L/(2J).

    Solves min_{delta in (0, min(0.35, 3/L + 0.05))} (Phi_{N,d_eff,L}(delta) - delta) == 0 via brentq.
    """
    J = youden_j(alpha, beta_fp)
    N_asymp = (math.e * d_eff * L) / (2.0 * J)
    upper_d = min(0.35, (3.0 / L) + 0.05)
    ds = np.linspace(1e-4, upper_d, grid_pts)

    def min_drift(N_val: float) -> float:
        next_vals = exact_jeffreys_next_error(ds, d_eff, L, N_val, alpha, beta_fp)
        return float(np.min(next_vals - ds))

    lo = 1.0
    hi = max(100.0, 20.0 * N_asymp)
    while min_drift(hi) > 0.0 and hi < 1e8:
        hi *= 4.0
    if min_drift(lo) <= 0.0:
        return (lo, N_asymp)
    N_exact = float(brentq(min_drift, lo, hi, xtol=1e-6, rtol=1e-6))
    return (N_exact, N_asymp)


def submartingale_collapse_certificate(
    d_eff: int,
    L: int,
    N: int,
    alpha: float,
    beta_fp: float,
    delta_0: float = 0.05,
    delta_fail: float = 0.30,
    T: int = 50,
    grid_pts: int = 600,
) -> Dict[str, float]:
    """Compute exact uniform submartingale drift Delta_0, Optional-Stopping E[tau] bound, and Azuma tail."""
    ds = np.linspace(max(1e-5, 0.0), delta_fail, grid_pts)
    drifts = exact_jeffreys_next_error(ds, d_eff, L, N, alpha, beta_fp) - ds
    delta_min_drift = float(np.min(drifts))
    if delta_min_drift <= 0.0:
        return {
            "collapsed_drift": False,
            "delta_min_drift": delta_min_drift,
            "expected_tau_ub": float("inf"),
            "azuma_tail_ub": 1.0,
        }
    expected_tau_ub = max(1.0, (1.0 - delta_0) / delta_min_drift)
    excess = T * delta_min_drift - max(0.0, delta_fail - delta_0)
    if excess <= 0.0:
        azuma_tail_ub = 1.0
    else:
        azuma_tail_ub = float(min(1.0, math.exp((-2.0 * (excess ** 2)) / max(1, T))))
    return {
        "collapsed_drift": True,
        "delta_min_drift": delta_min_drift,
        "expected_tau_ub": float(expected_tau_ub),
        "azuma_tail_ub": azuma_tail_ub,
    }


def interference_wake_horizon(w: float, rho: float, gamma_0: float = 1.0) -> float:
    """Return the asymptotic (L -> inf, W_0) upper bound 0.5 + sqrt(2*W0/(rho*gamma_0) + 0.25) on Wake horizon.

    For finite L, use ``exact_finite_L_interference_wake_horizon``.
    """
    eff_gamma = rho * gamma_0
    return max_wake_horizon(w, eff_gamma)


def exact_finite_L_interference_wake_horizon(
    w: float, rho: float, gamma_0: float = 1.0, max_L: int = 10000
) -> int:
    """Return largest integer L >= 1 (up to max_L) with 0.5 * rho * gamma_0 * L * (L - 1) <= c_L(w)."""
    return exact_finite_L_wake_horizon(w, rho * gamma_0, max_L=max_L)


def grpo_zero_gradient_prob(p_acc: ArrayLike, G: int) -> ArrayLike:
    """Exact GRPO zero-gradient dead-zone probability p_acc^G + (1 - p_acc)^G."""
    if G < 2:
        raise ValueError(f"GRPO group size G must be >= 2; got {G}")
    p = np.asarray(p_acc, dtype=float)
    res = np.power(p, G) + np.power(1.0 - p, G)
    return float(res) if np.ndim(p_acc) == 0 else res
