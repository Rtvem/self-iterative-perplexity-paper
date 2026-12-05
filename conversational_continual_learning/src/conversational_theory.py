"""Exact information-theoretic and dynamical laws for continual self-distillation
from fallible human dialogue (Paper III).

All functions in this module are pure NumPy / SciPy / Python standard library
implementations (zero PyTorch dependency) covering:
1. Damped OPCD geometric-mixture targets and implicit Bayes-factor equivalence.
2. Fano, conversational turn upper, and Le Cam lower bounds.
3. Coupled human-AI linear error dynamics, stationary Pareto floor, and echo variance.
4. Ville's e-process MDL gate and Theorem 2(b) Hoeffding fixed-m bias sweep.
5. Clairvoyance Data Processing Inequality (exact binary KL inversion, Pinsker, Chernoff).
6. Factored-Gated Continual Self-Distillation (FG-CSD) two-stage updates.
7. Markov-burst continual SGD exact MSE amplification and Monte Carlo verification.
8. Fisher-Pareto continual updates and nullspace projection forgetting bounds.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Dict, Optional, Union

import numpy as np
from scipy import optimize


_PROB_EPS: float = 1e-15


def _validate_and_normalize_prob(
    dist: Any,
    name: str,
    eps: float = _PROB_EPS,
) -> np.ndarray:
    """Validate a 1D non-negative distribution and normalize with epsilon clipping."""
    arr = np.asarray(dist, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError(f"{name} must have strictly positive total mass.")
    arr = arr / total
    arr = np.clip(arr, eps, None)
    arr = arr / np.sum(arr)
    return arr


def _validate_and_normalize_rows(
    mat: Any,
    name: str,
    eps: float = _PROB_EPS,
) -> np.ndarray:
    """Validate a 2D row-stochastic matrix and normalize each row safely."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    row_sums = np.sum(arr, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"Every row of {name} must have strictly positive total mass.")
    arr = arr / row_sums
    arr = np.clip(arr, eps, None)
    arr = arr / np.sum(arr, axis=1, keepdims=True)
    return arr


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    """Compute KL(p || q) in nats for positive normalized probability vectors."""
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _entropy(p: np.ndarray) -> float:
    """Compute Shannon entropy H(p) in nats for a positive normalized vector."""
    return float(-np.sum(p * np.log(p)))


def damped_opcd_target(
    pi_t: Any,
    q_u: Any,
    eta: float,
) -> Dict[str, Any]:
    """Compute the exact damped OPCD geometric-mixture target and KL/PMI diagnostics.

    Minimizes ``(1 - eta) * KL(p || pi_t) + eta * KL(p || q_u)`` over the simplex
    and verifies equivalence with the implicit Bayes-factor (PMI) reweighting form.

    Args:
        pi_t: Prior/model distribution (1D non-negative array).
        q_u: User-induced / teacher distribution (1D non-negative array).
        eta: Damping / trust weight in ``[0, 1]``.

    Returns:
        Dictionary containing ``target``, ``kl_to_pi``, ``kl_to_q``,
        ``pmi_equiv_err``, ``entropy_shift``, and ``kl_obj_val``.
    """
    eta_f = float(eta)
    if not (math.isfinite(eta_f) and 0.0 <= eta_f <= 1.0):
        raise ValueError(f"eta must be in [0, 1], got {eta}.")

    pi = _validate_and_normalize_prob(pi_t, "pi_t")
    q = _validate_and_normalize_prob(q_u, "q_u")
    if pi.shape != q.shape:
        raise ValueError(f"pi_t and q_u must have identical shapes, got {pi.shape} vs {q.shape}.")

    unnorm = (pi ** (1.0 - eta_f)) * (q ** eta_f)
    target = unnorm / np.sum(unnorm)

    pmi = np.log(q / pi)
    unnorm_pmi = pi * np.exp(eta_f * pmi)
    target_pmi = unnorm_pmi / np.sum(unnorm_pmi)
    pmi_equiv_err = float(np.max(np.abs(target - target_pmi)))

    kl_to_pi = _kl_div(target, pi)
    kl_to_q = _kl_div(target, q)
    entropy_shift = _entropy(target) - _entropy(pi)
    kl_obj_val = float((1.0 - eta_f) * kl_to_pi + eta_f * kl_to_q)

    return {
        "target": target,
        "kl_to_pi": kl_to_pi,
        "kl_to_q": kl_to_q,
        "pmi_equiv_err": pmi_equiv_err,
        "entropy_shift": entropy_shift,
        "kl_obj_val": kl_obj_val,
    }


def fano_scalar_turn_lower_bound(num_concepts: int, delta: float) -> float:
    """Fano lower bound (in bits / turns normalized by log 2) for concept recovery.

    Args:
        num_concepts: Number of hypotheses/concepts ``M >= 2``.
        delta: Target error probability in ``(0, 0.5)``.

    Returns:
        Minimum required mutual information / bit count under Fano's inequality.
    """
    if isinstance(num_concepts, bool) or not isinstance(num_concepts, (int, np.integer)):
        raise ValueError(f"num_concepts must be an integer >= 2, got {num_concepts}.")
    m_int = int(num_concepts)
    if m_int < 2:
        raise ValueError(f"num_concepts must be >= 2, got {num_concepts}.")
    delta_f = float(delta)
    if not (math.isfinite(delta_f) and 0.0 < delta_f < 0.5):
        raise ValueError(f"delta must be in (0, 0.5), got {delta}.")

    h2 = -delta_f * math.log(delta_f) - (1.0 - delta_f) * math.log(1.0 - delta_f)
    return float(((1.0 - delta_f) * math.log(m_int) - h2) / math.log(2.0))


def conversational_turn_upper_bound(
    num_concepts: int,
    c_lang: float,
    delta: float,
) -> float:
    """Upper bound on conversational turns to identify one of ``num_concepts``.

    Args:
        num_concepts: Number of hypotheses ``M >= 2``.
        c_lang: Effective per-turn language channel capacity ``> 0`` (nats/turn).
        delta: Failure probability tolerance in ``(0, 1)``.

    Returns:
        Turn count upper bound ``log(M / delta) / c_lang``.
    """
    if isinstance(num_concepts, bool) or not isinstance(num_concepts, (int, np.integer)):
        raise ValueError(f"num_concepts must be an integer >= 2, got {num_concepts}.")
    m_int = int(num_concepts)
    if m_int < 2:
        raise ValueError(f"num_concepts must be >= 2, got {num_concepts}.")
    c_f = float(c_lang)
    if not (math.isfinite(c_f) and c_f > 0.0):
        raise ValueError(f"c_lang must be > 0, got {c_lang}.")
    delta_f = float(delta)
    if not (math.isfinite(delta_f) and 0.0 < delta_f < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}.")

    return float(math.log(m_int / delta_f) / c_f)


def scalar_le_cam_lower_bound(eps_h: float, tv_dist: float) -> float:
    """Le Cam two-point minimax error lower bound under human prior error ``eps_h``.

    Args:
        eps_h: Human misconception / flip probability in ``[0, 1]``.
        tv_dist: Total variation distance between induced distributions in ``[0, 1]``.

    Returns:
        ``min(eps_h, 1 - eps_h) * (1 - tv_dist)``.
    """
    eps_f = float(eps_h)
    tv_f = float(tv_dist)
    if not (math.isfinite(eps_f) and 0.0 <= eps_f <= 1.0):
        raise ValueError(f"eps_h must be in [0, 1], got {eps_h}.")
    if not (math.isfinite(tv_f) and 0.0 <= tv_f <= 1.0):
        raise ValueError(f"tv_dist must be in [0, 1], got {tv_dist}.")
    return float(min(eps_f, 1.0 - eps_f) * (1.0 - tv_f))


def coupled_human_ai_stationary(
    e0: Any,
    b_h: Any,
    eta: float,
    lam0: float,
    gamma_h: float,
    mu_h: float,
) -> Dict[str, Any]:
    """Compute stationary bias, Pareto frontier, and spectral stability of coupled
    human-AI conversational error dynamics.

    Args:
        e0: Initial AI anchor error vector in ``R^d``.
        b_h: Human persistent bias vector in ``R^d``.
        eta: AI assimilation rate toward human state.
        lam0: AI anchor pull toward ``e0``.
        gamma_h: Human assimilation rate toward AI state.
        mu_h: Human anchor pull toward ``b_h``.

    Returns:
        Dictionary with ``e_inf``, ``omega``, ``pareto_floor_sq``,
        ``optimal_omega``, ``spectral_radius``, and ``echo_variance_rate``.
    """
    e0_arr = np.asarray(e0, dtype=np.float64)
    b_h_arr = np.asarray(b_h, dtype=np.float64)
    if e0_arr.ndim != 1 or b_h_arr.ndim != 1 or e0_arr.shape != b_h_arr.shape or e0_arr.size == 0:
        raise ValueError(
            f"e0 and b_h must be non-empty 1D arrays of equal shape, got {e0_arr.shape} and {b_h_arr.shape}."
        )
    if not (np.all(np.isfinite(e0_arr)) and np.all(np.isfinite(b_h_arr))):
        raise ValueError("e0 and b_h must be finite.")

    eta_f = float(eta)
    lam0_f = float(lam0)
    gamma_f = float(gamma_h)
    mu_f = float(mu_h)
    for name, val in [("eta", eta_f), ("lam0", lam0_f), ("gamma_h", gamma_f), ("mu_h", mu_f)]:
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"{name} must be non-negative, got {val}.")
    if eta_f + lam0_f >= 1.0:
        raise ValueError(f"Must satisfy eta + lam0 < 1, got {eta_f + lam0_f}.")
    if gamma_f + mu_f >= 1.0:
        raise ValueError(f"Must satisfy gamma_h + mu_h < 1, got {gamma_f + mu_f}.")

    a_mat = np.array(
        [[1.0 - eta_f - lam0_f, eta_f], [gamma_f, 1.0 - gamma_f - mu_f]],
        dtype=np.float64,
    )
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(a_mat))))
    echo_variance_rate = float(
        (gamma_f**2 + eta_f**2) / max((gamma_f + eta_f) ** 2, 1e-18)
    )

    diff = e0_arr - b_h_arr
    denom = float(np.dot(diff, diff))
    if denom > 1e-18:
        optimal_omega = float(np.clip(np.dot(diff, e0_arr) / denom, 0.0, 1.0))
    else:
        optimal_omega = 0.0
    pareto_vec = (1.0 - optimal_omega) * e0_arr + optimal_omega * b_h_arr
    pareto_floor_sq = float(np.sum(pareto_vec**2))

    if lam0_f + mu_f > 0.0:
        w_denom = eta_f * mu_f + lam0_f * (gamma_f + mu_f)
        if w_denom > 0.0:
            omega: Optional[float] = float((eta_f * mu_f) / w_denom)
            e_inf: Optional[np.ndarray] = (1.0 - omega) * e0_arr + omega * b_h_arr
        elif lam0_f > 0.0 and eta_f == 0.0:
            omega = 0.0
            e_inf = e0_arr.copy()
        else:
            omega = None
            e_inf = None
    else:
        omega = None
        e_inf = None

    return {
        "e_inf": e_inf,
        "omega": omega,
        "pareto_floor_sq": pareto_floor_sq,
        "optimal_omega": optimal_omega,
        "spectral_radius": spectral_radius,
        "echo_variance_rate": echo_variance_rate,
    }


def simulate_coupled_human_ai(
    d: int,
    T: int,
    eta: float,
    lam0: float,
    gamma_h: float,
    mu_h: float,
    e0: Any,
    b_h: Any,
    sigma_ai: float,
    sigma_h: float,
    n_trials: int = 2000,
    seed: int = 42,
    h0: Optional[Any] = None,
) -> Dict[str, Any]:
    """Simulate vectorized Monte Carlo trajectories of coupled human-AI error dynamics.

    Args:
        d: Parameter dimension.
        T: Number of conversational rounds.
        eta: AI assimilation rate toward human state.
        lam0: AI anchor pull toward ``e0``.
        gamma_h: Human assimilation rate toward AI state.
        mu_h: Human anchor pull toward ``b_h``.
        e0: Initial AI anchor error vector of shape ``(d,)``.
        b_h: Human persistent bias vector of shape ``(d,)``.
        sigma_ai: Per-step isotropic AI noise standard deviation.
        sigma_h: Per-step isotropic human noise standard deviation.
        n_trials: Number of Monte Carlo trajectories.
        seed: Random seed for reproducibility.
        h0: Optional initial human error vector of shape ``(d,)`` (defaults to zeros).

    Returns:
        Dictionary with ``mean_err_norm_traj``, ``trace_cov_traj``,
        ``final_mean_err``, ``final_trace_cov``, ``empirical_slope_last_half``,
        and ``theoretical_e_inf``.
    """
    if d < 1 or T < 1 or n_trials < 1:
        raise ValueError("d, T, and n_trials must all be >= 1.")
    sigma_ai_f = float(sigma_ai)
    sigma_h_f = float(sigma_h)
    if sigma_ai_f < 0.0 or sigma_h_f < 0.0:
        raise ValueError("sigma_ai and sigma_h must be non-negative.")

    e0_arr = np.asarray(e0, dtype=np.float64)
    b_h_arr = np.asarray(b_h, dtype=np.float64)
    if e0_arr.shape != (d,) or b_h_arr.shape != (d,):
        raise ValueError(f"e0 and b_h must have shape ({d},), got {e0_arr.shape} and {b_h_arr.shape}.")

    stat = coupled_human_ai_stationary(e0_arr, b_h_arr, eta, lam0, gamma_h, mu_h)

    if h0 is None:
        dh = np.zeros((n_trials, d), dtype=np.float64)
    else:
        h0_arr = np.asarray(h0, dtype=np.float64)
        if h0_arr.shape != (d,):
            raise ValueError(f"h0 must have shape ({d},), got {h0_arr.shape}.")
        dh = np.broadcast_to(h0_arr, (n_trials, d)).copy()

    e = np.broadcast_to(e0_arr, (n_trials, d)).copy()
    rng = np.random.default_rng(seed)

    mean_err_norm_traj = np.empty(T + 1, dtype=np.float64)
    trace_cov_traj = np.empty(T + 1, dtype=np.float64)

    mean_err_norm_traj[0] = float(np.linalg.norm(np.mean(e, axis=0)))
    trace_cov_traj[0] = float(np.sum(np.var(e, axis=0)))

    c_ai_self = 1.0 - float(eta) - float(lam0)
    c_h_self = 1.0 - float(gamma_h) - float(mu_h)
    lam0_e0 = float(lam0) * e0_arr
    mu_b_h = float(mu_h) * b_h_arr
    eta_f = float(eta)
    gamma_f = float(gamma_h)

    for t in range(T):
        noise_ai = rng.normal(0.0, sigma_ai_f, size=(n_trials, d)) if sigma_ai_f > 0.0 else 0.0
        noise_h = rng.normal(0.0, sigma_h_f, size=(n_trials, d)) if sigma_h_f > 0.0 else 0.0

        e_next = c_ai_self * e + eta_f * dh + lam0_e0 + noise_ai
        dh_next = c_h_self * dh + gamma_f * e + mu_b_h + noise_h
        e = e_next
        dh = dh_next

        mean_err_norm_traj[t + 1] = float(np.linalg.norm(np.mean(e, axis=0)))
        trace_cov_traj[t + 1] = float(np.sum(np.var(e, axis=0)))

    y_tail = trace_cov_traj[T // 2 :]
    if y_tail.size >= 2:
        x_tail = np.arange(y_tail.size, dtype=np.float64)
        x_centered = x_tail - np.mean(x_tail)
        y_centered = y_tail - np.mean(y_tail)
        denom = float(np.dot(x_centered, x_centered))
        slope = float(np.dot(x_centered, y_centered) / denom) if denom > 0.0 else 0.0
    else:
        slope = 0.0

    return {
        "mean_err_norm_traj": mean_err_norm_traj,
        "trace_cov_traj": trace_cov_traj,
        "final_mean_err": float(mean_err_norm_traj[-1]),
        "final_trace_cov": float(trace_cov_traj[-1]),
        "empirical_slope_last_half": slope,
        "theoretical_e_inf": stat["e_inf"],
    }


def ville_eprocess_step(
    e_prev: float,
    ell: float,
    lam_e: float,
    m_bound: float,
) -> float:
    """Single Hoeffding supermartingale step for a bounded increment ``ell``.

    Args:
        e_prev: Previous e-value ``>= 0``.
        ell: Observed MDL / log-likelihood increment bounded by ``m_bound``.
        lam_e: Predictable betting parameter ``>= 0``.
        m_bound: Uniform magnitude bound ``> 0`` on ``|ell|``.

    Returns:
        Updated e-value ``e_prev * exp(lam_e * ell - 0.5 * lam_e**2 * m_bound**2)``.
    """
    e_f = float(e_prev)
    ell_f = float(ell)
    lam_f = float(lam_e)
    m_f = float(m_bound)

    if not (math.isfinite(m_f) and m_f > 0.0):
        raise ValueError(f"m_bound must be > 0, got {m_bound}.")
    if not (math.isfinite(lam_f) and lam_f >= 0.0):
        raise ValueError(f"lam_e must be >= 0, got {lam_e}.")
    if math.isnan(e_f) or e_f < 0.0:
        raise ValueError(f"e_prev must be >= 0, got {e_prev}.")
    if not math.isfinite(ell_f) or abs(ell_f) > m_f + 1e-12:
        raise ValueError(f"|ell| must be <= m_bound ({m_bound}), got {ell}.")

    if e_f == 0.0:
        return 0.0
    if math.isinf(e_f):
        return float("inf")

    exponent = lam_f * ell_f - 0.5 * (lam_f**2) * (m_f**2)
    if exponent > 709.0:
        return float("inf")
    res = e_f * math.exp(exponent)
    return float("inf") if math.isinf(res) else float(res)


class VilleMDLGate:
    """Anytime-valid sequential MDL gate based on Ville's inequality.

    Maintains a non-negative supermartingale ``E_t`` under the strictly
    history-conditional null ``H0`` (``E[ell_t | F_{t-1}] <= 0``) and triggers
    when ``E_t >= 1 / alpha_sys``. Conditional independence of probes is
    required; substituting marginal zero-mean or pooled variance under serial
    dependence violates Ville's inequality.
    """

    def __init__(
        self,
        alpha_sys: float = 0.01,
        m_bound: float = 2.0,
        lam_e: Optional[float] = 0.25,
    ) -> None:
        alpha_f = float(alpha_sys)
        m_f = float(m_bound)
        if not (math.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha_sys must be in (0, 1), got {alpha_sys}.")
        if alpha_f < sys.float_info.min:
            raise ValueError(
                f"alpha_sys must be >= sys.float_info.min ({sys.float_info.min}) to avoid threshold overflow, got {alpha_sys}."
            )
        if not (math.isfinite(m_f) and m_f > 0.0):
            raise ValueError(f"m_bound must be > 0, got {m_bound}.")
        if lam_e is not None:
            lam_f = float(lam_e)
            if not (math.isfinite(lam_f) and lam_f > 0.0):
                raise ValueError(f"lam_e must be None or > 0, got {lam_e}.")
            self.lam_e: Optional[float] = lam_f
        else:
            self.lam_e = None

        self.alpha_sys: float = alpha_f
        self.m_bound: float = m_f
        self.threshold: float = 1.0 / self.alpha_sys
        self.e_value: float = 1.0
        self.n_probes: int = 0
        self.triggered: bool = False
        self.sum_ell: float = 0.0
        self.history: list[float] = []

    def reset(self) -> None:
        """Reset sequential state to initial conditions."""
        self.e_value = 1.0
        self.n_probes = 0
        self.triggered = False
        self.sum_ell = 0.0
        self.history = []

    def update(self, ell: float) -> bool:
        """Observe one bounded probe increment ``ell`` and return trigger status."""
        ell_f = float(ell)
        if self.lam_e is None:
            lam_t = min(
                0.95 / self.m_bound,
                max(1e-3, self.sum_ell / max(1, self.n_probes)) / (self.m_bound**2),
            )
        else:
            lam_t = self.lam_e

        self.e_value = ville_eprocess_step(self.e_value, ell_f, lam_t, self.m_bound)
        self.n_probes += 1
        self.sum_ell += ell_f
        self.history.append(self.e_value)
        self.triggered = self.triggered or (self.e_value >= self.threshold)
        return self.triggered

    def expected_stopping_time_bound(self, delta_plus: float) -> float:
        """Wald-type upper bound on expected stopping time under mean drift ``delta_plus``."""
        dp_f = float(delta_plus)
        if not (math.isfinite(dp_f) and dp_f > 0.0):
            raise ValueError(f"delta_plus must be > 0, got {delta_plus}.")
        return float(
            (2.0 * (self.m_bound**2) * (-math.log(self.alpha_sys)) + 2.0 * self.m_bound * dp_f)
            / (dp_f**2)
        )


def simulate_ville_gate_mc(
    n_trials: int = 2000,
    max_probes: int = 200,
    m_bound: float = 2.0,
    alpha_sys: float = 0.01,
    delta_plus: float = 0.5,
    delta_minus: float = 0.2,
    eps_h: float = 0.30,
    b_h_norm: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Monte Carlo verification of Ville MDL gate Type-I error, power, stopping time,
    and Theorem 2(b) Hoeffding fixed-``m`` probe sweep.

    Returns:
        Dictionary with ``empirical_type1``, ``empirical_power``, ``mean_stop_h1``,
        ``wald_upper_bound``, ``stop_times_h1``, ``m_values``, ``beta_gate``,
        ``alpha_gate``, ``effective_bias_ratio``, ``m_grid_pareto_bias_norm``,
        ``threshold``, and ``lam_e``.
    """
    if n_trials < 1 or max_probes < 1:
        raise ValueError("n_trials and max_probes must be >= 1.")
    m_f = float(m_bound)
    alpha_f = float(alpha_sys)
    dp_f = float(delta_plus)
    dm_f = float(delta_minus)
    eps_f = float(eps_h)
    bh_f = float(b_h_norm)
    if m_f <= 0.0 or not (0.0 < alpha_f < 1.0):
        raise ValueError("Require m_bound > 0 and 0 < alpha_sys < 1.")
    if not (0.0 < dp_f <= m_f) or not (0.0 <= dm_f <= m_f):
        raise ValueError("Require 0 < delta_plus <= m_bound and 0 <= delta_minus <= m_bound.")
    if not (0.0 <= eps_f <= 1.0) or bh_f < 0.0:
        raise ValueError("Require 0 <= eps_h <= 1 and b_h_norm >= 0.")

    rng = np.random.default_rng(seed)
    p_plus_h0 = (m_f - dm_f) / (2.0 * m_f)
    p_plus_h1 = (m_f + dp_f) / (2.0 * m_f)

    ell_h0 = np.where(rng.random((n_trials, max_probes)) < p_plus_h0, m_f, -m_f)
    ell_h1 = np.where(rng.random((n_trials, max_probes)) < p_plus_h1, m_f, -m_f)

    lam_e = dp_f / (m_f**2)
    drift_penalty = 0.5 * (lam_e**2) * (m_f**2)
    log_e_h0 = np.cumsum(lam_e * ell_h0 - drift_penalty, axis=1)
    log_e_h1 = np.cumsum(lam_e * ell_h1 - drift_penalty, axis=1)

    log_thresh = math.log(1.0 / alpha_f)
    hit_h0 = np.any(log_e_h0 >= log_thresh, axis=1)
    hit_h1_mat = log_e_h1 >= log_thresh
    hit_h1 = np.any(hit_h1_mat, axis=1)

    first_idx = np.argmax(hit_h1_mat, axis=1) + 1
    stop_times_h1 = np.where(hit_h1, first_idx, max_probes)

    wald_upper_bound = VilleMDLGate(
        alpha_sys=alpha_f,
        m_bound=m_f,
        lam_e=lam_e,
    ).expected_stopping_time_bound(dp_f)

    m_values = np.array([1, 5, 10, 20, 40, 80, 120], dtype=np.int64)
    _ = 0.5 * (dp_f + dm_f)  # gap delta
    tau_thresh = 0.5 * (dp_f - dm_f)
    beta_gate = np.exp(-m_values * ((tau_thresh + dm_f) ** 2) / (2.0 * (m_f**2)))
    alpha_gate = 1.0 - np.exp(-m_values * ((dp_f - tau_thresh) ** 2) / (2.0 * (m_f**2)))
    effective_bias_ratio = (eps_f * beta_gate) / np.maximum(
        (1.0 - eps_f) * alpha_gate + eps_f * beta_gate,
        1e-18,
    )
    m_grid_pareto_bias_norm = bh_f * effective_bias_ratio

    return {
        "empirical_type1": float(np.mean(hit_h0)),
        "empirical_power": float(np.mean(hit_h1)),
        "mean_stop_h1": float(np.mean(stop_times_h1)),
        "wald_upper_bound": float(wald_upper_bound),
        "stop_times_h1": stop_times_h1,
        "m_values": m_values,
        "beta_gate": beta_gate,
        "alpha_gate": alpha_gate,
        "effective_bias_ratio": effective_bias_ratio,
        "m_grid_pareto_bias_norm": m_grid_pareto_bias_norm,
        "threshold": float(1.0 / alpha_f),
        "lam_e": float(lam_e),
    }


def _d_kl_bin(p: float, q: float) -> float:
    """Binary KL divergence ``d_KL(p || q)`` in nats for ``p in [0, 1], q in (0, 1)``."""
    if p <= 0.0:
        return math.log(1.0 / (1.0 - q))
    if p >= 1.0:
        return math.log(1.0 / q)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def clairvoyance_dpi_bounds(eps_cl: float, delta_opt: float) -> Dict[str, float]:
    """Compute exact binary KL inversion, Pinsker, and Chernoff upper bounds under DPI.

    Args:
        eps_cl: Baseline clairvoyance / oracle failure probability in ``(0, 0.5)``.
        delta_opt: KL divergence budget ``D_KL(P_student || P_teacher) >= 0``.

    Returns:
        Dictionary with ``p_max_exact``, ``ub_pinsker``, ``ub_chernoff``, and
        ``dpi_kl_at_pmax``.
    """
    eps_f = float(eps_cl)
    delta_f = float(delta_opt)
    if not (math.isfinite(eps_f) and 0.0 < eps_f < 0.5):
        raise ValueError(f"eps_cl must be in (0, 0.5), got {eps_cl}.")
    if not (math.isfinite(delta_f) and delta_f >= 0.0):
        raise ValueError(f"delta_opt must be >= 0, got {delta_opt}.")

    hi = 1.0 - 1e-12
    if delta_f == 0.0:
        p_max_exact = eps_f
    elif _d_kl_bin(hi, eps_f) <= delta_f:
        p_max_exact = 1.0
    else:
        p_max_exact = float(
            optimize.brentq(lambda p: _d_kl_bin(p, eps_f) - delta_f, eps_f, hi)
        )

    ub_pinsker = min(1.0, eps_f + math.sqrt(delta_f / 2.0))
    ub_chernoff = min(1.0, (delta_f + math.log(2.0)) / math.log(1.0 / eps_f))
    dpi_kl_at_pmax = _d_kl_bin(p_max_exact, eps_f)

    return {
        "p_max_exact": float(p_max_exact),
        "ub_pinsker": float(ub_pinsker),
        "ub_chernoff": float(ub_chernoff),
        "dpi_kl_at_pmax": float(dpi_kl_at_pmax),
    }


def fg_csd_two_stage_update(
    pi_r0: Any,
    q_ru: Any,
    pi_a_given_r0: Any,
    q_au_given_r: Any,
    gate_r: float = 0.0,
    gate_a: float = 1.0,
    p_ver: float = 0.90,
    p_short: float = 0.25,
    ood_idx: int = 1,
) -> Dict[str, Any]:
    """Factored-Gated Continual Self-Distillation (FG-CSD) two-stage ``(R, A|R)`` update.

    Compares naive unfactored distillation against factored-gated distillation that
    decouples deliberation-mode routing ``R`` (with gate ``gate_r``) from conditional
    answer knowledge ``A | R`` (with gate ``gate_a``).

    Returns:
        Dictionary with ``naive_dist``, ``fg_dist``, ``naive_r``, ``fg_r``,
        ``ood_acc_base``, ``ood_acc_naive``, ``ood_acc_fg``,
        ``kl_delib_naive``, and ``kl_delib_fg``.
    """
    gr = float(gate_r)
    ga = float(gate_a)
    pv = float(p_ver)
    ps = float(p_short)
    for name, val in [("gate_r", gr), ("gate_a", ga), ("p_ver", pv), ("p_short", ps)]:
        if not (math.isfinite(val) and 0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}.")

    pi_r = _validate_and_normalize_prob(pi_r0, "pi_r0")
    q_r = _validate_and_normalize_prob(q_ru, "q_ru")
    if pi_r.shape != q_r.shape or pi_r.size < 2:
        raise ValueError("pi_r0 and q_ru must share shape (K,) with K >= 2.")

    pi_a = _validate_and_normalize_rows(pi_a_given_r0, "pi_a_given_r0")
    q_a = _validate_and_normalize_rows(q_au_given_r, "q_au_given_r")
    if pi_a.shape != q_a.shape or pi_a.shape[0] != pi_r.size:
        raise ValueError("pi_a_given_r0 and q_au_given_r must have shape (K, A) matching pi_r0.")
    if not (0 <= ood_idx < pi_r.size):
        raise ValueError(f"ood_idx must be in [0, {pi_r.size - 1}], got {ood_idx}.")

    naive_r = q_r.copy()
    fg_r_unnorm = (pi_r ** (1.0 - gr)) * (q_r**gr)
    fg_r = fg_r_unnorm / np.sum(fg_r_unnorm)

    naive_a = q_a.copy()
    fg_a_unnorm = (pi_a ** (1.0 - ga)) * (q_a**ga)
    fg_a = fg_a_unnorm / np.sum(fg_a_unnorm, axis=1, keepdims=True)

    naive_dist = naive_r[:, None] * naive_a
    fg_dist = fg_r[:, None] * fg_a

    def _ood_acc(dist_r: np.ndarray, dist_a: np.ndarray) -> float:
        weights = np.full(dist_r.shape[0], ps, dtype=np.float64)
        weights[ood_idx] = pv
        return float(np.sum(dist_r * weights * dist_a[:, 0]))

    return {
        "naive_dist": naive_dist,
        "fg_dist": fg_dist,
        "naive_r": naive_r,
        "fg_r": fg_r,
        "ood_acc_base": _ood_acc(pi_r, pi_a),
        "ood_acc_naive": _ood_acc(naive_r, naive_a),
        "ood_acc_fg": _ood_acc(fg_r, fg_a),
        "kl_delib_naive": _kl_div(naive_r, pi_r),
        "kl_delib_fg": _kl_div(fg_r, pi_r),
    }


def markov_burst_exact_mse(
    eigvals_h: Any,
    sigma_g_diag: Any,
    sigma_zeta_diag: Any,
    eta: float,
    rho: float,
) -> Dict[str, Any]:
    """Exact steady-state MSE decomposition for Markov-burst continual SGD (Theorem 4).

    Args:
        eigvals_h: Diagonal curvature eigenvalues of shape ``(d,)``.
        sigma_g_diag: Variance of gradient offsets across Markov states, shape ``(d,)``.
        sigma_zeta_diag: Per-mode i.i.d. stochastic noise variance, shape ``(d,)``.
        eta: Learning rate ``> 0``.
        rho: Markov persistence parameter in ``[0, 1)``.

    Returns:
        Dictionary with ``mu``, ``amplification``, ``noise_mse``, ``burst_mse``,
        ``mode_mse``, ``total_mse``, and ``iid_total_mse``.
    """
    h_arr = np.asarray(eigvals_h, dtype=np.float64)
    sg_arr = np.asarray(sigma_g_diag, dtype=np.float64)
    sz_arr = np.asarray(sigma_zeta_diag, dtype=np.float64)
    if h_arr.ndim != 1 or h_arr.size == 0 or sg_arr.shape != h_arr.shape or sz_arr.shape != h_arr.shape:
        raise ValueError("eigvals_h, sigma_g_diag, sigma_zeta_diag must be non-empty 1D arrays of equal shape.")
    if np.any(sg_arr < 0.0) or np.any(sz_arr < 0.0):
        raise ValueError("Variances sigma_g_diag and sigma_zeta_diag must be non-negative.")

    eta_f = float(eta)
    rho_f = float(rho)
    if not (math.isfinite(eta_f) and eta_f > 0.0):
        raise ValueError(f"eta must be > 0, got {eta}.")
    if not (math.isfinite(rho_f) and 0.0 <= rho_f < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}.")

    mu = 1.0 - eta_f * h_arr
    if not np.all((mu > 0.0) & (mu < 1.0)):
        raise ValueError("All contraction factors mu = 1 - eta * eigvals_h must lie strictly in (0, 1).")

    amplification = (1.0 + mu * rho_f) / (1.0 - mu * rho_f)
    denom = 1.0 - mu**2
    noise_mse = (eta_f**2) * sz_arr / denom
    base_burst_mse = (eta_f**2) * sg_arr / denom
    burst_mse = base_burst_mse * amplification
    mode_mse = noise_mse + burst_mse
    iid_total_mse = float(np.sum(noise_mse + base_burst_mse))

    return {
        "mu": mu,
        "amplification": amplification,
        "noise_mse": noise_mse,
        "burst_mse": burst_mse,
        "mode_mse": mode_mse,
        "total_mse": float(np.sum(mode_mse)),
        "iid_total_mse": iid_total_mse,
    }


def simulate_markov_burst_sgd(
    eigvals_h: Any,
    targets: Any,
    eta: float,
    rho: float,
    sigma_zeta: Union[float, np.ndarray],
    T: int = 60000,
    burn_in: int = 5000,
    seed: int = 42,
    heterogeneous_h: Optional[Any] = None,
) -> Dict[str, Any]:
    """Simulate symmetric K-state Markov-burst SGD and compare against Theorem 4 MSE.

    Args:
        eigvals_h: Mean curvature eigenvalues of shape ``(d,)``.
        targets: Per-state target vectors of shape ``(K, d)``.
        eta: Learning rate ``> 0``.
        rho: Markov persistence parameter in ``[0, 1)``.
        sigma_zeta: Per-step isotropic (scalar) or diagonal (``(d,)``) noise std.
        T: Total SGD steps.
        burn_in: Burn-in steps discarded before averaging MSE.
        seed: Random seed.
        heterogeneous_h: Optional state-dependent curvatures of shape ``(K, d)``.

    Returns:
        Dictionary with ``exact_total_mse``, ``exact_mode_mse``,
        ``empirical_mode_mse``, ``empirical_total_mse``, ``rel_error``,
        ``amplification``, and ``iid_total_mse``.
    """
    h_arr = np.asarray(eigvals_h, dtype=np.float64)
    tgt_arr = np.asarray(targets, dtype=np.float64)
    if h_arr.ndim != 1 or h_arr.size == 0:
        raise ValueError("eigvals_h must be a non-empty 1D array.")
    d = h_arr.size
    if tgt_arr.ndim != 2 or tgt_arr.shape[0] < 2 or tgt_arr.shape[1] != d:
        raise ValueError(f"targets must have shape (K, {d}) with K >= 2, got {tgt_arr.shape}.")
    k_states = tgt_arr.shape[0]
    if T <= burn_in or burn_in < 0:
        raise ValueError("Require T > burn_in >= 0.")

    sz_arr = np.asarray(sigma_zeta, dtype=np.float64)
    if sz_arr.ndim == 0:
        sz_vec = np.full(d, float(sz_arr), dtype=np.float64)
    elif sz_arr.shape == (d,):
        sz_vec = sz_arr.copy()
    else:
        raise ValueError(f"sigma_zeta must be scalar or shape ({d},), got {sz_arr.shape}.")
    if np.any(sz_vec < 0.0):
        raise ValueError("sigma_zeta must be non-negative.")

    eta_f = float(eta)
    rho_f = float(rho)
    if heterogeneous_h is None:
        h_states = None
        g_table = h_arr[None, :] * (tgt_arr - np.mean(tgt_arr, axis=0, keepdims=True))
    else:
        h_states = np.asarray(heterogeneous_h, dtype=np.float64)
        if h_states.shape != (k_states, d):
            raise ValueError(
                f"heterogeneous_h must have shape ({k_states}, {d}), got {h_states.shape}."
            )
        raw_g = h_states * (tgt_arr - np.mean(tgt_arr, axis=0, keepdims=True))
        g_table = raw_g - np.mean(raw_g, axis=0, keepdims=True)

    sigma_g_diag = np.var(g_table, axis=0)
    sigma_zeta_diag = sz_vec**2
    exact = markov_burst_exact_mse(h_arr, sigma_g_diag, sigma_zeta_diag, eta_f, rho_f)

    rng = np.random.default_rng(seed)
    theta = np.zeros(d, dtype=np.float64)
    sq_sum = np.zeros(d, dtype=np.float64)

    k = int(rng.integers(0, k_states))
    switch_draws = rng.random(T)
    next_draws = rng.integers(0, k_states, size=T)
    noise_all = rng.normal(0.0, 1.0, size=(T, d)) * sz_vec[None, :]

    if h_states is None:
        mu = 1.0 - eta_f * h_arr
        for t in range(T):
            if switch_draws[t] >= rho_f:
                k = int(next_draws[t])
            theta = mu * theta + eta_f * g_table[k] + eta_f * noise_all[t]
            if t >= burn_in:
                sq_sum += theta**2
    else:
        mu_states = 1.0 - eta_f * h_states
        for t in range(T):
            if switch_draws[t] >= rho_f:
                k = int(next_draws[t])
            theta = mu_states[k] * theta + eta_f * g_table[k] + eta_f * noise_all[t]
            if t >= burn_in:
                sq_sum += theta**2

    empirical_mode_mse = sq_sum / float(T - burn_in)
    empirical_total_mse = float(np.sum(empirical_mode_mse))
    exact_total_mse = float(exact["total_mse"])
    rel_error = float(abs(empirical_total_mse - exact_total_mse) / max(exact_total_mse, 1e-18))

    return {
        "exact_total_mse": exact_total_mse,
        "exact_mode_mse": exact["mode_mse"],
        "empirical_mode_mse": empirical_mode_mse,
        "empirical_total_mse": empirical_total_mse,
        "rel_error": rel_error,
        "amplification": exact["amplification"],
        "iid_total_mse": exact["iid_total_mse"],
    }


def _fisher_quad(f_old: np.ndarray, v: np.ndarray) -> float:
    """Evaluate quadratic form ``v^T F v`` for 1D diagonal or 2D matrix ``f_old``."""
    if f_old.ndim == 1:
        return float(np.sum(f_old * (v**2)))
    return float(v @ (f_old @ v))


def fisher_pareto_update(
    f_old: Any,
    g_new: Any,
    lam: float,
    budget_forgetting: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Fisher-preconditioned Pareto-optimal continual update (Theorem 4(b)).

    Args:
        f_old: Old-task Fisher information as 1D diagonal ``(d,)`` or 2D PSD ``(d, d)``.
        g_new: New-task ascent direction / gradient of shape ``(d,)``.
        lam: Tikhonov / KL damping parameter ``>= 0``.
        budget_forgetting: Optional exact forgetting budget ``0.5 * delta^T F delta``.

    Returns:
        Dictionary with ``delta``, ``new_gain``, ``old_forgetting``, and
        ``sgd_gain_at_same_forgetting``.
    """
    f_arr = np.asarray(f_old, dtype=np.float64)
    g_arr = np.asarray(g_new, dtype=np.float64)
    if g_arr.ndim != 1 or g_arr.size == 0:
        raise ValueError("g_new must be a non-empty 1D array.")
    d = g_arr.size

    lam_f = float(lam)
    if not (math.isfinite(lam_f) and lam_f >= 0.0):
        raise ValueError(f"lam must be >= 0, got {lam}.")
    if budget_forgetting is not None and (
        not math.isfinite(float(budget_forgetting)) or float(budget_forgetting) < 0.0
    ):
        raise ValueError(f"budget_forgetting must be >= 0, got {budget_forgetting}.")

    if f_arr.ndim == 1:
        if f_arr.shape != (d,) or np.any(f_arr < 0.0):
            raise ValueError("1D f_old must be non-negative with shape matching g_new.")
        denom = f_arr + lam_f
        if np.any(denom <= 0.0):
            raise ValueError("f_old + lam must be strictly positive when f_old is 1D.")
        raw_delta = g_arr / denom
        f_sym = f_arr
    elif f_arr.ndim == 2:
        if f_arr.shape != (d, d):
            raise ValueError(f"2D f_old must have shape ({d}, {d}), got {f_arr.shape}.")
        f_sym = 0.5 * (f_arr + f_arr.T)
        eigvals = np.linalg.eigvalsh(f_sym)
        min_eig = float(np.min(eigvals))
        if min_eig < -1e-10:
            raise ValueError("2D f_old must be positive semidefinite.")
        max_eig = float(np.max(eigvals))
        if min_eig + lam_f <= 1e-12 * max(1.0, max_eig):
            raise ValueError("f_old + lam * I must be strictly positive definite when f_old is 2D.")
        try:
            raw_delta = np.linalg.solve(f_sym + lam_f * np.eye(d, dtype=np.float64), g_arr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("f_old + lam * I is singular and cannot be inverted.") from exc
    else:
        raise ValueError(f"f_old must be 1D or 2D, got ndim={f_arr.ndim}.")

    raw_f = _fisher_quad(f_sym, raw_delta)
    if budget_forgetting is not None and raw_f > 1e-18:
        scale = math.sqrt(2.0 * float(budget_forgetting) / raw_f)
        delta = raw_delta * scale
    else:
        delta = raw_delta

    old_forgetting = 0.5 * _fisher_quad(f_sym, delta)
    g_f = _fisher_quad(f_sym, g_arr)
    if g_f > 1e-18 and old_forgetting > 0.0:
        delta_sgd = g_arr * math.sqrt((2.0 * old_forgetting) / g_f)
    else:
        delta_sgd = np.zeros(d, dtype=np.float64)

    return {
        "delta": delta,
        "new_gain": float(np.dot(g_arr, delta)),
        "old_forgetting": float(old_forgetting),
        "sgd_gain_at_same_forgetting": float(np.dot(g_arr, delta_sgd)),
    }


def fisher_nullspace_project(
    f_old: Any,
    g_new: Any,
    rank_r: int,
) -> Dict[str, Any]:
    """Project ``g_new`` onto the complement of the top-``rank_r`` Fisher subspace.

    Guarantees forgetting bound ``0.5 * proj^T F proj <= 0.5 * eig_{r+1}(F) * ||proj||^2``.

    Args:
        f_old: Old-task Fisher matrix ``(d, d)`` or diagonal ``(d,)``.
        g_new: Update vector ``(d,)``.
        rank_r: Number of top Fisher directions to project out (``0 <= rank_r <= d``).

    Returns:
        Dictionary with ``projected_update``, ``eigval_r_plus_1``,
        ``forgetting``, and ``upper_bound``.
    """
    f_arr = np.asarray(f_old, dtype=np.float64)
    g_arr = np.asarray(g_new, dtype=np.float64)
    if g_arr.ndim != 1 or g_arr.size == 0:
        raise ValueError("g_new must be a non-empty 1D array.")
    d = g_arr.size
    if isinstance(rank_r, bool) or not isinstance(rank_r, (int, np.integer)):
        raise ValueError(f"rank_r must be an integer, got {rank_r}.")
    r_int = int(rank_r)
    if not (0 <= r_int <= d):
        raise ValueError(f"rank_r must be in [0, {d}], got {rank_r}.")

    if f_arr.ndim == 1:
        if f_arr.shape != (d,) or np.any(f_arr < 0.0):
            raise ValueError("1D f_old must be non-negative with shape matching g_new.")
        order = np.argsort(f_arr)[::-1]
        eigvals_desc = f_arr[order]
        proj = g_arr.copy()
        if r_int > 0:
            proj[order[:r_int]] = 0.0
        eig_r1 = float(eigvals_desc[r_int]) if r_int < d else 0.0
        forgetting = 0.5 * _fisher_quad(f_arr, proj)
    elif f_arr.ndim == 2:
        if f_arr.shape != (d, d):
            raise ValueError(f"2D f_old must have shape ({d}, {d}), got {f_arr.shape}.")
        f_sym = 0.5 * (f_arr + f_arr.T)
        eigvals, eigvecs = np.linalg.eigh(f_sym)
        if float(np.min(eigvals)) < -1e-10:
            raise ValueError("2D f_old must be positive semidefinite.")
        eigvals_desc = eigvals[::-1]
        eigvecs_desc = eigvecs[:, ::-1]
        if r_int > 0:
            v_r = eigvecs_desc[:, :r_int]
            proj = g_arr - v_r @ (v_r.T @ g_arr)
        else:
            proj = g_arr.copy()
        eig_r1 = float(max(0.0, eigvals_desc[r_int])) if r_int < d else 0.0
        forgetting = 0.5 * _fisher_quad(f_sym, proj)
    else:
        raise ValueError(f"f_old must be 1D or 2D, got ndim={f_arr.ndim}.")

    upper_bound = 0.5 * eig_r1 * float(np.dot(proj, proj))

    return {
        "projected_update": proj,
        "eigval_r_plus_1": eig_r1,
        "forgetting": float(forgetting),
        "upper_bound": float(upper_bound),
    }
