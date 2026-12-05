"""Exact information-theoretic and compute-scaling laws for compute-optimal
self-iteration (Paper IV: Breaking the Self-Iterative Compute-Coverage Singularity).

Pure NumPy / SciPy / Python standard library implementations (zero PyTorch
dependency) covering:
1. Theorem 1: Support extinction thresholds (EI vs. GRPO), pass@K inversion,
   mixture-anchor KL bound, and Monte Carlo logit-particle trajectories.
2. Theorem 2: Stop-on-Signal expected rollouts, stopped-RLOO optional-stopping
   distortion, unbiased contrastive pair variance, Bang-per-FLOP index, and
   the exact cumulative compute potential Phi(p).
3. Theorem 3: Compositional verifiable bridge optimal chunking (sound and noisy),
   end-to-end validity decay, and the polynomial-scaling noise threshold.
4. Theorem 4: Two-phase lifecycle compute optimality, critical query threshold,
   closed-form target accuracy p*(Q), and small-iterative vs. large-static
   break-even query threshold.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, special


def _validate_int(value: Any, name: str, min_value: Optional[int] = None) -> int:
    """Validate that value is a non-boolean integer satisfying min_value."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    return ival


def _validate_float(
    value: Any,
    name: str,
    min_value: Optional[float] = None,
    min_inclusive: bool = True,
    max_value: Optional[float] = None,
    max_inclusive: bool = True,
) -> float:
    """Validate that value is a finite real scalar within optional bounds."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}.") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval}.")
    if min_value is not None:
        if min_inclusive and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fval}.")
        if not min_inclusive and fval <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {fval}.")
    if max_value is not None:
        if max_inclusive and fval > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fval}.")
        if not max_inclusive and fval >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {fval}.")
    return fval


def _validate_prob_input(
    p: Any,
    name: str = "p",
    allow_zero: bool = True,
    allow_one: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Validate scalar or ndarray probabilities in [0,1] or (0,1)."""
    if isinstance(p, (bool, np.bool_)):
        raise ValueError(f"{name} must not be boolean.")
    is_scalar = np.ndim(p) == 0
    arr_raw = np.asarray(p)
    if arr_raw.dtype == np.bool_:
        raise ValueError(f"{name} must not have boolean dtype.")
    try:
        arr = np.asarray(arr_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not is_scalar and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if allow_zero:
        if np.any(arr < 0.0):
            raise ValueError(f"{name} must be >= 0.")
    else:
        if np.any(arr <= 0.0):
            raise ValueError(f"{name} must be strictly > 0.")
    if allow_one:
        if np.any(arr > 1.0):
            raise ValueError(f"{name} must be <= 1.")
    else:
        if np.any(arr >= 1.0):
            raise ValueError(f"{name} must be strictly < 1.")
    return arr, is_scalar


def _format_scalar_or_array(arr: np.ndarray, is_scalar: bool) -> Union[float, np.ndarray]:
    """Return a Python float if input was scalar, otherwise float64 ndarray."""
    if is_scalar:
        return float(arr.item())
    return np.asarray(arr, dtype=np.float64)


# ---------------------------------------------------------------------------
# Theorem 1: Support Extinction, pass@K Inversion, and Mixture Anchor
# ---------------------------------------------------------------------------


def extinction_threshold_ei(G: int, gamma_over_eta: float) -> float:
    """Compute exact Expert-Iteration support extinction threshold p_ext.

    Solves eta * (1 - (1 - p)^G) - gamma * (1 - p)^G = 0:
        p_ext = 1 - (1 / (1 + gamma_over_eta))^(1 / G).
    """
    g_int = _validate_int(G, "G", min_value=1)
    r = _validate_float(gamma_over_eta, "gamma_over_eta", min_value=0.0, min_inclusive=False)
    return float(1.0 - (1.0 / (1.0 + r)) ** (1.0 / float(g_int)))


def extinction_threshold_grpo(
    G: int,
    gamma_over_eta: float,
    dead_one_factor: float = 1.0,
) -> Tuple[float, float]:
    """Compute exact GRPO lower extinction threshold and upper equilibrium.

    Solves:
        eta * (1 - (1 - p)^G - p^G) - gamma * ((1 - p)^G + d1 * p^G) = 0,
    equivalently:
        (1 + r) * (1 - p)^G + (1 + d1 * r) * p^G = 1,
    where r = gamma_over_eta and d1 = dead_one_factor.
    """
    g_int = _validate_int(G, "G", min_value=2)
    r = _validate_float(gamma_over_eta, "gamma_over_eta", min_value=0.0, min_inclusive=False)
    d1 = _validate_float(dead_one_factor, "dead_one_factor", min_value=0.0, min_inclusive=True)

    a = 1.0 + r
    b = 1.0 + d1 * r

    def lhs_minus_one(p: float) -> float:
        return a * ((1.0 - p) ** g_int) + b * (p ** g_int) - 1.0

    # Unique interior minimum of strictly convex LHS(p) = a*(1-p)^G + b*p^G.
    ratio_pow = (b / a) ** (1.0 / float(g_int - 1))
    p_min = 1.0 / (1.0 + ratio_pow)

    if lhs_minus_one(p_min) >= 0.0:
        raise ValueError(
            "GRPO drift is everywhere non-positive for the given "
            f"(G={g_int}, gamma_over_eta={r}, dead_one_factor={d1}); "
            "no positive-drift survival interval exists."
        )

    p_ext_low = float(optimize.brentq(lhs_minus_one, 0.0, p_min, xtol=1e-14, rtol=1e-14))
    if d1 == 0.0:
        p_eq_high = 1.0
    else:
        p_eq_high = float(optimize.brentq(lhs_minus_one, p_min, 1.0, xtol=1e-14, rtol=1e-14))
    return p_ext_low, p_eq_high


def pass_at_k(
    p: Union[float, np.ndarray],
    k: Union[int, Sequence[int], np.ndarray],
) -> Union[float, np.ndarray]:
    """Evaluate exact pass@K = 1 - (1 - p)^K for scalar or array p in [0,1] and k >= 1."""
    p_arr, p_scalar = _validate_prob_input(p, "p", allow_zero=True, allow_one=True)

    if isinstance(k, (bool, np.bool_)):
        raise ValueError("k must not be boolean.")
    k_scalar = np.ndim(k) == 0
    k_raw = np.asarray(k)
    if k_raw.dtype == np.bool_:
        raise ValueError("k must not have boolean dtype.")
    try:
        k_arr = np.asarray(k_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("k must be numeric integer(s) >= 1.") from exc
    if not k_scalar and k_arr.size == 0:
        raise ValueError("k must not be empty.")
    if not np.all(np.isfinite(k_arr)):
        raise ValueError("k must contain finite integers >= 1.")
    if np.any(k_arr < 1.0) or not np.all(np.floor(k_arr) == k_arr):
        raise ValueError("k must contain integers >= 1.")

    res = 1.0 - np.power(1.0 - p_arr, k_arr)
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), p_scalar and k_scalar)


def mixture_anchor_kl_bound(eps_anchor: float) -> float:
    """Compute worst-case KL(pi_0 || pi_mix) upper bound ln(1 / eps_anchor)."""
    eps = _validate_float(
        eps_anchor, "eps_anchor", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=True
    )
    return float(math.log(1.0 / eps))


def pass_at_k_inversion_curve(
    p_lo: float,
    p_hi: float,
    q_hard: float,
    k_values: Sequence[int],
    eps_anchor: float = 0.0,
) -> Dict[str, Any]:
    """Compute two-point pass@K inversion curve and exact crossover K_inv.

    Two-point task population: fraction q_hard at p_lo, fraction (1 - q_hard) at p_hi.
    - Base: q_hard * pass@K(p_lo) + (1 - q_hard) * pass@K(p_hi)
    - Unanchored post-RL (p_lo -> 0, p_hi -> 1): constant (1 - q_hard)
    - Anchored post-RL: hard -> eps_anchor * p_lo, easy -> (1 - eps_anchor) + eps_anchor * p_hi
    """
    p_l = _validate_float(p_lo, "p_lo", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    p_h = _validate_float(p_hi, "p_hi", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    if not (p_l < p_h):
        raise ValueError(f"Expected 0 < p_lo < p_hi < 1, got p_lo={p_l}, p_hi={p_h}.")
    q_h = _validate_float(q_hard, "q_hard", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    eps = _validate_float(
        eps_anchor, "eps_anchor", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False
    )

    k_raw = np.asarray(k_values)
    if k_raw.ndim != 1 or k_raw.size == 0 or k_raw.dtype == np.bool_:
        raise ValueError("k_values must be a non-empty 1D sequence of integers >= 1.")
    try:
        k_float = np.asarray(k_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("k_values must contain integers >= 1.") from exc
    if not np.all(np.isfinite(k_float)) or np.any(k_float < 1.0) or not np.all(np.floor(k_float) == k_float):
        raise ValueError("k_values must contain finite integers >= 1.")
    k_arr = k_float.astype(np.int64)

    base_pass = q_h * np.asarray(pass_at_k(p_l, k_arr), dtype=np.float64) + (1.0 - q_h) * np.asarray(
        pass_at_k(p_h, k_arr), dtype=np.float64
    )
    post_rl_pass = np.full(k_arr.shape, 1.0 - q_h, dtype=np.float64)
    delta_pass = post_rl_pass - base_pass

    p_hard_anch = eps * p_l
    p_easy_anch = (1.0 - eps) + eps * p_h
    anchored_pass = q_h * np.asarray(pass_at_k(p_hard_anch, k_arr), dtype=np.float64) + (
        1.0 - q_h
    ) * np.asarray(pass_at_k(p_easy_anch, k_arr), dtype=np.float64)
    anchored_delta = anchored_pass - base_pass

    def crossover_fn(K: float) -> float:
        return (1.0 - q_h) * ((1.0 - p_h) ** K) - q_h * (1.0 - ((1.0 - p_l) ** K))

    lo = 1e-9
    hi = 2.0
    while hi < 1e12 and crossover_fn(hi) > 0.0:
        hi *= 2.0

    if crossover_fn(lo) > 0.0 and crossover_fn(hi) < 0.0:
        k_inv_exact = float(optimize.brentq(crossover_fn, lo, hi, xtol=1e-12, rtol=1e-12))
    else:
        # Asymptotic fallback when K_inv lies outside [1e-9, 1e12].
        k_inv_exact = float(math.log(q_h / (1.0 - q_h)) / math.log(1.0 - p_h))

    kl_bound = mixture_anchor_kl_bound(eps) if eps > 0.0 else float("inf")

    return {
        "k_values": k_arr,
        "base_pass_at_k": base_pass,
        "post_rl_pass_at_k": post_rl_pass,
        "delta_pass_at_k": delta_pass,
        "anchored_pass_at_k": anchored_pass,
        "anchored_delta_pass_at_k": anchored_delta,
        "k_inv_exact": k_inv_exact,
        "crossover_kl_bound": kl_bound,
    }


def simulate_support_extinction(
    p_grid: Union[Sequence[float], np.ndarray],
    G: int,
    eta: float,
    gamma: float,
    T: int,
    mode: str = "ei",
    eps_anchor: float = 0.0,
    dead_one_factor: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate Monte Carlo logit trajectories over p_grid (N_mc=200 particles each)."""
    p_arr, is_scalar = _validate_prob_input(p_grid, "p_grid", allow_zero=False, allow_one=False)
    if is_scalar:
        p_arr = p_arr.reshape(1)
    elif p_arr.ndim != 1:
        raise ValueError(f"p_grid must be 1D, got shape {p_arr.shape}.")

    if mode not in ("ei", "grpo"):
        raise ValueError(f"mode must be 'ei' or 'grpo', got {mode!r}.")
    min_g = 1 if mode == "ei" else 2
    g_int = _validate_int(G, "G", min_value=min_g)
    eta_f = _validate_float(eta, "eta", min_value=0.0, min_inclusive=False)
    gamma_f = _validate_float(gamma, "gamma", min_value=0.0, min_inclusive=False)
    t_int = _validate_int(T, "T", min_value=1)
    eps_f = _validate_float(
        eps_anchor, "eps_anchor", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False
    )
    d1_f = _validate_float(dead_one_factor, "dead_one_factor", min_value=0.0, min_inclusive=True)
    seed_int = _validate_int(seed, "seed", min_value=0)

    n_mc = 200
    rng = np.random.default_rng(seed_int)
    p0 = p_arr[:, None]
    logit = np.broadcast_to(np.log(p0 / (1.0 - p0)), (p_arr.size, n_mc)).copy()
    p_curr = np.broadcast_to(p0, (p_arr.size, n_mc)).copy()

    for _ in range(t_int):
        k_succ = rng.binomial(g_int, p_curr)
        if mode == "ei":
            active = k_succ >= 1
            logit = np.where(active, logit + eta_f, logit - gamma_f)
        else:
            active = (k_succ > 0) & (k_succ < g_int)
            dead_zero = k_succ == 0
            logit = logit + np.where(
                active,
                eta_f,
                np.where(dead_zero, -gamma_f, -d1_f * gamma_f),
            )
        p_curr = (1.0 - eps_f) * special.expit(logit) + eps_f * p0

    final_mean_p = np.mean(p_curr, axis=1)
    final_pass32 = np.mean(np.asarray(pass_at_k(p_curr, 32), dtype=np.float64), axis=1)
    if eps_f > 0.0:
        survived = (p_curr > 0.5 * p0) | (p_curr >= eps_f * p0 - 1e-15)
    else:
        survived = p_curr > 0.5 * p0
    survival_fraction = np.mean(survived.astype(np.float64), axis=1)

    return {
        "initial_p": p_arr.copy(),
        "final_mean_p": final_mean_p,
        "final_pass32": final_pass32,
        "survival_fraction": survival_fraction,
    }


# ---------------------------------------------------------------------------
# Theorem 2: Stop-on-Signal Variance, RLOO Distortion, and Compute Potential
# ---------------------------------------------------------------------------


def stop_on_signal_expected_rollouts(
    p: Union[float, np.ndarray],
    G_max: Optional[int] = None,
) -> Union[float, np.ndarray]:
    """Compute exact expected rollouts E[tau] for Stop-on-Signal sampling."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    if G_max is None:
        res = (1.0 - p_arr + p_arr ** 2) / (p_arr * (1.0 - p_arr))
    else:
        g_int = _validate_int(G_max, "G_max", min_value=2)
        res = (
            1.0
            + p_arr * (1.0 - np.power(p_arr, g_int - 1)) / (1.0 - p_arr)
            + (1.0 - p_arr) * (1.0 - np.power(1.0 - p_arr, g_int - 1)) / p_arr
        )
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), is_scalar)


def stopped_rloo_bias_factor(p: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Compute exact E[1 / tau_inf] distortion factor of stopped RLOO."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    res = (p_arr / (1.0 - p_arr)) * (-np.log(p_arr) - (1.0 - p_arr)) + (
        (1.0 - p_arr) / p_arr
    ) * (-np.log(1.0 - p_arr) - p_arr)
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), is_scalar)


def contrastive_pair_variance_exact(
    p: Union[float, np.ndarray],
    sigma_pos: float = 1.0,
    sigma_neg: float = 1.0,
) -> Union[float, np.ndarray]:
    """Compute exact conditional variance Var(g_pair | E_pair) for uncapped SOS."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    s_pos = _validate_float(sigma_pos, "sigma_pos", min_value=0.0, min_inclusive=True)
    s_neg = _validate_float(sigma_neg, "sigma_neg", min_value=0.0, min_inclusive=True)
    res = (s_pos ** 2) * (1.0 - p_arr) * (1.0 - np.log(1.0 - p_arr)) + (
        s_neg ** 2
    ) * p_arr * (1.0 - np.log(p_arr))
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), is_scalar)


def bang_per_flop_index(
    p: Union[float, np.ndarray],
    cost: float = 1.0,
    eta_eff: float = 1.0,
) -> Union[float, np.ndarray]:
    """Compute Bang-per-FLOP progress index I(p) = (eta_eff / cost) * p^2(1-p)^2 / (1-p+p^2)."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    c_f = _validate_float(cost, "cost", min_value=0.0, min_inclusive=False)
    eta_f = _validate_float(eta_eff, "eta_eff", min_value=0.0, min_inclusive=False)
    res = (eta_f / c_f) * ((p_arr ** 2) * ((1.0 - p_arr) ** 2)) / (1.0 - p_arr + p_arr ** 2)
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), is_scalar)


def compute_potential_phi(
    p: Union[float, np.ndarray],
    cost: float = 1.0,
    eta_eff: float = 1.0,
) -> Union[float, np.ndarray]:
    """Compute exact cumulative compute potential Phi(p) = int 1/I(p) dp."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    c_f = _validate_float(cost, "cost", min_value=0.0, min_inclusive=False)
    eta_f = _validate_float(eta_eff, "eta_eff", min_value=0.0, min_inclusive=False)
    res = (c_f / eta_f) * (1.0 / (1.0 - p_arr) - 1.0 / p_arr + np.log(p_arr / (1.0 - p_arr)))
    return _format_scalar_or_array(np.asarray(res, dtype=np.float64), is_scalar)


def simulate_stop_on_signal_bias_and_variance(
    p: float,
    G_max: Optional[int] = None,
    n_trials: int = 20000,
    sigma_pos: float = 1.0,
    sigma_neg: float = 1.0,
    max_cap: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate Stop-on-Signal Bernoulli rollouts with Gaussian score gradients.

    Score gradients follow s|R=1 ~ N(1-p, sigma_pos^2) and s|R=0 ~ N(-p, sigma_neg^2),
    so score_diff = 1.0 = grad logit and dp/d(logit) = p*(1-p).
    """
    p_f = _validate_float(p, "p", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    if G_max is not None:
        g_cap = _validate_int(G_max, "G_max", min_value=2)
    else:
        g_cap = _validate_int(max_cap, "max_cap", min_value=2)
    n_tr = _validate_int(n_trials, "n_trials", min_value=1)
    s_pos = _validate_float(sigma_pos, "sigma_pos", min_value=0.0, min_inclusive=True)
    s_neg = _validate_float(sigma_neg, "sigma_neg", min_value=0.0, min_inclusive=True)
    _ = _validate_int(max_cap, "max_cap", min_value=2)
    seed_int = _validate_int(seed, "seed", min_value=0)

    rng = np.random.default_rng(seed_int)
    first_pos = rng.random(n_tr) < p_f
    n_pos_first = int(np.sum(first_pos))
    n_neg_first = n_tr - n_pos_first

    n_pos = np.empty(n_tr, dtype=np.int64)
    n_neg = np.empty(n_tr, dtype=np.int64)
    tau = np.empty(n_tr, dtype=np.int64)
    e_pair = np.zeros(n_tr, dtype=bool)

    if n_pos_first > 0:
        # First rollout was 1; count run of 1s until first 0.
        run_1 = rng.geometric(1.0 - p_f, size=n_pos_first)
        pair_mask_1 = run_1 < g_cap
        n_pos[first_pos] = np.where(pair_mask_1, run_1, g_cap)
        n_neg[first_pos] = np.where(pair_mask_1, 1, 0)
        tau[first_pos] = np.where(pair_mask_1, run_1 + 1, g_cap)
        e_pair[first_pos] = pair_mask_1

    if n_neg_first > 0:
        # First rollout was 0; count run of 0s until first 1.
        run_0 = rng.geometric(p_f, size=n_neg_first)
        pair_mask_0 = run_0 < g_cap
        n_pos[~first_pos] = np.where(pair_mask_0, 1, 0)
        n_neg[~first_pos] = np.where(pair_mask_0, run_0, g_cap)
        tau[~first_pos] = np.where(pair_mask_0, run_0 + 1, g_cap)
        e_pair[~first_pos] = pair_mask_0

    n_pair = int(np.sum(e_pair))
    g_rloo_all = np.zeros(n_tr, dtype=np.float64)
    if n_pair > 0:
        mean_s_pos = (1.0 - p_f) + s_pos * rng.standard_normal(n_pair) / np.sqrt(n_pos[e_pair])
        mean_s_neg = (-p_f) + s_neg * rng.standard_normal(n_pair) / np.sqrt(n_neg[e_pair])
        g_pair = mean_s_pos - mean_s_neg
        g_rloo_all[e_pair] = g_pair / tau[e_pair]
        emp_pair_mean = float(np.mean(g_pair))
        emp_pair_var = float(np.var(g_pair, ddof=1)) if n_pair > 1 else 0.0
    else:
        emp_pair_mean = float("nan")
        emp_pair_var = float("nan")

    return {
        "p": p_f,
        "G_max": G_max,
        "n_trials": n_tr,
        "empirical_tau_mean": float(np.mean(tau)),
        "theoretical_tau_mean": float(stop_on_signal_expected_rollouts(p_f, G_max=G_max)),
        "pair_event_rate": float(n_pair / n_tr),
        "empirical_g_pair_mean": emp_pair_mean,
        "theoretical_g_pair_mean": 1.0,
        "empirical_g_rloo_mean": float(np.mean(g_rloo_all)),
        "theoretical_rloo_bias_factor": float(stopped_rloo_bias_factor(p_f)),
        "empirical_g_pair_var": emp_pair_var,
        "theoretical_g_pair_var": float(contrastive_pair_variance_exact(p_f, s_pos, s_neg)),
        "var_upper_bound": float(s_pos ** 2 + s_neg ** 2),
    }


# ---------------------------------------------------------------------------
# Theorem 3: Compositional Verifiable Bridges and Noise Threshold
# ---------------------------------------------------------------------------


def optimal_bridge_chunk_sound(r_overhead: float, q0: float) -> float:
    """Compute exact optimal sound-bridge chunk length k*(0)."""
    r = _validate_float(r_overhead, "r_overhead", min_value=0.0, min_inclusive=False)
    q = _validate_float(q0, "q0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    neg_ln_q = -math.log(q)
    return float((-r + math.sqrt(r * r + 4.0 * r / neg_ln_q)) / 2.0)


def bridge_e2e_validity(L: int, k: float, q0: float, eps_br: float) -> float:
    """Compute end-to-end validity p_e2e = (1 + eps_br * (q0^(-k) - 1))^(-L / k)."""
    l_int = _validate_int(L, "L", min_value=1)
    k_f = _validate_float(k, "k", min_value=0.0, min_inclusive=False)
    q = _validate_float(q0, "q0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    eps = _validate_float(eps_br, "eps_br", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=True)
    if eps == 0.0:
        return 1.0
    q_inv_pow_minus_one = math.expm1(-k_f * math.log(q))
    return float(math.exp((-float(l_int) / k_f) * math.log1p(eps * q_inv_pow_minus_one)))


def compositional_bridge_compute(
    L: int,
    k: float,
    q0: float,
    c_tok: float = 1.0,
    c_chk: float = 5.0,
    c_e2e: float = 10.0,
    eps_br: float = 0.0,
) -> float:
    """Compute expected compositional bridge discovery compute C_bridge(L, k, eps_br)."""
    l_int = _validate_int(L, "L", min_value=1)
    k_f = _validate_float(k, "k", min_value=0.0, min_inclusive=False)
    q = _validate_float(q0, "q0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    ct = _validate_float(c_tok, "c_tok", min_value=0.0, min_inclusive=False)
    cc = _validate_float(c_chk, "c_chk", min_value=0.0, min_inclusive=True)
    ce = _validate_float(c_e2e, "c_e2e", min_value=0.0, min_inclusive=True)
    eps = _validate_float(eps_br, "eps_br", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=True)

    p_e2e = bridge_e2e_validity(l_int, k_f, q, eps)
    q_inv_k = math.exp(-k_f * math.log(q))
    denom_pass = 1.0 + eps * (q_inv_k - 1.0)
    return float((float(l_int) * (ct + cc / k_f) * q_inv_k / denom_pass + ce) / p_e2e)


def polynomial_bridge_eps_threshold(L: int, k: float, q0: float) -> float:
    """Compute exact noise threshold eps_thresh yielding p_e2e = exp(-1)."""
    l_int = _validate_int(L, "L", min_value=1)
    k_f = _validate_float(k, "k", min_value=0.0, min_inclusive=False)
    q = _validate_float(q0, "q0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    return float(math.expm1(k_f / float(l_int)) / math.expm1(-k_f * math.log(q)))


def optimal_bridge_chunk_noisy(
    L: int,
    q0: float,
    c_tok: float = 1.0,
    c_chk: float = 5.0,
    c_e2e: float = 10.0,
    eps_br: float = 0.01,
) -> Dict[str, Any]:
    """Find optimal continuous and divisor chunk sizes for noisy local bridges."""
    l_int = _validate_int(L, "L", min_value=1)
    q = _validate_float(q0, "q0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    ct = _validate_float(c_tok, "c_tok", min_value=0.0, min_inclusive=False)
    cc = _validate_float(c_chk, "c_chk", min_value=0.0, min_inclusive=False)
    ce = _validate_float(c_e2e, "c_e2e", min_value=0.0, min_inclusive=True)
    eps = _validate_float(eps_br, "eps_br", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=True)

    k_opt_sound = optimal_bridge_chunk_sound(cc / ct, q)
    c_opt_sound = compositional_bridge_compute(l_int, k_opt_sound, q, ct, cc, ce, eps_br=0.0)

    lo_k = min(1e-4, 0.25 * float(k_opt_sound), 0.5 * float(l_int))
    hi_k = float(l_int)
    if lo_k >= hi_k:
        k_opt_noisy = hi_k
        c_opt_noisy = compositional_bridge_compute(l_int, k_opt_noisy, q, ct, cc, ce, eps_br=eps)
    else:
        res = optimize.minimize_scalar(
            lambda k_val: compositional_bridge_compute(l_int, k_val, q, ct, cc, ce, eps_br=eps),
            bounds=(lo_k, hi_k),
            method="bounded",
            options={"xatol": 1e-10},
        )
        k_opt_noisy = float(res.x)
        c_opt_noisy = float(res.fun)

    divisors = [d for d in range(1, l_int + 1) if l_int % d == 0]
    k_best_div = min(
        divisors,
        key=lambda d: compositional_bridge_compute(l_int, float(d), q, ct, cc, ce, eps_br=eps),
    )
    c_best_div = compositional_bridge_compute(l_int, float(k_best_div), q, ct, cc, ce, eps_br=eps)

    c_monolithic = float(l_int) * ct * math.exp(-float(l_int) * math.log(q)) + ce
    p_e2e_opt = bridge_e2e_validity(l_int, k_opt_noisy, q, eps)
    rho_bridge_opt = float(eps * math.expm1(-k_opt_noisy * math.log(q)))
    eps_thresh_opt = polynomial_bridge_eps_threshold(l_int, k_opt_noisy, q)

    return {
        "k_opt_sound": float(k_opt_sound),
        "k_opt_noisy": float(k_opt_noisy),
        "c_opt_sound": float(c_opt_sound),
        "c_opt_noisy": float(c_opt_noisy),
        "k_best_divisor": int(k_best_div),
        "c_best_divisor": float(c_best_div),
        "c_monolithic": float(c_monolithic),
        "p_e2e_at_opt": float(p_e2e_opt),
        "rho_bridge_at_opt": float(rho_bridge_opt),
        "eps_threshold_at_k_opt": float(eps_thresh_opt),
    }


# ---------------------------------------------------------------------------
# Theorem 4: Two-Phase Lifecycle Compute Law & Small-vs-Large Break-Even
# ---------------------------------------------------------------------------


def _phi_tilde(p: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Dimensionless compute potential Phi_tilde(p) = 1/(1-p) - 1/p + ln(p/(1-p))."""
    return 1.0 / (1.0 - p) - 1.0 / p + np.log(p / (1.0 - p))


def lifecycle_critical_queries(
    p0: float,
    kappa_tr: float,
    c_inf: float,
    eps_fail: float,
) -> float:
    """Compute critical query threshold Q_crit separating Phase I (p*=p0) and Phase II."""
    p0_f = _validate_float(p0, "p0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    k_tr = _validate_float(kappa_tr, "kappa_tr", min_value=0.0, min_inclusive=False)
    c_i = _validate_float(c_inf, "c_inf", min_value=0.0, min_inclusive=False)
    ef = _validate_float(eps_fail, "eps_fail", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False)

    g_p0 = (1.0 - p0_f + p0_f ** 2) / ((1.0 - p0_f) ** 2)
    return float((k_tr / (c_i * (1.0 - ef))) * g_p0)


def optimal_lifecycle_target_p(
    Q: float,
    p0: float,
    p_max: float,
    kappa_tr: float,
    c_inf: float,
    eps_fail: float,
) -> float:
    """Compute exact two-phase optimal self-iteration target accuracy p*(Q)."""
    q_f = _validate_float(Q, "Q", min_value=0.0, min_inclusive=True)
    p0_f = _validate_float(p0, "p0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    pm_f = _validate_float(p_max, "p_max", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    if p0_f > pm_f:
        raise ValueError(f"Expected p0 <= p_max, got p0={p0_f}, p_max={pm_f}.")
    k_tr = _validate_float(kappa_tr, "kappa_tr", min_value=0.0, min_inclusive=False)
    c_i = _validate_float(c_inf, "c_inf", min_value=0.0, min_inclusive=False)
    ef = _validate_float(eps_fail, "eps_fail", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False)

    lam = q_f * c_i * (1.0 - ef) / k_tr
    g_p0 = (1.0 - p0_f + p0_f ** 2) / ((1.0 - p0_f) ** 2)
    if lam <= g_p0:
        return float(p0_f)

    p_star = 1.0 - 2.0 / (1.0 + math.sqrt(4.0 * lam - 3.0))
    return float(min(pm_f, p_star))


def total_lifecycle_cost(
    p: Union[float, np.ndarray],
    Q: float,
    p0: float,
    kappa_tr: float,
    c_inf: float,
    eps_fail: float,
) -> Union[float, np.ndarray]:
    """Evaluate total lifecycle compute C_life(p; Q) = kappa_tr*(Phi(p)-Phi(p0)) + Q*c_inf*(1-eps_fail)/p."""
    p_arr, is_scalar = _validate_prob_input(p, "p", allow_zero=False, allow_one=False)
    q_f = _validate_float(Q, "Q", min_value=0.0, min_inclusive=True)
    p0_f = _validate_float(p0, "p0", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    k_tr = _validate_float(kappa_tr, "kappa_tr", min_value=0.0, min_inclusive=False)
    c_i = _validate_float(c_inf, "c_inf", min_value=0.0, min_inclusive=False)
    ef = _validate_float(eps_fail, "eps_fail", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False)

    phi_0 = float(_phi_tilde(p0_f))
    cost = k_tr * (_phi_tilde(p_arr) - phi_0) + q_f * c_i * (1.0 - ef) / p_arr
    return _format_scalar_or_array(np.asarray(cost, dtype=np.float64), is_scalar)


def break_even_queries_small_vs_large(
    p0_s: float,
    p_max_s: float,
    c_s: float,
    kappa_tr: float,
    p_L: float,
    c_L: float,
    eps_fail: float,
) -> float:
    """Compute infimum break-even query volume Q_beat where self-iterated small beats static large."""
    p0_f = _validate_float(p0_s, "p0_s", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    pm_f = _validate_float(p_max_s, "p_max_s", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    if p0_f > pm_f:
        raise ValueError(f"Expected p0_s <= p_max_s, got p0_s={p0_f}, p_max_s={pm_f}.")
    cs_f = _validate_float(c_s, "c_s", min_value=0.0, min_inclusive=False)
    k_tr = _validate_float(kappa_tr, "kappa_tr", min_value=0.0, min_inclusive=False)
    pl_f = _validate_float(p_L, "p_L", min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=False)
    cl_f = _validate_float(c_L, "c_L", min_value=0.0, min_inclusive=False)
    ef = _validate_float(eps_fail, "eps_fail", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False)

    large_unit_cost = cl_f / pl_f
    if cs_f / pm_f >= large_unit_cost:
        return float("inf")

    p_cross = pl_f * cs_f / cl_f
    if p0_f > p_cross:
        return 0.0

    phi_0 = float(_phi_tilde(p0_f))

    def q_required(p_val: float) -> float:
        denom = (1.0 - ef) * (large_unit_cost - cs_f / p_val)
        return float(k_tr * (float(_phi_tilde(p_val)) - phi_0) / denom)

    q_right = q_required(pm_f)
    p_low = max(p0_f, p_cross)
    margin = min(1e-9, 0.01 * (pm_f - p_low))
    lo_bound = p_low + margin

    if lo_bound >= pm_f:
        return float(q_right)

    res = optimize.minimize_scalar(
        q_required,
        bounds=(lo_bound, pm_f),
        method="bounded",
        options={"xatol": 1e-12},
    )
    best_q = min(float(res.fun), q_right)

    # If p0_s == p_cross exactly, also check the L'Hopital right-hand limit at p0_s+.
    if abs(p0_f - p_cross) <= 1e-15:
        q_lhop = float((k_tr / (1.0 - ef)) * ((1.0 - p0_f + p0_f ** 2) / ((1.0 - p0_f) ** 2)) / cs_f)
        best_q = min(best_q, q_lhop)

    return float(best_q)


__all__ = [
    "extinction_threshold_ei",
    "extinction_threshold_grpo",
    "pass_at_k",
    "pass_at_k_inversion_curve",
    "mixture_anchor_kl_bound",
    "simulate_support_extinction",
    "stop_on_signal_expected_rollouts",
    "stopped_rloo_bias_factor",
    "contrastive_pair_variance_exact",
    "bang_per_flop_index",
    "compute_potential_phi",
    "simulate_stop_on_signal_bias_and_variance",
    "optimal_bridge_chunk_sound",
    "bridge_e2e_validity",
    "compositional_bridge_compute",
    "optimal_bridge_chunk_noisy",
    "polynomial_bridge_eps_threshold",
    "lifecycle_critical_queries",
    "optimal_lifecycle_target_p",
    "total_lifecycle_cost",
    "break_even_queries_small_vs_large",
]
