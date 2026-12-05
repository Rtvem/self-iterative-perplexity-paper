#!/usr/bin/env python3
"""Optimal Tricritical Gittins Test-Time Compute Scheduler & Smith's Rule Cascade Optimizer.

Implements Theorem 4.2(d) (Tricritical Beta-Bernoulli TTC Phase Transition at a = 1) and
classical extensions (tab:excluded_known #12 / ex-Thm 4.13: Exact Bayesian Posterior
Hazard Stopping, Multi-Prompt Gittins Index Allocation I_i(k) = h_i(k) / c_i, Smith's
Rule r_j / c_j Verifier Stage Ordering, and Speculative Draft-then-Escalate Pareto
Check c_1 / c_2 < p_1).

Drop-in compatible with any local runner (vLLM, SGLang, Ollama, SWE-bench harness) with
zero GPU or external ML library requirements (pure NumPy + Python stdlib; optional SciPy).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import json
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.special import digamma as _digamma  # type: ignore
except ImportError:  # pragma: no cover - fallback implemented below
    _digamma = None


def _psi(x: float) -> float:
    """Digamma function with pure-Python asymptotic recurrence fallback."""
    if _digamma is not None:
        return float(_digamma(x))
    # Shift x upward to x >= 10 via psi(z+1) = psi(z) + 1/z, then use Stirling series
    res = 0.0
    z = float(x)
    while z < 10.0:
        res -= 1.0 / z
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return res + math.log(z) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))


_STIRLING_COEFFS = (
    (1, 1.0 / 12.0),
    (3, -1.0 / 360.0),
    (5, 1.0 / 1260.0),
    (7, -1.0 / 1680.0),
    (9, 1.0 / 1188.0),
)


def _stirling_rem(z: float) -> float:
    """Asymptotic Stirling remainder R(z) = lgamma(z) - ((z - 0.5)*log(z) - z + 0.5*log(2*pi))."""
    inv = 1.0 / z
    inv2 = inv * inv
    return inv * (
        1.0 / 12.0
        - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 / 1188.0)))
    )


def _d_gamma_ratio_rest(z: float, a: float, subtract_a: bool = True) -> float:
    """Cancellation-free remainder of lgamma(z + a) - lgamma(z) - a*log(z + a) for z >= 20."""
    t = a / z
    if t <= 0.1:
        s = -0.5
        pow_t = -1.0
        for n in range(3, 18):
            pow_t *= -t
            s += pow_t / n
        z_part = a * t * s
        if not subtract_a:
            z_part += a
        l1p = math.log1p(t)
        rem_diff = 0.0
        for p, coeff in _STIRLING_COEFFS:
            rem_diff += coeff * (z ** -p) * math.expm1(-p * l1p)
        return z_part - 0.5 * l1p + rem_diff
    l1p = math.log1p(t)
    base = (z - 0.5) * l1p - (a if subtract_a else 0.0)
    return base + (_stirling_rem(z + a) - _stirling_rem(z))


def _neg_log_u_beta(k: int, a: float, b: float) -> float:
    """Cancellation-free -log(B(a, b + k) / B(a, b)) for k > 4096."""
    m = max(0, math.ceil(20.0 - b))
    shift_sum = 0.0
    for j in range(m):
        shift_sum += math.log1p(a / (b + j))
    b0 = b + m
    main_log = a * math.log1p((k - m) / (a + b0))
    both_large_t = (a / (b + k) > 0.1) and (a / b0 > 0.1)
    r2 = _d_gamma_ratio_rest(b + k, a, subtract_a=not both_large_t)
    r1 = _d_gamma_ratio_rest(b0, a, subtract_a=not both_large_t)
    return max(0.0, main_log + (r2 - r1) + shift_sum)


def _psi_diff(b: float, k: int) -> float:
    """Cancellation-free digamma difference psi(b + k) - psi(b) for k >= 1, b > 0."""
    m = max(0, math.ceil(20.0 - b))
    if k <= m:
        return sum(1.0 / (b + j) for j in range(k))
    shift = sum(1.0 / (b + j) for j in range(m))
    z1 = b + m
    dk = k - m
    l1p = math.log1p(dk / z1)
    diff = l1p + 0.5 * dk / (z1 * (z1 + dk))
    for p, coeff in (
        (2, -1.0 / 12.0),
        (4, 1.0 / 120.0),
        (6, -1.0 / 252.0),
        (8, 1.0 / 240.0),
    ):
        diff += coeff * (z1 ** -p) * math.expm1(-p * l1p)
    return shift + diff


def u_k_beta(k: int, a: float, b: float) -> float:
    """Exact failure survival E[(1 - theta)^k | theta ~ Beta(a, b)] = B(a, b+k) / B(a, b)."""
    if k <= 0:
        return 1.0
    if k <= 4096:
        u = 1.0
        for j in range(k):
            u *= (b + j) / (a + b + j)
        return float(u)
    return float(math.exp(-_neg_log_u_beta(k, a, b)))


def _delta_over_eps(k: int, eps: float, b: float) -> float:
    """Cancellation-free sum_{j=0}^{k-1} log(1 + eps / (b + 1 + j)) / eps for k > 4096, 0 < |eps| <= 0.1."""
    z_start = b + 1.0
    m = max(0, math.ceil(20.0 - z_start))
    shift = 0.0
    for j in range(m):
        zj = z_start + j
        x = eps / zj
        shift += (math.log1p(x) / x) / zj if x != 0.0 else 1.0 / zj
    z0 = z_start + m
    z1 = z_start + k
    main = math.log1p((k - m) / (z0 + eps))

    def _rest_over_eps(z: float) -> float:
        t = eps / z
        if t == 0.0:
            return -0.5 / z
        s = -0.5
        pow_t = -1.0
        for n in range(3, 18):
            pow_t *= -t
            s += pow_t / n
        z_part = t * s
        l1p = math.log1p(t)
        half_term = -0.5 * (l1p / t) / z
        rem_diff = 0.0
        for p, coeff in _STIRLING_COEFFS:
            rem_diff += coeff * (z ** (-p - 1)) * (math.expm1(-p * l1p) / t)
        return z_part + half_term + rem_diff

    return shift + main + (_rest_over_eps(z1) - _rest_over_eps(z0))


def expected_compute_closed_form(K: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact closed-form expected rollouts E[tau(K)] under early stopping (Theorem 4.2(d))."""
    if K <= 0:
        return 0.0
    if not (0.0 <= zeta < 1.0):
        raise ValueError(f"zeta must lie in [0, 1), got {zeta}")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters (a, b) must be positive, got ({a}, {b})")

    if K <= 4096:
        u = 1.0
        sum_u = 1.0
        for k in range(K - 1):
            u *= (b + k) / (a + b + k)
            sum_u += u
    else:
        eps = a - 1.0
        if eps == 0.0:
            sum_u = b * _psi_diff(b, K)
        elif abs(eps) <= 0.1:
            # Factor out u_k(1, b) = b/(b+k) so both terms are positive and cancellation-free near a=1 and large b.
            d_over_eps = _delta_over_eps(K, eps, b)
            delta = eps * d_over_eps
            neg_log_uk = _neg_log_u_beta(K, a, b)
            one_minus_uk = -math.expm1(-neg_log_uk)
            ratio = d_over_eps if delta == 0.0 else (-math.expm1(-delta) / delta) * d_over_eps
            sum_u = one_minus_uk + b * ratio
        else:
            neg_log_uk = _neg_log_u_beta(K, a, b)
            sum_u = ((a + b - 1.0) * math.expm1(-neg_log_uk) + K * math.exp(-neg_log_uk)) / (1.0 - a)
    return float(K * zeta + (1.0 - zeta) * sum_u)


def bayesian_hazard(k: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact posterior pass probability of draw k+1 given first k failed (tab:excluded_known #12 / ex-Thm 4.13(b))."""
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters (a, b) must be positive, got ({a}, {b})")
    base_h = a / (a + b + k)
    if zeta <= 0.0:
        return float(base_h)
    if zeta >= 1.0:
        return 0.0
    uk = u_k_beta(k, a, b)
    p_solv = (1.0 - zeta) * uk / (zeta + (1.0 - zeta) * uk)
    return float(p_solv * base_h)


def optimal_stopping_cap(
    a: float,
    b: float,
    zeta: float = 0.0,
    shadow_price_mu: float = 0.01,
    cost: float = 1.0,
    max_k: int = 512,
) -> int:
    """Globally optimal per-prompt stopping cap K*(mu) maximizing P_solve - mu * E[cost] (tab:excluded_known #12 / ex-Thm 4.13(b))."""
    if shadow_price_mu <= 0.0:
        return max_k
    thresh = shadow_price_mu * cost
    for k in range(max_k):
        if bayesian_hazard(k, a, b, zeta=zeta) < thresh:
            return k
    return max_k


@dataclass
class TaskPrior:
    """Calibrated Beta-Bernoulli + zero-support prior for one prompt or stratum."""

    task_id: str
    a: float
    b: float
    zeta: float = 0.0
    cost: float = 1.0

    @classmethod
    def from_p_rho(
        cls,
        task_id: str,
        p: float,
        rho: float,
        zeta: float = 0.0,
        cost: float = 1.0,
    ) -> "TaskPrior":
        if not (0.0 < p < 1.0):
            raise ValueError(f"p must lie in (0, 1), got {p}")
        if not (0.0 < rho < 1.0):
            raise ValueError(f"rho must lie in (0, 1), got {rho}")
        s = (1.0 - rho) / rho
        return cls(task_id=task_id, a=p * s, b=(1.0 - p) * s, zeta=zeta, cost=cost)

    @property
    def phase(self) -> str:
        if self.a > 1.0 + 1e-8:
            return "FINITE_COMPUTE_CEILING (a > 1)"
        if abs(self.a - 1.0) <= 1e-8:
            return "TRICRITICAL_LOGARITHMIC (a = 1)"
        return "COLLAPSED_POWER_LAW (a < 1)"

    @property
    def asymptotic_compute_ceiling(self) -> float:
        """Exact C_inf = (a + b - 1) / (a - 1) when a > 1 and zeta = 0, else inf."""
        if self.zeta > 0.0 or self.a <= 1.0:
            return math.inf
        return float((self.a + self.b - 1.0) / (self.a - 1.0))

    def index_at(self, k_failures: int) -> float:
        return bayesian_hazard(k_failures, self.a, self.b, self.zeta) / max(self.cost, 1e-12)


class GittinsTTCScheduler:
    """Stateful globally optimal multi-prompt Gittins Index test-time compute allocator (tab:excluded_known #12 / ex-Thm 4.13(c)).

    Because Bayesian hazard h_i(k) is strictly decreasing in consecutive failures k, the exact
    Gittins dynamic allocation index equals I_i(k_i) = h_i(k_i) / c_i, tracing out the optimal
    concave accuracy-vs-compute Pareto frontier without wasting rollouts on hopeless prompts.
    """

    def __init__(self, tasks: Iterable[TaskPrior], max_k_per_task: int = 128) -> None:
        self.priors: Dict[str, TaskPrior] = {}
        self.failures: Dict[str, int] = {}
        self.solved: Dict[str, bool] = {}
        self.max_k = int(max_k_per_task)
        self._heap: List[Tuple[float, int, str, int]] = []
        self._seq = 0

        for t in tasks:
            self.priors[t.task_id] = t
            self.failures[t.task_id] = 0
            self.solved[t.task_id] = False
            idx = t.index_at(0)
            heapq.heappush(self._heap, (-idx, self._seq, t.task_id, 0))
            self._seq += 1

    def peek_best(self) -> Optional[Tuple[str, float]]:
        while self._heap:
            neg_idx, _, tid, k_pushed = self._heap[0]
            if self.solved[tid] or k_pushed != self.failures[tid] or self.failures[tid] >= self.max_k:
                heapq.heappop(self._heap)
                continue
            return tid, -neg_idx
        return None

    def next_task(self, min_marginal_index: float = 0.0) -> Optional[str]:
        best = self.peek_best()
        if best is None:
            return None
        tid, idx = best
        if idx < min_marginal_index:
            return None
        return tid

    def observe(self, task_id: str, passed: bool) -> None:
        if task_id not in self.priors:
            raise KeyError(f"Unknown task_id: {task_id!r}")
        if self.solved[task_id]:
            return
        if passed:
            self.solved[task_id] = True
            return
        self.failures[task_id] += 1
        k = self.failures[task_id]
        if k < self.max_k:
            idx = self.priors[task_id].index_at(k)
            heapq.heappush(self._heap, (-idx, self._seq, task_id, k))
            self._seq += 1

    def run_batch(
        self,
        rollout_fn: Callable[[str, int], bool],
        total_budget: float,
        min_marginal_index: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute rollouts under total compute budget using exact Gittins priority order."""
        spent = 0.0
        n_rollouts = 0
        history: List[Tuple[str, int, bool, float]] = []

        while True:
            tid = self.next_task(min_marginal_index=min_marginal_index)
            if tid is None:
                break
            c = self.priors[tid].cost
            if spent + c > total_budget + 1e-12:
                break
            attempt_idx = self.failures[tid]
            ok = bool(rollout_fn(tid, attempt_idx))
            spent += c
            n_rollouts += 1
            self.observe(tid, ok)
            history.append((tid, attempt_idx, ok, spent))

        n_tasks = max(1, len(self.priors))
        n_solved = sum(1 for v in self.solved.values() if v)
        return {
            "n_tasks": len(self.priors),
            "n_solved": n_solved,
            "solve_rate": round(n_solved / n_tasks, 6),
            "budget_used": round(spent, 4),
            "mean_cost_per_task": round(spent / n_tasks, 4),
            "total_rollouts": n_rollouts,
        }


def optimal_cascade_order(verifiers: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Order m conditional-rejection verifier stages by Smith's Rule descending r_j / c_j (tab:excluded_known #12 / ex-Thm 4.13(c)).

    Each stage dict must supply:
      - name: str
      - reject_prob: float in (0, 1] (marginal conditional rejection probability r_j)
      - cost: float > 0 (latency ms or dollar cost c_j)
    """
    if not verifiers:
        raise ValueError("Need at least one verifier stage")
    for v in verifiers:
        if v["cost"] <= 0 or not (0.0 <= v["reject_prob"] <= 1.0):
            raise ValueError(f"Invalid verifier spec: {v}")

    ordered = sorted(verifiers, key=lambda v: -float(v["reject_prob"]) / float(v["cost"]))
    worst = sorted(verifiers, key=lambda v: float(v["reject_prob"]) / float(v["cost"]))

    def _expected_cost(seq: Sequence[Dict[str, Any]]) -> float:
        surv = 1.0
        tot = 0.0
        for st in seq:
            tot += surv * float(st["cost"])
            surv *= 1.0 - float(st["reject_prob"])
        return tot

    c_opt = _expected_cost(ordered)
    c_naive_rev = _expected_cost(worst)
    c_all = sum(float(v["cost"]) for v in verifiers)
    return {
        "optimal_order": [v["name"] for v in ordered],
        "rejection_efficiency_ratios": [round(float(v["reject_prob"]) / float(v["cost"]), 4) for v in ordered],
        "expected_cost_optimal": round(c_opt, 4),
        "expected_cost_worst_order": round(c_naive_rev, 4),
        "expected_cost_unshortcircuited": round(c_all, 4),
        "speedup_vs_worst_order": round(c_naive_rev / max(c_opt, 1e-12), 2),
        "speedup_vs_no_shortcircuit": round(c_all / max(c_opt, 1e-12), 2),
    }


def speculative_escalation_check(
    p_draft: float,
    c_draft: float,
    p_big: float,
    c_big: float,
) -> Dict[str, Any]:
    """Exact Pareto check c_draft / c_big < p_draft for speculative draft-then-escalate (tab:excluded_known #12 / ex-Thm 4.13(c))."""
    if c_draft <= 0 or c_big <= 0:
        raise ValueError("Costs must be positive")
    cost_ratio = c_draft / c_big
    pareto_dominant = bool(cost_ratio < p_draft)
    hybrid_solve = p_draft + (1.0 - p_draft) * p_big
    hybrid_cost = c_draft + (1.0 - p_draft) * c_big
    return {
        "pareto_dominant": pareto_dominant,
        "threshold_ratio_c1_over_c2": round(cost_ratio, 4),
        "draft_pass_p1": round(p_draft, 4),
        "hybrid_solve_rate": round(hybrid_solve, 4),
        "baseline_big_solve_rate": round(p_big, 4),
        "hybrid_expected_cost": round(hybrid_cost, 4),
        "baseline_big_cost": round(c_big, 4),
        "cost_savings_pct": round(100.0 * (c_big - hybrid_cost) / c_big, 2),
    }


def run_demo() -> Dict[str, Any]:
    """Demonstrate Gittins multi-task test-time allocation & Smith's Rule cascade on CPU."""
    rng = np.random.default_rng(2027)
    strata = [
        ("easy", 150, 3.0, 1.5, 0.04, 0.5),
        ("med", 150, 1.8, 3.2, 0.12, 1.0),
        ("hard", 150, 1.1, 4.5, 0.28, 1.5),
        ("extreme", 150, 0.7, 5.5, 0.48, 2.5),
    ]
    priors: List[TaskPrior] = []
    outcomes: Dict[str, np.ndarray] = {}
    max_k = 32
    for label, cnt, a, b, zt, cost in strata:
        for i in range(cnt):
            tid = f"{label}_{i}"
            priors.append(TaskPrior(tid, a, b, zt, cost))
            if rng.random() < zt:
                outcomes[tid] = np.zeros(max_k, dtype=int)
            else:
                th = float(rng.beta(a, b))
                outcomes[tid] = rng.binomial(1, th, size=max_k)

    # Compare Fixed Best-of-8 vs Gittins at the SAME compute budget
    mean_c = float(np.mean([p.cost for p in priors]))
    k_fix = 8
    fixed_budget = len(priors) * k_fix * mean_c
    fixed_solved = sum(1 for arr in outcomes.values() if np.any(arr[:k_fix] == 1))
    fixed_acc = fixed_solved / len(priors)

    sched = GittinsTTCScheduler(priors, max_k_per_task=max_k)
    res_g = sched.run_batch(lambda tid, k: bool(outcomes[tid][k]), total_budget=fixed_budget)

    # Find compute needed by Gittins to reach fixed_acc
    sched2 = GittinsTTCScheduler(priors, max_k_per_task=max_k)
    spent2 = 0.0
    sol2 = 0
    while True:
        tid = sched2.next_task()
        if tid is None:
            break
        k = sched2.failures[tid]
        spent2 += sched2.priors[tid].cost
        ok = bool(outcomes[tid][k])
        sched2.observe(tid, ok)
        if ok:
            sol2 += 1
        if sol2 >= fixed_solved:
            break

    cascade = optimal_cascade_order([
        {"name": "AST_Syntax", "reject_prob": 0.35, "cost": 0.1},
        {"name": "UnitTests_Docker", "reject_prob": 0.55, "cost": 5.0},
        {"name": "Neural_PRM_1.5B", "reject_prob": 0.45, "cost": 40.0},
        {"name": "ThinkPRM_7B", "reject_prob": 0.40, "cost": 400.0},
    ])
    spec = speculative_escalation_check(p_draft=0.45, c_draft=1.0, p_big=0.70, c_big=8.0)

    out = {
        "fixed_best_of_8_acc": round(fixed_acc, 4),
        "gittins_same_budget_acc": round(res_g["solve_rate"], 4),
        "gittins_speedup_at_same_acc": round(fixed_budget / max(spent2, 1e-9), 2),
        "cascade_smith_order": cascade,
        "speculative_draft_32b_to_frontier": spec,
    }
    print(json.dumps(out, indent=2))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Optimal Gittins TTC Scheduler & Smith Cascade Optimizer")
    parser.add_argument("--demo", action="store_true", help="Run multi-prompt CPU benchmark comparing Gittins vs Fixed Best-of-K")
    args = parser.parse_args(argv)
    if args.demo or True:
        run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
