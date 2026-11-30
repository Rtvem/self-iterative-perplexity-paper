#!/usr/bin/env python3
"""Optimal Tricritical Gittins Test-Time Compute Scheduler & Smith's Rule Cascade Optimizer.

Implements Theorem 4.13 (Tricritical Beta-Bernoulli TTC Phase Transition at a = 1,
Exact Bayesian Posterior Hazard Stopping, Globally Optimal Multi-Prompt Gittins Index
Allocation I_i(k) = h_i(k) / c_i, Smith's Rule r_j / c_j Verifier Stage Ordering, and
Speculative Draft-then-Escalate Pareto Check c_1 / c_2 < p_1).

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


def u_k_beta(k: int, a: float, b: float) -> float:
    """Exact failure survival E[(1 - theta)^k | theta ~ Beta(a, b)] = B(a, b+k) / B(a, b)."""
    if k <= 0:
        return 1.0
    return float(
        math.exp(
            math.lgamma(a + b)
            + math.lgamma(b + k)
            - math.lgamma(b)
            - math.lgamma(a + b + k)
        )
    )


def expected_compute_closed_form(K: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact closed-form expected rollouts E[tau(K)] under early stopping (Theorem 4.13a)."""
    if K <= 0:
        return 0.0
    if not (0.0 <= zeta < 1.0):
        raise ValueError(f"zeta must lie in [0, 1), got {zeta}")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters (a, b) must be positive, got ({a}, {b})")

    if abs(a - 1.0) < 1e-10:
        sum_u = b * (_psi(b + K) - _psi(b))
    else:
        uK = u_k_beta(K, a, b)
        sum_u = ((a + b + K - 1.0) * uK - (a + b - 1.0)) / (1.0 - a)
    return float(K * zeta + (1.0 - zeta) * sum_u)


def bayesian_hazard(k: int, a: float, b: float, zeta: float = 0.0) -> float:
    """Exact posterior pass probability of draw k+1 given first k failed (Theorem 4.13b)."""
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
    """Globally optimal per-prompt stopping cap K*(mu) maximizing P_solve - mu * E[cost] (Theorem 4.13b)."""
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
    """Stateful globally optimal multi-prompt Gittins Index test-time compute allocator (Theorem 4.13c).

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
    """Order m conditional-rejection verifier stages by Smith's Rule descending r_j / c_j (Theorem 4.13c).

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
    """Exact Pareto check c_draft / c_big < p_draft for speculative draft-then-escalate (Theorem 4.13c)."""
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
