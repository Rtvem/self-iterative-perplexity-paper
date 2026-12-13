"""Coordinator independent audit of Paper IV Theorem 3(b) noisy bridge compute and shrinkage.

Verifies two analytical defects in `compute_optimal_self_iteration/paper/main.tex` (Eq. `eq:cbridge_noisy`,
Theorem 3(b)) and `compute_optimal_self_iteration/src/compute_optimal_theory.py` (`compositional_bridge_compute`):
1. The local-bridge expected trials per bridge under false-positive rate `eps_br > 0` (FN = 0) is
   `1 / (q0^k + (1 - q0^k) * eps_br)`, NOT `q0^(-k)`. Dividing by `p_e2e = (1 + eps_br*(q0^(-k)-1))^(-L/k)`
   therefore yields exponent `(L/k - 1)` on the local generation/check term, whereas the paper and code
   use exponent `L/k`, systematically overcounting local compute by `1 + eps_br * (q0^(-k) - 1)`.
2. Under the exact Wald expected-compute formula, Theorem 3(b)'s unconditional leftward shrinkage claim
   (`k*(eps_br) < k*(0)` for every `L >= 1, eps_br in (0,1), c_e2e >= 0` with `k*(0) <= L`) is FALSE:
   when `k*(0)` is close enough to `L` and `c_e2e` is small (e.g. `c_e2e = 0`), the true noisy minimizer
   shifts strictly RIGHTWARD (`k*_true(eps_br) > k*(0)`), even collapsing to `k = L`.

All analytical claims are cross-checked against an independent discrete Monte Carlo simulation of the
actual noisy-bridge rejection-sampling process.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import optimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compute_optimal_self_iteration.src.compute_optimal_theory import (  # noqa: E402
    bridge_e2e_validity,
    compositional_bridge_compute,
    optimal_bridge_chunk_noisy,
    optimal_bridge_chunk_sound,
)


def true_noisy_bridge_compute(
    L: int,
    k: float,
    q0: float,
    c_tok: float = 1.0,
    c_chk: float = 5.0,
    c_e2e: float = 10.0,
    eps_br: float = 0.0,
) -> float:
    """Exact Wald expected compute for noisy local bridge verification (FN=0, FP=eps_br)."""
    q_pow_k = q0 ** k
    p_pass = q_pow_k + (1.0 - q_pow_k) * eps_br
    # Expected compute of one full chain attempt (L/k bridges each passing local check + 1 e2e check)
    c_round = (L / k) * (k * c_tok + c_chk) / p_pass + c_e2e
    p_e2e = bridge_e2e_validity(L, k, q0, eps_br)
    return float(c_round / p_e2e)


def simulate_noisy_bridge_mc(
    L: int,
    k: int,
    q0: float,
    c_tok: float,
    c_chk: float,
    c_e2e: float,
    eps_br: float,
    n_trials: int = 50000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Independent discrete Monte Carlo of the actual noisy bridge rejection-sampling process."""
    assert L % k == 0, "Monte Carlo requires integer number of bridges M = L // k."
    M = L // k
    rng = np.random.default_rng(seed)
    q_pow_k = q0 ** k
    p_pass = q_pow_k + (1.0 - q_pow_k) * eps_br
    p_valid_given_pass = q_pow_k / p_pass
    p_e2e = p_valid_given_pass ** M

    # Number of full-chain rounds until all M bridges are genuinely valid ~ Geometric(p_e2e)
    rounds = rng.geometric(p_e2e, size=n_trials)
    # Total bridges constructed across all rounds = rounds * M; each bridge takes Geometric(p_pass) draws.
    # Sum of K iid Geometric(p_pass) = K + NegativeBinomial(K, p_pass).
    total_bridges = rounds * M
    extra_failures = rng.negative_binomial(total_bridges, p_pass)
    total_local_draws = total_bridges + extra_failures

    total_compute = total_local_draws * (k * c_tok + c_chk) + rounds * c_e2e
    mean_c = float(np.mean(total_compute))
    se_c = float(np.std(total_compute, ddof=1) / math.sqrt(n_trials))
    return {"mc_mean": mean_c, "mc_se": se_c, "n_trials": float(n_trials)}


def minimize_true_continuous_k(
    L: int,
    q0: float,
    c_tok: float,
    c_chk: float,
    c_e2e: float,
    eps_br: float,
) -> float:
    """Global minimizer on (0, L] of true_noisy_bridge_compute via fine grid + bounded Brent."""
    grid = np.linspace(1e-3, float(L), 4000)
    vals = np.array(
        [true_noisy_bridge_compute(L, float(kv), q0, c_tok, c_chk, c_e2e, eps_br) for kv in grid]
    )
    idx = int(np.argmin(vals))
    best_k = float(grid[idx])
    best_val = float(vals[idx])
    lo = float(grid[max(0, idx - 2)])
    hi = float(grid[min(len(grid) - 1, idx + 2)])
    res = optimize.minimize_scalar(
        lambda x: true_noisy_bridge_compute(L, float(x), q0, c_tok, c_chk, c_e2e, eps_br),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    if float(res.fun) < best_val:
        best_k = float(res.x)
        best_val = float(res.fun)
    # Check boundary k = L explicitly
    val_L = true_noisy_bridge_compute(L, float(L), q0, c_tok, c_chk, c_e2e, eps_br)
    if val_L <= best_val:
        best_k = float(L)
    return best_k


def run_audit(task_id: str, publish: bool = False) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    row_ids: List[str] = []

    # 1. Paper IV canonical noisy-bridge fixture (L=12, k=2, q0=0.45, c_tok=1, c_chk=5, c_e2e=10, eps_br=0.05)
    L1, k1, q0_1, ct1, cc1, ce1, eps1 = 12, 2, 0.45, 1.0, 5.0, 10.0, 0.05
    paper_c1 = compositional_bridge_compute(L1, k1, q0_1, ct1, cc1, ce1, eps1)
    true_c1 = true_noisy_bridge_compute(L1, k1, q0_1, ct1, cc1, ce1, eps1)
    mc1 = simulate_noisy_bridge_mc(L1, k1, q0_1, ct1, cc1, ce1, eps1, n_trials=60000, seed=2026)
    z_true = abs(mc1["mc_mean"] - true_c1) / mc1["mc_se"]
    z_paper = abs(mc1["mc_mean"] - paper_c1) / mc1["mc_se"]
    assert z_true < 3.5, f"MC disagreed with true formula: z={z_true}"
    assert z_paper > 40.0, f"Expected massive separation from paper formula, got z={z_paper}"
    overcount_ratio = paper_c1 / true_c1
    print(
        f"[Check 1: Canonical L=12,k=2,eps=0.05] paper={paper_c1:.4f}, true={true_c1:.4f}, "
        f"MC={mc1['mc_mean']:.4f} +/- {mc1['mc_se']:.4f} (z_true={z_true:.2f}, z_paper={z_paper:.1f}, "
        f"paper/true={overcount_ratio:.4f})"
    )
    records.append(
        {
            "agent_track": "coordinator",
            "paper": "Paper IV",
            "target": "Theorem 3(b) eq:cbridge_noisy (canonical L=12, k=2, eps_br=0.05)",
            "check_type": "exact_wald_vs_mc",
            "verdict": "FLAW_CONFIRMED",
            "metric_name": "paper_to_true_compute_ratio",
            "metric_value": round(overcount_ratio, 6),
            "baseline_or_bound": 1.0,
            "script_path": "self-iterative-perplexity-paper-main/audit/coordinator_thm3_audit.py",
            "summary": (
                f"eq:cbridge_noisy uses sound trial count q0^-k instead of 1/p_pass: paper={paper_c1:.2f} vs "
                f"exact Wald={true_c1:.2f} and MC={mc1['mc_mean']:.2f}+/-{mc1['mc_se']:.2f} "
                f"(overcounts by {overcount_ratio:.4f}x)."
            ),
        }
    )
    row_ids.append(f"{task_id}-p4-thm3-cbridge-overcount")

    # 2. Extreme single-bridge boundary L=k=4, c_e2e=0, q0=0.45, eps_br=0.05
    L2, k2, q0_2, ct2, cc2, ce2, eps2 = 4, 4, 0.45, 1.0, 5.0, 0.0, 0.05
    paper_c2 = compositional_bridge_compute(L2, k2, q0_2, ct2, cc2, ce2, eps2)
    true_c2 = true_noisy_bridge_compute(L2, k2, q0_2, ct2, cc2, ce2, eps2)
    mc2 = simulate_noisy_bridge_mc(L2, k2, q0_2, ct2, cc2, ce2, eps2, n_trials=40000, seed=2027)
    z_true2 = abs(mc2["mc_mean"] - true_c2) / mc2["mc_se"]
    factor2 = 1.0 + eps2 * (q0_2 ** (-k2) - 1.0)
    assert abs(paper_c2 / true_c2 - factor2) < 1e-12
    assert z_true2 < 3.5
    print(
        f"[Check 2: Single-bridge L=k=4,c_e2e=0,eps=0.05] paper={paper_c2:.4f}, true={true_c2:.4f}, "
        f"MC={mc2['mc_mean']:.4f} +/- {mc2['mc_se']:.4f} (ratio={paper_c2/true_c2:.4f} == {factor2:.4f})"
    )
    records.append(
        {
            "agent_track": "coordinator",
            "paper": "Paper IV",
            "target": "Theorem 3(b) eq:cbridge_noisy (boundary L=k=4, c_e2e=0)",
            "check_type": "boundary_overcount_identity",
            "verdict": "FLAW_CONFIRMED",
            "metric_name": "paper_to_true_compute_ratio_L_eq_k",
            "metric_value": round(paper_c2 / true_c2, 6),
            "baseline_or_bound": 1.0,
            "script_path": "self-iterative-perplexity-paper-main/audit/coordinator_thm3_audit.py",
            "summary": (
                f"At L=k=4, c_e2e=0, true local cost is invariant to eps_br ({true_c2:.2f}, MC={mc2['mc_mean']:.2f}) "
                f"because (L/k - 1)=0, whereas eq:cbridge_noisy inflates it by {paper_c2/true_c2:.4f}x to {paper_c2:.2f}."
            ),
        }
    )
    row_ids.append(f"{task_id}-p4-thm3-single-bridge-boundary")

    # 3. Counterexample to Theorem 3(b) unconditional leftward shrinkage k*(eps_br) < k*(0)
    # Parameter set within theorem hypotheses: L=2, q0=0.45, c_tok=1, c_chk=5, c_e2e=0.
    # k*(0) = 1.0372 <= L = 2. Under paper formula, k*_paper(eps) < k*(0).
    # Under exact Wald formula, k*_true(eps) shifts STRICTLY RIGHTWARD even at eps=0.05 (1.0813 > 1.0372),
    # and at eps=0.35 both continuous optimum (1.9119 > 1.0372) and discrete optimum flip from k=1 to k=2!
    L3, q0_3, ct3, cc3, ce3 = 2, 0.45, 1.0, 5.0, 0.0
    eps3_small, eps3_flip = 0.05, 0.35
    k0_3 = optimal_bridge_chunk_sound(cc3 / ct3, q0_3)
    k_paper_3_small = float(optimal_bridge_chunk_noisy(L3, q0_3, ct3, cc3, ce3, eps3_small)["k_opt_noisy"])
    k_true_3_small = minimize_true_continuous_k(L3, q0_3, ct3, cc3, ce3, eps3_small)
    k_paper_3 = float(optimal_bridge_chunk_noisy(L3, q0_3, ct3, cc3, ce3, eps3_flip)["k_opt_noisy"])
    k_true_3 = minimize_true_continuous_k(L3, q0_3, ct3, cc3, ce3, eps3_flip)

    # Discrete check at L=2 (k=1 vs k=2) verified by independent MC at eps_br=0.35
    c_true_k1 = true_noisy_bridge_compute(L3, 1.0, q0_3, ct3, cc3, ce3, eps3_flip)
    c_true_k2 = true_noisy_bridge_compute(L3, 2.0, q0_3, ct3, cc3, ce3, eps3_flip)
    c_sound_k1 = true_noisy_bridge_compute(L3, 1.0, q0_3, ct3, cc3, ce3, 0.0)
    c_sound_k2 = true_noisy_bridge_compute(L3, 2.0, q0_3, ct3, cc3, ce3, 0.0)
    mc_k1 = simulate_noisy_bridge_mc(L3, 1, q0_3, ct3, cc3, ce3, eps3_flip, n_trials=60000, seed=2028)
    mc_k2 = simulate_noisy_bridge_mc(L3, 2, q0_3, ct3, cc3, ce3, eps3_flip, n_trials=60000, seed=2029)
    assert k0_3 < L3 and k_paper_3_small < k0_3 and k_true_3_small > k0_3
    assert k_paper_3 < k0_3 and k_true_3 > k0_3
    assert c_sound_k1 < c_sound_k2 and c_true_k2 < c_true_k1
    assert abs(mc_k1["mc_mean"] - c_true_k1) / mc_k1["mc_se"] < 3.5
    assert abs(mc_k2["mc_mean"] - c_true_k2) / mc_k2["mc_se"] < 3.5

    print(
        f"[Check 3: Rightward shift counterexample L=2,c_e2e=0,r=5,q0=0.45] "
        f"k*(0)={k0_3:.4f}; at eps=0.05: k*_paper={k_paper_3_small:.4f}, k*_true={k_true_3_small:.4f}; "
        f"at eps=0.35: k*_paper={k_paper_3:.4f}, k*_true={k_true_3:.4f} (RIGHTWARD!). "
        f"Discrete L=2: sound C(k=1)={c_sound_k1:.3f} < C(k=2)={c_sound_k2:.3f}, "
        f"noisy(0.35) exact C(k=2)={c_true_k2:.3f} (MC {mc_k2['mc_mean']:.3f}) < "
        f"C(k=1)={c_true_k1:.3f} (MC {mc_k1['mc_mean']:.3f})!"
    )
    records.append(
        {
            "agent_track": "coordinator",
            "paper": "Paper IV",
            "target": "Theorem 3(b) eq:leftward_shrinkage (L=2, c_e2e=0, r=5, q0=0.45)",
            "check_type": "adversarial_counterexample",
            "verdict": "FLAW_CONFIRMED",
            "metric_name": "k_star_true_minus_k_star_sound_at_eps035",
            "metric_value": round(k_true_3 - k0_3, 6),
            "baseline_or_bound": 0.0,
            "script_path": "self-iterative-perplexity-paper-main/audit/coordinator_thm3_audit.py",
            "summary": (
                f"Counterexample refuting unconditional k*(eps_br) < k*(0): under exact Wald cost at L=2, c_e2e=0, "
                f"k*(0)={k0_3:.4f} shifts RIGHTWARD to {k_true_3_small:.4f} at eps=0.05 and {k_true_3:.4f} at eps=0.35 "
                f"(discrete optimum flips from k=1 at sound {c_sound_k1:.2f}<{c_sound_k2:.2f} to k=2 at noisy "
                f"{c_true_k2:.2f}<{c_true_k1:.2f}, MC-verified)."
            ),
        }
    )
    row_ids.append(f"{task_id}-p4-thm3-rightward-counterexample")

    # 4. Also check canonical Paper IV L=12, c_e2e=10, eps_br=0.05: leftward shift STILL holds when L >> k and c_e2e > 0,
    # but the exact minimizer differs from the paper's reported 0.7983.
    k_paper_12 = float(optimal_bridge_chunk_noisy(12, 0.45, 1.0, 5.0, 10.0, 0.05)["k_opt_noisy"])
    k_true_12 = minimize_true_continuous_k(12, 0.45, 1.0, 5.0, 10.0, 0.05)
    print(
        f"[Check 4: Canonical L=12,c_e2e=10,eps=0.05] k*(0)={k0_3:.4f}, k*_paper={k_paper_12:.4f}, k*_true={k_true_12:.4f}"
    )
    records.append(
        {
            "agent_track": "coordinator",
            "paper": "Paper IV",
            "target": "Theorem 3(b) canonical L=12, c_e2e=10, eps_br=0.05 minimizer",
            "check_type": "exact_wald_recalibration",
            "verdict": "LIMITATION_QUANTIFIED",
            "metric_name": "k_star_true_at_L12_eps005",
            "metric_value": round(k_true_12, 6),
            "baseline_or_bound": round(k_paper_12, 6),
            "script_path": "self-iterative-perplexity-paper-main/audit/coordinator_thm3_audit.py",
            "summary": (
                f"At large L=12 with c_e2e=10, leftward shrinkage still occurs qualitatively, but the exact Wald "
                f"minimizer is k*_true={k_true_12:.4f} rather than the paper's {k_paper_12:.4f} (from k*(0)={k0_3:.4f})."
            ),
        }
    )
    row_ids.append(f"{task_id}-p4-thm3-L12-recalibration")

    if publish:
        import qualia

        receipt = asyncio.run(qualia.table("paper-audit-results").write(records, row_ids=row_ids))
        print(f"Published {len(records)} rows to paper-audit-results: {receipt}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Paper IV Theorem 3(b) noisy bridge formula.")
    parser.add_argument("--task-id", default="T-0ab00282547a")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    records = run_audit(task_id=args.task_id, publish=args.publish)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
