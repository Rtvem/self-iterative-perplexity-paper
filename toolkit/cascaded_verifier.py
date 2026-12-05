#!/usr/bin/env python3
"""Minimal Functional Cascaded Verifier & Test-Time Compute Engine (CLRA Option II/IV).

Implements Theorem 4.2(a,c) (and tab:excluded_known #8 process-verified beam search):
  - Tier-1 Deterministic Code Sandbox: AST parse + import allow/deny + isolated
    Python subprocess execution under hard timeout (`eta_FP,1 -> ~0%` for syntax/tests).
  - Tier-2 Learned PRM Scorer: pluggable callable or OpenAI-compatible local
    vLLM/SGLang/Ollama judge.
  - Distribution-free Frechet-Hoeffding Soundness Barrier diagnostics.
  - Best-of-K AND Step-Wise Process Tree Search.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Soundness Barrier & Frechet-Hoeffding Analytical Guards (Thm 4.2(a,c))
# ---------------------------------------------------------------------------

def soundness_barrier_report(
    p_L: float,
    p_F: float,
    eta_fp: float,
    eta_fn: float,
) -> Dict[str, Any]:
    """Check whether verifier (eta_fp, eta_fn) breaks or hits the Soundness Barrier."""
    eta_fp_crit = (1.0 - eta_fn) * (p_L / (1.0 - p_L)) * ((1.0 - p_F) / p_F)
    a = p_L * (1.0 - eta_fn)
    b = (1.0 - p_L) * eta_fp
    s = a + b
    asymptote = a / s if s > 0 else 0.0
    passes_barrier = eta_fp < eta_fp_crit and (eta_fp + eta_fn < 1.0)
    k_star: Optional[int] = None
    if passes_barrier and asymptote > p_F:
        denom_in = asymptote - (p_L * eta_fn / (1.0 - s))
        if denom_in > 0 and s < 1.0:
            num = math.log((asymptote - p_F) / denom_in)
            den = math.log(1.0 - s)
            k_star = max(1, math.ceil(num / den))
    return {
        "p_L": round(p_L, 4),
        "p_F": round(p_F, 4),
        "eta_fp": round(eta_fp, 4),
        "eta_fn": round(eta_fn, 4),
        "eta_fp_crit": round(eta_fp_crit, 4),
        "asymptotic_ceiling": round(asymptote, 4),
        "passes_soundness_barrier": passes_barrier,
        "K_star": k_star,
    }


def frechet_hoeffding_safe(
    p_L: float,
    p_F: float,
    eta_fp_1: float,
    eta_fn_1: float,
    eta_fp_2: float,
    eta_fn_2: float,
) -> Dict[str, Any]:
    """Check distribution-free Frechet-Hoeffding cascade immunity (Thm 4.2(c))."""
    worst_fp = min(eta_fp_1, eta_fp_2)
    worst_recall = max(0.0, 1.0 - eta_fn_1 - eta_fn_2)
    worst_crit = worst_recall * (p_L / (1.0 - p_L)) * ((1.0 - p_F) / p_F)
    return {
        "worst_case_fp": round(worst_fp, 4),
        "worst_case_crit": round(worst_crit, 4),
        "unconditionally_correlation_immune": worst_fp < worst_crit,
    }


# ---------------------------------------------------------------------------
# Tier-1 Deterministic Sandbox & Tier-2 Pluggable PRM Verifier
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    """Strip <think>...</think> blocks and extract ```python ... ``` code if present."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else cleaned).strip()


@dataclass
class SandboxResult:
    passed: bool
    reason: str
    elapsed_ms: float
    stdout: str = ""
    stderr: str = ""


class DeterministicCodeSandbox:
    """Tier-1 deterministic verifier: AST check + banned modules + isolated subprocess."""

    DEFAULT_BANNED = frozenset({"ctypes", "subprocess", "socket", "http", "urllib", "shutil", "os"})

    def __init__(
        self,
        timeout_s: float = 2.0,
        banned_imports: Optional[Sequence[str]] = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.banned = set(banned_imports) if banned_imports is not None else set(self.DEFAULT_BANNED)

    def check_ast_safety(self, code: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in self.banned:
                        return False, f"Blocked import: {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in self.banned:
                    return False, f"Blocked from-import: {top}"
        return True, "ast_ok"

    def verify(self, candidate_text: str, unit_test_harness: str) -> SandboxResult:
        t0 = time.perf_counter()
        code = extract_python_code(candidate_text)
        ok, msg = self.check_ast_safety(code)
        if not ok:
            return SandboxResult(False, msg, (time.perf_counter() - t0) * 1000.0)

        script = f"{code}\n\n# --- Tier-1 Verification Harness ---\n{unit_test_harness}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            if proc.returncode == 0:
                return SandboxResult(True, "tests_passed", dt, stdout=proc.stdout, stderr=proc.stderr)
            err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip().splitlines()[-1]
            return SandboxResult(False, err, dt, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired:
            dt = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(False, f"TimeoutExpired (>{self.timeout_s:.1f}s)", dt)


class NeuralPRMVerifier:
    """Tier-2 process/outcome scorer wrapping any Python callable or OpenAI-compatible judge."""

    def __init__(
        self,
        score_fn: Optional[Callable[[str, str], float]] = None,
        threshold: float = 0.5,
    ) -> None:
        self.score_fn = score_fn
        self.threshold = threshold

    def score(self, prompt: str, candidate: str) -> Tuple[bool, float]:
        if self.score_fn is None:
            # Structural heuristic fallback: penalize missing code / truncated <think>
            has_unclosed_think = "<think>" in candidate and "</think>" not in candidate
            s = 0.2 if has_unclosed_think else 0.85
            return s >= self.threshold, s
        val = float(self.score_fn(prompt, candidate))
        return val >= self.threshold, val


class OpenAICompatibleGenerator:
    """Zero-dependency client for local vLLM / SGLang / Ollama OpenAI endpoints."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout_s: float = 60.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def __call__(self, prompt: str, k: int, temperature: float = 0.7) -> List[str]:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "n": k,
            "temperature": temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [choice["message"]["content"] for choice in data["choices"]]


@dataclass
class CandidateResult:
    index: int
    text: str
    v1_tier1_pass: bool
    v1_reason: str
    v2_prm_pass: bool
    v2_prm_score: float
    cas_accept: bool
    joint_score: float


class CascadedTestTimeEngine:
    """Tier-1 Deterministic Sandbox + Tier-2 PRM Test-Time Cascade (Algorithm 1)."""

    def __init__(
        self,
        sandbox: Optional[DeterministicCodeSandbox] = None,
        prm: Optional[NeuralPRMVerifier] = None,
    ) -> None:
        self.sandbox = sandbox or DeterministicCodeSandbox()
        self.prm = prm or NeuralPRMVerifier()

    def solve_best_of_k(
        self,
        prompt: str,
        candidates: Sequence[str],
        unit_test_harness: str,
    ) -> Dict[str, Any]:
        """Filter K candidates sequentially through Tier-1 Sandbox -> Tier-2 PRM."""
        evaluated: List[CandidateResult] = []
        survivors: List[CandidateResult] = []
        tier1_pass_count = 0

        for idx, cand in enumerate(candidates):
            sb = self.sandbox.verify(cand, unit_test_harness)
            if sb.passed:
                tier1_pass_count += 1
                v2_ok, v2_score = self.prm.score(prompt, cand)
            else:
                v2_ok, v2_score = False, 0.0
            cas_ok = bool(sb.passed and v2_ok)
            joint = (1.0 if sb.passed else 0.0) * v2_score
            res = CandidateResult(
                index=idx,
                text=cand,
                v1_tier1_pass=sb.passed,
                v1_reason=sb.reason,
                v2_prm_pass=v2_ok,
                v2_prm_score=round(v2_score, 4),
                cas_accept=cas_ok,
                joint_score=round(joint, 4),
            )
            evaluated.append(res)
            if sb.passed:
                survivors.append(res)

        accepted = [r for r in evaluated if r.cas_accept]
        if accepted:
            selected = max(accepted, key=lambda r: r.joint_score)
            status = "CASCADE_VERIFIED"
        elif survivors:
            selected = max(survivors, key=lambda r: r.joint_score)
            status = "TIER1_ONLY_SURVIVOR"
        else:
            selected = evaluated[0]
            status = "ALL_REJECTED_FALLBACK"

        return {
            "status": status,
            "k_total": len(candidates),
            "tier1_survivors": tier1_pass_count,
            "cascade_accepted": len(accepted),
            "selected_index": selected.index,
            "selected_text": selected.text,
            "selected_score": selected.joint_score,
            "trace": [
                {
                    "index": r.index,
                    "v1_pass": r.v1_tier1_pass,
                    "v1_reason": r.v1_reason,
                    "v2_score": r.v2_prm_score,
                    "cas_accept": r.cas_accept,
                }
                for r in evaluated
            ],
        }

    def solve_stepwise_horizon(
        self,
        initial_state: str,
        step_proposer: Callable[[str, int, int], List[str]],
        step_verifiers: Sequence[Callable[[str, str], SandboxResult]],
        k_branch: int = 4,
    ) -> Dict[str, Any]:
        """H-step process-verified beam search (O(H / q_L log H), tab:excluded_known #8 / Sec. 6.2)."""
        prefix = initial_state
        step_logs: List[Dict[str, Any]] = []
        total_step_evals = 0

        for h, step_test in enumerate(step_verifiers):
            cands = step_proposer(prefix, h, k_branch)
            best_score = -1.0
            best_cand: Optional[str] = None
            tier1_hits = 0
            for c in cands:
                total_step_evals += 1
                sb = step_test(prefix, c)
                if sb.passed:
                    tier1_hits += 1
                    _, prm_sc = self.prm.score(prefix, c)
                    if prm_sc > best_score:
                        best_score = prm_sc
                        best_cand = c
            step_logs.append({
                "step": h,
                "k_generated": len(cands),
                "tier1_survivors": tier1_hits,
                "advanced": best_cand is not None,
                "best_score": round(max(0.0, best_score), 4),
            })
            if best_cand is None:
                return {
                    "solved_horizon": False,
                    "completed_steps": h,
                    "total_steps": len(step_verifiers),
                    "total_step_evals": total_step_evals,
                    "step_logs": step_logs,
                    "final_trajectory": prefix,
                }
            prefix = f"{prefix}\n{best_cand}".strip()

        return {
            "solved_horizon": True,
            "completed_steps": len(step_verifiers),
            "total_steps": len(step_verifiers),
            "total_step_evals": total_step_evals,
            "step_logs": step_logs,
            "final_trajectory": prefix,
        }


def run_demo() -> None:
    """Demonstrate why a noisy PRM alone fails Soundness and how Tier-1 Sandbox saves it."""
    prompt = "Write Python `longest_balanced_subarray(nums)` returning max length with equal 0s and 1s."
    tests = (
        "assert longest_balanced_subarray([0, 1, 0, 1]) == 4\n"
        "assert longest_balanced_subarray([0, 1, 1, 0, 1, 1, 0]) == 4\n"
        "assert longest_balanced_subarray([1, 1, 1]) == 0\n"
    )
    # Candidate 0 is a plausible-looking O(N) false positive that fools a noisy PRM (score 0.96)!
    # Candidate 1 has a SyntaxError. Candidate 2 passes all tests (PRM score 0.84).
    candidates = [
        "<think>Count pairs directly.</think>\n```python\ndef longest_balanced_subarray(nums):\n    return 2 * min(nums.count(0), nums.count(1))\n```",
        "<think>Try sliding window.</think>\n```python\ndef longest_balanced_subarray(nums)\n    return 0\n```",
        "<think>Prefix sum +/-1 with first-seen index hash map.</think>\n```python\ndef longest_balanced_subarray(nums):\n    seen = {0: -1}\n    pref = best = 0\n    for i, x in enumerate(nums):\n        pref += 1 if x == 1 else -1\n        if pref in seen:\n            best = max(best, i - seen[pref])\n        else:\n            seen[pref] = i\n    return best\n```",
    ]
    # Simulated noisy PRM that over-scores the buggy heuristic 0.96 vs valid code 0.84
    prm_scores = {candidates[0]: 0.96, candidates[1]: 0.40, candidates[2]: 0.84}
    engine = CascadedTestTimeEngine(
        sandbox=DeterministicCodeSandbox(timeout_s=2.0),
        prm=NeuralPRMVerifier(score_fn=lambda _p, c: prm_scores[c], threshold=0.5),
    )
    out = engine.solve_best_of_k(prompt, candidates, tests)
    barrier = soundness_barrier_report(p_L=0.22, p_F=0.699, eta_fp=0.01, eta_fn=0.18)
    fh = frechet_hoeffding_safe(0.22, 0.699, eta_fp_1=0.03, eta_fn_1=0.05, eta_fp_2=0.15, eta_fn_2=0.12)
    print(json.dumps({
        "soundness_barrier_check": barrier,
        "frechet_hoeffding_check": fh,
        "cascade_result": {k: v for k, v in out.items() if k != "selected_text"},
    }, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cascaded Deterministic+PRM Test-Time Compute Engine")
    parser.add_argument("--demo", action="store_true", help="Run live AST/subprocess sandbox + noisy PRM demo")
    args = parser.parse_args(argv)
    if args.demo:
        run_demo()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
