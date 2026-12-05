#!/usr/bin/env python3
"""Turnkey CLRA-Local End-to-End Orchestrator, AST/BM25 Virtualizer & OpenAI Proxy.

Unifies all primitives of the CLRA-32B architecture into a single runnable local runtime:
  1. AST + BM25 Repository Context Virtualizer (Section 6.4, capped at <= 16k tokens).
  2. Speculative Draft-then-Escalate Gate (tab:excluded_known #12 Pareto condition c1/c2 < p1).
  3. Smith's Rule Ordered Verification Cascade (Theorem 4.2(a,c) & tab:excluded_known #12).
  4. Multi-Task Gittins Index Test-Time Compute Scheduler (tab:excluded_known #12).
  5. Automatic JSONL Telemetry Logging -> Finite-Sample Clopper-Pearson GO/NO-GO Audit.
  6. Stdlib ThreadingHTTPServer OpenAI-compatible proxy (`/v1/chat/completions`, `/health`).

Zero external ML dependencies required for CPU demo/proxy/orchestration (pure Python stdlib + NumPy).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

from .adaptive_ttc_scheduler import (
    GittinsTTCScheduler,
    TaskPrior,
    optimal_cascade_order,
    speculative_escalation_check,
)
from .cascaded_verifier import (
    DeterministicCodeSandbox,
    NeuralPRMVerifier,
    OpenAICompatibleGenerator,
    extract_python_code,
)
from .clra_calibrator import calibrate_jsonl

DEFAULT_SKIP_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".tox",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
})


def _tokenize_code_text(text: str) -> List[str]:
    """Split identifiers on camelCase, snake_case, and non-alphanumerics for BM25."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", s) if len(tok) >= 2]


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4.0) if text else 0


@dataclass
class CodeChunk:
    rel_path: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    text: str
    tokens_bm25: List[str] = field(repr=False)


class ASTRepoVirtualizer:
    """Zero-dependency AST + BM25 repository slicer keeping prompt context <= 16k tokens."""

    def __init__(
        self,
        repo_dir: str | Path,
        max_file_bytes: int = 250_000,
        skip_dirs: Sequence[str] = tuple(DEFAULT_SKIP_DIRS),
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.max_file_bytes = int(max_file_bytes)
        self.skip_dirs = set(skip_dirs)
        self.chunks: List[CodeChunk] = []
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_counts: List[Counter[str]] = []
        self._avg_dl: float = 1.0
        self._files_indexed: int = 0
        self.build_index()

    def build_index(self) -> None:
        self.chunks.clear()
        self._doc_freqs.clear()
        self._doc_term_counts.clear()
        self._files_indexed = 0

        if not self.repo_dir.exists():
            return

        py_files: List[Path] = []
        for path in sorted(self.repo_dir.rglob("*.py")):
            if any(part in self.skip_dirs for part in path.parts):
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
            except OSError:
                continue
            py_files.append(path)

        for path in py_files:
            try:
                src = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(path.relative_to(self.repo_dir)).replace("\\", "/")
            self._files_indexed += 1
            file_chunks = self._extract_chunks(rel, src)
            self.chunks.extend(file_chunks)

        for ch in self.chunks:
            tf = Counter(ch.tokens_bm25)
            self._doc_term_counts.append(tf)
            for term in tf:
                self._doc_freqs[term] += 1

        if self.chunks:
            self._avg_dl = sum(len(c.tokens_bm25) for c in self.chunks) / float(len(self.chunks))
        else:
            self._avg_dl = 1.0

    def _extract_chunks(self, rel_path: str, src: str) -> List[CodeChunk]:
        lines = src.splitlines()
        out: List[CodeChunk] = []
        try:
            tree = ast.parse(src)
        except SyntaxError:
            snippet = "\n".join(lines[:60])
            toks = _tokenize_code_text(f"{rel_path} {snippet}")
            out.append(CodeChunk(rel_path, "<module>", "file", 1, min(len(lines), 60), snippet, toks))
            return out

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s_ln = getattr(node, "lineno", 1)
                e_ln = getattr(node, "end_lineno", min(len(lines), s_ln + 60))
                snippet = "\n".join(lines[s_ln - 1 : min(e_ln, s_ln + 90)])
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                toks = _tokenize_code_text(f"{rel_path} {node.name} {snippet}")
                out.append(CodeChunk(rel_path, node.name, kind, s_ln, e_ln, snippet, toks))
                if isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            ms = getattr(sub, "lineno", s_ln)
                            me = getattr(sub, "end_lineno", min(len(lines), ms + 45))
                            m_snip = "\n".join(lines[ms - 1 : min(me, ms + 55)])
                            qual = f"{node.name}.{sub.name}"
                            mtoks = _tokenize_code_text(f"{rel_path} {qual} {m_snip}")
                            out.append(CodeChunk(rel_path, qual, "method", ms, me, m_snip, mtoks))

        if not out and lines:
            snippet = "\n".join(lines[:60])
            toks = _tokenize_code_text(f"{rel_path} {snippet}")
            out.append(CodeChunk(rel_path, "<module>", "file", 1, min(len(lines), 60), snippet, toks))
        return out

    def _bm25_score(self, query_terms: List[str], idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return 0.0
        tf_map = self._doc_term_counts[idx]
        dl = max(1, len(self.chunks[idx].tokens_bm25))
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = self._doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * dl / max(self._avg_dl, 1.0))
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    def retrieve(
        self,
        query: str,
        max_tokens: int = 12000,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Return bounded AST+BM25 context strictly obeying `estimated_tokens <= max_tokens`."""
        q_terms = _tokenize_code_text(query)
        if not self.chunks or not q_terms or max_tokens <= 0:
            return {
                "context": "",
                "estimated_tokens": 0,
                "chunks": [],
                "files_hit": [],
                "n_indexed": len(self.chunks),
                "files_indexed": self._files_indexed,
            }

        scored: List[Tuple[float, int]] = []
        for i in range(len(self.chunks)):
            sc = self._bm25_score(q_terms, i)
            if sc > 0.0:
                scored.append((sc, i))
        scored.sort(key=lambda x: (-x[0], x[1]))

        max_chars = max(64, int(max_tokens) * 4)
        parts: List[str] = []
        picked: List[Dict[str, Any]] = []
        files_hit: List[str] = []
        used_chars = 0

        for sc, idx in scored[: max(1, top_k * 2)]:
            if len(picked) >= top_k:
                break
            ch = self.chunks[idx]
            block = (
                f"# [{ch.kind}] {ch.rel_path}:{ch.start_line}-{ch.end_line} ({ch.symbol})\n"
                f"{ch.text}\n"
            )
            sep_len = 2 if parts else 0
            if used_chars + sep_len + len(block) > max_chars:
                if not parts and max_chars > 120:
                    trunc = block[: max_chars - 20].rstrip() + "\n# [truncated]"
                    parts.append(trunc)
                    used_chars += len(trunc)
                    picked.append({
                        "file": ch.rel_path,
                        "symbol": ch.symbol,
                        "lines": f"{ch.start_line}-{ch.end_line}",
                        "bm25": round(sc, 3),
                    })
                    if ch.rel_path not in files_hit:
                        files_hit.append(ch.rel_path)
                break
            parts.append(block)
            used_chars += sep_len + len(block)
            picked.append({
                "file": ch.rel_path,
                "symbol": ch.symbol,
                "lines": f"{ch.start_line}-{ch.end_line}",
                "bm25": round(sc, 3),
            })
            if ch.rel_path not in files_hit:
                files_hit.append(ch.rel_path)

        context = "\n".join(parts)
        return {
            "context": context,
            "estimated_tokens": _estimate_tokens(context),
            "chunks": picked,
            "files_hit": files_hit,
            "n_indexed": len(self.chunks),
            "files_indexed": self._files_indexed,
        }


@dataclass
class VerifierStage:
    """Single conditional verifier stage scheduled by Smith's Rule descending r_j / c_j."""

    name: str
    check_fn: Callable[[str, str, str], Tuple[bool, float, str]]
    reject_prob: float
    cost_ms: float


@dataclass
class CLRAEngineConfig:
    model_name: str = "CLRA-32B"
    draft_model_name: Optional[str] = None
    cost_main: float = 4.0
    cost_draft: float = 1.0
    p_draft_prior: float = 0.45
    p_main_prior: float = 0.70
    draft_attempts: int = 1
    max_k_default: int = 8
    temperature: float = 0.7
    sandbox_timeout_s: float = 2.0
    max_context_tokens: int = 12000
    jsonl_log_path: Optional[Path | str] = None
    always_speculate: bool = False


@dataclass
class CLRATask:
    task_id: str
    prompt: str
    unit_tests: str
    prior: Optional[TaskPrior] = None
    oracle_tests: Optional[str] = None
    repo_query: Optional[str] = None
    draft_prior_p: Optional[float] = None


def _estimate_think_tokens(text: str) -> int:
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if m:
        return max(1, _estimate_tokens(m.group(1)))
    if "<think>" in text:
        return max(1, _estimate_tokens(text.split("<think>", 1)[1]))
    return 0


def _call_generator(
    gen: Callable[..., Any],
    prompt: str,
    temperature: float,
    task_id: str,
    attempt_idx: int,
) -> str:
    """Invoke either standard `gen(prompt, k, temperature)` or mock generators cleanly."""
    res = gen(prompt, 1, temperature)
    if isinstance(res, str):
        return res
    if isinstance(res, Sequence) and len(res) > 0:
        return str(res[0])
    raise ValueError(f"Generator returned empty output for task={task_id}, attempt={attempt_idx}")


def _safe_calibrate(jsonl_path: Path) -> Dict[str, Any]:
    try:
        return calibrate_jsonl(jsonl_path)
    except ValueError as exc:
        return {"status": "skipped_calibration", "reason": str(exc)}


class CLRAEngine:
    """Unified CLRA-Local test-time compute orchestrator and verifier cascade."""

    def __init__(
        self,
        main_generator: Callable[..., Any],
        draft_generator: Optional[Callable[..., Any]] = None,
        sandbox: Optional[DeterministicCodeSandbox] = None,
        prm: Optional[NeuralPRMVerifier] = None,
        repo_virtualizer: Optional[ASTRepoVirtualizer] = None,
        stages: Optional[Sequence[VerifierStage]] = None,
        config: Optional[CLRAEngineConfig] = None,
    ) -> None:
        self.main_generator = main_generator
        self.draft_generator = draft_generator
        self.config = config or CLRAEngineConfig()
        self.sandbox = sandbox or DeterministicCodeSandbox(timeout_s=self.config.sandbox_timeout_s)
        self.prm = prm or NeuralPRMVerifier()
        self.repo_virtualizer = repo_virtualizer
        self._log_lock = threading.Lock()

        if stages is None:
            raw_stages = [
                VerifierStage(
                    name="AST_Syntax_Safety",
                    check_fn=self._stage_ast,
                    reject_prob=0.35,
                    cost_ms=0.1,
                ),
                VerifierStage(
                    name="UnitTests_Subprocess",
                    check_fn=self._stage_sandbox,
                    reject_prob=0.55,
                    cost_ms=5.0,
                ),
                VerifierStage(
                    name="Neural_PRM",
                    check_fn=self._stage_prm,
                    reject_prob=0.45,
                    cost_ms=40.0,
                ),
            ]
        else:
            raw_stages = list(stages)

        self.smith_plan = optimal_cascade_order(
            [{"name": s.name, "reject_prob": s.reject_prob, "cost": s.cost_ms} for s in raw_stages]
        )
        by_name = {s.name: s for s in raw_stages}
        self.stages_ordered: List[VerifierStage] = [by_name[n] for n in self.smith_plan["optimal_order"]]
        self.speculative_plan = speculative_escalation_check(
            p_draft=self.config.p_draft_prior,
            c_draft=max(self.config.cost_draft, 1e-6),
            p_big=self.config.p_main_prior,
            c_big=max(self.config.cost_main, 1e-6),
        )

    def _stage_ast(self, _prompt: str, candidate: str, _unit_tests: str) -> Tuple[bool, float, str]:
        code = extract_python_code(candidate)
        if not code:
            return False, 0.0, "empty_code"
        ok, msg = self.sandbox.check_ast_safety(code)
        return ok, (1.0 if ok else 0.0), msg

    def _stage_sandbox(self, _prompt: str, candidate: str, unit_tests: str) -> Tuple[bool, float, str]:
        if not unit_tests.strip():
            return True, 1.0, "no_unit_tests"
        sb = self.sandbox.verify(candidate, unit_tests)
        return sb.passed, (1.0 if sb.passed else 0.0), sb.reason

    def _stage_prm(self, prompt: str, candidate: str, _unit_tests: str) -> Tuple[bool, float, str]:
        ok, score = self.prm.score(prompt, candidate)
        return ok, float(score), f"prm_score={score:.4f}"

    def _build_prompt(self, prompt: str, repo_query: Optional[str]) -> Tuple[str, int]:
        if self.repo_virtualizer is None:
            return prompt, 0
        q = (repo_query if repo_query is not None else prompt).strip()
        if not q:
            return prompt, 0
        slice_res = self.repo_virtualizer.retrieve(q, max_tokens=min(self.config.max_context_tokens, 16000))
        ctx = slice_res["context"]
        if not ctx:
            return prompt, 0
        augmented = (
            "### Virtualized Repository Context (AST + BM25)\n"
            f"{ctx}\n\n"
            "### Task\n"
            f"{prompt}"
        )
        return augmented, int(slice_res["estimated_tokens"])

    def _use_draft(self, attempt_idx: int, task: Optional[CLRATask] = None) -> bool:
        if self.draft_generator is None or attempt_idx >= self.config.draft_attempts:
            return False
        if self.config.always_speculate:
            return True
        if task is not None and task.draft_prior_p is not None:
            p_eff = float(task.draft_prior_p)
            ratio = float(self.config.cost_draft) / max(float(self.config.cost_main), 1e-12)
            return ratio < p_eff
        return bool(self.speculative_plan["pareto_dominant"])

    def _step_cost(self, use_draft: bool, task: Optional[CLRATask] = None) -> float:
        base = float(task.prior.cost) if (task is not None and task.prior is not None) else float(self.config.cost_main)
        if use_draft:
            return base * (float(self.config.cost_draft) / max(float(self.config.cost_main), 1e-12))
        return base

    def verify_candidate(self, prompt: str, candidate: str, unit_tests: str) -> Dict[str, Any]:
        """Run stages sequentially in Smith's Rule order, short-circuiting on first failure."""
        t0 = time.perf_counter()
        stages_run: List[str] = []
        last_score = 1.0
        for st in self.stages_ordered:
            stages_run.append(st.name)
            ok, sc, reason = st.check_fn(prompt, candidate, unit_tests)
            last_score = sc
            if not ok:
                return {
                    "accepted": False,
                    "score": round(float(sc), 4),
                    "reject_stage": st.name,
                    "reason": reason,
                    "stages_run": stages_run,
                    "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        return {
            "accepted": True,
            "score": round(float(last_score), 4),
            "reject_stage": None,
            "reason": "cascade_verified",
            "stages_run": stages_run,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _append_telemetry(self, record: Dict[str, Any]) -> None:
        log_path = self.config.jsonl_log_path
        if log_path is None:
            return
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record) + "\n"
        with self._log_lock:
            with p.open("a", encoding="utf-8") as f:
                f.write(line)

    def draw_and_verify_once(
        self,
        task: CLRATask,
        attempt_idx: int,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate 1 sample (draft if Pareto-justified else main), run Smith cascade, log JSONL."""
        t0 = time.perf_counter()
        full_prompt, ctx_tokens = self._build_prompt(task.prompt, task.repo_query)
        temp = self.config.temperature if temperature is None else float(temperature)
        use_draft = self._use_draft(attempt_idx, task)
        gen = self.draft_generator if (use_draft and self.draft_generator is not None) else self.main_generator
        tier = "draft" if use_draft else "main"
        step_cost = self._step_cost(use_draft, task)

        text = _call_generator(gen, full_prompt, temp, task.task_id, attempt_idx)
        v_res = self.verify_candidate(task.prompt, text, task.unit_tests)

        if task.oracle_tests:
            oracle_pass = bool(self.sandbox.verify(text, task.oracle_tests).passed)
            gt_known = True
        else:
            oracle_pass = bool(v_res["accepted"])
            gt_known = False

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        think_tok = _estimate_think_tokens(text)
        rec = {
            "prompt_id": task.task_id,
            "attempt": attempt_idx,
            "passed": 1 if oracle_pass else 0,
            "verifier_passed": 1 if v_res["accepted"] else 0,
            "ground_truth_known": gt_known,
            "think_tokens": think_tok,
            "model_tier": tier,
            "cost": round(step_cost, 4),
            "latency_ms": round(elapsed_ms, 2),
            "reject_stage": v_res["reject_stage"],
            "score": v_res["score"],
        }
        self._append_telemetry(rec)
        return {
            "text": text,
            "context_tokens": ctx_tokens,
            "verification": v_res,
            "oracle_passed": oracle_pass,
            "telemetry": rec,
        }

    def solve_single(
        self,
        prompt: str,
        unit_tests: str = "",
        max_k: Optional[int] = None,
        task_id: str = "req_0",
        oracle_tests: Optional[str] = None,
        repo_query: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Solve a single prompt with speculative draft->main escalation & Smith cascade."""
        if not unit_tests.strip():
            t0 = time.perf_counter()
            full_prompt, ctx_tokens = self._build_prompt(prompt, repo_query)
            temp = self.config.temperature if temperature is None else float(temperature)
            text = _call_generator(self.main_generator, full_prompt, temp, task_id, 0)
            prm_ok, prm_score = self.prm.score(prompt, text)
            return {
                "status": "SINGLE_PASS_NO_TESTS",
                "text": text,
                "accepted": bool(prm_ok),
                "score": round(float(prm_score), 4),
                "attempts": 1,
                "total_cost": round(float(self.config.cost_main), 4),
                "tiers_used": ["main"],
                "smith_order": list(self.smith_plan["optimal_order"]),
                "context_tokens": ctx_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "trace": [],
            }

        k_lim = max(1, int(self.config.max_k_default if max_k is None else max_k))
        task = CLRATask(
            task_id=task_id,
            prompt=prompt,
            unit_tests=unit_tests,
            oracle_tests=oracle_tests,
            repo_query=repo_query,
        )

        trace: List[Dict[str, Any]] = []
        tiers_used: List[str] = []
        total_cost = 0.0
        ctx_tokens = 0
        best_text = ""
        best_score = -1.0
        accepted_result: Optional[Dict[str, Any]] = None

        for attempt in range(k_lim):
            draw = self.draw_and_verify_once(task, attempt_idx=attempt, temperature=temperature)
            ctx_tokens = max(ctx_tokens, draw["context_tokens"])
            tel = draw["telemetry"]
            ver = draw["verification"]
            total_cost += tel["cost"]
            tiers_used.append(tel["model_tier"])
            trace.append({
                "attempt": attempt,
                "tier": tel["model_tier"],
                "accepted": ver["accepted"],
                "reject_stage": ver["reject_stage"],
                "reason": ver["reason"],
                "score": ver["score"],
                "stages_run": ver["stages_run"],
            })
            if ver["score"] > best_score:
                best_score = ver["score"]
                best_text = draw["text"]
            if ver["accepted"]:
                accepted_result = draw
                break

        if accepted_result is not None:
            status = "CASCADE_VERIFIED"
            out_text = accepted_result["text"]
            out_score = accepted_result["verification"]["score"]
            accepted = True
        else:
            status = "ALL_REJECTED_FALLBACK"
            out_text = best_text
            out_score = max(0.0, best_score)
            accepted = False

        return {
            "status": status,
            "text": out_text,
            "accepted": accepted,
            "score": round(float(out_score), 4),
            "attempts": len(trace),
            "total_cost": round(total_cost, 4),
            "tiers_used": tiers_used,
            "smith_order": list(self.smith_plan["optimal_order"]),
            "context_tokens": ctx_tokens,
            "trace": trace,
        }

    def solve_batch(
        self,
        tasks: Sequence[CLRATask],
        total_budget: float,
        max_k_per_task: int = 16,
        min_marginal_index: float = 0.0,
        run_calibration: bool = True,
    ) -> Dict[str, Any]:
        """Allocate test-time compute across heterogeneous prompts using Gittins Index."""
        if not tasks:
            raise ValueError("Need at least one CLRATask")
        task_map: Dict[str, CLRATask] = {t.task_id: t for t in tasks}
        priors: List[TaskPrior] = []
        for t in tasks:
            if t.prior is not None:
                priors.append(t.prior)
            else:
                priors.append(
                    TaskPrior(t.task_id, a=1.6, b=5.7, zeta=0.10, cost=self.config.cost_main)
                )

        sched = GittinsTTCScheduler(priors, max_k_per_task=max_k_per_task)
        spent = 0.0
        total_rollouts = 0
        draft_rollouts = 0
        main_rollouts = 0
        verifier_solved: Dict[str, bool] = {t.task_id: False for t in tasks}
        oracle_solved: Dict[str, bool] = {t.task_id: False for t in tasks}
        best_solutions: Dict[str, str] = {}

        while True:
            tid = sched.next_task(min_marginal_index=min_marginal_index)
            if tid is None:
                break
            attempt = sched.failures[tid]
            next_cost = self._step_cost(self._use_draft(attempt, task_map[tid]), task_map[tid])
            if spent + next_cost > total_budget + 1e-12:
                break

            draw = self.draw_and_verify_once(task_map[tid], attempt_idx=attempt)
            tel = draw["telemetry"]
            spent += tel["cost"]
            total_rollouts += 1
            if tel["model_tier"] == "draft":
                draft_rollouts += 1
            else:
                main_rollouts += 1

            ok = bool(draw["verification"]["accepted"])
            sched.observe(tid, ok)
            if ok:
                verifier_solved[tid] = True
                best_solutions[tid] = draw["text"]
            if draw["oracle_passed"]:
                oracle_solved[tid] = True

        n_tasks = len(tasks)
        n_ver = sum(1 for v in verifier_solved.values() if v)
        n_ora = sum(1 for v in oracle_solved.values() if v)
        out: Dict[str, Any] = {
            "n_tasks": n_tasks,
            "budget_limit": round(total_budget, 4),
            "budget_used": round(spent, 4),
            "total_rollouts": total_rollouts,
            "draft_rollouts": draft_rollouts,
            "main_rollouts": main_rollouts,
            "verifier_solved": n_ver,
            "verifier_solve_rate": round(n_ver / n_tasks, 4),
            "oracle_solved": n_ora,
            "oracle_solve_rate": round(n_ora / n_tasks, 4),
            "smith_order": list(self.smith_plan["optimal_order"]),
            "speculative_pareto_dominant": bool(self.speculative_plan["pareto_dominant"]),
            "solved_task_ids": [tid for tid, ok in oracle_solved.items() if ok],
        }
        if run_calibration and self.config.jsonl_log_path is not None and Path(self.config.jsonl_log_path).is_file():
            out["calibration_audit"] = _safe_calibrate(Path(self.config.jsonl_log_path))
        return out


# ---------------------------------------------------------------------------
# OpenAI-Compatible Local HTTP Proxy Server (/v1/chat/completions, /health)
# ---------------------------------------------------------------------------

def _extract_user_prompt(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    sys_parts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "system"]
    user_parts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    body = user_parts[-1] if user_parts else str(messages[-1].get("content", ""))
    if sys_parts:
        return f"{' '.join(sys_parts)}\n\n{body}".strip()
    return body.strip()


def create_openai_proxy_server(
    host: str,
    port: int,
    engine: CLRAEngine,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer exposing OpenAI-compatible CLRA-Local routes."""

    class _CLRAProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                virt = engine.repo_virtualizer
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.config.model_name,
                    "draft_model": engine.config.draft_model_name,
                    "smith_order": list(engine.smith_plan["optimal_order"]),
                    "speculative_pareto_dominant": engine.speculative_plan["pareto_dominant"],
                    "repo_chunks_indexed": len(virt.chunks) if virt else 0,
                })
                return
            if self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": engine.config.model_name, "object": "model", "owned_by": "clra-local"}],
                })
                return
            self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body) if body else {}
                prompt = _extract_user_prompt(req.get("messages"))
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid request: {exc}"})
                return

            clra_opts = req.get("clra") if isinstance(req.get("clra"), dict) else {}
            unit_tests = str(clra_opts.get("unit_tests", ""))
            max_k = clra_opts.get("max_k")
            repo_query = clra_opts.get("repo_query")
            prompt_id = str(clra_opts.get("prompt_id", f"req_{uuid.uuid4().hex[:8]}"))
            temperature = req.get("temperature")

            res = engine.solve_single(
                prompt=prompt,
                unit_tests=unit_tests,
                max_k=int(max_k) if max_k is not None else None,
                task_id=prompt_id,
                repo_query=repo_query,
                temperature=float(temperature) if temperature is not None else None,
            )
            prompt_toks = _estimate_tokens(prompt) + int(res.get("context_tokens", 0))
            comp_toks = _estimate_tokens(res["text"])
            self._send_json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", engine.config.model_name),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "clra_meta": {
                    "status": res["status"],
                    "accepted": res["accepted"],
                    "score": res["score"],
                    "attempts": res["attempts"],
                    "total_cost": res["total_cost"],
                    "tiers_used": res["tiers_used"],
                    "smith_order": res["smith_order"],
                    "context_tokens": res["context_tokens"],
                },
            })

    return ThreadingHTTPServer((host, int(port)), _CLRAProxyHandler)


def serve_openai_proxy(host: str, port: int, engine: CLRAEngine, quiet: bool = False) -> None:
    """Serve CLRA-Local OpenAI proxy until Ctrl+C."""
    srv = create_openai_proxy_server(host, port, engine, quiet=quiet)
    print(f"CLRA-Local OpenAI proxy listening on http://{host}:{srv.server_port}/v1")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        srv.shutdown()
        srv.server_close()


def run_demo() -> Dict[str, Any]:
    """Self-contained CPU demo: AST Repo Virtualizer + Speculative 8B->32B + Smith + Gittins."""
    repo_root = Path(__file__).resolve().parent
    virtualizer = ASTRepoVirtualizer(repo_root)
    slice_check = virtualizer.retrieve("GittinsTTCScheduler optimal_cascade_order merge_lora_fisher_tsvm", max_tokens=1500)

    tasks = [
        CLRATask(
            task_id="sum_even",
            prompt="Write sum_even(nums) summing even ints.",
            unit_tests="assert sum_even([1, 2, 3, 4]) == 6\nassert sum_even([]) == 0\n",
            prior=TaskPrior("sum_even", a=3.0, b=1.5, zeta=0.05, cost=1.0),
        ),
        CLRATask(
            task_id="is_pal",
            prompt="Write is_pal(s) ignoring non-alnum case.",
            unit_tests="assert is_pal('A man, a plan, a canal: Panama') is True\nassert is_pal('abc') is False\n",
            prior=TaskPrior("is_pal", a=1.8, b=3.0, zeta=0.08, cost=1.5),
        ),
        CLRATask(
            task_id="balanced_sub",
            prompt="Write longest_balanced(nums) max subarray length with equal 0s and 1s.",
            unit_tests="assert longest_balanced([0, 1, 0, 1]) == 4\nassert longest_balanced([0, 1, 1, 0, 1, 1, 0]) == 4\n",
            prior=TaskPrior("balanced_sub", a=1.1, b=4.5, zeta=0.15, cost=2.5),
        ),
        CLRATask(
            task_id="rpn_eval",
            prompt="Write eval_rpn(tokens) evaluating reverse polish notation with trunc-zero int div.",
            unit_tests="assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['13', '5', '/']) == 2\n",
            prior=TaskPrior("rpn_eval", a=1.4, b=3.8, zeta=0.10, cost=2.0),
        ),
    ]

    solutions = {
        "sum_even": "<think>Filter x % 2 == 0.</think>\n```python\ndef sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```",
        "is_pal": "<think>Normalize alnum lower.</think>\n```python\ndef is_pal(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]\n```",
        "longest_balanced": "<think>Prefix sum +/-1 hashmap.</think>\n```python\ndef longest_balanced(nums):\n    seen = {0: -1}\n    pref = best = 0\n    for i, x in enumerate(nums):\n        pref += 1 if x == 1 else -1\n        if pref in seen:\n            best = max(best, i - seen[pref])\n        else:\n            seen[pref] = i\n    return best\n```",
        "eval_rpn": "<think>Stack evaluator.</think>\n```python\ndef eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+', '-', '*', '/'):\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a + b)\n            elif t == '-': st.append(a - b)\n            elif t == '*': st.append(a * b)\n            else: st.append(int(a / b))\n        else:\n            st.append(int(t))\n    return st[0]\n```",
    }
    calls: Dict[str, int] = {}

    def _task_body(p: str) -> str:
        return p.split("### Task\n")[-1]

    def draft_gen(prompt: str, _k: int, _t: float) -> List[str]:
        if "sum_even" in _task_body(prompt):
            return [solutions["sum_even"]]
        return ["```python\ndef broken(\n    return 0\n```"]

    def main_gen(prompt: str, _k: int, _t: float) -> List[str]:
        body = _task_body(prompt)
        for key, code in solutions.items():
            if key in body:
                calls[key] = calls.get(key, 0) + 1
                if key == "longest_balanced" and calls[key] == 1:
                    return ["```python\ndef longest_balanced(nums):\n    return 2 * min(nums.count(0), nums.count(1))\n```"]
                return [code]
        return ["```python\npass\n```"]

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "clra_demo_rollouts.jsonl"
        cfg = CLRAEngineConfig(
            model_name="CLRA-32B-mock",
            draft_model_name="CLRA-8B-draft-mock",
            cost_main=4.0,
            cost_draft=1.0,
            jsonl_log_path=log_path,
        )
        engine = CLRAEngine(
            main_generator=main_gen,
            draft_generator=draft_gen,
            repo_virtualizer=virtualizer,
            config=cfg,
        )
        batch_out = engine.solve_batch(tasks, total_budget=30.0, max_k_per_task=4, run_calibration=True)
        out = {
            "ast_virtualizer": {
                "chunks_indexed": slice_check["n_indexed"],
                "files_indexed": slice_check["files_indexed"],
                "estimated_tokens": slice_check["estimated_tokens"],
                "files_hit": slice_check["files_hit"],
            },
            "batch_summary": {k: v for k, v in batch_out.items() if k != "calibration_audit"},
            "calibration_status": (
                batch_out.get("calibration_audit", {}).get("soundness_gate", {}).get("decision")
                or batch_out.get("calibration_audit", {}).get("status", "ok")
            ),
        }
        print(json.dumps(out, indent=2))
        return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Turnkey CLRA-Local Orchestrator, AST/BM25 Virtualizer & OpenAI Proxy"
    )
    parser.add_argument("--demo", action="store_true", help="Run CPU end-to-end demo (AST + Speculative + Smith + Gittins)")
    parser.add_argument("--serve", action="store_true", help="Start OpenAI-compatible local proxy on --host:--port")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--upstream", type=str, default="http://localhost:11434/v1", help="Upstream OpenAI base URL (Ollama/vLLM/SGLang)")
    parser.add_argument("--model", type=str, default="qwen3:32b")
    parser.add_argument("--draft-model", type=str, default=None)
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--repo-dir", type=Path, default=None, help="Optional repo root for AST+BM25 context injection")
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional JSONL telemetry output path")
    parser.add_argument("--max-k", type=int, default=8)
    args = parser.parse_args(argv)

    if args.demo or not args.serve:
        run_demo()
        return 0

    main_gen = OpenAICompatibleGenerator(args.upstream, args.model, api_key=args.api_key)
    draft_gen = OpenAICompatibleGenerator(args.upstream, args.draft_model, api_key=args.api_key) if args.draft_model else None
    virt = ASTRepoVirtualizer(args.repo_dir) if args.repo_dir else None
    cfg = CLRAEngineConfig(
        model_name=args.model,
        draft_model_name=args.draft_model,
        max_k_default=args.max_k,
        jsonl_log_path=args.log_jsonl,
    )
    engine = CLRAEngine(
        main_generator=main_gen,
        draft_generator=draft_gen,
        repo_virtualizer=virt,
        config=cfg,
    )
    serve_openai_proxy(args.host, args.port, engine, quiet=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
