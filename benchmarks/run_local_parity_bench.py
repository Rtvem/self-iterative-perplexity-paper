#!/usr/bin/env python3
"""Reproducible 1-Command Local Parity Benchmark for CLRA-Local.

Compares three inference strategies at strictly matched compute budget on coding tasks
executed inside the real Tier-1 Deterministic AST/Subprocess Code Sandbox:
  1. Fixed Best-of-K (Main 32B only, uniform K draws per task, no early stopping)
  2. Naive Early-Stop (Main 32B only, uniform round-robin / cap with early stop)
  3. CLRA-Local (Gittins Index TTC Scheduler + Smith's Rule Cascade + Speculative 8B->32B)

Supports two modes:
  - `--mode mock` (default): 100% CPU-runnable simulation using real Python subprocess tests
    and realistic Beta-Bernoulli / heavy-tailed failure modes for 8B draft + 32B main.
  - `--mode openai`: runs live against any local Ollama / vLLM / SGLang OpenAI server.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toolkit.adaptive_ttc_scheduler import TaskPrior
from toolkit.cascaded_verifier import (
    DeterministicCodeSandbox,
    NeuralPRMVerifier,
    OpenAICompatibleGenerator,
)
from toolkit.clra_calibrator import calibrate_jsonl, certify_soundness_barrier
from toolkit.clra_engine import CLRAEngine, CLRAEngineConfig, CLRATask


@dataclass
class BenchmarkProblemSpec:
    task_id: str
    stratum: str
    prompt: str
    public_tests: str
    oracle_tests: str
    prior_a: float
    prior_b: float
    prior_zeta: float
    prior_cost: float
    correct_code: str
    wrong_code: str
    syntax_err_code: str
    draft_pass_prob: float
    main_pass_prob: float


BUILTIN_BENCHMARK_SPECS: List[BenchmarkProblemSpec] = [
    BenchmarkProblemSpec(
        task_id="easy_reverse_words",
        stratum="easy",
        prompt="Write Python `reverse_words(s)` reversing word order separated by single spaces.",
        public_tests="assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b c ') == 'c b a'\n",
        oracle_tests="assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b c ') == 'c b a'\nassert reverse_words('') == ''\nassert reverse_words('single') == 'single'\n",
        prior_a=3.2,
        prior_b=1.4,
        prior_zeta=0.02,
        prior_cost=2.0,
        correct_code="def reverse_words(s):\n    return ' '.join(s.split()[::-1])\n",
        wrong_code="def reverse_words(s):\n    return ' '.join(s.split(' ')[::-1])\n",
        syntax_err_code="def reverse_words(s)\n    return s\n",
        draft_pass_prob=0.60,
        main_pass_prob=0.88,
    ),
    BenchmarkProblemSpec(
        task_id="easy_is_anagram",
        stratum="easy",
        prompt="Write Python `is_anagram(a, b)` ignoring spaces and case.",
        public_tests="assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('Dormitory', 'Dirty room') is True\n",
        oracle_tests="assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('Dormitory', 'Dirty room') is True\nassert is_anagram('rat', 'car') is False\nassert is_anagram('', '   ') is True\n",
        prior_a=3.2,
        prior_b=1.4,
        prior_zeta=0.02,
        prior_cost=2.0,
        correct_code="def is_anagram(a, b):\n    return sorted(a.replace(' ', '').lower()) == sorted(b.replace(' ', '').lower())\n",
        wrong_code="def is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())\n",
        syntax_err_code="def is_anagram(a, b:\n    return False\n",
        draft_pass_prob=0.58,
        main_pass_prob=0.86,
    ),
    BenchmarkProblemSpec(
        task_id="easy_rle_encode",
        stratum="easy",
        prompt="Write Python `rle_encode(s)` compressing runs like 'aaabbc' -> '3a2b1c'.",
        public_tests="assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_encode('') == ''\nassert rle_encode('aabaa') == '2a1b2a'\n",
        oracle_tests="assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_encode('') == ''\nassert rle_encode('x') == '1x'\nassert rle_encode('aabaa') == '2a1b2a'\n",
        prior_a=3.0,
        prior_b=1.6,
        prior_zeta=0.03,
        prior_cost=2.0,
        correct_code=(
            "def rle_encode(s):\n"
            "    if not s:\n"
            "        return ''\n"
            "    out = []\n"
            "    cur, cnt = s[0], 1\n"
            "    for ch in s[1:]:\n"
            "        if ch == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append(f'{cnt}{cur}')\n"
            "            cur, cnt = ch, 1\n"
            "    out.append(f'{cnt}{cur}')\n"
            "    return ''.join(out)\n"
        ),
        wrong_code="def rle_encode(s):\n    return ''.join(f'{s.count(c)}{c}' for c in dict.fromkeys(s))\n",
        syntax_err_code="def rle_encode(s):\n    return [1\n",
        draft_pass_prob=0.52,
        main_pass_prob=0.82,
    ),
    BenchmarkProblemSpec(
        task_id="med_longest_balanced",
        stratum="medium",
        prompt="Write Python `longest_balanced(nums)` returning max contiguous subarray length with equal 0s and 1s.",
        public_tests="assert longest_balanced([0, 1, 0, 1]) == 4\nassert longest_balanced([0, 1, 1, 0, 1, 1, 0]) == 4\n",
        oracle_tests="assert longest_balanced([0, 1, 0, 1]) == 4\nassert longest_balanced([0, 1, 1, 0, 1, 1, 0]) == 4\nassert longest_balanced([1, 1, 1]) == 0\nassert longest_balanced([]) == 0\n",
        prior_a=1.8,
        prior_b=3.0,
        prior_zeta=0.08,
        prior_cost=4.0,
        correct_code=(
            "def longest_balanced(nums):\n"
            "    seen = {0: -1}\n"
            "    pref = best = 0\n"
            "    for i, x in enumerate(nums):\n"
            "        pref += 1 if x == 1 else -1\n"
            "        if pref in seen:\n"
            "            best = max(best, i - seen[pref])\n"
            "        else:\n"
            "            seen[pref] = i\n"
            "    return best\n"
        ),
        wrong_code="def longest_balanced(nums):\n    return 2 * min(nums.count(0), nums.count(1))\n",
        syntax_err_code="def longest_balanced(nums):\n    return best =\n",
        draft_pass_prob=0.18,
        main_pass_prob=0.48,
    ),
    BenchmarkProblemSpec(
        task_id="med_merge_intervals",
        stratum="medium",
        prompt="Write Python `merge_intervals(intervals)` merging overlapping [start, end] pairs.",
        public_tests="assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]\nassert merge_intervals([[5, 7], [1, 5]]) == [[1, 7]]\n",
        oracle_tests="assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]\nassert merge_intervals([[5, 7], [1, 5]]) == [[1, 7]]\nassert merge_intervals([]) == []\nassert merge_intervals([[1, 4], [2, 3]]) == [[1, 4]]\n",
        prior_a=1.9,
        prior_b=2.8,
        prior_zeta=0.07,
        prior_cost=4.0,
        correct_code=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    pts = sorted([list(x) for x in intervals])\n"
            "    out = [pts[0]]\n"
            "    for s, e in pts[1:]:\n"
            "        if s <= out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        ),
        wrong_code="def merge_intervals(intervals):\n    return sorted(intervals)\n",
        syntax_err_code="def merge_intervals(intervals)\n    return []\n",
        draft_pass_prob=0.22,
        main_pass_prob=0.52,
    ),
    BenchmarkProblemSpec(
        task_id="med_eval_rpn",
        stratum="medium",
        prompt="Write Python `eval_rpn(tokens)` evaluating Reverse Polish Notation with trunc-zero int division.",
        public_tests="assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['13', '-5', '/']) == -2\n",
        oracle_tests="assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['13', '-5', '/']) == -2\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6\n",
        prior_a=1.8,
        prior_b=3.0,
        prior_zeta=0.08,
        prior_cost=4.0,
        correct_code=(
            "def eval_rpn(tokens):\n"
            "    st = []\n"
            "    for t in tokens:\n"
            "        if t in ('+', '-', '*', '/'):\n"
            "            b, a = st.pop(), st.pop()\n"
            "            if t == '+': st.append(a + b)\n"
            "            elif t == '-': st.append(a - b)\n"
            "            elif t == '*': st.append(a * b)\n"
            "            else: st.append(int(a / b))\n"
            "        else:\n"
            "            st.append(int(t))\n"
            "    return st[0]\n"
        ),
        wrong_code=(
            "def eval_rpn(tokens):\n"
            "    st = []\n"
            "    for t in tokens:\n"
            "        if t in ('+', '-', '*', '/'):\n"
            "            b, a = st.pop(), st.pop()\n"
            "            st.append(a // b if t == '/' else eval(f'{a}{t}{b}'))\n"
            "        else:\n"
            "            st.append(int(t))\n"
            "    return st[0]\n"
        ),
        syntax_err_code="def eval_rpn(tokens):\n    st = [\n",
        draft_pass_prob=0.20,
        main_pass_prob=0.50,
    ),
    BenchmarkProblemSpec(
        task_id="med_valid_brackets",
        stratum="medium",
        prompt="Write Python `valid_brackets(s)` validating nested (), [], {}.",
        public_tests="assert valid_brackets('({[]})') is True\nassert valid_brackets('([)]') is False\n",
        oracle_tests="assert valid_brackets('({[]})') is True\nassert valid_brackets('([)]') is False\nassert valid_brackets('') is True\nassert valid_brackets('(((') is False\n",
        prior_a=2.0,
        prior_b=2.6,
        prior_zeta=0.06,
        prior_cost=4.0,
        correct_code=(
            "def valid_brackets(s):\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    st = []\n"
            "    for c in s:\n"
            "        if c in '([{':\n"
            "            st.append(c)\n"
            "        elif c in pairs:\n"
            "            if not st or st.pop() != pairs[c]:\n"
            "                return False\n"
            "    return not st\n"
        ),
        wrong_code="def valid_brackets(s):\n    return s.count('(') == s.count(')') and s.count('[') == s.count(']')\n",
        syntax_err_code="def valid_brackets(s):\n    return {)\n",
        draft_pass_prob=0.24,
        main_pass_prob=0.55,
    ),
    BenchmarkProblemSpec(
        task_id="hard_min_edit_distance",
        stratum="hard",
        prompt="Write Python `min_edit_distance(a, b)` returning Levenshtein edit distance.",
        public_tests="assert min_edit_distance('horse', 'ros') == 3\nassert min_edit_distance('intention', 'execution') == 5\n",
        oracle_tests="assert min_edit_distance('horse', 'ros') == 3\nassert min_edit_distance('intention', 'execution') == 5\nassert min_edit_distance('', 'abc') == 3\nassert min_edit_distance('abc', 'abc') == 0\n",
        prior_a=1.1,
        prior_b=4.2,
        prior_zeta=0.18,
        prior_cost=6.0,
        correct_code=(
            "def min_edit_distance(a, b):\n"
            "    m, n = len(a), len(b)\n"
            "    dp = list(range(n + 1))\n"
            "    for i in range(1, m + 1):\n"
            "        prev, dp[0] = dp[0], i\n"
            "        for j in range(1, n + 1):\n"
            "            cur = dp[j]\n"
            "            if a[i - 1] == b[j - 1]:\n"
            "                dp[j] = prev\n"
            "            else:\n"
            "                dp[j] = 1 + min(prev, dp[j], dp[j - 1])\n"
            "            prev = cur\n"
            "    return dp[n]\n"
        ),
        wrong_code="def min_edit_distance(a, b):\n    return abs(len(a) - len(b))\n",
        syntax_err_code="def min_edit_distance(a, b):\n    dp = [range(\n",
        draft_pass_prob=0.05,
        main_pass_prob=0.28,
    ),
    BenchmarkProblemSpec(
        task_id="hard_toposort_kahn",
        stratum="hard",
        prompt="Write Python `kahn_toposort(n, edges)` returning lex-smallest topological order of 0..n-1, or [] on cycle.",
        public_tests="assert kahn_toposort(4, [(1, 0), (2, 0), (3, 1)]) == [2, 3, 1, 0]\nassert kahn_toposort(2, [(0, 1), (1, 0)]) == []\n",
        oracle_tests="assert kahn_toposort(4, [(1, 0), (2, 0), (3, 1)]) == [2, 3, 1, 0]\nassert kahn_toposort(2, [(0, 1), (1, 0)]) == []\nassert kahn_toposort(3, []) == [0, 1, 2]\n",
        prior_a=1.1,
        prior_b=4.5,
        prior_zeta=0.22,
        prior_cost=6.0,
        correct_code=(
            "import heapq\n"
            "def kahn_toposort(n, edges):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    h = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(h)\n"
            "    order = []\n"
            "    while h:\n"
            "        u = heapq.heappop(h)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(h, v)\n"
            "    return order if len(order) == n else []\n"
        ),
        wrong_code="def kahn_toposort(n, edges):\n    return list(range(n))\n",
        syntax_err_code="import heapq\ndef kahn_toposort(n, edges):\n    return [for x]\n",
        draft_pass_prob=0.04,
        main_pass_prob=0.26,
    ),
    BenchmarkProblemSpec(
        task_id="hard_dijkstra_shortest",
        stratum="hard",
        prompt="Write Python `shortest_paths(n, edges, src)` returning shortest path lengths (-1 unreachable) for weighted directed edges (u, v, w).",
        public_tests="assert shortest_paths(4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1)], 0) == [0, 3, 1, 4]\n",
        oracle_tests="assert shortest_paths(4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1)], 0) == [0, 3, 1, 4]\nassert shortest_paths(3, [(0, 1, 2)], 0) == [0, 2, -1]\n",
        prior_a=1.1,
        prior_b=4.5,
        prior_zeta=0.22,
        prior_cost=6.0,
        correct_code=(
            "import heapq\n"
            "def shortest_paths(n, edges, src):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "    dist = [-1] * n\n"
            "    dist[src] = 0\n"
            "    h = [(0, src)]\n"
            "    while h:\n"
            "        d, u = heapq.heappop(h)\n"
            "        if d > dist[u]:\n"
            "            continue\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if dist[v] == -1 or nd < dist[v]:\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(h, (nd, v))\n"
            "    return dist\n"
        ),
        wrong_code="def shortest_paths(n, edges, src):\n    return [0 if i == src else -1 for i in range(n)]\n",
        syntax_err_code="import heapq\ndef shortest_paths(n, edges, src)\n    pass\n",
        draft_pass_prob=0.04,
        main_pass_prob=0.25,
    ),
    BenchmarkProblemSpec(
        task_id="ext_lru_cache_trace",
        stratum="extreme",
        prompt="Write Python `run_lru(capacity, ops)` executing ('put', k, v) and ('get', k) ops and returning get outputs (-1 on miss).",
        public_tests="assert run_lru(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('get', 3)]) == [1, -1, 3]\n",
        oracle_tests="assert run_lru(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('get', 3)]) == [1, -1, 3]\nassert run_lru(0, [('put', 1, 1), ('get', 1)]) == [-1]\n",
        prior_a=0.70,
        prior_b=5.5,
        prior_zeta=0.45,
        prior_cost=10.0,
        correct_code=(
            "from collections import OrderedDict\n"
            "def run_lru(capacity, ops):\n"
            "    od = OrderedDict()\n"
            "    out = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            k = op[1]\n"
            "            if k not in od:\n"
            "                out.append(-1)\n"
            "            else:\n"
            "                od.move_to_end(k)\n"
            "                out.append(od[k])\n"
            "        else:\n"
            "            _, k, v = op\n"
            "            if capacity <= 0:\n"
            "                continue\n"
            "            if k in od:\n"
            "                od.move_to_end(k)\n"
            "                od[k] = v\n"
            "            else:\n"
            "                if len(od) >= capacity:\n"
            "                    od.popitem(last=False)\n"
            "                od[k] = v\n"
            "    return out\n"
        ),
        wrong_code="def run_lru(capacity, ops):\n    d = {}\n    out = []\n    for op in ops:\n        if op[0] == 'get': out.append(d.get(op[1], -1))\n        else: d[op[1]] = op[2]\n    return out\n",
        syntax_err_code="from collections import OrderedDict\ndef run_lru(capacity, ops:\n    return []\n",
        draft_pass_prob=0.01,
        main_pass_prob=0.12,
    ),
    BenchmarkProblemSpec(
        task_id="ext_weighted_intervals",
        stratum="extreme",
        prompt="Write Python `max_interval_weight(intervals)` for non-overlapping [start, end, weight] intervals.",
        public_tests="assert max_interval_weight([[1, 3, 50], [2, 4, 10], [3, 5, 40], [3, 6, 70]]) == 120\n",
        oracle_tests="assert max_interval_weight([[1, 3, 50], [2, 4, 10], [3, 5, 40], [3, 6, 70]]) == 120\nassert max_interval_weight([]) == 0\n",
        prior_a=0.70,
        prior_b=5.5,
        prior_zeta=0.48,
        prior_cost=10.0,
        correct_code=(
            "from bisect import bisect_right\n"
            "def max_interval_weight(intervals):\n"
            "    if not intervals:\n"
            "        return 0\n"
            "    jobs = sorted(intervals, key=lambda x: x[1])\n"
            "    ends = [j[1] for j in jobs]\n"
            "    dp = [0] * (len(jobs) + 1)\n"
            "    for i, (s, _e, w) in enumerate(jobs, start=1):\n"
            "        p = bisect_right(ends, s, 0, i - 1)\n"
            "        dp[i] = max(dp[i - 1], w + dp[p])\n"
            "    return dp[-1]\n"
        ),
        wrong_code="def max_interval_weight(intervals):\n    return max((w for _, _, w in intervals), default=0)\n",
        syntax_err_code="from bisect import bisect_right\ndef max_interval_weight(:\n    return 0\n",
        draft_pass_prob=0.01,
        main_pass_prob=0.10,
    ),
]


def _sample_latent_probs(
    specs: Sequence[BenchmarkProblemSpec],
    tasks: Sequence[CLRATask],
    seed: int = 2026,
) -> Dict[str, Tuple[float, float]]:
    """Sample shared per-task latent pass probabilities (draft, main) with zero-support zeta."""
    rng = np.random.default_rng(seed)
    by_prefix = {s.task_id: s for s in specs}
    probs: Dict[str, Tuple[float, float]] = {}
    for t in tasks:
        base_id = t.task_id.split("__r", 1)[0]
        sp = by_prefix.get(base_id, specs[0])
        if rng.random() < sp.prior_zeta:
            probs[t.task_id] = (0.0, 0.0)
        else:
            th_main = float(rng.beta(sp.prior_a, sp.prior_b))
            prior_mean = sp.prior_a / (sp.prior_a + sp.prior_b)
            if sp.draft_pass_prob > 0.02:
                th_draft = min(0.95, min(th_main, sp.draft_pass_prob * (th_main / max(prior_mean, 0.1))))
            else:
                th_draft = 0.0
            probs[t.task_id] = (th_draft, th_main)
    return probs


def _make_mock_generators(
    specs: Sequence[BenchmarkProblemSpec],
    latent_probs: Dict[str, Tuple[float, float]],
    seed: int = 2026,
    syntax_err_rate: float = 0.20,
) -> Tuple[Callable[[str, int, float], List[str]], Callable[[str, int, float], List[str]]]:
    """Build reproducible per-(task, tier, call) generators for apples-to-apples comparison."""
    by_prefix = {s.task_id: s for s in specs}
    task_ids_sorted = sorted(latent_probs.keys(), key=len, reverse=True)
    call_counts: Dict[Tuple[str, str], int] = {}

    def _identify_task(prompt: str) -> Tuple[str, BenchmarkProblemSpec]:
        for tid in task_ids_sorted:
            if f"[{tid}]" in prompt or tid in prompt:
                sp = by_prefix.get(tid.split("__r", 1)[0], specs[0])
                return tid, sp
        return specs[0].task_id, specs[0]

    def _draw_one(prompt: str, tier: str) -> str:
        tid, sp = _identify_task(prompt)
        key = (tid, tier)
        idx = call_counts.get(key, 0)
        call_counts[key] = idx + 1
        h = zlib.crc32(f"{seed}:{tid}:{tier}:{idx}".encode("utf-8"))
        local_rng = np.random.default_rng(h)
        p_pass = latent_probs[tid][0] if tier == "draft" else latent_probs[tid][1]
        if float(local_rng.random()) < p_pass:
            return f"<think>Verified step-by-step plan for {tid}.</think>\n```python\n{sp.correct_code}```"
        if float(local_rng.random()) < syntax_err_rate:
            return f"<think>Drafting solution.</think>\n```python\n{sp.syntax_err_code}```"
        return f"<think>Attempt for {tid}.</think>\n```python\n{sp.wrong_code}```"

    def draft_gen(prompt: str, k: int = 1, _temp: float = 0.7) -> List[str]:
        return [_draw_one(prompt, "draft") for _ in range(max(1, k))]

    def main_gen(prompt: str, k: int = 1, _temp: float = 0.7) -> List[str]:
        return [_draw_one(prompt, "main") for _ in range(max(1, k))]

    return draft_gen, main_gen


def _load_tasks_jsonl(path: Path) -> List[CLRATask]:
    tasks: List[CLRATask] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        tid = str(obj["task_id"])
        prior = TaskPrior(
            task_id=tid,
            a=float(obj.get("a", 1.6)),
            b=float(obj.get("b", 5.7)),
            zeta=float(obj.get("zeta", 0.1)),
            cost=float(obj.get("cost", 4.0)),
        )
        tasks.append(
            CLRATask(
                task_id=tid,
                prompt=str(obj["prompt"]),
                unit_tests=str(obj.get("unit_tests", "")),
                oracle_tests=obj.get("oracle_tests"),
                prior=prior,
            )
        )
    if not tasks:
        raise ValueError(f"No tasks loaded from {path}")
    return tasks


def _expand_tasks(
    specs: Sequence[BenchmarkProblemSpec],
    repeats: int,
) -> List[CLRATask]:
    tasks: List[CLRATask] = []
    for rep in range(repeats):
        for sp in specs:
            tid = f"{sp.task_id}__r{rep}" if repeats > 1 else sp.task_id
            prior = TaskPrior(
                task_id=tid,
                a=sp.prior_a,
                b=sp.prior_b,
                zeta=sp.prior_zeta,
                cost=float(sp.prior_cost),
            )
            tasks.append(
                CLRATask(
                    task_id=tid,
                    prompt=f"[{tid}] {sp.prompt}",
                    unit_tests=sp.public_tests,
                    oracle_tests=sp.oracle_tests,
                    prior=prior,
                    draft_prior_p=sp.draft_pass_prob,
                )
            )
    return tasks


def _run_fixed_best_of_k(
    engine: CLRAEngine,
    tasks: Sequence[CLRATask],
    k_per_task: int,
    rollout_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fixed Best-of-K baseline using main generator only without early stopping."""
    t0 = time.perf_counter()
    spent = 0.0
    total_rollouts = 0
    solved_oracle = 0
    solved_verifier = 0
    records: List[str] = []

    for task in tasks:
        task_cost = float(task.prior.cost) if task.prior is not None else float(engine.config.cost_main)
        task_v_ok = False
        task_o_ok = False
        for idx in range(max(1, k_per_task)):
            cand = engine.main_generator(task.prompt, 1, engine.config.temperature)[0]
            ver = engine.verify_candidate(task.prompt, cand, task.unit_tests)
            o_ok = bool(engine.sandbox.verify(cand, task.oracle_tests).passed) if task.oracle_tests else bool(ver["accepted"])
            v_ok = bool(ver["accepted"])
            spent += task_cost
            total_rollouts += 1
            if v_ok:
                task_v_ok = True
            if o_ok:
                task_o_ok = True
            records.append(json.dumps({
                "prompt_id": task.task_id,
                "passed": 1 if o_ok else 0,
                "verifier_passed": 1 if v_ok else 0,
            }))
        if task_v_ok:
            solved_verifier += 1
        if task_o_ok:
            solved_oracle += 1

    if rollout_log_path is not None:
        rollout_log_path.parent.mkdir(parents=True, exist_ok=True)
        rollout_log_path.write_text("\n".join(records) + "\n", encoding="utf-8")

    n = max(1, len(tasks))
    return {
        "strategy": f"Fixed Best-of-{k_per_task} (Main only)",
        "n_tasks": len(tasks),
        "solved": solved_oracle,
        "solve_rate": round(solved_oracle / n, 4),
        "verifier_solve_rate": round(solved_verifier / n, 4),
        "total_cost": round(spent, 2),
        "cost_per_solved": round(spent / max(solved_oracle, 1), 2),
        "total_rollouts": total_rollouts,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _run_naive_early_stop(
    engine: CLRAEngine,
    tasks: Sequence[CLRATask],
    total_budget: float,
    max_cap: int = 16,
) -> Dict[str, Any]:
    """Naive uniform round-robin early-stop baseline using main model only at matched budget."""
    t0 = time.perf_counter()
    spent = 0.0
    total_rollouts = 0
    ver_done: Dict[str, bool] = {t.task_id: False for t in tasks}
    ora_done: Dict[str, bool] = {t.task_id: False for t in tasks}

    for _round in range(max_cap):
        progressed = False
        for task in tasks:
            if ver_done[task.task_id]:
                continue
            task_cost = float(task.prior.cost) if task.prior is not None else float(engine.config.cost_main)
            if spent + task_cost > total_budget + 1e-12:
                continue
            progressed = True
            cand = engine.main_generator(task.prompt, 1, engine.config.temperature)[0]
            ver = engine.verify_candidate(task.prompt, cand, task.unit_tests)
            o_ok = bool(engine.sandbox.verify(cand, task.oracle_tests).passed) if task.oracle_tests else bool(ver["accepted"])
            spent += task_cost
            total_rollouts += 1
            if ver["accepted"]:
                ver_done[task.task_id] = True
            if o_ok:
                ora_done[task.task_id] = True
        if not progressed:
            break

    solved_oracle = sum(1 for v in ora_done.values() if v)
    solved_ver = sum(1 for v in ver_done.values() if v)
    n = max(1, len(tasks))
    return {
        "strategy": "Naive Early-Stop (Main only)",
        "n_tasks": len(tasks),
        "solved": solved_oracle,
        "solve_rate": round(solved_oracle / n, 4),
        "verifier_solve_rate": round(solved_ver / n, 4),
        "total_cost": round(spent, 2),
        "cost_per_solved": round(spent / max(solved_oracle, 1), 2),
        "total_rollouts": total_rollouts,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_benchmark(
    mode: str = "mock",
    base_url: str = "http://localhost:11434/v1",
    model: str = "qwen3:32b",
    draft_model: Optional[str] = "qwen3:8b",
    api_key: str = "EMPTY",
    tasks_path: Optional[Path] = None,
    budget_per_task: float = 10.0,
    repeats: int = 2,
    seed: int = 2026,
    rollouts_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute full head-to-head parity benchmark and calibration audit."""
    cost_draft = 1.0
    cost_main = 4.0

    if tasks_path is not None:
        tasks = _load_tasks_jsonl(tasks_path)
    else:
        tasks = _expand_tasks(BUILTIN_BENCHMARK_SPECS, repeats=max(1, repeats))

    total_budget = float(budget_per_task) * len(tasks)
    single_pass_cost = sum(float(t.prior.cost) if t.prior is not None else cost_main for t in tasks)
    k_fixed = max(1, int(round(total_budget / max(single_pass_cost, 1e-9))))

    if mode == "mock":
        latent_probs = _sample_latent_probs(BUILTIN_BENCHMARK_SPECS, tasks, seed=seed)
        _, main_gen_fixed = _make_mock_generators(BUILTIN_BENCHMARK_SPECS, latent_probs, seed=seed)
        _, main_gen_naive = _make_mock_generators(BUILTIN_BENCHMARK_SPECS, latent_probs, seed=seed)
        draft_gen_clra, main_gen_clra = _make_mock_generators(BUILTIN_BENCHMARK_SPECS, latent_probs, seed=seed)
        model_label = "CLRA-32B-mock"
        draft_label = "CLRA-8B-draft-mock"
    elif mode == "openai":
        main_gen = OpenAICompatibleGenerator(base_url=base_url, model=model, api_key=api_key)
        draft_gen = OpenAICompatibleGenerator(base_url=base_url, model=draft_model, api_key=api_key) if draft_model else None
        main_gen_fixed = main_gen
        main_gen_naive = main_gen
        main_gen_clra = main_gen
        draft_gen_clra = draft_gen
        model_label = model
        draft_label = draft_model
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    sandbox = DeterministicCodeSandbox(timeout_s=2.0)
    prm = NeuralPRMVerifier()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        base_log = tmp_root / "fixed_baseline_rollouts.jsonl"
        clra_log = rollouts_out if rollouts_out is not None else (tmp_root / "clra_rollouts.jsonl")
        if clra_log.exists():
            clra_log.unlink()

        fixed_engine = CLRAEngine(
            main_generator=main_gen_fixed,
            draft_generator=None,
            sandbox=sandbox,
            prm=prm,
            config=CLRAEngineConfig(model_name=model_label, cost_main=cost_main),
        )
        naive_engine = CLRAEngine(
            main_generator=main_gen_naive,
            draft_generator=None,
            sandbox=sandbox,
            prm=prm,
            config=CLRAEngineConfig(model_name=model_label, cost_main=cost_main),
        )
        res_fixed = _run_fixed_best_of_k(fixed_engine, tasks, k_per_task=k_fixed, rollout_log_path=base_log)
        res_naive = _run_naive_early_stop(naive_engine, tasks, total_budget=total_budget, max_cap=16)

        t_clra = time.perf_counter()
        clra_engine = CLRAEngine(
            main_generator=main_gen_clra,
            draft_generator=draft_gen_clra,
            sandbox=sandbox,
            prm=prm,
            config=CLRAEngineConfig(
                model_name=model_label,
                draft_model_name=draft_label,
                cost_main=cost_main,
                cost_draft=cost_draft,
                jsonl_log_path=clra_log,
            ),
        )
        batch_clra = clra_engine.solve_batch(tasks, total_budget=total_budget, max_k_per_task=16, run_calibration=False)
        wall_clra = round(time.perf_counter() - t_clra, 2)

        solved_clra = int(batch_clra["oracle_solved"])
        res_clra = {
            "strategy": "CLRA-Local (Gittins + Smith + 8B->32B)",
            "n_tasks": len(tasks),
            "solved": solved_clra,
            "solve_rate": batch_clra["oracle_solve_rate"],
            "verifier_solve_rate": batch_clra["verifier_solve_rate"],
            "total_cost": round(float(batch_clra["budget_used"]), 2),
            "cost_per_solved": round(float(batch_clra["budget_used"]) / max(solved_clra, 1), 2),
            "total_rollouts": int(batch_clra["total_rollouts"]),
            "draft_rollouts": int(batch_clra["draft_rollouts"]),
            "main_rollouts": int(batch_clra["main_rollouts"]),
            "wall_s": wall_clra,
        }

        cal_base = calibrate_jsonl(base_log) if k_fixed >= 2 else {"status": "skipped_k_lt_2"}
        # Compute Soundness Gate counts across CLRA telemetry
        clra_lines = [json.loads(ln) for ln in clra_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_p_pass = sum(r["passed"] for r in clra_lines)
        n_p_total = len(clra_lines)
        n_invalid = sum(1 for r in clra_lines if r["passed"] == 0)
        n_valid = sum(1 for r in clra_lines if r["passed"] == 1)
        n_fp = sum(1 for r in clra_lines if r["passed"] == 0 and r["verifier_passed"] == 1)
        n_fn = sum(1 for r in clra_lines if r["passed"] == 1 and r["verifier_passed"] == 0)
        gate_clra = certify_soundness_barrier(
            n_p_pass=n_p_pass,
            n_p_total=n_p_total,
            n_fp=n_fp,
            n_invalid=max(1, n_invalid),
            n_fn=n_fn,
            n_valid=max(1, n_valid),
            p_F=0.699,
        )

    return {
        "mode": mode,
        "scope_note": (
            "CPU DeterministicCodeSandbox execution with calibrated stochastic 8B/32B mock generators"
            if mode == "mock"
            else f"Live OpenAI endpoint ({base_url}, model={model}, draft={draft_model})"
        ),
        "n_tasks": len(tasks),
        "budget_per_task": budget_per_task,
        "total_budget": round(total_budget, 2),
        "smith_order": list(clra_engine.smith_plan["optimal_order"]),
        "speculative_pareto_dominant": bool(clra_engine.speculative_plan["pareto_dominant"]),
        "results": [res_fixed, res_naive, res_clra],
        "baseline_calibration": {
            "rho_unbiased": cal_base.get("base_correlation", {}).get("rho_unbiased"),
            "a_power_law": cal_base.get("base_correlation", {}).get("a_power_law"),
        },
        "clra_soundness_audit": {
            "decision": gate_clra["decision"],
            "n_fp": n_fp,
            "n_invalid": n_invalid,
            "eta_fp_ucb": gate_clra["certified_bounds"]["eta_fp_ucb"],
            "eta_fp_crit_lcb": gate_clra["certified_bounds"]["eta_fp_crit_lcb"],
        },
    }


def render_markdown_report(rep: Dict[str, Any]) -> str:
    lines = [
        f"## CLRA-Local Parity Benchmark (`mode={rep['mode']}`)",
        "",
        f"- **Scope:** {rep['scope_note']}",
        f"- **Tasks:** `{rep['n_tasks']}` | **Matched Compute Budget:** `{rep['total_budget']}` (`{rep['budget_per_task']}` / task)",
        f"- **Smith Cascade Order:** `{' -> '.join(rep['smith_order'])}` | **Speculative Pareto Gate (`c1/c2 < p1`):** `{rep['speculative_pareto_dominant']}`",
        "",
        "| Strategy | Solved | Accuracy | Total Cost | Cost / Solved | Rollouts | Wall (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rep["results"]:
        acc_pct = f"{100.0 * r['solve_rate']:.1f}%"
        lines.append(
            f"| {r['strategy']} | {r['solved']}/{r['n_tasks']} | {acc_pct} | {r['total_cost']} | {r['cost_per_solved']} | {r['total_rollouts']} | {r['wall_s']}s |"
        )
    cal = rep["baseline_calibration"]
    sg = rep["clra_soundness_audit"]
    lines.extend([
        "",
        f"- **ANOVA Intra-Class Correlation (Baseline):** `rho_unbiased={cal.get('rho_unbiased')}`, `a={cal.get('a_power_law')}`",
        f"- **Tier-1+2 Cascade Audit:** `n_fp={sg['n_fp']}/{sg['n_invalid']}`, `eta_fp_ucb={sg['eta_fp_ucb']}` vs `crit_lcb={sg['eta_fp_crit_lcb']}`, `Clopper-Pearson Decision={sg['decision']}`",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible 1-Command CLRA-Local Parity Benchmark")
    parser.add_argument("--mode", choices=["mock", "openai"], default="mock")
    parser.add_argument("--base-url", type=str, default="http://localhost:11434/v1")
    parser.add_argument("--model", type=str, default="qwen3:32b")
    parser.add_argument("--draft-model", type=str, default="qwen3:8b")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--tasks", type=Path, default=None, help="Optional custom JSONL task file")
    parser.add_argument("--budget-per-task", type=float, default=10.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rollouts-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    rep = run_benchmark(
        mode=args.mode,
        base_url=args.base_url,
        model=args.model,
        draft_model=args.draft_model,
        api_key=args.api_key,
        tasks_path=args.tasks,
        budget_per_task=args.budget_per_task,
        repeats=args.repeats,
        seed=args.seed,
        rollouts_out=args.rollouts_out,
    )
    md = render_markdown_report(rep)
    print(md)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
