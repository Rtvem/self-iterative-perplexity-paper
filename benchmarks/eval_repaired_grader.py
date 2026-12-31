"""Greedy Qwen4 evaluation that keeps every text and finish reason, then regrades offline.

GPU part (one checkpoint per call):
  python benchmarks/eval_repaired_grader.py run --model DIR --label frozen --data math500.jsonl ...
CPU part (paired comparison of two saved ledgers):
  python benchmarks/eval_repaired_grader.py compare OUT/frozen.jsonl OUT/r3b.jsonl
"""

import argparse
import asyncio
import json
from math import comb
from pathlib import Path

from regrade_rollouts import RULES, PARSERS


def run(a):
    from transformers import AutoTokenizer
    from train_qwen4_darwin_math import format_prompts, split_math
    from train_qwen4_darwin_r8_6gen import load_manifest_items
    from vllm import LLM, SamplingParams

    if a.manifest:
        items, _ = load_manifest_items(a.data, a.manifest)
    else:
        (items,) = split_math(a.data, 0, (a.n_items,))
    tokenizer_dir = str(a.model / "tokenizer-compat")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    llm = LLM(
        model=str(a.model),
        tokenizer=tokenizer_dir,
        tokenizer_mode="hf",
        language_model_only=True,
        kv_cache_dtype="fp8",
        max_model_len=a.max_tokens + 1024,
        gpu_memory_utilization=0.85,
        max_num_seqs=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        moe_backend="cutlass",
    )
    # One generation at the largest cap: greedy prefixes give every smaller cap offline.
    params = SamplingParams(temperature=0, max_tokens=a.max_tokens, seed=0)
    outputs = llm.generate(format_prompts(tokenizer, items), params)
    a.output.mkdir(parents=True, exist_ok=True)
    with open(a.output / f"{a.label}.jsonl", "w") as f:
        for (pid, _, target), result in zip(items, outputs, strict=True):
            best = result.outputs[0]
            f.write(
                json.dumps(
                    dict(
                        problem_id=pid,
                        target=target,
                        text=best.text,
                        token_ids=list(best.token_ids),
                        completion_tokens=len(best.token_ids),
                        finish_reason=best.finish_reason,
                    )
                )
                + "\n"
            )


def exact_p(wins, losses):
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a):
    left, right = (
        {r["problem_id"]: r for r in map(json.loads, open(path))} for path in (a.first, a.second)
    )
    assert left.keys() == right.keys()
    rows = []
    for cap in a.caps:
        for rule in RULES:

            def ok(r):
                return r["completion_tokens"] <= cap and PARSERS[rule](r["text"]) == r["target"]

            pairs = [(ok(left[k]), ok(right[k])) for k in left]
            wins = sum(y and not x for x, y in pairs)
            losses = sum(x and not y for x, y in pairs)
            rows.append(
                dict(
                    pair=f"{a.first.stem} vs {a.second.stem}",
                    cap=cap,
                    rule=rule,
                    n=len(pairs),
                    first=sum(x for x, _ in pairs),
                    second=sum(y for _, y in pairs),
                    wins=wins,
                    losses=losses,
                    exact_p=exact_p(wins, losses),
                )
            )
            print(rows[-1])
    if a.capture:
        asyncio.run(capture(rows))


async def capture(rows):
    import qualia

    t = qualia.table(
        "qwen4-repaired-eval-v1",
        title="Comparaison appariée Qwen4 par plafond et règle de notation",
    )
    ids = [f"{r['pair']}-{r['cap']}-{r['rule']}" for r in rows]
    print((await t.write(rows, row_ids=ids))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    for name in ("model", "data", "output"):
        r.add_argument(f"--{name}", type=Path, required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--manifest", type=Path)
    r.add_argument("--n-items", type=int, default=300)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.set_defaults(go=run)
    c = sub.add_parser("compare")
    c.add_argument("first", type=Path)
    c.add_argument("second", type=Path)
    c.add_argument("--caps", type=int, nargs="+", default=[768, 1024, 2048, 4096])
    c.add_argument("--capture", action="store_true")
    c.set_defaults(go=compare)
    args = p.parse_args()
    args.go(args)
