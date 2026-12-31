"""Split archived Qwen4 failures into unfinished, wrong and unparsed answers.

Rollouts keep their text, so a wrong final integer can be told apart from a missing
one. Evaluation ledgers keep only a length and a pass flag; there a failure is
classified as ``at cap`` when its length is within 4 tokens of the token limit.
"""

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from regrade_rollouts import ROUNDS, archived as vote

EVALS = {
    "holdout-200": ("qwen4-star-eval200-rtx", 768),
    "math500-300": ("qwen4-star-ood-math500", 1024),
}


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rollouts(audit):
    out = []
    for name, (folder, policy) in ROUNDS.items():
        rows = read(audit / folder / "rollouts.jsonl")
        cap = max(r["completion_tokens"] for r in rows)
        fails = [r for r in rows if not r["passed"]]
        wrong = [r for r in fails if vote(r["text"]) is not None]
        rest = [r for r in fails if vote(r["text"]) is None]
        at_cap = [r for r in rest if r["completion_tokens"] >= cap - 4]
        boxed = [r for r in rest if r["completion_tokens"] < cap - 4 and "\\boxed{" in r["text"]]
        out.append(
            dict(
                source=name,
                policy=policy,
                n=len(rows),
                longest=cap,
                passed=len(rows) - len(fails),
                wrong_integer=len(wrong),
                unparsed_at_cap=len(at_cap),
                other_boxed=len(boxed),
                other=len(rest) - len(at_cap) - len(boxed),
            )
        )
    return out


def evaluations(audit):
    out = []
    for name, (folder, cap) in EVALS.items():
        groups = defaultdict(dict)
        for r in read(audit / folder / "problem_results.jsonl"):
            groups[r["measurement"]][r["problem_id"]] = r
        for label, items in groups.items():
            rows = list(items.values())
            done = [r for r in rows if r["completion_tokens"] < cap - 4]
            out.append(
                dict(
                    source=name,
                    policy=label,
                    n=len(rows),
                    cap=cap,
                    passed=sum(r["passed"] for r in rows),
                    failed_at_cap=sum(
                        not r["passed"] and r["completion_tokens"] >= cap - 4 for r in rows
                    ),
                    finished=len(done),
                    finished_correct=sum(r["passed"] for r in done),
                )
            )
    return out


async def capture(a, b):
    import qualia

    t = qualia.table(
        "qwen4-rollout-failures-v1", title="Nature des échecs sur 7 200 trajectoires Qwen4"
    )
    r = await t.write(a, row_ids=[x["source"] for x in a])
    u = qualia.table(
        "qwen4-eval-completion-v1",
        title="Réponses terminées et justes par point de contrôle Qwen4",
    )
    s = await u.write(b, row_ids=[x["source"] + "-" + x["policy"] for x in b])
    print(r["table_id"], s["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--output", type=Path, default=Path("audit/label-free-consensus"))
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    first, second = rollouts(a.audit), evaluations(a.audit)
    for r in first + second:
        print(r)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "failures.json").write_text(
        json.dumps(dict(rollouts=first, evaluations=second), indent=2) + "\n"
    )
    if a.capture:
        asyncio.run(capture(first, second))
