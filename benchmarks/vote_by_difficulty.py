"""Does reference-free voting survive harder questions? Untrained Qwen4, 50 prompts x 16.

For every question, votes are averaged exactly over all subsets of 8 of its 16 attempts.
A subset selects its most frequent integer when it has at least ``--min-votes`` votes.
Reference answers only score the selection.
"""

import argparse
import asyncio
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def subset_vote(counts, total, k, threshold):
    """P(an answer reaches the threshold in a random k-subset), for threshold > k/2."""
    assert 2 * threshold > k
    return {
        a: sum(comb(c, i) * comb(total - c, k - i) for i in range(threshold, min(c, k) + 1))
        / comb(total, k)
        for a, c in counts.items()
    }


def summarize(items):
    kept = sum(x["selected"] for x in items)
    right = sum(x["selected_correct"] for x in items)
    solvable = sum(x["any_correct"] for x in items)
    return dict(
        questions=len(items),
        accuracy=sum(x["accuracy"] for x in items) / len(items),
        expected_kept=kept,
        expected_correct=right,
        precision=right / kept if kept else float("nan"),
        reference_kept=solvable,
        recovered=right / solvable if solvable else float("nan"),
    )


def main(a):
    groups = defaultdict(list)
    for line in open(a.rollouts):
        r = json.loads(line)
        groups[(r["tier"], r["task_id"])].append(r)
    items = []
    for (tier, task), rows in groups.items():
        assert len(rows) == 16 and len({r["ground_truth"] for r in rows}) == 1
        gold = rows[0]["ground_truth"]
        counts = Counter(r["extracted_answer"] for r in rows if r["extracted_answer"] is not None)
        wins = subset_vote(counts, 16, a.k, a.min_votes)
        correct = sum(bool(r["correct"]) for r in rows)
        assert correct == counts.get(gold, 0), task
        items.append(
            dict(
                tier=tier,
                task=task,
                accuracy=correct / 16,
                any_correct=1 - comb(16 - correct, a.k) / comb(16, a.k),
                selected=sum(wins.values()),
                selected_correct=wins.get(gold, 0.0),
                finished=sum(r["finish_reason"] == "stop" for r in rows) / 16,
                wrong_majority=max((c for v, c in counts.items() if v != gold), default=0),
            )
        )
    tiers = sorted({x["tier"] for x in items})
    hard = [x for x in items if x["accuracy"] <= 0.5]
    named = [(t, [x for x in items if x["tier"] == t]) for t in tiers]
    named += [("accuracy <= 50%", hard), ("all", items)]
    rows = []
    for label, group in named:
        if not group:
            continue
        rng, n = random.Random(0), len(group)
        draws = [summarize([group[rng.randrange(n)] for _ in range(n)]) for _ in range(4000)]
        values = sorted(d["precision"] for d in draws if d["precision"] == d["precision"])
        row = dict(group=label, **summarize(group))
        row["precision_low"] = values[int(0.025 * len(values))]
        row["precision_high"] = values[int(0.975 * len(values))]
        row["finished"] = sum(x["finished"] for x in group) / n
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    print("largest wrong agreement out of 16:")
    for x in sorted(items, key=lambda x: -x["wrong_majority"])[:8]:
        print(x["tier"], x["task"], "wrong", x["wrong_majority"], "correct", round(16 * x["accuracy"]))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "vote-by-difficulty.json").write_text(json.dumps(rows, indent=2) + "\n")
    if a.capture:
        asyncio.run(capture(rows))


async def capture(rows):
    import qualia

    t = qualia.table(
        "vote-difficulty-v1",
        title="Fiabilité du vote de Qwen4 gelé selon la difficulté, AIME et MATH-500",
    )
    print((await t.write(rows, row_ids=[r["group"] for r in rows]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, default=Path("audit/qwen4_nvfp4_rollouts.jsonl"))
    p.add_argument("--output", type=Path, default=Path("audit/label-free-consensus"))
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--min-votes", type=int, default=5)
    p.add_argument("--capture", action="store_true")
    main(p.parse_args())
