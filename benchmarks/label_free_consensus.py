"""What would STaR select on archived Qwen4 rollouts if no reference answer were available?

Votes use only the final boxed integer of each rollout, read with the repaired rule of
``regrade_rollouts.py``. Public MATH answers score the result and never select a trace.
"""

import argparse
import asyncio
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from regrade_rollouts import ROUNDS, answers, value

def load(audit, gold):
    problems = []
    for name, (folder, _) in ROUNDS.items():
        groups = defaultdict(list)
        with open(audit / folder / "rollouts.jsonl") as f:
            for line in f:
                r = json.loads(line)
                groups[r["problem_id"]].append(r)
        for pid, rows in groups.items():
            rows.sort(key=lambda r: r["rollout_idx"])
            assert len(rows) == 8, pid
            found = [value(r["text"]) for r in rows]
            for a, r in zip(found, rows):
                r["passed"] = a == gold[pid]
            counts = Counter(a for a in found if a is not None)
            top = counts.most_common()
            tie = len(top) > 1 and top[0][1] == top[1][1]
            mode, share = (top[0][0], top[0][1]) if top and not tie else (None, 0)
            chosen = [r for a, r in zip(found, rows) if mode is not None and a == mode]
            problems.append(
                dict(
                    round=name,
                    pid=pid,
                    votes=share,
                    correct_votes=sum(r["passed"] for r in rows),
                    parsed=sum(a is not None for a in found),
                    mode_correct=mode == gold[pid],
                    fastest=[r["completion_tokens"] for r in rows if r["passed"]],
                    trace=min(chosen, key=lambda r: r["completion_tokens"]) if chosen else None,
                )
            )
    return problems


def summarize(problems, threshold):
    kept = [p for p in problems if p["votes"] >= threshold]
    good = sum(p["mode_correct"] for p in kept)
    solved = sum(p["correct_votes"] > 0 for p in problems)
    return dict(
        problems=len(problems),
        min_votes=threshold,
        kept=len(kept),
        kept_correct=good,
        precision=good / len(kept) if kept else float("nan"),
        reference_solved=solved,
        recovered_fraction=good / solved,
    )


def interval(problems, threshold, key, draws=4000, seed=0):
    rng, n = random.Random(seed), len(problems)
    values = sorted(
        summarize([problems[rng.randrange(n)] for _ in range(n)], threshold)[key]
        for _ in range(draws)
    )
    return values[int(0.025 * draws)], values[int(0.975 * draws)]


async def capture(rows, ceilings):
    import qualia

    t = qualia.table(
        "label-free-consensus-v2",
        title="Pseudo-étiquettes par vote sur 8 trajectoires Qwen4, notation réparée",
    )
    r = await t.write(rows, row_ids=[f"{x['round']}-{x['min_votes']}" for x in rows])
    c = qualia.table(
        "label-free-ceiling-v2",
        title="Justesse d’un tirage, du vote et d’au moins un succès sur 8, Qwen4, notation réparée",
    )
    s = await c.write(ceilings, row_ids=[x["round"] for x in ceilings])
    print(r["table_id"], s["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquets", type=Path, nargs="+")
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--output", type=Path, default=Path("audit/label-free-consensus"))
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    everything = load(a.audit, answers(a.parquets))
    short = [sum(t <= 768 for t in q["fastest"]) for q in everything]
    long = [sum(t > 768 for t in q["fastest"]) for q in everything]
    groups = dict(
        solved=sum(i + j > 0 for i, j in zip(short, long)),
        short_only=sum(i > 0 and j == 0 for i, j in zip(short, long)),
        both=sum(i > 0 and j > 0 for i, j in zip(short, long)),
        long_only=sum(i == 0 and j > 0 for i, j in zip(short, long)),
        all_eight=sum(i + j == 8 for i, j in zip(short, long)),
    )
    print(groups)
    rows, ceilings = [], []
    for name in [*ROUNDS, "all"]:
        group = [q for q in everything if name in ("all", q["round"])]
        ceilings.append(
            dict(
                round=name,
                problems=len(group),
                single_sample=sum(q["correct_votes"] for q in group) / (8 * len(group)),
                vote_correct=sum(q["mode_correct"] for q in group) / len(group),
                any_of_8=sum(q["correct_votes"] > 0 for q in group) / len(group),
                unanimous_wrong=sum(q["votes"] == 8 and not q["mode_correct"] for q in group),
                parsed_rate=sum(q["parsed"] for q in group) / (8 * len(group)),
            )
        )
        for m in range(1, 9):
            row = dict(round=name, **summarize(group, m))
            row["precision_low"], row["precision_high"] = interval(group, m, "precision")
            rows.append(row)
    for c in ceilings:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()})
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "summary.json").write_text(
        json.dumps(dict(ceilings=ceilings, thresholds=rows, groups=groups), indent=2) + "\n"
    )
    if a.capture:
        asyncio.run(capture(rows, ceilings))
