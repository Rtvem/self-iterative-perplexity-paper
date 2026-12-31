"""Regrade the 7,200 archived Qwen4 rollouts against the public MATH answers.

The archived grader required the text to end with ``\\boxed{n}`` after stripping spaces
and periods only, so ``\\boxed{15}$$`` was scored as a failure. Three nested rules:

archived  the original rule, replayed as a check of the recovered answers;
closing   the same rule, also ignoring closing ``$``, ``\\]``, ``\\)`` and ``*``;
value     the last box anywhere, with thousands separators and units removed.
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BOX = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")
CLOSERS = re.compile(r"(?:\s|\.|\$|\*|\\\]|\\\))+$")
ROUNDS = {
    "R1": ("qwen4-star-harvest-rtx", "frozen"),
    "R2": ("qwen4-star-harvest-r2-rtx", "after round 1"),
    "R3": ("qwen4-star-harvest-r3-rtx", "after round 2"),
}
RULES = ("archived", "closing", "value")


def last_box(text):
    start = text.rfind(r"\boxed{")
    return text[start:] if start >= 0 else None


def archived(text):
    box = last_box(text.rstrip())
    match = BOX.fullmatch(box.rstrip(" .")) if box else None
    return int(match[1]) if match and len(match[1]) <= 64 else None


def closing(text):
    box = last_box(text)
    match = BOX.fullmatch(CLOSERS.sub("", box)) if box else None
    return int(match[1]) if match and len(match[1]) <= 64 else None


def value(text):
    box = last_box(text)
    if not box:
        return None
    depth, body = 0, None
    for i, char in enumerate(box):
        depth += (char == "{") - (char == "}")
        if char == "}" and depth == 0:
            body = box[len(r"\boxed{") : i]
            break
    if body is None:
        return None
    body = re.sub(r"\\(?:text|mathrm|mbox)\s*\{[^{}]*\}", "", body)
    body = re.sub(r"\\[!,;: ]|\\%|\\\$|\^\s*\{?\\circ\}?|\$|%|\s", "", body)
    body = body.replace("{,}", "").replace(",", "")
    body = body.rsplit("=", 1)[-1].strip(".")
    return int(body) if re.fullmatch(r"[+-]?\d{1,64}", body) else None


PARSERS = dict(archived=archived, closing=closing, value=value)


def answers(parquets):
    out = {}
    for path in parquets:
        table = pq.read_table(path, columns=["problem", "answer"]).to_pylist()
        for row in table:
            answer = str(row["answer"]).strip()
            if re.fullmatch(r"-?(?:0|[1-9]\d*)", answer):
                key = hashlib.sha256(row["problem"].strip().encode()).hexdigest()[:16]
                out[key] = int(answer)
    return out


def interval(groups, draws=4000, seed=0):
    rng, n = random.Random(seed), len(groups)
    means = sorted(
        sum(groups[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)
    )
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


async def capture(rows):
    import qualia

    t = qualia.table(
        "qwen4-regrade-v1",
        title="Justesse des 7 200 trajectoires Qwen4 selon la règle de notation",
    )
    print((await t.write(rows, row_ids=[r["round"] + "-" + r["rule"] for r in rows]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquets", type=Path, nargs="+")
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--output", type=Path, default=Path("audit/label-free-consensus"))
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    gold = answers(a.parquets)
    rows, leftovers = [], []
    for name, (folder, policy) in ROUNDS.items():
        problems = defaultdict(list)
        with open(a.audit / folder / "rollouts.jsonl") as f:
            for line in f:
                r = json.loads(line)
                problems[r["problem_id"]].append(r)
        missing = [k for k in problems if k not in gold]
        print(name, "problems", len(problems), "without recovered answer", len(missing))
        assert not missing
        for k, group in problems.items():
            for r in group:
                r["marks"] = {m: PARSERS[m](r["text"]) == gold[k] for m in RULES}
                assert r["marks"]["archived"] == r["passed"], (k, r["rollout_idx"])
                if not r["marks"]["value"] and r["completion_tokens"] < 1020:
                    leftovers.append((name, gold[k], r["text"][-90:]))
        for rule in RULES:
            rates = [sum(r["marks"][rule] for r in g) / 8 for g in problems.values()]
            low, high = interval(rates)
            parsed = [PARSERS[rule](r["text"]) for g in problems.values() for r in g]
            rows.append(
                dict(
                    round=name,
                    policy=policy,
                    rule=rule,
                    rollouts=8 * len(rates),
                    correct=round(8 * sum(rates)),
                    accuracy=sum(rates) / len(rates),
                    low=low,
                    high=high,
                    any_of_8=sum(x > 0 for x in rates),
                    parsed=sum(x is not None for x in parsed),
                )
            )
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    print("still wrong before the cap:", len(leftovers))
    for item in random.Random(1).sample(leftovers, min(25, len(leftovers))):
        print(item)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "regrade.json").write_text(json.dumps(rows, indent=2) + "\n")
    if a.capture:
        asyncio.run(capture(rows))
