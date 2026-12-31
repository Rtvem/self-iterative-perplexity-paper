"""Build first-cycle SFT sets from the same frozen-Qwen4 rollouts.

reference  shortest trace whose answer matches the public MATH answer;
vote       shortest trace agreeing with an answer given by at least 5 of 8 attempts,
           without reading any reference answer;
unchecked  shortest trace ending in any boxed integer, right or wrong, on every question;
random     one uniformly drawn trace with the vote's integer, on the vote's questions.

``unchecked`` tests whether checking answers matters. ``random`` keeps the vote's questions,
order and loss weights, so against ``vote`` it isolates the choice of the shortest trace.

Only round R1 is used: later rounds were sampled from models trained with references,
so they could not support a claim about training without references.
"""

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq
from regrade_rollouts import ROUNDS, answers, value

FIELDS = (
    "problem_id",
    "prompt",
    "completion",
    "completion_tokens",
    "pass_rate",
    "difficulty_weight",
    "n_correct",
    "k",
)


def prompts(parquets, archive):
    """Rebuild prompts from public questions, checked against every archived prompt."""
    question = {}
    for path in parquets:
        for row in pq.read_table(path, columns=["problem"]).to_pylist():
            text = row["problem"].strip()
            question[hashlib.sha256(text.encode()).hexdigest()[:16]] = text
    known = [json.loads(line) for line in open(archive)]
    first = known[0]
    head, tail = first["prompt"].split(question[first["problem_id"]])
    for r in known:
        assert r["prompt"] == head + question[r["problem_id"]] + tail
    return lambda pid: head + question[pid] + tail


def record(pid, prompt, chosen, votes, k):
    best = min(chosen, key=lambda r: (r["completion_tokens"], r["rollout_idx"]))
    row = (
        pid,
        prompt,
        best["text"],
        best["completion_tokens"],
        votes / k,
        round(1 + (k - votes) / k, 4),
        votes,
        k,
    )
    return dict(zip(FIELDS, row))


async def capture(rows, pairs, length):
    import qualia

    t = qualia.table(
        "cycle1-arms-v3",
        title="Jeux d’entraînement du cycle 1 depuis Qwen4 gelé, avec et sans corrigé",
    )
    print((await t.write(rows, row_ids=[r["arm"] for r in rows]))["table_id"])
    t = qualia.table(
        "cycle1-overlap-v2",
        title="Traces identiques entre jeux d’entraînement du cycle 1, sur problèmes communs",
    )
    print((await t.write(pairs, row_ids=[r["pair"] for r in pairs]))["table_id"])
    t = qualia.table(
        "cycle1-length-v1",
        title="Marge de longueur entre traces de même réponse majoritaire, cycle 1",
    )
    print((await t.write([length], row_ids=["vote-questions"]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquets", type=Path, nargs="+")
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--min-votes", type=int, default=5)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    folder = a.audit / ROUNDS["R1"][0]
    gold = answers(a.parquets)
    prompt = prompts(a.parquets, folder / "sft_verified.jsonl")
    problems = defaultdict(list)
    for line in open(folder / "rollouts.jsonl"):
        r = json.loads(line)
        problems[r["problem_id"]].append(r)
    spread = []
    arms = dict(reference=[], vote=[], unchecked=[], random=[])
    rng = random.Random(20261231)
    for pid, rows in problems.items():
        found = [value(r["text"]) for r in rows]
        right = [r for r, v in zip(rows, found) if v == gold[pid]]
        if right:
            arms["reference"].append(record(pid, prompt(pid), right, len(right), len(rows)))
        counts = Counter(v for v in found if v is not None).most_common(1)
        if counts and counts[0][1] >= a.min_votes:
            mode, votes = counts[0]
            agree = [r for r, v in zip(rows, found) if v == mode]
            lengths = [r["completion_tokens"] for r in agree]
            spread.append((min(lengths), sum(lengths) / len(lengths), len(set(lengths)) > 1))
            arms["vote"].append(record(pid, prompt(pid), agree, votes, len(rows)))
            arms["random"].append(
                record(pid, prompt(pid), [rng.choice(agree)], votes, len(rows))
            )
        finished = [r for r, v in zip(rows, found) if v is not None]
        if finished:
            arms["unchecked"].append(record(pid, prompt(pid), finished, len(finished), len(rows)))
    out = a.audit / "cycle1-arms"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, rows in arms.items():
        with open(out / f"sft_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        summary.append(
            dict(
                arm=name,
                traces=len(rows),
                correct=sum(value(r["completion"]) == gold[r["problem_id"]] for r in rows),
                tokens=sum(r["completion_tokens"] for r in rows),
                closing_dollar=sum(r["completion"].rstrip().endswith("$") for r in rows),
            )
        )
    traces = {k: {r["problem_id"]: r["completion"] for r in v} for k, v in arms.items()}
    pairs = []
    for x, y in combinations(arms, 2):
        common = traces[x].keys() & traces[y].keys()
        same = sum(traces[x][q] == traces[y][q] for q in common)
        pairs.append(dict(pair=f"{x}/{y}", common_problems=len(common), identical_traces=same))
    length = dict(
        questions=len(spread),
        can_vary=sum(v for *_, v in spread),
        shorter_by_20_percent=sum(lo <= 0.8 * mean for lo, mean, _ in spread),
        mean_shortest=sum(lo for lo, *_ in spread) / len(spread),
        mean_agreeing=sum(mean for _, mean, _ in spread) / len(spread),
    )
    print(length)
    for row in summary + pairs:
        print(row)
    (out / "manifest.json").write_text(
        json.dumps(dict(min_votes=a.min_votes, arms=summary, overlap=pairs, length=length), indent=2) + "\n"
    )
    if a.capture:
        asyncio.run(capture(summary, pairs, length))
