"""Precision and recovery of reference-free voting at every threshold, 50 prompts x 16.

Exact enumeration of the 12,870 subsets of 8 attempts per question. A subset selects its
strictly most frequent integer if it has at least m votes; ties select nothing. Intervals
resample questions, since attempts at one question are not independent questions.
This audits selection on archived text. It is not a training result.
"""

import argparse
import asyncio
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

SUBSETS = np.array(list(combinations(range(16), 8)))


def curves(rows):
    """Selection and correct-selection probability for m = 1..8, plus usable probability."""
    names = sorted({r["extracted_answer"] for r in rows if r["extracted_answer"] is not None})
    gold = rows[0]["ground_truth"]
    if not names:
        return np.zeros(8), np.zeros(8), 0.0
    onehot = np.array([[r["extracted_answer"] == a for a in names] for r in rows], dtype=int)
    counts = onehot[SUBSETS].sum(1)
    top = counts.max(1)
    unique = (counts == top[:, None]).sum(1) == 1
    is_gold = np.array([a == gold for a in names])
    right = is_gold[counts.argmax(1)] & unique
    levels = np.arange(1, 9)[:, None]
    usable = float((counts[:, is_gold].sum(1) > 0).mean())
    return ((top >= levels) & unique).mean(1), ((top >= levels) & right).mean(1), usable


def main(a):
    groups = defaultdict(list)
    for line in open(a.rollouts):
        r = json.loads(line)
        groups[(r["tier"], r["task_id"])].append(r)
    tiers = [tier for tier, _ in groups]
    accuracy = np.array([sum(bool(r["correct"]) for r in g) / 16 for g in groups.values()])
    kept, right, usable = (np.array(x) for x in zip(*(curves(g) for g in groups.values())))
    masks = {
        "AIME 2024": np.array([t == "aime_2024" for t in tiers]),
        "accuracy <= 50%": accuracy <= 0.5,
        "all": np.ones(len(tiers), bool),
    }
    rng, out = np.random.default_rng(0), []
    for label, mask in masks.items():
        ids = np.flatnonzero(mask)
        draws = rng.choice(ids, (4000, len(ids)))
        for m in range(1, 9):
            k, c = kept[:, m - 1], right[:, m - 1]
            bk, bc, bu = k[draws].sum(1), c[draws].sum(1), usable[draws].sum(1)
            precision = np.divide(bc, bk, out=np.full(len(bk), np.nan), where=bk > 0)
            recovered = bc / bu
            row = dict(
                group=label,
                min_votes=m,
                questions=len(ids),
                expected_kept=float(k[ids].sum()),
                expected_correct=float(c[ids].sum()),
                precision=float(c[ids].sum() / k[ids].sum()),
                recovered=float(c[ids].sum() / usable[ids].sum()),
            )
            row["precision_low"], row["precision_high"] = map(
                float, np.nanpercentile(precision, [2.5, 97.5])
            )
            row["recovered_low"], row["recovered_high"] = map(
                float, np.percentile(recovered, [2.5, 97.5])
            )
            out.append(row)
            print({x: round(v, 3) if isinstance(v, float) else v for x, v in row.items()})
    (a.output / "vote-thresholds.json").write_text(json.dumps(out, indent=2) + "\n")
    if a.capture:
        asyncio.run(capture(out))


async def capture(rows):
    import qualia

    t = qualia.table(
        "vote-thresholds-v1",
        title="Vote de Qwen4 gelé : précision et couverture selon le nombre de voix exigé",
    )
    ids = [f"{r['group']}-{r['min_votes']}" for r in rows]
    print((await t.write(rows, row_ids=ids))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, default=Path("audit/qwen4_nvfp4_rollouts.jsonl"))
    p.add_argument("--output", type=Path, default=Path("audit/label-free-consensus"))
    p.add_argument("--capture", action="store_true")
    main(p.parse_args())
