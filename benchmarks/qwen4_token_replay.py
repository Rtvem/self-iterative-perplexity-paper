"""Sequential replay of recorded Qwen4 math completions, no model calls required."""

import argparse
import asyncio
import csv
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / 'audit/qwen4_nvfp4_rollouts.jsonl'
TABLE = 'qwen4-math-token-replay-v1'


@dataclass(frozen=True)
class Draw:
    seed: int
    tokens: int
    correct: bool


@dataclass(frozen=True)
class Candidate:
    task_id: str
    tier: str
    failures: int
    spent: int


def load_traces(path=TRACES):
    traces, tiers = defaultdict(list), {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['task_id']
            if row['completion_tokens'] <= 0 or row['correct'] not in (0, 1):
                raise ValueError(f'Invalid completion for {key}')
            if tiers.setdefault(key, row['tier']) != row['tier']:
                raise ValueError(f'Inconsistent tier for {key}')
            traces[key].append(Draw(row['seed'], row['completion_tokens'], bool(row['correct'])))
    for key, draws in traces.items():
        draws.sort(key=lambda d: d.seed)
        if len(draws) != 16 or len({d.seed for d in draws}) != 16:
            raise ValueError(f'Expected 16 distinct seeds for {key}')
    return dict(traces), tiers


def strata_folds(tiers):
    by_tier = defaultdict(list)
    for key, tier in tiers.items():
        by_tier[tier].append(key)
    folds = [[] for _ in range(5)]
    offset = 0
    for _, keys in sorted(by_tier.items()):
        ordered = sorted(keys, key=lambda k: hashlib.sha256(f'1729:{k}'.encode()).digest())
        for index, key in enumerate(ordered, offset):
            folds[index % 5].append(key)
        offset += len(keys)
    return folds


def round_robin(_training, _tiers):
    return lambda c: -c.failures


def replay(test, tiers, priority, budget):
    """Policy sees tier and previous failures/spend, never future cost or label."""
    progress = dict.fromkeys(test, 0)
    spend = dict.fromkeys(test, 0)
    solved = set()
    left = budget
    while left > 0:
        candidates = [Candidate(k, tiers[k], progress[k], spend[k]) for k in sorted(test)
                      if k not in solved and progress[k] < len(test[k])]
        if not candidates:
            break
        choice = max(candidates, key=priority).task_id
        draw = test[choice][progress[choice]]
        used = min(left, draw.tokens)
        spend[choice] += used
        left -= used
        progress[choice] += 1
        if used == draw.tokens and draw.correct:
            solved.add(choice)
    return spend, solved


def cross_validate(factory, path=TRACES, tokens_per_prompt=4000):
    traces, tiers = load_traces(path)
    rows = []
    for fold, keys in enumerate(strata_folds(tiers)):
        test = {key: traces[key] for key in keys}
        train = {key: draws for key, draws in traces.items() if key not in test}
        priority = factory(train, {key: tiers[key] for key in train})
        spend, solved = replay(test, tiers, priority, tokens_per_prompt * len(test))
        rows.extend(dict(fold=fold, task_id=key, tier=tiers[key],
                         spent=spend[key], solved=int(key in solved)) for key in sorted(keys))
    return rows


async def report(rows, approach, layer, task_id=None, output=None):
    metrics = dict(solve_rate=sum(r['solved'] for r in rows) / len(rows),
                   tokens_per_prompt=sum(r['spent'] for r in rows) / len(rows),
                   layer=layer, approach=approach)
    print(json.dumps(metrics, sort_keys=True))
    if output:
        with Path(output).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if task_id:
        import qualia
        table = qualia.table(TABLE, title='Math solves under a fixed completion-token budget')
        print(await table.write([metrics], row_ids=[task_id]))
        for field in ('solve_rate', 'tokens_per_prompt'):
            print(await table.bind_output(task_id, field, row_ids=[task_id], columns=[field]))


def main(factory=round_robin, approach='Verifier round robin', layer=0):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-id')
    parser.add_argument('--trace-file', type=Path, default=TRACES)
    parser.add_argument('--output')
    args = parser.parse_args()
    rows = cross_validate(factory, args.trace_file)
    asyncio.run(report(rows, approach, layer, args.task_id, args.output))


if __name__ == '__main__':
    main()
