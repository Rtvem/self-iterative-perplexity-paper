"""Replay Beta and round robin on identical within-prompt draw permutations."""

import argparse
import asyncio
from collections import Counter
import csv
from fractions import Fraction
from pathlib import Path
import random

from tqdm import trange

from qwen4_priority_beta import beta_priority
from qwen4_token_replay import ROOT, TRACES, load_traces, replay, round_robin, strata_folds

OUTPUT = ROOT / 'logbook/qwen4-token-replay/order-sensitivity.csv'
TABLE = 'qwen4-math-order-sensitivity-v1'
TOKENS_PER_PROMPT = 4000


def freeze_folds(traces, tiers):
    folds = []
    for keys in strata_folds(tiers):
        test_keys = tuple(sorted(keys))
        train = {key: draws for key, draws in traces.items() if key not in keys}
        train_tiers = {key: tiers[key] for key in train}
        folds.append((test_keys, beta_priority(train, train_tiers), round_robin(train, train_tiers)))
    assert sorted(key for keys, _, _ in folds for key in keys) == sorted(traces)
    return folds


def replay_pair(ordered, tiers, folds):
    counts = [0, 0]
    for keys, *priorities in folds:
        test = {key: ordered[key] for key in keys}
        budget = TOKENS_PER_PROMPT * len(keys)
        for i, priority in enumerate(priorities):
            spend, solved = replay(test, tiers, priority, budget)
            assert sum(spend.values()) <= budget
            counts[i] += len(solved)
    return tuple(counts)


def check_seed_order(ordered, tiers, folds):
    for index, filename in enumerate(('beta.csv', 'round-robin.csv')):
        with (OUTPUT.parent / filename).open(newline='') as stream:
            expected = {row['task_id']: (int(row['spent']), int(row['solved']))
                        for row in csv.DictReader(stream)}
        actual = {}
        for keys, beta, rr in folds:
            test = {key: ordered[key] for key in keys}
            spent, solved = replay(test, tiers, (beta, rr)[index], TOKENS_PER_PROMPT * len(keys))
            actual.update({key: (spent[key], int(key in solved)) for key in keys})
        if actual != expected:
            raise ValueError(f'Seed-order replay diverges from {filename}')
    return replay_pair(ordered, tiers, folds)


async def main(args):
    traces, tiers = load_traces(args.trace_file)
    folds = freeze_folds(traces, tiers)
    n = len(traces)
    baseline = (check_seed_order(traces, tiers, folds) if args.trace_file == TRACES
                else replay_pair(traces, tiers, folds))
    print(f'Seed order: Beta={baseline[0]}/{n}, round robin={baseline[1]}/{n}', flush=True)
    keys = sorted(traces)
    rng = random.Random(args.seed)
    records, deltas = [], []
    for order in trange(1, args.orders + 1, desc='Paired draw orders'):
        ordered = {key: rng.sample(traces[key], k=len(traces[key])) for key in keys}
        beta, rr = replay_pair(ordered, tiers, folds)
        deltas.append(beta - rr)
        records.append(dict(order=order, beta_solve_rate=beta / n,
                            round_robin_solve_rate=rr / n, paired_delta=(beta - rr) / n))

    signs = Counter((delta > 0) - (delta < 0) for delta in deltas)
    mean_delta = Fraction(sum(deltas), n * len(deltas))
    print(f'Permutation mean delta: {float(100 * mean_delta):+.3f} pp '
          f'({mean_delta}); positive={signs[1]}, tied={signs[0]}, negative={signs[-1]}', flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    if args.capture:
        import qualia

        table = qualia.table(TABLE, title='Paired replay sensitivity to draw order')
        row_ids = [f'seed-{args.seed}:order-{r["order"]}' for r in records]
        receipt = await table.write(records, row_ids=row_ids)
        print(receipt)
        snapshot = await table.read()
        matching = {r['order']: r for r in snapshot['rows']}
        assert all(all(matching[r['order']][k] == v for k, v in r.items()) for r in records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-file', type=Path, default=TRACES)
    parser.add_argument('--orders', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.orders < 1:
        parser.error('--orders must be positive')
    if args.capture and (args.orders != 100 or args.seed != 1729 or args.trace_file != TRACES):
        parser.error('--capture is reserved for the canonical replay protocol')
    asyncio.run(main(args))
