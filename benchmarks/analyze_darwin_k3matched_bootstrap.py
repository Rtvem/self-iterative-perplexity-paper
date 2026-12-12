"""Clustered item-level paired bootstrap on k3-controlled Darwin crossover per-item ledger."""

import argparse
import asyncio
import json
from pathlib import Path
import numpy as np

TABLE = 'qwen4-darwin-bootstrap-v1'


def load_ledger(path: Path):
    by_meas = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_meas.setdefault(r['measurement'], {})[r['problem_id']] = {
            'passed': int(bool(r['passed'])),
            'tokens': int(r['completion_tokens']),
        }
    return by_meas


def clustered_paired_bootstrap(a_list, b_list, n_boot=10000, seed=42):
    """Resample the N items jointly across seeds (each item is one cluster)."""
    # a_list, b_list: lists of 1D arrays of length N (one per seed)
    n = len(a_list[0])
    diff_per_item = np.mean([np.asarray(a, float) - np.asarray(b, float) for a, b in zip(a_list, b_list)], axis=0)
    obs = float(diff_per_item.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_per_item[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided paired sign-flip permutation p-value at the item-cluster level
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm = (signs * diff_per_item[None, :]).mean(axis=1)
    p_val = float((np.abs(perm) >= abs(obs) - 1e-12).mean())
    return dict(mean_diff=round(obs, 5), ci_lo=round(float(lo), 5), ci_hi=round(float(hi), 5), cluster_perm_p=round(p_val, 4))


def analyze(ledger_path: Path, n_boot=10000, seed=42):
    by_m = load_ledger(ledger_path)
    frozen = by_m['frozen-holdout']
    ids = sorted(frozen)
    f_acc = np.array([frozen[i]['passed'] for i in ids], float)
    f_tok = np.array([frozen[i]['tokens'] for i in ids], float)

    b1 = by_m['s104729-holdout-block_choice']
    b2 = by_m['s209441-holdout-block_choice']
    rc1 = by_m['s104729-holdout-random_choice']
    rm1 = by_m['s104729-holdout-random_mean']

    b1_acc, b1_tok = np.array([b1[i]['passed'] for i in ids], float), np.array([b1[i]['tokens'] for i in ids], float)
    b2_acc, b2_tok = np.array([b2[i]['passed'] for i in ids], float), np.array([b2[i]['tokens'] for i in ids], float)
    rc1_acc, rc1_tok = np.array([rc1[i]['passed'] for i in ids], float), np.array([rc1[i]['tokens'] for i in ids], float)
    rm1_acc, rm1_tok = np.array([rm1[i]['passed'] for i in ids], float), np.array([rm1[i]['tokens'] for i in ids], float)

    # Inter-seed agreement on gains/losses vs frozen
    g1, g2 = (b1_acc > f_acc), (b2_acc > f_acc)
    l1, l2 = (b1_acc < f_acc), (b2_acc < f_acc)
    shared_gains = int((g1 & g2).sum())
    shared_losses = int((l1 & l2).sum())

    # Token delta decomposition (mean across both block_choice seeds)
    mean_b_tok = 0.5 * (b1_tok + b2_tok)
    tok_diff = mean_b_tok - f_tok
    both_solved = (f_acc == 1) & (b1_acc == 1) & (b2_acc == 1)
    both_failed = (f_acc == 0) & (b1_acc == 0) & (b2_acc == 0)
    flipped = ~both_solved & ~both_failed

    comparisons = {
        'block_choice_2seed_vs_frozen': {
            'acc': clustered_paired_bootstrap([b1_acc, b2_acc], [f_acc, f_acc], n_boot, seed),
            'tok': clustered_paired_bootstrap([b1_tok, b2_tok], [f_tok, f_tok], n_boot, seed + 1),
            'tok_pct': round(100.0 * float(tok_diff.mean() / f_tok.mean()), 2),
        },
        's104729_block_vs_random_choice': {
            'acc': clustered_paired_bootstrap([b1_acc], [rc1_acc], n_boot, seed + 2),
            'tok': clustered_paired_bootstrap([b1_tok], [rc1_tok], n_boot, seed + 3),
        },
        's104729_block_vs_random_mean': {
            'acc': clustered_paired_bootstrap([b1_acc], [rm1_acc], n_boot, seed + 4),
            'tok': clustered_paired_bootstrap([b1_tok], [rm1_tok], n_boot, seed + 5),
        },
    }
    return dict(
        n_items=len(ids),
        n_boot=n_boot,
        frozen_mean_tokens=round(float(f_tok.mean()), 2),
        inter_seed_agreement=dict(
            seed1_gains=int(g1.sum()), seed2_gains=int(g2.sum()), shared_gains=shared_gains,
            seed1_losses=int(l1.sum()), seed2_losses=int(l2.sum()), shared_losses=shared_losses,
        ),
        token_decomposition=dict(
            always_solved_n=int(both_solved.sum()),
            always_solved_mean_tok_diff=round(float(tok_diff[both_solved].mean()), 2),
            always_failed_n=int(both_failed.sum()),
            always_failed_mean_tok_diff=round(float(tok_diff[both_failed].mean()), 2),
            flipped_n=int(flipped.sum()),
            flipped_mean_tok_diff=round(float(tok_diff[flipped].mean()), 2),
        ),
        comparisons=comparisons,
    )


async def capture(res):
    import qualia

    rows = []
    for name, c in res['comparisons'].items():
        rows.append(dict(
            comparison=name, n_items=res['n_items'],
            acc_diff=c['acc']['mean_diff'], acc_ci_lo=c['acc']['ci_lo'], acc_ci_hi=c['acc']['ci_hi'],
            acc_cluster_p=c['acc']['cluster_perm_p'],
            tok_diff=c['tok']['mean_diff'], tok_ci_lo=c['tok']['ci_lo'], tok_ci_hi=c['tok']['ci_hi'],
            tok_cluster_p=c['tok']['cluster_perm_p'],
        ))
    table = qualia.table(TABLE, title='Clustered item-level paired bootstrap on k3-controlled Darwin crossover')
    print(await table.write(rows, row_ids=[r['comparison'] for r in rows]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger', type=Path, default=Path('audit/qwen4-darwin-k3matched-rtx/problem_results.jsonl'))
    p.add_argument('--out', type=Path, default=Path('audit/qwen4-darwin-k3matched-rtx/bootstrap_analysis.json'))
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    res = analyze(args.ledger, n_boot=args.n_boot)
    args.out.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2))
    if args.capture:
        asyncio.run(capture(res))


if __name__ == '__main__':
    main()
