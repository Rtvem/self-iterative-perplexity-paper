"""Offline study of STaR proof-compression curricula across 7,200 archived Qwen4-35B-A3B-NVFP4 training rollouts (900 problems, zero test-set leakage)."""

import asyncio
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TABLE = 'qwen4-star-compression-offline-v1'

HARVEST_DIRS = (
    ('R1_frozen_k8', Path('audit/qwen4-star-harvest-rtx')),
    ('R2_v1_k8', Path('audit/qwen4-star-harvest-r2-rtx')),
    ('R3_r2a_k8', Path('audit/qwen4-star-harvest-r3-rtx')),
)


def analyze_compression(root: Path):
    # Verify strict zero-overlap with the 200-item confirmatory holdout manifest
    ho_man = json.loads((root / 'audit/qwen4-darwin-confirm200-rtx/manifest.json').read_text())
    ho_ids = set(ho_man['splits']['holdout']) | set(ho_man['splits']['anchor'])

    by_pid = {}
    round_of = {}
    for rname, rel in HARVEST_DIRS:
        rpath = root / rel / 'rollouts.jsonl'
        tmp = defaultdict(list)
        for line in rpath.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                tmp[rec['problem_id']].append(rec)
        for pid, recs in tmp.items():
            if len(recs) < 8:
                continue
            assert pid not in ho_ids, f'Test leakage detected for {pid}'
            by_pid[pid] = recs
            round_of[pid] = rname

    n_total = len(by_pid)
    # Collect per-problem correct rollout lengths
    solved_pids = []
    first_lens, med_lens, min_lens, max_lens = [], [], [], []
    multi_gaps = []
    retained_768_pids, retained_1024_pids, long_only_pids = [], [], []

    for pid in sorted(by_pid):
        recs = sorted(by_pid[pid], key=lambda r: r['rollout_idx'])
        goods = [r for r in recs if r['passed']]
        if not goods:
            continue
        solved_pids.append(pid)
        lens = [int(r['completion_tokens']) for r in goods]
        s_lens = sorted(lens)
        first_lens.append(lens[0])
        med_lens.append(s_lens[len(s_lens) // 2])
        min_lens.append(s_lens[0])
        max_lens.append(s_lens[-1])
        if len(s_lens) >= 2:
            multi_gaps.append(s_lens[-1] - s_lens[0])
        if s_lens[0] <= 768:
            retained_768_pids.append(pid)
        if s_lens[0] <= 1024:
            retained_1024_pids.append(pid)
        if s_lens[0] > 768:
            long_only_pids.append(pid)

    def summarize(policy: str, arr: list[int], ref_mean: float, cap: int | None = None):
        a = np.asarray(arr, float)
        kept = a if cap is None else a[a <= cap]
        mean_tok = float(kept.mean()) if len(kept) else 0.0
        return dict(
            policy=policy,
            n_total_problems=n_total,
            n_retained=int(len(kept)),
            retention_of_solved_pct=round(100.0 * len(kept) / len(solved_pids), 2),
            mean_tokens=round(mean_tok, 2),
            median_tokens=round(float(np.median(kept)), 1) if len(kept) else 0.0,
            p90_tokens=round(float(np.percentile(kept, 90)), 1) if len(kept) else 0.0,
            savings_vs_first_correct_pct=round(100.0 * (1.0 - mean_tok / ref_mean), 2),
            savings_vs_r3_shortest_pct=round(100.0 * (1.0 - mean_tok / float(np.mean(min_lens))), 2),
        )

    ref_first = float(np.mean(first_lens))
    policy_rows = [
        summarize('first_correct_cap1024', first_lens, ref_first, cap=1024),
        summarize('median_correct_cap1024', med_lens, ref_first, cap=1024),
        summarize('shortest_correct_R3B_cap1024', min_lens, ref_first, cap=1024),
        summarize('first_correct_cap768', first_lens, ref_first, cap=768),
        summarize('shortest_correct_cap768', min_lens, ref_first, cap=768),
        summarize('shortest_correct_cap640', min_lens, ref_first, cap=640),
    ]

    # Build frozen reproducible R4 curriculum manifest (hard + compact priority, strictly training-only)
    r4_items = []
    for pid in sorted(by_pid):
        goods = sorted([r for r in by_pid[pid] if r['passed']], key=lambda r: r['completion_tokens'])
        if not goods:
            continue
        best = goods[0]
        if best['completion_tokens'] <= 768:
            # Upweight hard problems (low pass rate) that ALSO have a concise <=768 verified proof
            pass_rate = len(goods) / 8.0
            comp_ratio = best['completion_tokens'] / max(1, goods[-1]['completion_tokens'])
            r4_items.append(dict(
                problem_id=pid,
                source_round=round_of[pid],
                shortest_tokens=int(best['completion_tokens']),
                longest_correct_tokens=int(goods[-1]['completion_tokens']),
                n_correct=len(goods),
                compression_ratio=round(comp_ratio, 4),
                r4_weight=round((1.0 + (1.0 - pass_rate)) * (1.25 - 0.5 * comp_ratio), 4),
            ))

    manifest = dict(
        protocol='R4_proof_compression_vs_R3B_matched_cap',
        n_training_problems_scanned=n_total,
        n_solved_any_k8=len(solved_pids),
        n_retained_cap1024=len(retained_1024_pids),
        n_retained_cap768=len(retained_768_pids),
        n_long_only_gt768=len(long_only_pids),
        multi_correct_problems=len(multi_gaps),
        mean_intra_problem_gap_tokens=round(float(np.mean(multi_gaps)), 2),
        p90_intra_problem_gap_tokens=round(float(np.percentile(multi_gaps, 90)), 1),
        zero_test_overlap_verified=True,
        eval_protocol=dict(
            comparator='star_sft_r3b (172/200 at cap=768; 252/300 OOD MATH-500 at cap=1024)',
            matched_caps=[768, 1024],
            rank=32, alpha=64, steps=110, grad_accum=2, lr=1.6e-4,
            primary_metrics=['exact_accuracy', 'mcnemar_exact_p', 'truncation_count', 'completion_tokens', 'wall_seconds'],
            status='offline_ready_pending_gpu_credits',
        ),
        curriculum_sha256=hashlib.sha256(json.dumps(r4_items, sort_keys=True).encode()).hexdigest(),
        n_r4_items=len(r4_items),
        r4_problem_ids=[x['problem_id'] for x in r4_items],
    )
    return dict(policies=policy_rows, manifest=manifest)


async def capture(rows):
    import qualia

    table = qualia.table(TABLE, title='Offline STaR trace compression analysis across 7,200 archived Qwen4 rollouts (900 train problems)')
    print(await table.write(rows, row_ids=[r['policy'] for r in rows]), flush=True)


def main():
    root = Path('.')
    res = analyze_compression(root)
    out_dir = root / 'audit/qwen4-star-compression-r4'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'offline_compression_summary.json').write_text(json.dumps(res['policies'], indent=2) + '\n')
    (out_dir / 'curriculum_manifest.json').write_text(json.dumps(res['manifest'], indent=2) + '\n')
    for r in res['policies']:
        print(r)
    print('Manifest summary:', {k: v for k, v in res['manifest'].items() if k != 'r4_problem_ids'})
    asyncio.run(capture(res['policies']))


if __name__ == '__main__':
    main()
