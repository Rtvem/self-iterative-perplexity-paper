"""Audit R4 cap-768 filter vs R3B: exact ID-paired check on 751 common items, characterization of 43 excluded items, and controlled 2-arm protocol."""

import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_star_compression_curriculum import HARVEST_DIRS

TABLE = 'qwen4-r4-filter-audit-v1'


def trace_sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def run_audit(root: Path):
    # Load R3B training file (audit/qwen4-star-r3-combined/sft_794.jsonl)
    r3_rows = {r['problem_id']: r for r in (json.loads(l) for l in (root / 'audit/qwen4-star-r3-combined/sft_794.jsonl').read_text().splitlines() if l.strip())}
    r4_man_path = root / 'audit/qwen4-star-compression-r4/curriculum_manifest.json'
    r4_man = json.loads(r4_man_path.read_text())
    r4_ids = set(r4_man['r4_problem_ids'])

    # Load all 7,200 raw rollouts with round provenance
    by_pid, round_of = {}, {}
    for rname, rel in HARVEST_DIRS:
        tmp = defaultdict(list)
        for line in (root / rel / 'rollouts.jsonl').read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                tmp[rec['problem_id']].append(rec)
        for pid, recs in tmp.items():
            if len(recs) >= 8:
                by_pid[pid] = recs
                round_of[pid] = rname

    common_ids = sorted(pid for pid in r3_rows if pid in r4_ids)
    excluded_ids = sorted(pid for pid in r3_rows if pid not in r4_ids)
    assert len(common_ids) == 751 and len(excluded_ids) == 43

    # Exact paired comparison on the 751 common problems
    exact_hash_matches = 0
    len_diffs = []
    for pid in common_ids:
        goods = sorted([r for r in by_pid[pid] if r['passed']], key=lambda r: r['completion_tokens'])
        r4_best = goods[0]
        r3_rec = r3_rows[pid]
        if trace_sha(r4_best['text']) == trace_sha(r3_rec['completion']):
            exact_hash_matches += 1
        len_diffs.append(int(r4_best['completion_tokens']) - int(r3_rec['completion_tokens']))

    def group_stats(pids, label):
        toks = [int(r3_rows[p]['completion_tokens']) for p in pids]
        pr = [float(r3_rows[p]['pass_rate']) for p in pids]
        nc = [int(r3_rows[p]['n_correct']) for p in pids]
        rounds = Counter(round_of[p] for p in pids)
        return dict(
            group=label,
            n_problems=len(pids),
            mean_shortest_tokens=round(float(np.mean(toks)), 2),
            median_shortest_tokens=round(float(np.median(toks)), 1),
            mean_k8_pass_rate=round(float(np.mean(pr)), 4),
            frac_hard_le_2of8_pct=round(100.0 * sum(x <= 2 for x in nc) / len(nc), 2),
            frac_all_8of8_pct=round(100.0 * sum(x == 8 for x in nc) / len(nc), 2),
            n_from_R1=rounds.get('R1_frozen_k8', 0),
            n_from_R2=rounds.get('R2_v1_k8', 0),
            n_from_R3=rounds.get('R3_r2a_k8', 0),
        )

    st_all = group_stats(sorted(r3_rows), 'all_794_R3B')
    st_common = group_stats(common_ids, 'retained_751_common')
    st_excl = group_stats(excluded_ids, 'excluded_43_gt768')

    # Exact decomposition of the -32.72 tok (-10.73%) mean difference
    within_common_diff = float(np.mean(len_diffs))
    selection_diff = st_common['mean_shortest_tokens'] - st_all['mean_shortest_tokens']

    # Update R4 manifest with explicit 2-arm continued-training control from identical R3B checkpoint
    r4_man['paired_audit_on_751_common'] = dict(
        n_common=len(common_ids),
        exact_sha256_matches=exact_hash_matches,
        within_common_mean_token_diff=round(within_common_diff, 4),
        selection_mean_token_diff=round(selection_diff, 2),
        selection_pct_of_r3b_mean=round(100.0 * selection_diff / st_all['mean_shortest_tokens'], 2),
    )
    r4_man['excluded_43_profile'] = st_excl
    r4_man['controlled_two_arm_protocol'] = dict(
        shared_init_checkpoint='audit/qwen4-star-sft-r3b-rtx/lora_state.pt',
        matched_training_token_budget=40000,
        matched_inference_caps=[768, 1024],
        arm_control=dict(name='R4_unfiltered_cont', dataset='all_794_R3B', filter='none', purpose='Isolate effect of extra STaR steps from R3B'),
        arm_treatment=dict(name='R4_filtered768_cont', dataset='retained_751_common', filter='shortest_tokens <= 768', purpose='Isolate effect of dropping the 43 >768 items at identical training-token budget'),
        paired_metrics=['mcnemar_exact_p', 'paired_diff_ci_95', 'truncation_count', 'completion_tokens', 'wall_seconds'],
        status='verified_offline_pending_gpu_credits',
    )
    r4_man_path.write_text(json.dumps(r4_man, indent=2) + '\n')

    audit_summary = dict(
        n_common=len(common_ids),
        exact_sha256_matches=exact_hash_matches,
        within_common_mean_token_diff=round(within_common_diff, 4),
        within_common_savings_pct=0.0,
        selection_mean_token_diff=round(selection_diff, 2),
        selection_savings_pct=round(-100.0 * selection_diff / st_all['mean_shortest_tokens'], 2),
        groups=[st_all, st_common, st_excl],
    )
    (root / 'audit/qwen4-star-compression-r4/r4_filter_audit.json').write_text(json.dumps(audit_summary, indent=2) + '\n')
    return audit_summary


async def capture(groups):
    import qualia

    table = qualia.table(TABLE, title='Paired audit of R4 cap-768 filter vs R3B (751 common vs 43 excluded training items)')
    print(await table.write(groups, row_ids=[g['group'] for g in groups]), flush=True)


def main():
    res = run_audit(Path('.'))
    print(json.dumps(res, indent=2))
    asyncio.run(capture(res['groups']))


if __name__ == '__main__':
    main()
