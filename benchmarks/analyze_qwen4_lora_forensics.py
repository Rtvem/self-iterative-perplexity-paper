"""Mechanistic weight forensics on real gradient-trained Qwen4-35B-A3B-NVFP4 LoRA checkpoints + 500-item failure analysis."""

import asyncio
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def family_of(name: str) -> str:
    if '.self_attn.' in name:
        return 'full_attention'
    if '.linear_attn.' in name:
        return 'gdn_linear_attn'
    if '.mlp.shared_expert.' in name:
        return 'shared_expert_mlp'
    if name.endswith('.mlp.gate'):
        return 'moe_router'
    return 'other'


def layer_of(name: str) -> int:
    parts = name.split('.')
    idx = parts.index('layers')
    return int(parts[idx + 1])


def effective_rank(s: torch.Tensor) -> float:
    p = (s.float() ** 2)
    tot = float(p.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = p / tot
    p = p[p > 1e-12]
    return float(math.exp(-float((p * p.log()).sum().item())))


def delta_w(entry: dict) -> torch.Tensor:
    return (entry['B'].float() @ entry['A'].float()) * float(entry['scaling'])


def analyze_weights(root: Path):
    ckpts = {
        'R1_v1': torch.load(root / 'audit/qwen4-star-sft-rtx/lora_state.pt', map_location='cpu', weights_only=True),
        'R2_a': torch.load(root / 'audit/qwen4-star-sft-r2a-rtx/lora_state.pt', map_location='cpu', weights_only=True),
        'R3_a': torch.load(root / 'audit/qwen4-star-sft-r3-rtx/lora_state.pt', map_location='cpu', weights_only=True),
        'R3_b': torch.load(root / 'audit/qwen4-star-sft-r3b-rtx/lora_state.pt', map_location='cpu', weights_only=True),
    }

    # 1) Module-family & depth energy + effective rank on champion R3_b and R3_a
    fam_stats = defaultdict(lambda: {'n_mods': 0, 'frob_sq': 0.0, 'eranks': [], 'top4_frac': [], 'cos_r3ab': [], 'norm_r3a': 0.0, 'norm_r3b': 0.0})
    depth_stats = defaultdict(lambda: {'frob_sq': 0.0, 'n_mods': 0})

    for name in sorted(ckpts['R3_b'].keys()):
        fam = family_of(name)
        lyr = layer_of(name)
        band = 'early_0_13' if lyr <= 13 else ('mid_14_26' if lyr <= 26 else 'late_27_39')

        dw_b = delta_w(ckpts['R3_b'][name])
        dw_a = delta_w(ckpts['R3_a'][name])
        f_b = float((dw_b * dw_b).sum().item())
        f_a = float((dw_a * dw_a).sum().item())
        cos = float((dw_a * dw_b).sum().item() / (math.sqrt(f_a * f_b) + 1e-12))

        # Exact singular values via QR of B and A (fast for rank<=32!)
        qa, ra = torch.linalg.qr(ckpts['R3_b'][name]['A'].float().T)
        qb, rb = torch.linalg.qr(ckpts['R3_b'][name]['B'].float())
        s = torch.linalg.svdvals(rb @ ra.T) * float(ckpts['R3_b'][name]['scaling'])
        er = effective_rank(s)
        t4 = float((s[:4] ** 2).sum().item() / max(float((s ** 2).sum().item()), 1e-18))

        st = fam_stats[fam]
        st['n_mods'] += 1
        st['frob_sq'] += f_b
        st['norm_r3b'] += f_b
        st['norm_r3a'] += f_a
        st['eranks'].append(er)
        st['top4_frac'].append(t4)
        st['cos_r3ab'].append(cos)

        depth_stats[band]['frob_sq'] += f_b
        depth_stats[band]['n_mods'] += 1

    total_frob_sq = sum(v['frob_sq'] for v in fam_stats.values())
    family_rows = []
    for fam, st in sorted(fam_stats.items(), key=lambda kv: -kv[1]['frob_sq']):
        family_rows.append(dict(
            family=fam,
            n_modules=st['n_mods'],
            energy_share_pct=round(100.0 * st['frob_sq'] / total_frob_sq, 2),
            rms_frob_per_mod=round(math.sqrt(st['frob_sq'] / st['n_mods']), 4),
            r3b_vs_r3a_norm_ratio=round(math.sqrt(st['norm_r3b'] / max(st['norm_r3a'], 1e-12)), 4),
            mean_erank_of_32=round(float(np.mean(st['eranks'])), 2),
            top4_sv_energy_pct=round(100.0 * float(np.mean(st['top4_frac'])), 2),
            mean_cos_r3a_r3b=round(float(np.mean(st['cos_r3ab'])), 4),
        ))

    depth_rows = {
        band: dict(
            n_modules=st['n_mods'],
            energy_share_pct=round(100.0 * st['frob_sq'] / total_frob_sq, 2),
            rms_frob_per_mod=round(math.sqrt(st['frob_sq'] / st['n_mods']), 4),
        )
        for band, st in sorted(depth_stats.items())
    }

    # Global cosine alignment between all 4 checkpoints on shared modules
    pair_cos = {}
    names = sorted(ckpts['R1_v1'].keys())
    for k1 in ('R1_v1', 'R2_a', 'R3_a'):
        for k2 in ('R2_a', 'R3_a', 'R3_b'):
            if k1 >= k2:
                continue
            dot, n1, n2 = 0.0, 0.0, 0.0
            for nm in names:
                d1 = delta_w(ckpts[k1][nm])
                d2 = delta_w(ckpts[k2][nm])
                dot += float((d1 * d2).sum().item())
                n1 += float((d1 * d1).sum().item())
                n2 += float((d2 * d2).sum().item())
            pair_cos[f'{k1}_vs_{k2}'] = round(dot / (math.sqrt(n1 * n2) + 1e-12), 4)

    return dict(family_rows=family_rows, depth_rows=depth_rows, pair_cos=pair_cos)


def mcnemar_exact(a: dict, b: dict):
    ids = sorted(a)
    w = sum(a[i]['passed'] and not b[i]['passed'] for i in ids)
    l = sum(b[i]['passed'] and not a[i]['passed'] for i in ids)
    n = w + l
    k = min(w, l)
    p = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / (2 ** n))
    return dict(n=len(ids), wins=w, losses=l, net=w - l, diff_pp=round(100.0 * (w - l) / len(ids), 2), exact_p=round(p, 5))


def analyze_failures(root: Path):
    def load(path: Path):
        by_m = defaultdict(dict)
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                by_m[r['measurement']][r['problem_id']] = r
        return by_m

    ho200 = load(root / 'audit/qwen4-star-eval200-rtx/problem_results.jsonl')
    ho200_f = load(root / 'audit/qwen4-darwin-confirm200-rtx/problem_results.jsonl')['frozen-200']
    ood300 = load(root / 'audit/qwen4-star-ood-math500/problem_results.jsonl')

    def fail_decomp(recs: dict, cap: int):
        fails = [r for r in recs.values() if not r['passed']]
        trunc = sum(r['completion_tokens'] >= cap - 4 for r in fails)
        wrong_short = len(fails) - trunc
        return dict(
            n=len(recs), solved=len(recs) - len(fails), failed=len(fails),
            failed_truncated=trunc, failed_wrong_before_cap=wrong_short,
            trunc_share_of_fails_pct=round(100.0 * trunc / max(1, len(fails)), 1),
        )

    return dict(
        holdout200_failures=dict(
            frozen=fail_decomp(ho200_f, 768),
            star_sft_r3a=fail_decomp(ho200['star_sft_r3_rank32'], 768),
            star_sft_r3b=fail_decomp(ho200['star_sft_r3b'], 768),
            darwin_block_r3axr3b=fail_decomp(ho200['darwin_block_r3axr3b'], 768),
            darwin_avg_r3axr3b=fail_decomp(ho200['darwin_avg_r3axr3b'], 768),
        ),
        ood300_failures=dict(
            frozen=fail_decomp(ood300['frozen_math500'], 1024),
            star_sft_r3a=fail_decomp(ood300['star_sft_r3_rank32_math500'], 1024),
            star_sft_r3b=fail_decomp(ood300['star_sft_r3b_math500'], 1024),
            darwin_block_r3axr3b=fail_decomp(ood300['darwin_block_r3axr3b_math500'], 1024),
            darwin_avg_r3axr3b=fail_decomp(ood300['darwin_avg_r3axr3b_math500'], 1024),
        ),
        paired_tests=dict(
            ho200_r3b_vs_r3a=mcnemar_exact(ho200['star_sft_r3b'], ho200['star_sft_r3_rank32']),
            ho200_block_vs_avg=mcnemar_exact(ho200['darwin_block_r3axr3b'], ho200['darwin_avg_r3axr3b']),
            ood300_r3b_vs_frozen=mcnemar_exact(ood300['star_sft_r3b_math500'], ood300['frozen_math500']),
            ood300_r3b_vs_r3a=mcnemar_exact(ood300['star_sft_r3b_math500'], ood300['star_sft_r3_rank32_math500']),
            ood300_block_vs_avg=mcnemar_exact(ood300['darwin_block_r3axr3b_math500'], ood300['darwin_avg_r3axr3b_math500']),
        ),
    )


async def capture(w_res):
    import qualia

    table = qualia.table('qwen4-lora-forensics-v1', title='Mechanistic LoRA weight forensics by module family (Qwen4-35B-A3B-NVFP4)')
    print(await table.write(w_res['family_rows'], row_ids=[r['family'] for r in w_res['family_rows']]), flush=True)


def main():
    root = Path('.')
    w_res = analyze_weights(root)
    f_res = analyze_failures(root)
    out = dict(weights=w_res, failures=f_res)
    out_path = root / 'audit/qwen4-star-eval200-rtx/lora_forensics_summary.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
    asyncio.run(capture(w_res))


if __name__ == '__main__':
    main()
