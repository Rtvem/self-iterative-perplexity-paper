"""Ablation isolating random choice vs deterministic elite protection in SVD space on 250 real Qwen4 R3A/R3B modules (r=32, matched Frobenius norm, 5 seeds)."""

import asyncio
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_qwen4_lora_forensics import family_of
from darwin_code_evo.crossover import _compact_lora_svd
from eval_norm_matched_svd_on_r3ab import (
    factor_svd_block_choice_from_svd,
    factor_svd_truncated_avg,
    lowrank_erank,
    lowrank_frob_norm,
    lowrank_inner,
)

TABLE = 'qwen4-r3ab-svd-ablation-v1'


def factor_svd_det_top16(la, sa, ra, lb, sb, rb):
    """Deterministic balanced spectral merge: top r//2 modes from each parent, zero randomness."""
    h = int(sa.shape[0]) // 2
    l_all = torch.cat([la[:, :h], lb[:, :h]], dim=1)
    s_sqrt = torch.cat([sa[:h], sb[:h]], dim=0).clamp_min(0.0).sqrt()
    r_all = torch.cat([ra[:h, :], rb[:h, :]], dim=0)
    return s_sqrt[:, None] * r_all, l_all * s_sqrt[None, :]


def band_retention(la, sa_sc, ra, bm, am, eff_sc, lo_idx: int, hi_idx: int) -> float:
    sl_l = la[:, lo_idx:hi_idx]
    sl_s = sa_sc[lo_idx:hi_idx]
    sl_r = ra[lo_idx:hi_idx, :]
    denom = float((sl_s ** 2).sum().item()) + 1e-12
    proj = eff_sc * ((sl_l.T @ bm) * (sl_r @ am.T)).sum(dim=1)
    return float((proj.clamp(min=0.0).minimum(sl_s) ** 2).sum().item() / denom)


def run_ablation(root: Path, seeds=(11, 22, 33, 44, 55)):
    r3a = torch.load(root / 'audit/qwen4-star-sft-r3-rtx/lora_state.pt', map_location='cpu', weights_only=True)
    r3b = torch.load(root / 'audit/qwen4-star-sft-r3b-rtx/lora_state.pt', map_location='cpu', weights_only=True)

    methods = ('svd_det_top16', 'svd_block_elite8', 'svd_rand_k0', 'svd_truncated_avg')
    buckets = defaultdict(lambda: defaultdict(list))

    for name in sorted(r3a.keys()):
        fam = family_of(name)
        sc = float(r3a[name]['scaling'])
        aa, ba = r3a[name]['A'].float(), r3a[name]['B'].float()
        ab, bb = r3b[name]['A'].float(), r3b[name]['B'].float()

        la, sa, ra = _compact_lora_svd(aa, ba)
        lb, sb, rb = _compact_lora_svd(ab, bb)
        sa_sc, sb_sc = sa * sc, sb * sc
        na, nb = float(sa_sc.norm().item()), float(sb_sc.norm().item())
        ab_dot = (sc * sc) * lowrank_inner(aa, ba, ab, bb)
        sum_norm = math.sqrt(max(1e-18, na * na + nb * nb + 2.0 * ab_dot))
        target_norm = 0.5 * (na + nb)

        for method in methods:
            m_seeds = seeds if method in ('svd_block_elite8', 'svd_rand_k0') else (seeds[0],)
            for s_idx in m_seeds:
                if method == 'svd_det_top16':
                    am, bm = factor_svd_det_top16(la, sa, ra, lb, sb, rb)
                elif method == 'svd_block_elite8':
                    am, bm = factor_svd_block_choice_from_svd(la, sa, ra, lb, sb, rb, seed=s_idx, elite_k=8)
                elif method == 'svd_rand_k0':
                    am, bm = factor_svd_block_choice_from_svd(la, sa, ra, lb, sb, rb, seed=s_idx, elite_k=0)
                else:
                    am, bm = factor_svd_truncated_avg(aa, ba, ab, bb)

                cur_norm = sc * lowrank_frob_norm(am, bm)
                eff_sc = sc * ((target_norm / cur_norm) if cur_norm > 1e-12 else 0.0)

                # Separate retention on protected (0:8), unprotected tail (8:32), and full (0:32)
                p_a = band_retention(la, sa_sc, ra, bm, am, eff_sc, 0, 8)
                p_b = band_retention(lb, sb_sc, rb, bm, am, eff_sc, 0, 8)
                u_a = band_retention(la, sa_sc, ra, bm, am, eff_sc, 8, 32)
                u_b = band_retention(lb, sb_sc, rb, bm, am, eff_sc, 8, 32)
                f_a = band_retention(la, sa_sc, ra, bm, am, eff_sc, 0, 32)
                f_b = band_retention(lb, sb_sc, rb, bm, am, eff_sc, 0, 32)

                dot_sum = eff_sc * sc * (lowrank_inner(am, bm, aa, ba) + lowrank_inner(am, bm, ab, bb))
                cos_sum = float(dot_sum / (target_norm * sum_norm + 1e-12))
                er = lowrank_erank(am, bm)

                for scope in ('all_250_modules', fam):
                    b = buckets[(method, scope)]
                    b['prot_mean'].append(0.5 * (p_a + p_b))
                    b['prot_min'].append(min(p_a, p_b))
                    b['tail_mean'].append(0.5 * (u_a + u_b))
                    b['tail_min'].append(min(u_a, u_b))
                    b['full_mean'].append(0.5 * (f_a + f_b))
                    b['full_min'].append(min(f_a, f_b))
                    b['cos_sum'].append(cos_sum)
                    b['erank'].append(er)

    rows = []
    for (method, scope), b in sorted(buckets.items()):
        rows.append(dict(
            method=method,
            scope=scope,
            protected_1_8_mean_pct=round(100.0 * float(np.mean(b['prot_mean'])), 2),
            protected_1_8_min_pct=round(100.0 * float(np.mean(b['prot_min'])), 2),
            tail_9_32_mean_pct=round(100.0 * float(np.mean(b['tail_mean'])), 2),
            tail_9_32_min_pct=round(100.0 * float(np.mean(b['tail_min'])), 2),
            full_1_32_mean_pct=round(100.0 * float(np.mean(b['full_mean'])), 2),
            full_1_32_min_pct=round(100.0 * float(np.mean(b['full_min'])), 2),
            cos_to_parent_sum=round(float(np.mean(b['cos_sum'])), 4),
            mean_erank_of_32=round(float(np.mean(b['erank'])), 2),
        ))
    return rows


async def capture(rows):
    import qualia

    table = qualia.table(TABLE, title='Ablation of random choice vs deterministic elite protection in SVD space (R3A/R3B, r=32, matched norm)')
    print(await table.write(rows, row_ids=[f'{r["method"]}:{r["scope"]}' for r in rows]), flush=True)


def main():
    root = Path('.')
    rows = run_ablation(root)
    out = root / 'audit/qwen4-star-eval200-rtx/r3ab_svd_ablation.json'
    out.write_text(json.dumps(rows, indent=2) + '\n')
    for r in rows:
        if r['scope'] == 'all_250_modules':
            print(r)
    asyncio.run(capture(rows))


if __name__ == '__main__':
    main()
