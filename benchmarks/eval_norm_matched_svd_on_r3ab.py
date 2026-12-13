"""Norm-matched, rank-matched (r=32) comparison of LoRA merge operators on real Qwen4 R3A & R3B weights (250 modules, 5 seeds)."""

import asyncio
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_qwen4_lora_forensics import effective_rank, family_of
from darwin_code_evo.crossover import _compact_lora_svd

TABLE = 'qwen4-r3ab-norm-matched-merge-v1'


def factor_svd_block_choice_from_svd(la, sa, ra, lb, sb, rb, seed: int, elite_k: int = 8):
    r = int(sa.shape[0])
    k = min(r // 2, int(elite_k))
    gen = torch.Generator().manual_seed(int(seed))
    l_parts, s_parts, r_parts = [la[:, :k], lb[:, :k]], [sa[:k], sb[:k]], [ra[:k, :], rb[:k, :]]
    rem = r - 2 * k
    if rem > 0:
        mask = torch.rand((rem,), generator=gen) < 0.5
        l_parts.append(torch.where(mask[None, :], la[:, k:k + rem], lb[:, k:k + rem]))
        s_parts.append(torch.where(mask, sa[k:k + rem], sb[k:k + rem]))
        r_parts.append(torch.where(mask[:, None], ra[k:k + rem, :], rb[k:k + rem, :]))
    l_all = torch.cat(l_parts, dim=1)
    s_sqrt = torch.cat(s_parts, dim=0).clamp_min(0.0).sqrt()
    r_all = torch.cat(r_parts, dim=0)
    return s_sqrt[:, None] * r_all, l_all * s_sqrt[None, :]


def lowrank_erank(a: torch.Tensor, b: torch.Tensor) -> float:
    """Exact effective rank of B @ A in O(r^3) via Gram matrix eigenvalues."""
    g = (b.T @ b) @ (a @ a.T)
    ev = torch.linalg.eigvals(g).real.clamp_min(0.0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = ev / tot
    p = p[p > 1e-12]
    return float(math.exp(-float((p * p.log()).sum().item())))


def factor_block_choice(aa, ba, ab, bb, seed: int):
    r = int(aa.shape[0])
    gen = torch.Generator().manual_seed(int(seed))
    mask = torch.rand((r,), generator=gen) < 0.5
    return torch.where(mask[:, None], aa.float(), ab.float()), torch.where(mask[None, :], ba.float(), bb.float())


def factor_svd_truncated_avg(aa, ba, ab, bb):
    """Exact rank-r SVD truncation of 0.5 * (B_a A_a + B_b A_b) in O(d * (2r)^2)."""
    r = int(aa.shape[0])
    a_cat = torch.cat([aa.float(), ab.float()], dim=0)
    b_cat = 0.5 * torch.cat([ba.float(), bb.float()], dim=1)
    l_all, s_all, r_all = _compact_lora_svd(a_cat, b_cat)
    s_sqrt = s_all[:r].clamp_min(0.0).sqrt()
    return s_sqrt[:, None] * r_all[:r, :], l_all[:, :r] * s_sqrt[None, :]


def factor_linear(aa, ba, ab, bb):
    return 0.5 * (aa.float() + ab.float()), 0.5 * (ba.float() + bb.float())


def match_frob_norm(dw: torch.Tensor, target_norm: float) -> torch.Tensor:
    cur = float(dw.norm().item())
    if cur <= 1e-12:
        return dw
    return dw * (target_norm / cur)


def lowrank_frob_norm(a: torch.Tensor, b: torch.Tensor) -> float:
    return math.sqrt(max(0.0, float(((b.T @ b) * (a @ a.T)).sum().item())))


def lowrank_inner(a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor) -> float:
    return float(((b1.T @ b2) * (a1 @ a2.T)).sum().item())


def evaluate_r3ab(root: Path, seeds=(11, 22, 33, 44, 55)):
    r3a = torch.load(root / 'audit/qwen4-star-sft-r3-rtx/lora_state.pt', map_location='cpu', weights_only=True)
    r3b = torch.load(root / 'audit/qwen4-star-sft-r3b-rtx/lora_state.pt', map_location='cpu', weights_only=True)

    methods = ('svd_block_choice', 'svd_truncated_avg', 'block_choice', 'linear_factors')
    buckets = defaultdict(lambda: defaultdict(list))

    for name in sorted(r3a.keys()):
        fam = family_of(name)
        sc = float(r3a[name]['scaling'])
        aa, ba = r3a[name]['A'].float(), r3a[name]['B'].float()
        ab, bb = r3b[name]['A'].float(), r3b[name]['B'].float()

        la, sa, ra = _compact_lora_svd(aa, ba)
        lb, sb, rb = _compact_lora_svd(ab, bb)
        sa_sc, sb_sc = sa * sc, sb * sc
        na = float(sa_sc.norm().item())
        nb = float(sb_sc.norm().item())
        # Exact ||dW_A + dW_B||_F via low-rank inner product (zero dense materialization!)
        ab_dot = (sc * sc) * lowrank_inner(aa, ba, ab, bb)
        sum_norm = math.sqrt(max(1e-18, na * na + nb * nb + 2.0 * ab_dot))
        target_norm = 0.5 * (na + nb)

        e4_a = float((sa_sc[:4] ** 2).sum().item()) + 1e-12
        e4_b = float((sb_sc[:4] ** 2).sum().item()) + 1e-12

        for method in methods:
            m_seeds = seeds if method in ('svd_block_choice', 'block_choice') else (seeds[0],)
            for s_idx in m_seeds:
                if method == 'svd_block_choice':
                    am, bm = factor_svd_block_choice_from_svd(la, sa, ra, lb, sb, rb, seed=s_idx, elite_k=8)
                elif method == 'block_choice':
                    am, bm = factor_block_choice(aa, ba, ab, bb, seed=s_idx)
                elif method == 'svd_truncated_avg':
                    am, bm = factor_svd_truncated_avg(aa, ba, ab, bb)
                else:
                    am, bm = factor_linear(aa, ba, ab, bb)

                cur_norm = sc * lowrank_frob_norm(am, bm)
                scale_f = (target_norm / cur_norm) if cur_norm > 1e-12 else 0.0
                eff_sc = sc * scale_f

                proj_a = eff_sc * ((la[:, :4].T @ bm) * (ra[:4, :] @ am.T)).sum(dim=1)
                proj_b = eff_sc * ((lb[:, :4].T @ bm) * (rb[:4, :] @ am.T)).sum(dim=1)
                rec_a = float((proj_a.clamp(min=0.0).minimum(sa_sc[:4]) ** 2).sum().item() / e4_a)
                rec_b = float((proj_b.clamp(min=0.0).minimum(sb_sc[:4]) ** 2).sum().item() / e4_b)

                dot_sum = eff_sc * sc * (lowrank_inner(am, bm, aa, ba) + lowrank_inner(am, bm, ab, bb))
                cos_sum = float(dot_sum / (target_norm * sum_norm + 1e-12))

                er = lowrank_erank(am, bm)

                for scope in ('all_250_modules', fam):
                    b = buckets[(method, scope)]
                    b['top4_rec_a'].append(rec_a)
                    b['top4_rec_b'].append(rec_b)
                    b['top4_rec_mean'].append(0.5 * (rec_a + rec_b))
                    b['top4_rec_min'].append(min(rec_a, rec_b))
                    b['cos_to_sum'].append(cos_sum)
                    b['erank'].append(er)

    rows = []
    for (method, scope), b in sorted(buckets.items()):
        rows.append(dict(
            method=method,
            scope=scope,
            top4_retention_mean_pct=round(100.0 * float(np.mean(b['top4_rec_mean'])), 2),
            top4_retention_std_pct=round(100.0 * float(np.std(b['top4_rec_mean'])), 2),
            top4_retention_min_parent_pct=round(100.0 * float(np.mean(b['top4_rec_min'])), 2),
            cos_to_parent_sum=round(float(np.mean(b['cos_to_sum'])), 4),
            mean_erank_of_32=round(float(np.mean(b['erank'])), 2),
        ))
    return rows


async def capture(rows):
    import qualia

    table = qualia.table(TABLE, title='Norm- and rank-matched (r=32) LoRA merge on real Qwen4 R3A/R3B weights (250 modules, 5 seeds)')
    print(await table.write(rows, row_ids=[f'{r["method"]}:{r["scope"]}' for r in rows]), flush=True)


def main():
    root = Path('.')
    rows = evaluate_r3ab(root)
    out = root / 'audit/qwen4-star-eval200-rtx/r3ab_norm_matched_merge.json'
    out.write_text(json.dumps(rows, indent=2) + '\n')
    for r in rows:
        if r['scope'] == 'all_250_modules':
            print(r)
    asyncio.run(capture(rows))


if __name__ == '__main__':
    main()
