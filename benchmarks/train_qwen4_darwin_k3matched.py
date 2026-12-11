"""Multi-seed k3-controlled Darwin crossover on Qwen4 NVFP4: block_choice vs random_choice vs random_mean."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_crossover import cost_aware_key
from train_qwen4_darwin_dense import paired
from train_qwen4_darwin_math import (
    TRUST, FusedAttentionUpdates, Population, anchors, drift, exact_p,
    fixed_logps, format_prompts, record_details, solve, split_math,
)

TABLE = 'qwen4-darwin-k3matched-v1'
ARMS = ('block_choice', 'random_choice', 'random_mean')


def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        raise ValueError('n must be positive')
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def paired_diff_ci(wins, losses, n, z=1.959963984540054):
    if n <= 0:
        raise ValueError('n must be positive')
    diff = (wins - losses) / n
    var = ((wins + losses) / n - diff * diff) / n
    se = math.sqrt(max(0.0, var))
    return round(diff, 4), round(diff - z * se, 4), round(diff + z * se, 4)


def crossover_b_mode(pa, pb, mode, seed, sigma_mut=0.0):
    """Combine B tensors on a shared orthonormal A basis by block_choice, random_choice, or random_mean."""
    import torch

    gen = torch.Generator().manual_seed(int(seed))
    child = {}
    for key in sorted(pa.keys()):
        a = pa[key].float()
        b = pb[key].float()
        if mode == 'block_choice':
            # Coupled rank-column discrete choice: each rank column r stays intact from one parent
            col_mask = (torch.rand((1, a.shape[1]), generator=gen) < 0.5)
            w = torch.where(col_mask, a, b)
        elif mode == 'random_choice':
            mask = torch.rand(a.shape, generator=gen) < 0.5
            w = torch.where(mask, a, b)
        elif mode == 'random_mean':
            u = torch.rand(a.shape, generator=gen)
            w = u * a + (1.0 - u) * b
        else:
            raise ValueError(f'Unknown mode: {mode}')
        if sigma_mut > 0.0:
            w = w + sigma_mut * torch.randn(w.shape, generator=gen)
        norm = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
        w.mul_((0.12 / norm).clamp(max=1.0))
        child[key] = w
    return child


def scale_b(b_dict, factor):
    return {k: v.float() * float(factor) for k, v in b_dict.items()}


def damp_to_trust(b_dict, measure_k3, target=0.045, ceiling=TRUST, max_steps=3):
    """Paper II closed-loop anchor damping: rescale B to bring k3 inside the trust region."""
    cur = b_dict
    k3 = measure_k3(cur)
    scale_total = 1.0
    for _ in range(max_steps):
        if k3 <= ceiling or k3 <= 1e-12:
            break
        factor = max(0.15, min(0.85, math.sqrt(target / k3)))
        cur = scale_b(cur, factor)
        scale_total *= factor
        k3 = measure_k3(cur)
    return cur, k3, scale_total


async def capture(records, run_id, table_name):
    import qualia

    table = qualia.table(table_name, title='k3-controlled multi-seed Darwin crossover on Qwen4 NVFP4')
    print(await table.write(records, row_ids=[f'{run_id}:{r["name"]}' for r in records]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    # Deterministic partition on fresh MATH-lighteval integer pool (strictly disjoint from MATH-500)
    selection, holdout, cal = split_math(args.data, args.split_seed, (args.selection_size, args.holdout_size, 8))
    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    manifest = dict(
        split_seed=args.split_seed, seeds=args.seeds, dataset_sha256=dataset_sha,
        max_tokens=args.max_tokens, sigma_init=args.sigma_init, sigma_mut=args.sigma_mut,
        splits={k: [r[0] for r in d] for k, d in zip(('selection', 'holdout', 'anchor'), (selection, holdout, cal), strict=True)},
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    longest = max(len(tokenizer.encode(p, add_special_tokens=False))
                  for p in format_prompts(tokenizer, selection + holdout + cal))
    if longest + args.max_tokens >= 2048:
        raise ValueError(f'Prompt+cap exceeds context: {longest} + {args.max_tokens} >= 2048')

    pop0 = Population(args.model, root / 'adapters', args.seeds[0])
    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.82, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    merger = FusedAttentionUpdates(llm, args.model, pop0)
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=args.split_seed)
    refs, starts = anchors(llm, tokenizer, cal, SamplingParams)
    anchor_base = fixed_logps(llm, refs, starts, SamplingParams)

    def measure_k3(update):
        if update is None:
            return 0.0
        merger.apply(update)
        try:
            k3 = drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams))
        finally:
            merger.apply()
        if not math.isfinite(k3):
            raise RuntimeError('Non-finite k3')
        return float(k3)

    zero_k3 = measure_k3(pop0.zero)
    if zero_k3 > 1e-4:
        raise RuntimeError(f'Zero control k3 failed: {zero_k3}')
    print(f'Anchor tokens={len(anchor_base)}, zero_k3={zero_k3:.6g}', flush=True)

    rows, sent = [], 0

    def publish_new():
        nonlocal sent
        if args.capture and len(rows) > sent:
            asyncio.run(capture(rows[sent:], root.name, args.table_name))
            sent = len(rows)

    def eval_run(name, seed, arm, split, data, update, k3, damping=1.0):
        t0 = monotonic()
        merger.apply(update)
        try:
            res = solve(llm, tokenizer, data, gen)
        finally:
            merger.apply()
        wall = monotonic() - t0
        record_details(root, name, res)
        solved = sum(r['passed'] for r in res)
        lo, hi = wilson_ci(solved, len(res))
        row = dict(
            name=name, seed=seed, arm=arm, split=split, n=len(res), solved=solved,
            accuracy=round(solved / len(res), 4), wilson_lo=lo, wilson_hi=hi,
            completion_tokens=sum(r['completion_tokens'] for r in res),
            wall_seconds=round(wall, 2), anchor_k3=round(float(k3), 5),
            damping=round(float(damping), 4), eligible=bool(k3 <= TRUST),
        )
        rows.append(row)
        print(row, flush=True)
        return res, row

    # Shared frozen baseline on selection and holdout
    _, base_sel = eval_run('frozen-selection', 0, 'frozen', 'selection', selection, None, 0.0)
    frozen_ho, frozen_ho_row = eval_run('frozen-holdout', 0, 'frozen', 'holdout', holdout, None, 0.0)
    publish_new()

    seed_summaries = {}
    for seed in args.seeds:
        if monotonic() - started > args.seconds - 240:
            break
        pop_s = Population(args.model, root / 'adapters' / f's{seed}', seed)
        # Share the exact same orthonormal A basis bound in merger so only B varies cleanly across seeds
        pop_s.a = pop0.a

        # Build two genuinely distinct non-zero k3-damped parent elites for this seed
        parents = []
        for idx, b_raw in enumerate(pop_s.mutants(pop_s.zero, args.sigma_init)):
            b_damped, k3, damp = damp_to_trust(b_raw, measure_k3)
            _, r = eval_run(f's{seed}-init-{idx}', seed, 'shared_init', 'selection', selection, b_damped, k3, damp)
            if r['eligible']:
                parents.append((r, b_damped))
        publish_new()
        parents.sort(key=lambda pair: cost_aware_key(pair[0]), reverse=True)
        p0_r, p0_b = parents[0]
        p1_r, p1_b = parents[1] if len(parents) > 1 else (p0_r, p0_b)

        seed_ho = {}
        seed_sel = {}
        for arm in ARMS:
            if monotonic() - started > args.seconds - 180:
                break
            best_r, best_b = base_sel, None
            for c_idx in range(args.children):
                c_raw = crossover_b_mode(p0_b, p1_b, arm, seed=seed * 100 + c_idx, sigma_mut=args.sigma_mut)
                c_damped, k3, damp = damp_to_trust(c_raw, measure_k3)
                _, r = eval_run(f's{seed}-{arm}-c{c_idx}', seed, arm, 'selection', selection, c_damped, k3, damp)
                if r['eligible'] and cost_aware_key(r) > cost_aware_key(best_r):
                    best_r, best_b = r, c_damped
            publish_new()
            if best_b is not None:
                pop_s.save(f'selected-{arm}', best_b)
            ho_res, ho_row = eval_run(f's{seed}-holdout-{arm}', seed, arm, 'holdout', holdout,
                                      best_b, best_r['anchor_k3'], best_r['damping'])
            publish_new()
            vs = paired(frozen_ho, ho_res)
            diff, ci_lo, ci_hi = paired_diff_ci(vs['wins'], vs['losses'], len(holdout))
            seed_ho[arm] = dict(selected=best_r['name'], holdout_solved=ho_row['solved'],
                                tokens=ho_row['completion_tokens'], wall_s=ho_row['wall_seconds'],
                                anchor_k3=ho_row['anchor_k3'], **vs, diff=diff, diff_ci=[ci_lo, ci_hi])
            seed_sel[arm] = best_r['name']
        seed_summaries[str(seed)] = seed_ho
        (root / 'checkpoint.json').write_text(json.dumps(seed_summaries, indent=2) + '\n')

    summary = dict(
        frozen_holdout=dict(solved=frozen_ho_row['solved'], n=len(holdout),
                            wilson_ci=[frozen_ho_row['wilson_lo'], frozen_ho_row['wilson_hi']],
                            tokens=frozen_ho_row['completion_tokens'], wall_s=frozen_ho_row['wall_seconds']),
        by_seed=seed_summaries,
        elapsed_seconds=round(monotonic() - started, 2),
        records=rows,
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--split-seed', type=int, default=314159)
    p.add_argument('--seeds', type=int, nargs='+', default=[104729, 209441])
    p.add_argument('--selection-size', type=int, default=24)
    p.add_argument('--holdout-size', type=int, default=96)
    p.add_argument('--children', type=int, default=3)
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--sigma-init', type=float, default=0.009)
    p.add_argument('--sigma-mut', type=float, default=0.003)
    p.add_argument('--seconds', type=int, default=1400)
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
