"""Live Darwin multi-parent LoRA crossover on Qwen4-35B-A3B-NVFP4: random_choice vs random_mean."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_dense import paired
from train_qwen4_darwin_math import (
    RANK, TRUST, FusedAttentionUpdates, Population, anchors, drift, exact_p,
    fixed_logps, format_prompts, fresh_partitions, record_details, solve,
)

TABLE = 'qwen4-darwin-crossover-rtx-v1'


def crossover_b(pa, pb, mode, seed, sigma_mut=0.0):
    """Combine two output-projection dicts B on a shared orthonormal A basis."""
    import torch

    gen = torch.Generator().manual_seed(int(seed))
    child = {}
    for key in sorted(pa.keys()):
        a = pa[key].float()
        b = pb[key].float()
        if mode == 'random_choice':
            mask = torch.rand(a.shape, generator=gen) < 0.5
            w = torch.where(mask, a, b)
        elif mode == 'random_mean':
            u = torch.rand(a.shape, generator=gen)
            w = u * a + (1.0 - u) * b
        else:
            raise ValueError(f'Unknown crossover mode: {mode}')
        if sigma_mut > 0.0:
            w = w + sigma_mut * torch.randn(w.shape, generator=gen)
        norm = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
        w.mul_((0.12 / norm).clamp(max=1.0))
        child[key] = w
    return child


def cost_aware_key(row):
    """Maximize exact solves, then minimize completion tokens, then anchor drift."""
    return (row['solved'], -row['completion_tokens'], -row['anchor_k3'])


async def capture(records, run_id, table_name):
    import qualia

    table = qualia.table(table_name, title='Darwin Qwen4 crossover: random_choice vs random_mean')
    print(await table.write(records, row_ids=[f'{run_id}:{r["name"]}' for r in records]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    sizes = (args.selection_size, args.holdout_size, 6)
    training, holdout, cal = fresh_partitions(args.data, args.seed, sizes, args.exclude_manifest)
    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    manifest = dict(
        seed=args.seed, dataset_sha256=dataset_sha, max_tokens=args.max_tokens,
        splits={label: [r[0] for r in data] for label, data in
                zip(('selection', 'holdout', 'anchor'), (training, holdout, cal), strict=True)},
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    pop = Population(args.model, root / 'adapters', args.seed)
    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    longest = max(len(tokenizer.encode(p, add_special_tokens=False))
                  for p in format_prompts(tokenizer, training + holdout + cal))
    if longest + args.max_tokens >= 2048:
        raise ValueError(f'Prompt+cap exceeds context: {longest} + {args.max_tokens} >= 2048')

    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.82, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    merger = FusedAttentionUpdates(llm, args.model, pop)
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=args.seed)
    refs, starts = anchors(llm, tokenizer, cal, SamplingParams)
    anchor_base = fixed_logps(llm, refs, starts, SamplingParams)

    merger.apply(pop.zero)
    zero_drift = drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams))
    merger.apply()
    if not math.isfinite(zero_drift) or zero_drift > 1e-4:
        raise RuntimeError(f'Zero control drift failed: {zero_drift}')
    print(f'Anchor tokens={len(anchor_base)}, zero_k3={zero_drift:.6g}', flush=True)

    rows, sent = [], 0

    def publish_new():
        nonlocal sent
        if args.capture and len(rows) > sent:
            asyncio.run(capture(rows[sent:], root.name, args.table_name))
            sent = len(rows)

    def eval_candidate(name, arm, split, data, update, generation):
        merger.apply(update)
        try:
            k3 = 0.0 if update is None else drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams))
            res = solve(llm, tokenizer, data, gen)
        finally:
            merger.apply()
        if not math.isfinite(k3):
            raise RuntimeError(f'Non-finite k3 for {name}')
        record_details(root, name, res)
        row = dict(
            name=name, arm=arm, split=split, generation=generation, n=len(res),
            solved=sum(r['passed'] for r in res),
            completion_tokens=sum(r['completion_tokens'] for r in res),
            anchor_k3=float(k3), eligible=bool(k3 <= TRUST),
        )
        rows.append(row)
        print(row, flush=True)
        return res, row

    # 1. Shared frozen baseline & shared Gen-0 parent pool (4 mirrored mutations)
    _, base_sel = eval_candidate('frozen-selection', 'frozen', 'selection', training, None, -1)
    publish_new()

    init_pool = [(base_sel, pop.zero)]
    for idx, b in enumerate(pop.mutants(pop.zero, 0.014)):
        _, r = eval_candidate(f'init-parent-{idx}', 'shared_init', 'selection', training, b, 0)
        if r['eligible']:
            init_pool.append((r, b))
    publish_new()

    init_pool.sort(key=lambda pair: cost_aware_key(pair[0]), reverse=True)
    # Two distinct top elites as shared initial parents for BOTH crossover arms
    p0_row, p0_b = init_pool[0]
    p1_row, p1_b = init_pool[1] if len(init_pool) > 1 else (p0_row, p0_b)
    print(f'Shared elites: {p0_row["name"]} ({p0_row["solved"]}/{p0_row["n"]}), '
          f'{p1_row["name"]} ({p1_row["solved"]}/{p1_row["n"]})', flush=True)

    # 2. Paired Darwin crossover arms: random_choice vs random_mean
    arm_best = {}
    for arm in ('random_choice', 'random_mean'):
        elites = [(p0_row, p0_b), (p1_row, p1_b)]
        for step in range(1, args.generations + 1):
            if monotonic() - started > args.seconds - 260:
                break
            pa_b, pb_b = elites[0][1], elites[1][1]
            sigma = 0.008 * (0.7 ** (step - 1))
            for c_idx in range(args.children_per_gen):
                if monotonic() - started > args.seconds - 260:
                    break
                c_seed = args.seed + step * 100 + c_idx
                child_b = crossover_b(pa_b, pb_b, arm, seed=c_seed, sigma_mut=sigma)
                _, r = eval_candidate(f'{arm}-g{step}-c{c_idx}', arm, 'selection', training, child_b, step)
                if r['eligible']:
                    elites.append((r, child_b))
            elites.sort(key=lambda pair: cost_aware_key(pair[0]), reverse=True)
            elites = elites[:2]
            publish_new()
            (root / 'selection_checkpoint.json').write_text(
                json.dumps({'arm': arm, 'step': step, 'top': [e[0]['name'] for e in elites]}, indent=2) + '\n'
            )
        best_r, best_b = elites[0]
        if best_r['name'] != 'frozen-selection':
            pop.save(f'selected-{arm}', best_b)
        arm_best[arm] = (best_r, best_b)

    # 3. Single paired held-out evaluation at identical cap
    frozen_ho, frozen_ho_row = eval_candidate('heldout-frozen', 'frozen', 'holdout', holdout, None, -1)
    ho_results = {'frozen': frozen_ho}
    for arm in ('random_choice', 'random_mean'):
        best_r, best_b = arm_best[arm]
        res, _ = eval_candidate(f'heldout-{arm}', arm, 'holdout', holdout,
                                None if best_r['name'] == 'frozen-selection' else best_b, best_r['generation'])
        ho_results[arm] = res
    publish_new()

    summary = dict(
        selected={arm: arm_best[arm][0]['name'] for arm in ('random_choice', 'random_mean')},
        zero_anchor_k3=zero_drift,
        vs_frozen={arm: paired(frozen_ho, ho_results[arm]) for arm in ('random_choice', 'random_mean')},
        choice_vs_mean=paired(ho_results['random_mean'], ho_results['random_choice']),
        max_completion_tokens=args.max_tokens,
        elapsed_seconds=monotonic() - started,
        records=rows,
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--seed', type=int, default=91427)
    p.add_argument('--generations', type=int, default=2)
    p.add_argument('--children-per-gen', type=int, default=3)
    p.add_argument('--selection-size', type=int, default=20)
    p.add_argument('--holdout-size', type=int, default=48)
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--seconds', type=int, default=1200)
    p.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
