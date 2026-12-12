"""Rank-8 multi-generation Darwin on Qwen4 NVFP4: block_choice vs mutation_only at matched k3 and token-penalized fitness."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_dense import paired
from train_qwen4_darwin_k3matched import crossover_b_mode, damp_to_trust, paired_diff_ci, wilson_ci
from train_qwen4_darwin_math import (
    TRUST, FusedAttentionUpdates, adapter_shapes, anchors, drift,
    fixed_logps, format_prompts, fresh_partitions, record_details, solve, split_math,
)

TABLE = 'qwen4-darwin-r8-6gen-v1'


class RankPopulation:
    def __init__(self, model, root, seed, rank=8):
        import torch

        self.torch = torch
        self.rank = int(rank)
        self.rng = torch.Generator().manual_seed(int(seed))
        self.root = root
        self.shapes = adapter_shapes(model)
        self.a = {
            key: torch.linalg.qr(torch.randn(cols, self.rank, generator=self.rng))[0].T.contiguous()
            for key, (_, cols) in self.shapes.items()
        }
        self.zero = {key: torch.zeros(rows, self.rank) for key, (rows, _) in self.shapes.items()}

    def mutants(self, parent, sigma, pairs=2):
        torch = self.torch
        for _ in range(pairs):
            noise = {key: sigma * torch.randn(value.shape, generator=self.rng) for key, value in parent.items()}
            for sign in (1, -1):
                upd = {key: value.float() + sign * noise[key] for key, value in parent.items()}
                for mat in upd.values():
                    norm = mat.norm(dim=1, keepdim=True).clamp_min(1e-9)
                    mat.mul_((0.12 / norm).clamp(max=1.0))
                yield upd

    def save(self, name, b):
        from safetensors.torch import save_file

        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(
            r=self.rank, lora_alpha=self.rank, lora_dropout=0.0, bias='none',
            peft_type='LORA', task_type='CAUSAL_LM', target_modules=['q_proj', 'v_proj'],
            base_model_name_or_path='primitive-ai/Qwen4-35B-A3B-NVFP4', inference_mode=True,
        )
        (folder / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
        weights = {
            f'base_model.model.{key}.lora_{side}.weight': mat.contiguous()
            for side, mats in (('A', self.a), ('B', b)) for key, mat in mats.items()
        }
        save_file(weights, folder / 'adapter_model.safetensors')
        return b


def mutate_only(parent, seed, sigma_mut):
    import torch

    gen = torch.Generator().manual_seed(int(seed))
    out = {}
    for key in sorted(parent.keys()):
        w = parent[key].float() + float(sigma_mut) * torch.randn(parent[key].shape, generator=gen)
        norm = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
        w.mul_((0.12 / norm).clamp(max=1.0))
        out[key] = w
    return out


def token_penalized_key(row, base_mean_tok, penalty_per_tok=0.005):
    """Maximize solved minus penalty for tokens above frozen baseline; break ties by fewer tokens and lower k3."""
    mean_tok = row['completion_tokens'] / max(1, row['n'])
    excess = max(0.0, mean_tok - float(base_mean_tok))
    eff_score = float(row['solved']) - float(penalty_per_tok) * excess
    return (round(eff_score, 4), int(row['solved']), -int(row['completion_tokens']), -float(row['anchor_k3']))


def load_manifest_items(data_path: Path, manifest_path: Path):
    """Reconstruct exact (id, problem, answer) tuples for the frozen holdout & anchor manifest."""
    man = json.loads(manifest_path.read_text())
    all_items, = split_math(data_path, 0, (sum(1 for _ in data_path.read_text().splitlines()),))
    by_id = {r[0]: r for r in all_items}
    holdout = [by_id[k] for k in man['splits']['holdout']]
    cal = [by_id[k] for k in man['splits']['anchor']]
    return holdout, cal


def load_opus_predictions(path: Path, holdout_ids):
    if path is None:
        return None
    by_id = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_id[r['problem_id']] = r
    if not set(holdout_ids).issubset(by_id):
        raise ValueError('Opus predictions file is missing holdout problem IDs')
    return [by_id[i] for i in holdout_ids]


async def capture(records, run_id, table_name):
    import qualia

    table = qualia.table(table_name, title='Rank-8 6-gen Darwin: block_choice vs mutation_only (k3-matched, n=200 holdout)')
    print(await table.write(records, row_ids=[f'{run_id}:{r["name"]}' for r in records]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)

    holdout, cal = load_manifest_items(args.data, args.confirm_manifest)
    selection, = fresh_partitions(
        args.data, args.seed, (args.selection_size,),
        [*args.exclude_manifest, args.confirm_manifest],
    )
    manifest = dict(
        seed=args.seed, rank=args.rank, generations=args.generations, children=args.children,
        selection_size=len(selection), holdout_size=len(holdout), max_tokens=args.max_tokens,
        sigma_init=args.sigma_init, sigma_mut=args.sigma_mut, token_penalty=args.token_penalty,
        confirm_manifest=str(args.confirm_manifest),
        opus_comparator='loaded' if args.opus_predictions else 'unavailable_no_authorized_endpoint',
        splits=dict(selection=[r[0] for r in selection], holdout=[r[0] for r in holdout], anchor=[r[0] for r in cal]),
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    pop = RankPopulation(args.model, root / 'adapters', args.seed, rank=args.rank)

    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.82, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    merger = FusedAttentionUpdates(llm, args.model, pop)
    gen_params = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=args.seed)
    refs, starts = anchors(llm, tokenizer, cal, SamplingParams)
    anchor_base = fixed_logps(llm, refs, starts, SamplingParams)

    def measure_k3(upd):
        if upd is None:
            return 0.0
        merger.apply(upd)
        try:
            return float(drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams)))
        finally:
            merger.apply()

    rows, sent = [], 0

    def publish_new():
        nonlocal sent
        if args.capture and len(rows) > sent:
            asyncio.run(capture(rows[sent:], root.name, args.table_name))
            sent = len(rows)

    def eval_run(name, arm, split, gen_idx, data, upd, k3, damp=1.0):
        t0 = monotonic()
        merger.apply(upd)
        try:
            res = solve(llm, tokenizer, data, gen_params)
        finally:
            merger.apply()
        wall = monotonic() - t0
        record_details(root, name, res)
        solved = sum(r['passed'] for r in res)
        lo, hi = wilson_ci(solved, len(res))
        row = dict(
            name=name, arm=arm, split=split, generation=gen_idx, n=len(res), solved=solved,
            accuracy=round(solved / len(res), 4), wilson_lo=lo, wilson_hi=hi,
            completion_tokens=sum(r['completion_tokens'] for r in res),
            wall_seconds=round(wall, 2), anchor_k3=round(float(k3), 5),
            damping=round(float(damp), 4), eligible=bool(k3 <= TRUST),
        )
        rows.append(row)
        print(row, flush=True)
        return res, row

    _, base_sel = eval_run('frozen-selection', 'frozen', 'selection', -1, selection, None, 0.0)
    base_mean_tok = base_sel['completion_tokens'] / len(selection)
    frozen_ho, frozen_ho_row = eval_run('frozen-holdout-200', 'frozen', 'holdout', -1, holdout, None, 0.0)
    publish_new()

    # Shared Rank-8 initial elite archive (4 mirrored mutants damped to k3<=0.06)
    init_elites = [(base_sel, pop.zero)]
    for idx, b_raw in enumerate(pop.mutants(pop.zero, args.sigma_init, pairs=2)):
        b_d, k3, damp = damp_to_trust(b_raw, measure_k3)
        _, r = eval_run(f'init-{idx}', 'shared_init', 'selection', 0, selection, b_d, k3, damp)
        if r['eligible']:
            init_elites.append((r, b_d))
    publish_new()
    init_elites.sort(key=lambda pair: token_penalized_key(pair[0], base_mean_tok, args.token_penalty), reverse=True)
    top_init = init_elites[:4]

    arm_best = {}
    for arm in ('block_choice', 'mutation_only'):
        archive = list(top_init)
        for g in range(1, args.generations + 1):
            if monotonic() - started > args.seconds - 420:
                break
            for c_idx in range(args.children):
                c_seed = args.seed * 1000 + g * 100 + c_idx + (0 if arm == 'block_choice' else 50)
                if arm == 'block_choice':
                    p0 = archive[c_idx % len(archive)][1]
                    p1 = archive[(c_idx + 1) % len(archive)][1]
                    cand_raw = crossover_b_mode(p0, p1, 'block_choice', seed=c_seed, sigma_mut=args.sigma_mut)
                else:
                    p0 = archive[c_idx % len(archive)][1]
                    cand_raw = mutate_only(p0, seed=c_seed, sigma_mut=args.sigma_mut)
                cand_d, k3, damp = damp_to_trust(cand_raw, measure_k3)
                _, r = eval_run(f'{arm}-g{g}-c{c_idx}', arm, 'selection', g, selection, cand_d, k3, damp)
                if r['eligible']:
                    archive.append((r, cand_d))
            archive.sort(key=lambda pair: token_penalized_key(pair[0], base_mean_tok, args.token_penalty), reverse=True)
            archive = archive[:4]
            publish_new()
        best_r, best_b = archive[0]
        pop.save(f'selected-{arm}', best_b)
        arm_best[arm] = (best_r, best_b)

    ho_summary = {}
    ho_results = {}
    for arm in ('block_choice', 'mutation_only'):
        best_r, best_b = arm_best[arm]
        res, row = eval_run(f'holdout200-{arm}', arm, 'holdout', args.generations, holdout,
                            best_b, best_r['anchor_k3'], best_r['damping'])
        publish_new()
        ho_results[arm] = res
        vs = paired(frozen_ho, res)
        diff, lo, hi = paired_diff_ci(vs['wins'], vs['losses'], len(holdout))
        ho_summary[arm] = dict(
            selected=best_r['name'], solved=row['solved'], n=len(holdout),
            wilson_ci=[row['wilson_lo'], row['wilson_hi']],
            tokens=row['completion_tokens'], wall_s=row['wall_seconds'],
            anchor_k3=row['anchor_k3'], **vs, diff=diff, diff_ci=[lo, hi],
        )

    bc_vs_mut = paired(ho_results['mutation_only'], ho_results['block_choice'])
    d_bm, lo_bm, hi_bm = paired_diff_ci(bc_vs_mut['wins'], bc_vs_mut['losses'], len(holdout))

    opus_preds = load_opus_predictions(args.opus_predictions, [r[0] for r in holdout])
    summary = dict(
        frozen_holdout=dict(
            solved=frozen_ho_row['solved'], n=len(holdout),
            wilson_ci=[frozen_ho_row['wilson_lo'], frozen_ho_row['wilson_hi']],
            tokens=frozen_ho_row['completion_tokens'], wall_s=frozen_ho_row['wall_seconds'],
        ),
        arms=ho_summary,
        block_vs_mutation_only=dict(**bc_vs_mut, diff=d_bm, diff_ci=[lo_bm, hi_bm]),
        opus_comparator='unavailable_no_authorized_endpoint' if opus_preds is None else 'evaluated',
        elapsed_seconds=round(monotonic() - started, 2),
        records=rows,
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'confirm-manifest', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    p.add_argument('--opus-predictions', type=Path, default=None)
    p.add_argument('--seed', type=int, default=424242)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--selection-size', type=int, default=32)
    p.add_argument('--generations', type=int, default=5)
    p.add_argument('--children', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--sigma-init', type=float, default=0.008)
    p.add_argument('--sigma-mut', type=float, default=0.003)
    p.add_argument('--token-penalty', type=float, default=0.005)
    p.add_argument('--seconds', type=int, default=2400)
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
