"""Confirmatory 200-item disjoint eval of frozen Qwen4 + run-12 block_choice adapters and their crossover."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic

from safetensors.torch import load_file
from train_qwen4_darwin_dense import paired
from train_qwen4_darwin_k3matched import crossover_b_mode, damp_to_trust, paired_diff_ci, wilson_ci
from train_qwen4_darwin_math import (
    TRUST, FusedAttentionUpdates, Population, anchors, drift,
    fixed_logps, format_prompts, fresh_partitions, record_details, solve,
)

TABLE = 'qwen4-darwin-confirm200-v1'


def load_b_dict(adapter_dir: Path):
    st = load_file(str(adapter_dir / 'adapter_model.safetensors'))
    out = {}
    for k, v in st.items():
        if k.endswith('.lora_B.weight'):
            base = k.removeprefix('base_model.model.').removesuffix('.lora_B.weight')
            out[base] = v.float()
    return out


def load_a_dict(adapter_dir: Path):
    st = load_file(str(adapter_dir / 'adapter_model.safetensors'))
    out = {}
    for k, v in st.items():
        if k.endswith('.lora_A.weight'):
            base = k.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
            out[base] = v.float()
    return out


async def capture(records, run_id, table_name):
    import qualia

    table = qualia.table(table_name, title='Confirmatory 200-item disjoint evaluation on Qwen4 NVFP4')
    print(await table.write(records, row_ids=[f'{run_id}:{r["name"]}' for r in records]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)

    # Strictly disjoint from MATH-500 (already excluded in math_fresh_pool.jsonl) AND run 12 manifest
    holdout, cal = fresh_partitions(
        args.data, args.split_seed, (args.holdout_size, 8), args.exclude_manifest
    )
    manifest = dict(
        split_seed=args.split_seed,
        dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        excluded_manifests=[str(p) for p in args.exclude_manifest],
        max_tokens=args.max_tokens,
        splits={'holdout': [r[0] for r in holdout], 'anchor': [r[0] for r in cal]},
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    longest = max(len(tokenizer.encode(p, add_special_tokens=False))
                  for p in format_prompts(tokenizer, holdout + cal))
    if longest + args.max_tokens >= 2048:
        raise ValueError(f'Prompt+cap exceeds context: {longest} + {args.max_tokens} >= 2048')

    # Load exact shared A basis and B tensors from run-12 adapters
    a1 = load_a_dict(args.adapter1)
    b1 = load_b_dict(args.adapter1)
    b2 = load_b_dict(args.adapter2)

    pop = Population(args.model, root / 'adapters', 0)
    pop.a = a1  # exact basis saved with run-12 adapters

    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.82, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    merger = FusedAttentionUpdates(llm, args.model, pop)
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=args.split_seed)
    refs, starts = anchors(llm, tokenizer, cal, SamplingParams)
    anchor_base = fixed_logps(llm, refs, starts, SamplingParams)

    def measure_k3(update):
        if update is None:
            return 0.0
        merger.apply(update)
        try:
            return float(drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams)))
        finally:
            merger.apply()

    # Build a k3-damped rank-block crossover child of s104729 x s209441
    b_cross_raw = crossover_b_mode(b1, b2, 'block_choice', seed=777, sigma_mut=0.0)
    b_cross, k3_cross, damp_cross = damp_to_trust(b_cross_raw, measure_k3)
    pop.save('s1xs2-block_choice', b_cross)

    candidates = [
        ('frozen-200', None, 0.0, 1.0),
        ('s104729-block_choice-200', b1, measure_k3(b1), 1.0),
        ('s209441-block_choice-200', b2, measure_k3(b2), 1.0),
        ('s1xs2-block_crossover-200', b_cross, k3_cross, damp_cross),
    ]

    rows, results_by_name = [], {}
    for name, upd, k3, damp in candidates:
        t0 = monotonic()
        merger.apply(upd)
        try:
            res = solve(llm, tokenizer, holdout, gen)
        finally:
            merger.apply()
        wall = monotonic() - t0
        record_details(root, name, res)
        results_by_name[name] = res
        solved = sum(r['passed'] for r in res)
        lo, hi = wilson_ci(solved, len(res))
        row = dict(
            name=name, n=len(res), solved=solved, accuracy=round(solved / len(res), 4),
            wilson_lo=lo, wilson_hi=hi,
            completion_tokens=sum(r['completion_tokens'] for r in res),
            wall_seconds=round(wall, 2), anchor_k3=round(float(k3), 5), damping=round(float(damp), 4),
        )
        rows.append(row)
        print(row, flush=True)
        if args.capture:
            asyncio.run(capture([row], root.name, args.table_name))

    vs_frozen = {}
    f_res = results_by_name['frozen-200']
    for name, _, _, _ in candidates[1:]:
        vs = paired(f_res, results_by_name[name])
        diff, ci_lo, ci_hi = paired_diff_ci(vs['wins'], vs['losses'], len(holdout))
        vs_frozen[name] = dict(**vs, diff=diff, diff_ci=[ci_lo, ci_hi])

    summary = dict(
        n_holdout=len(holdout),
        vs_frozen=vs_frozen,
        elapsed_seconds=round(monotonic() - started, 2),
        records=rows,
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output', 'adapter1', 'adapter2'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    p.add_argument('--split-seed', type=int, default=271828)
    p.add_argument('--holdout-size', type=int, default=200)
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
