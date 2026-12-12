"""Evaluate a fused Qwen4-35B-A3B-NVFP4 checkpoint on the frozen 200-item confirmatory holdout vs frozen-200."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_dense import paired
from train_qwen4_darwin_k3matched import paired_diff_ci, wilson_ci
from train_qwen4_darwin_math import format_prompts, record_details, solve
from train_qwen4_darwin_r8_6gen import load_manifest_items

TABLE = 'qwen4-star-eval200-v1'


def load_frozen_baseline(ledger_path: Path, holdout_ids):
    by_id = {}
    for line in ledger_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get('measurement') == 'frozen-200':
                by_id[r['problem_id']] = r
    return [by_id[i] for i in holdout_ids]


async def capture(row, row_id, table_name):
    import qualia

    table = qualia.table(table_name, title='Gradient STaR+SimPO + Darwin block_choice eval on frozen 200-item holdout')
    print(await table.write([row], row_ids=[row_id]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    holdout, _ = load_manifest_items(args.data, args.confirm_manifest)
    frozen_res = load_frozen_baseline(args.frozen_ledger, [r[0] for r in holdout])

    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.85, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=271828)
    t_eval = monotonic()
    res = solve(llm, tokenizer, holdout, gen)
    wall = monotonic() - t_eval
    record_details(root, args.label, res)

    solved = sum(r['passed'] for r in res)
    lo, hi = wilson_ci(solved, len(res))
    vs = paired(frozen_res, res)
    diff, d_lo, d_hi = paired_diff_ci(vs['wins'], vs['losses'], len(holdout))
    f_tok = sum(r['completion_tokens'] for r in frozen_res)
    m_tok = sum(r['completion_tokens'] for r in res)

    row = dict(
        name=args.label, n=len(res), solved=solved, accuracy=round(solved / len(res), 4),
        wilson_lo=lo, wilson_hi=hi,
        wins_vs_frozen=vs['wins'], losses_vs_frozen=vs['losses'],
        diff_vs_frozen=diff, diff_ci_lo=d_lo, diff_ci_hi=d_hi, exact_p=round(vs['exact_p'], 5),
        completion_tokens=m_tok, token_delta_pct=round(100.0 * (m_tok - f_tok) / f_tok, 2),
        wall_seconds=round(wall, 2),
    )
    (root / f'{args.label}_summary.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2), flush=True)
    if args.capture:
        asyncio.run(capture(row, args.label, args.table_name))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'confirm-manifest', 'frozen-ledger', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--max-tokens', type=int, default=768)
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
