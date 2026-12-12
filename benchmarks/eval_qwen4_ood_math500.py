"""Out-of-distribution evaluation of fused Qwen4-35B-A3B-NVFP4 checkpoints on MATH-500 integer problems (max_tokens=1024)."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_k3matched import wilson_ci
from train_qwen4_darwin_math import record_details, solve, split_math

TABLE = 'qwen4-star-ood-math500-v1'


async def capture(row, row_id, table_name):
    import qualia

    table = qualia.table(table_name, title='Out-of-distribution MATH-500 integer eval (Qwen4 frozen vs STaR+Darwin)')
    print(await table.write([row], row_ids=[row_id]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    # All 311 exact-integer problems in MATH-500 (strictly OOD from MATH-lighteval training pool!)
    pool, = split_math(args.data, 0, (args.n_items,))
    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.85, max_num_seqs=32, enforce_eager=True,
        enable_prefix_caching=False, moe_backend='cutlass',
    )
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=0)
    t0 = monotonic()
    res = solve(llm, tokenizer, pool, gen)
    wall = monotonic() - t0
    record_details(root, args.label, res)

    solved = sum(r['passed'] for r in res)
    lo, hi = wilson_ci(solved, len(res))
    row = dict(
        name=args.label, n=len(res), solved=solved, accuracy=round(solved / len(res), 4),
        wilson_lo=lo, wilson_hi=hi,
        completion_tokens=sum(r['completion_tokens'] for r in res),
        wall_seconds=round(wall, 2), max_tokens=args.max_tokens,
    )
    (root / f'{args.label}_summary.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2), flush=True)
    if args.capture:
        asyncio.run(capture(row, args.label, args.table_name))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--n-items', type=int, default=300)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--table-name', default=TABLE)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
