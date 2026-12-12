"""Harvest K=8 live self-verified reasoning traces from Qwen4-35B-A3B-NVFP4 for gradient STaR/DPO LoRA training."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic

from train_qwen4_darwin_math import format_prompts, fresh_partitions, grade

TABLE = 'qwen4-star-harvest-v1'


async def capture(row, run_id):
    import qualia

    table = qualia.table(TABLE, title='Live K=8 self-verified trace harvest on Qwen4-35B-A3B-NVFP4')
    print(await table.write([row], row_ids=[run_id]), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)

    train_pool, = fresh_partitions(
        args.data, args.seed, (args.num_problems,), args.exclude_manifest
    )
    manifest = dict(
        seed=args.seed, num_problems=len(train_pool), k=args.k,
        temperature=args.temperature, max_tokens=args.max_tokens,
        dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        excluded_manifests=[str(p) for p in args.exclude_manifest],
        problem_ids=[r[0] for r in train_pool],
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    prompts = format_prompts(tokenizer, train_pool)

    llm = LLM(
        model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
        language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
        gpu_memory_utilization=0.85, max_num_seqs=64, enforce_eager=True,
        enable_prefix_caching=True, moe_backend='cutlass',
    )
    sp = SamplingParams(
        n=args.k, temperature=args.temperature, top_p=0.95,
        max_tokens=args.max_tokens, seed=args.seed,
    )

    # Batch in chunks of 100 so progress is checkpointed incrementally
    sft_rows, dpo_rows = [], []
    pass1_sum, passk_sum, mixed_count, total_tokens = 0, 0, 0, 0
    raw_path = root / 'rollouts.jsonl'
    raw_f = raw_path.open('w', encoding='utf-8')

    for start in range(0, len(train_pool), args.chunk_size):
        chunk_items = train_pool[start:start + args.chunk_size]
        chunk_prompts = prompts[start:start + args.chunk_size]
        outputs = llm.generate(chunk_prompts, sp)
        for (pid, question, answer), prompt_text, req_out in zip(chunk_items, chunk_prompts, outputs, strict=True):
            goods, bads = [], []
            for idx, cand in enumerate(req_out.outputs):
                toks = len(cand.token_ids)
                total_tokens += toks
                ok = grade(cand.text, answer)
                rec = dict(
                    problem_id=pid, rollout_idx=idx, passed=ok,
                    completion_tokens=toks, text=cand.text,
                )
                raw_f.write(json.dumps(rec) + '\n')
                (goods if ok else bads).append(rec)
            pass1_sum += len(goods)
            if goods:
                passk_sum += 1
                # Pick shortest verified-correct solution to improve Pass@1 AND keep inference compact!
                goods.sort(key=lambda r: r['completion_tokens'])
                best = goods[0]
                difficulty_w = round(1.0 + (args.k - len(goods)) / args.k, 4)
                sft_rows.append(dict(
                    problem_id=pid, prompt=prompt_text, completion=best['text'],
                    completion_tokens=best['completion_tokens'],
                    pass_rate=round(len(goods) / args.k, 4),
                    difficulty_weight=difficulty_w,
                    n_correct=len(goods), k=args.k,
                ))
                if bads:
                    mixed_count += 1
                    # Pick a concise wrong solution (hardest negative with boxed wrong answer or median length)
                    bads.sort(key=lambda r: abs(r['completion_tokens'] - best['completion_tokens']))
                    dpo_rows.append(dict(
                        problem_id=pid, prompt=prompt_text,
                        chosen=best['text'], rejected=bads[0]['text'],
                        chosen_tokens=best['completion_tokens'],
                        rejected_tokens=bads[0]['completion_tokens'],
                        pass_rate=round(len(goods) / args.k, 4),
                    ))
        raw_f.flush()
        done = start + len(chunk_items)
        print(
            f'[{done}/{len(train_pool)}] pass@1={pass1_sum / (done * args.k):.3f} '
            f'pass@{args.k}={passk_sum / done:.3f} sft={len(sft_rows)} dpo_pairs={len(dpo_rows)} '
            f'elapsed={monotonic() - started:.1f}s',
            flush=True,
        )
    raw_f.close()

    with (root / 'sft_verified.jsonl').open('w', encoding='utf-8') as f:
        for r in sft_rows:
            f.write(json.dumps(r) + '\n')
    with (root / 'dpo_pairs.jsonl').open('w', encoding='utf-8') as f:
        for r in dpo_rows:
            f.write(json.dumps(r) + '\n')

    summary = dict(
        n_problems=len(train_pool), k=args.k,
        pass_at_1=round(pass1_sum / (len(train_pool) * args.k), 4),
        pass_at_k=round(passk_sum / len(train_pool), 4),
        headroom_pp=round(100.0 * (passk_sum / len(train_pool) - pass1_sum / (len(train_pool) * args.k)), 2),
        n_sft_verified=len(sft_rows),
        n_dpo_mixed_pairs=len(dpo_rows),
        total_completion_tokens=total_tokens,
        wall_seconds=round(monotonic() - started, 2),
    )
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    if args.capture:
        asyncio.run(capture(summary, root.name))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    p.add_argument('--seed', type=int, default=202612)
    p.add_argument('--num-problems', type=int, default=400)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--chunk-size', type=int, default=100)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
