"""Paired short/long generation-cap check for frozen and Darwin Qwen4."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
from time import monotonic

from train_qwen4_darwin_dense import SEED, load_reference_adapter, paired
from train_qwen4_darwin_math import FusedAttentionUpdates, Population, format_prompts, grade, split_math

TABLE = 'qwen4-darwin-token-cap-v1'
N = 32
BLOCK = 8
CAPS = (384, 1024)
SPLIT_SEED = 60922


def fresh_split(data, old_run, dense_run):
    first = json.loads((old_run / 'manifest.json').read_text())
    second = json.loads((dense_run / 'manifest.json').read_text())
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    if sha != first['dataset_sha256'] or sha != second['dataset_sha256']:
        raise ValueError('Dataset revision differs from the original two runs')
    used = set().union(*map(set, first['splits'].values()), *map(set, second['partitions'].values()))
    pool, = split_math(data, SPLIT_SEED, (len(used) + N,))
    fresh = [r for r in pool if r[0] not in used][:N]
    if len(fresh) != N or len({r[0] for r in fresh}) != N:
        raise ValueError('Not enough unique fresh problems')
    return fresh, sha


def summarize(rows, arm, cap, block):
    if not rows:
        raise ValueError('Empty block')
    return dict(arm=arm, cap=cap, block=block, n=len(rows),
                solved=sum(r['passed'] for r in rows),
                completion_tokens=sum(r['completion_tokens'] for r in rows),
                length_stops=sum(r['finish_reason'] == 'length' for r in rows))


async def capture(rows, run):
    import qualia
    table = qualia.table(TABLE, title='Greedy math accuracy by model and output-token cap')
    keys = [f'{run}:{r["arm"]}:{r["cap"]}:{r["block"]}' for r in rows]
    print(await table.write(rows, row_ids=keys), flush=True)


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    start = monotonic()
    test, digest = fresh_split(args.data, args.original, args.dense)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(dataset_sha256=digest, split_seed=SPLIT_SEED,
                    problem_ids=[r[0] for r in test], caps=CAPS, block_size=BLOCK)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    pop = Population(args.model, args.output / 'unused', SEED)
    selected = json.loads((args.original / 'summary.json').read_text())['selected']
    binary = load_reference_adapter(pop, args.original / 'adapters' / selected)
    tok_dir = str(args.model / 'tokenizer-compat')
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    llm = LLM(model=str(args.model), tokenizer=tok_dir, tokenizer_mode='hf', language_model_only=True,
              kv_cache_dtype='fp8', max_model_len=2048, gpu_memory_utilization=0.82, max_num_seqs=16,
              enforce_eager=True, enable_prefix_caching=False, moe_backend='cutlass')
    merge = FusedAttentionUpdates(llm, args.model, pop)
    config = [(arm, cap) for arm in ('frozen', 'binary') for cap in CAPS]
    combined = {key: [] for key in config}
    rng = random.Random(SPLIT_SEED)
    with (args.output / 'problem_results.jsonl').open('x') as stream:
        for block, pos in enumerate(range(0, N, BLOCK)):
            if monotonic() - start > args.seconds - 130:
                break
            problems = test[pos:pos+BLOCK]
            prompts = format_prompts(tok, problems)
            assert all(len(tok.encode(p, add_special_tokens=False)) + max(CAPS) < 2048 for p in prompts)
            records = []
            for arm, cap in rng.sample(config, len(config)):
                merge.apply(binary if arm == 'binary' else None)
                try:
                    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=cap, seed=SEED))
                finally:
                    merge.apply()
                rows = [dict(problem_id=key, arm=arm, cap=cap, block=block,
                             passed=grade(o.outputs[0].text, answer),
                             completion_tokens=len(o.outputs[0].token_ids),
                             finish_reason=o.outputs[0].finish_reason)
                        for (key, _, answer), o in zip(problems, outputs, strict=True)]
                if any(r['finish_reason'] not in ('stop', 'length') or not 0 < r['completion_tokens'] <= cap
                       for r in rows):
                    raise ValueError('Unexpected finish reason or completion length')
                combined[arm, cap].extend(rows)
                for r in rows:
                    stream.write(json.dumps(r, sort_keys=True) + '\n')
                stream.flush()
                records.append(summarize(rows, arm, cap, block))
            print(records, flush=True)
            if args.capture:
                asyncio.run(capture(records, args.output.name))
    totals = [summarize(combined[arm, cap], arm, cap, -1) for arm, cap in config if combined[arm, cap]]
    comparisons = {arm: paired(combined[arm, CAPS[0]], combined[arm, CAPS[1]])
                   for arm in ('frozen', 'binary')}
    at_cap = {cap: paired(combined['frozen', cap], combined['binary', cap]) for cap in CAPS}
    summary = dict(totals=totals, long_vs_short=comparisons, binary_vs_frozen=at_cap,
                   elapsed_seconds=monotonic()-start)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)
    if args.capture and totals:
        asyncio.run(capture(totals, args.output.name))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'data', 'original', 'dense', 'output'):
        p.add_argument(f'--{key}', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
