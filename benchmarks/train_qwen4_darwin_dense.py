"""Select Qwen4 math LoRAs by reference-token likelihood, then test on unseen prompts."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import monotonic

from train_qwen4_darwin_math import (
    BOX, TRUST, FusedAttentionUpdates, Population, anchors, drift, exact_p,
    fixed_logps, format_prompts, record_details, solve, split_math,
)

SEED = 20261206
MIN_IMPROVEMENT = 0.001
TABLE = 'qwen4-darwin-dense-math-v1'


def checked_solution(text, target):
    """Require the last boxed answer to agree with the dataset answer key."""
    index = text.rfind(r'\boxed{')
    match = BOX.match(text, index) if index >= 0 else None
    if match is None or len(match[1]) > 64 or int(match[1]) != target:
        return None
    return text[:match.end()].strip()


def fixed_splits(data_file, old_manifest):
    former = json.loads(old_manifest.read_text())
    digest = hashlib.sha256(data_file.read_bytes()).hexdigest()
    if digest != former['dataset_sha256'] or former['seed'] != SEED:
        raise ValueError('Reference run had a different data revision or seed')
    selection, previous_test, cal = split_math(data_file, SEED, (24, 48, 6))
    original = (selection, previous_test, cal)
    for key, subset in zip(('selection', 'holdout', 'anchor'), original, strict=True):
        if [r[0] for r in subset] != former['splits'][key]:
            raise ValueError('Reference partitions do not reproduce')
    used = {r[0] for subset in original for r in subset}
    pool, = split_math(data_file, 77161, (len(used) + 64,))
    fresh = [r for r in pool if r[0] not in used][:64]
    if len(fresh) != 64 or len({r[0] for r in fresh}) != 64:
        raise ValueError('Could not form the fresh held-out partition')
    return selection, fresh, cal, digest


def solution_references(tokenizer, problems, data_file):
    gold = {r['problem'].strip(): r['solution'] for r in map(json.loads, data_file.read_text().splitlines())}
    refs, starts = [], []
    for (_, question, target), prompt in zip(problems, format_prompts(tokenizer, problems), strict=True):
        text = checked_solution(gold[question], target)
        if text is None:
            continue
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        completion = tokenizer.encode(text, add_special_tokens=False)
        if completion and len(prefix) + len(completion) <= 2047:
            refs.append(dict(prompt_token_ids=prefix + completion))
            starts.append(len(prefix))
    if len(refs) < len(problems) // 2:
        raise ValueError('Too few eligible, nontruncated reference solutions')
    return refs, starts


def grouped_nll(flat, lengths):
    if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != len(flat):
        raise ValueError('Reference token counts do not match the log probabilities')
    pos, losses = 0, []
    for n in lengths:
        losses.append(-mean(flat[pos:pos+n]))
        pos += n
    return mean(losses)


def load_reference_adapter(pop, folder):
    from safetensors import safe_open

    updates = {}
    with safe_open(folder / 'adapter_model.safetensors', framework='pt', device='cpu') as weights:
        for key, a in pop.a.items():
            prefix = 'base_model.model.' + key
            if not pop.torch.equal(weights.get_tensor(prefix + '.lora_A.weight'), a):
                raise ValueError('Original adapter uses a different input projection')
            b = weights.get_tensor(prefix + '.lora_B.weight')
            if b.shape != pop.zero[key].shape or not b.isfinite().all():
                raise ValueError('Original adapter has invalid output projection')
            updates[key] = b
    return updates


async def capture(rows, tag):
    import qualia
    table = qualia.table(TABLE, title='Darwin reference-likelihood selection and fresh holdout')
    print(await table.write(rows, row_ids=[f'{tag}:{r["name"]}' for r in rows]), flush=True)


def paired(base, candidate):
    wins = sum(a['passed'] and not b['passed'] for b, a in zip(base, candidate, strict=True))
    losses = sum(b['passed'] and not a['passed'] for b, a in zip(base, candidate, strict=True))
    return dict(wins=wins, losses=losses, exact_p=exact_p(wins, losses))


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    start = monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    before = args.original
    selection, test, cal, digest = fixed_splits(args.data, before / 'manifest.json')
    prior = json.loads((before / 'summary.json').read_text())['selected']
    pop = Population(args.model, out / 'adapters', SEED)
    binary = load_reference_adapter(pop, before / 'adapters' / prior)
    tok_dir = str(args.model / 'tokenizer-compat')
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    refs, starts = solution_references(tok, selection, args.data)
    lengths = [len(r['prompt_token_ids']) - s for r, s in zip(refs, starts, strict=True)]
    manifest = dict(dataset_sha256=digest, fresh_seed=77161, proposal_seed=SEED,
                    reference_prompts=len(refs), reference_tokens=sum(lengths),
                    partitions={k: [r[0] for r in data] for k, data in
                                zip(('selection', 'holdout', 'anchor'), (selection, test, cal), strict=True)})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Reference data:', len(refs), 'eligible prompts;', sum(lengths), 'tokens;', len(test), 'fresh test items', flush=True)
    llm = LLM(model=str(args.model), tokenizer=tok_dir, tokenizer_mode='hf', language_model_only=True,
              kv_cache_dtype='fp8', max_model_len=2048, gpu_memory_utilization=0.82, max_num_seqs=32,
              enforce_eager=True, enable_prefix_caching=False, moe_backend='cutlass')
    merge = FusedAttentionUpdates(llm, args.model, pop)
    gen = SamplingParams(temperature=0, max_tokens=384, seed=SEED)
    anchor_refs, anchor_starts = anchors(llm, tok, cal, SamplingParams)
    anchor_base = fixed_logps(llm, anchor_refs, anchor_starts, SamplingParams)
    records = []

    def emit(rows):
        records.extend(rows)
        with (out / 'progress.jsonl').open('a') as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
        if args.capture:
            asyncio.run(capture(rows, out.name))

    def measure_nll(name, params, generation):
        merge.apply(params)
        try:
            nll = grouped_nll(fixed_logps(llm, refs, starts, SamplingParams), lengths)
            k3 = drift(anchor_base, fixed_logps(llm, anchor_refs, anchor_starts, SamplingParams))
        finally:
            merge.apply()
        if not math.isfinite(nll) or not math.isfinite(k3):
            raise ValueError('Nonfinite likelihood or drift')
        row = dict(name=name, split='selection', metric='reference_nll', value=nll, anchor_k3=k3,
                   generation=generation, selected=False, n=len(refs), tokens=sum(lengths))
        print(row, flush=True)
        return row

    initial = measure_nll('frozen-reference', None, -1)
    control = measure_nll('zero-reference-control', pop.zero, -1)
    if abs(initial['value'] - control['value']) > 1e-5 or control['anchor_k3'] > 1e-4:
        raise RuntimeError('Zero update fails likelihood or fixed-anchor preflight')
    binary_ref = measure_nll('binary-reference-diagnostic', binary, -1)
    emit([initial, control, binary_ref])
    parent, best = pop.zero, initial
    for generation in range(3):
        if monotonic() - start > args.seconds - 240:
            break
        evaluated = []
        for index, b in enumerate(pop.mutants(parent, 0.020 * 0.75**generation)):
            if monotonic() - start > args.seconds - 240:
                break
            name = f'dense-g{generation}-candidate-{index}'
            evaluated.append((measure_nll(name, b, generation), b))
        eligible = [item for item in evaluated if item[0]['anchor_k3'] <= TRUST
                    and item[0]['value'] < best['value'] - MIN_IMPROVEMENT]
        if eligible:
            best, parent = min(eligible, key=lambda pair: pair[0]['value'])
            best['selected'] = True
            pop.save(best['name'], parent)
        if evaluated:
            emit([row for row, _ in evaluated])
            (out / 'selection_checkpoint.json').write_text(json.dumps({'selected': best['name']}) + '\n')
    results = {}
    arms = [('heldout-frozen', None, 0.0), ('heldout-binary', binary, binary_ref['anchor_k3'])]
    if best is not initial:
        arms.append(('heldout-dense', parent, best['anchor_k3']))
    for name, params, k3 in arms:
        merge.apply(params)
        try:
            scores = solve(llm, tok, test, gen)
        finally:
            merge.apply()
        results[name] = scores
        record_details(out, name, scores)
        emit([dict(name=name, split='holdout', metric='exact_match', value=mean(r['passed'] for r in scores),
                   anchor_k3=k3, generation=-1, selected=False, n=len(scores),
                   tokens=sum(r['completion_tokens'] for r in scores))])
    stats = {name: paired(results['heldout-frozen'], scores) for name, scores in results.items()
             if name != 'heldout-frozen'}
    summary = dict(selected=best['name'], comparisons_vs_frozen=stats,
                   elapsed_seconds=monotonic() - start, records=records)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print({k: v for k, v in summary.items() if k != 'records'}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'original', 'output'):
        p.add_argument(f'--{arg}', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=1100)
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
