"""Derivative-free Darwin-style LoRA selection on Qwen4 NVFP4 exact-answer math."""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import math
import random
import re
from pathlib import Path
from time import monotonic


INTEGER = re.compile(r'-?(?:0|[1-9]\d*)')
BOX = re.compile(r'\\boxed\{\s*(-?\d+)\s*\}')
CLOSERS = re.compile(r'(?:\s|\.|\$|\*|\\\]|\\\))+$')
RANK = 4
TRUST = 0.06
TABLE = 'qwen4-darwin-math-v1'


def split_math(path, seed, sizes):
    by_level = defaultdict(list)
    seen = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        item = json.loads(line)
        question = item['problem'].strip()
        answer = str(item['answer']).strip()
        if INTEGER.fullmatch(answer) and question not in seen:
            seen.add(question)
            key = hashlib.sha256(question.encode()).hexdigest()[:16]
            by_level[int(item['level'])].append((key, question, int(answer)))
    rng = random.Random(seed)
    for level in by_level:
        by_level[level].sort()
        rng.shuffle(by_level[level])
    pool = []
    while any(by_level.values()):
        for level in sorted(by_level):
            if by_level[level]:
                pool.append(by_level[level].pop())
    if len(pool) < sum(sizes):
        raise ValueError('Not enough distinct integer-answer problems')
    ends = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
    return [pool[a:b] for a, b in zip(ends, ends[1:])]


def fresh_partitions(path, seed, sizes, manifests):
    if not manifests:
        return split_math(path, seed, sizes)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    excluded = set()
    for file in manifests:
        prior = json.loads(file.read_text())
        if prior['dataset_sha256'] != digest:
            raise ValueError(f'Different source dataset: {file}')
        groups = prior.get('splits', prior.get('partitions'))
        excluded.update(prior['problem_ids'] if groups is None else set().union(*map(set, groups.values())))
    pool, = split_math(path, seed, (len(excluded) + sum(sizes),))
    fresh = [item for item in pool if item[0] not in excluded]
    if len(fresh) < sum(sizes):
        raise ValueError('Not enough fresh prompts')
    edges = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
    return [fresh[a:b] for a, b in zip(edges, edges[1:])]


def grade(text, target):
    """Grade only a final boxed integer, never snippets of reasoning.

    Closing math delimiters are ignored. Runs archived before 2026-12-31 rejected
    answers such as ``\\boxed{15}$$``; see benchmarks/regrade_rollouts.py.
    """
    start = text.rfind(r'\boxed{')
    answer = BOX.fullmatch(CLOSERS.sub('', text[start:])) if start >= 0 else None
    return answer is not None and len(answer[1]) <= 64 and int(answer[1]) == target


def adapter_shapes(model):
    config = json.loads((model / 'config.json').read_text())['text_config']
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    headers, shapes = {}, {}
    for layer, kind in enumerate(config['layer_types']):
        if kind != 'full_attention':
            continue
        for suffix in ('q_proj', 'v_proj'):
            prefix = f'model.language_model.layers.{layer}.self_attn.{suffix}'
            file = index[prefix + '.weight']
            if file not in headers:
                with (model / file).open('rb') as stream:
                    n = int.from_bytes(stream.read(8), 'little')
                    headers[file] = json.loads(stream.read(n))
            shape = headers[file][prefix + '.weight']['shape']
            if len(shape) != 2 or shape[1] != config['hidden_size']:
                raise ValueError(f'Unexpected projection shape: {prefix}: {shape}')
            shapes[prefix] = tuple(shape)
    return shapes


class Population:
    def __init__(self, model, root, seed):
        import torch
        self.torch = torch
        self.rng = torch.Generator().manual_seed(seed)
        self.root = root
        self.shapes = adapter_shapes(model)
        self.a = {key: torch.linalg.qr(torch.randn(cols, RANK, generator=self.rng))[0].T.contiguous()
                  for key, (_, cols) in self.shapes.items()}
        self.zero = {key: torch.zeros(rows, RANK) for key, (rows, _) in self.shapes.items()}


    def mutants(self, parent, sigma):
        torch = self.torch
        for _ in range(2):
            noise = {key: sigma * torch.randn(value.shape, generator=self.rng)
                     for key, value in parent.items()}
            for sign in (1, -1):
                update = {key: value + sign * noise[key] for key, value in parent.items()}
                for matrix in update.values():
                    norm = matrix.norm(dim=1, keepdim=True).clamp_min(1e-9)
                    matrix.mul_((0.12 / norm).clamp(max=1.0))
                yield update

    def save(self, name, b):
        from safetensors.torch import save_file
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=False)
        config = dict(r=RANK, lora_alpha=RANK, lora_dropout=0.0, bias='none',
                      peft_type='LORA', task_type='CAUSAL_LM', target_modules=['q_proj', 'v_proj'],
                      base_model_name_or_path='primitive-ai/Qwen4-35B-A3B-NVFP4', inference_mode=True)
        (folder / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
        weights = {f'base_model.model.{key}.lora_{side}.weight': matrix.contiguous()
                   for side, matrices in (('A', self.a), ('B', b)) for key, matrix in matrices.items()}
        save_file(weights, folder / 'adapter_model.safetensors')
        return b


class FusedAttentionUpdates:
    """Merge local low-rank deltas while leaving NVFP4 MoE weights untouched."""

    def __init__(self, llm, model_dir, population):
        from safetensors import safe_open

        self.torch = population.torch
        self.views, self.initial, self.a = {}, {}, {}
        index = json.loads((model_dir / 'model.safetensors.index.json').read_text())['weight_map']

        @self.torch.inference_mode()
        def bind(model):
            parameters = dict(model.named_parameters())
            for key, (rows, cols) in population.shapes.items():
                prefix, projection = key.rsplit('.', 1)
                suffix = '.'.join(prefix.split('.')[-3:]) + '.qkv_proj.weight'
                matches = [value for name, value in parameters.items() if name.endswith(suffix)]
                if len(matches) != 1:
                    raise RuntimeError(f'Expected exactly one fused projection for {suffix}')
                fused = matches[0]
                if fused.dtype != self.torch.bfloat16 or fused.shape[1] != cols:
                    raise RuntimeError(f'Unexpected fused dtype/shape at {suffix}: {fused.dtype}, {fused.shape}')
                q_rows = population.shapes[prefix + '.q_proj'][0]
                offset = 0 if projection == 'q_proj' else q_rows + rows
                view = fused[offset:offset + rows]
                wkey = key + '.weight'
                with safe_open(model_dir / index[wkey], framework='pt', device='cpu') as original:
                    reference = original.get_slice(wkey)
                    for idx in (0, rows // 2, rows - 1):
                        if not self.torch.equal(view[idx:idx+1].cpu(), reference[idx:idx+1, :]):
                            raise RuntimeError(f'Fused layout check failed at {wkey}, row {idx}')
                self.views[key] = view
                self.initial[key] = view.clone()
                self.a[key] = population.a[key].to(device=view.device)
            return len(self.views)

        if llm.apply_model(bind) != [len(population.shapes)]:
            raise RuntimeError('Expected one local model worker; disable vLLM multiprocessing')

    def apply(self, update=None):
        with self.torch.inference_mode():
            for key, view in self.views.items():
                base = self.initial[key]
                if update is None:
                    view.copy_(base)
                else:
                    view.copy_(self.torch.addmm(base.float(), update[key].to(device=view.device), self.a[key]))


def format_prompts(tokenizer, problems):
    return [tokenizer.apply_chat_template(
        [{'role': 'user', 'content': q + '\nSolve the problem. End with the exact integer in \\boxed{...}.'}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, q, _ in problems]


def solve(llm, tokenizer, problems, gen_params):
    results = llm.generate(format_prompts(tokenizer, problems), gen_params)
    return [dict(problem_id=key, passed=grade(output.outputs[0].text, target),
                 completion_tokens=len(output.outputs[0].token_ids))
            for (key, _, target), output in zip(problems, results, strict=True)]


def anchors(llm, tokenizer, problems, sampling_cls):
    gen = llm.generate(format_prompts(tokenizer, problems), sampling_cls(temperature=0, max_tokens=64))
    references = [dict(prompt_token_ids=list(r.prompt_token_ids) + list(r.outputs[0].token_ids)) for r in gen]
    starts = [len(r.prompt_token_ids) for r in gen]
    return references, starts


def fixed_logps(llm, references, starts, sampling_cls):
    responses = llm.generate(references, sampling_cls(temperature=0, max_tokens=1, prompt_logprobs=1),
                             use_tqdm=False)
    values = [item.prompt_logprobs[i][item.prompt_token_ids[i]].logprob
              for item, start in zip(responses, starts, strict=True) for i in range(start, len(item.prompt_token_ids))]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('Anchor log probabilities missing or non-finite')
    return values


def drift(base, current):
    d = [b - a for a, b in zip(base, current, strict=True)]
    return sum(math.expm1(x) - x for x in d) / len(d)


def record_details(root, name, rows):
    with (root / 'problem_results.jsonl').open('a', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({'measurement': name, **row}, sort_keys=True) + '\n')


def exact_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


async def capture(records, run_id, table_name):
    import qualia
    table = qualia.table(table_name, title='Darwin LoRA math selection and held-out evaluation')
    print(await table.write(records, row_ids=[f'{run_id}:{r["name"]}' for r in records]), flush=True)


def main(args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    sizes = (args.selection_size, args.holdout_size, 6)
    training, holdout, cal = fresh_partitions(args.data, args.seed, sizes, args.exclude_manifest)
    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    manifest = dict(seed=args.seed, dataset_sha256=dataset_sha,
                    splits={label: [r[0] for r in data] for label, data in
                            zip(('selection', 'holdout', 'anchor'), (training, holdout, cal), strict=True)})
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    pop = Population(args.model, root / 'adapters', args.seed)
    print('LoRA shape preflight:', next(iter(pop.shapes.items())), 'targets:', len(pop.shapes), flush=True)
    tokenizer_dir = str(args.model / 'tokenizer-compat')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    longest = max(len(tokenizer.encode(prompt, add_special_tokens=False))
                  for prompt in format_prompts(tokenizer, training + holdout + cal))
    if longest + args.max_tokens >= 2048:
        raise ValueError('Output cap would not fit every prompt in the model context')
    llm = LLM(model=str(args.model), tokenizer=tokenizer_dir, tokenizer_mode='hf',
              language_model_only=True, kv_cache_dtype='fp8', max_model_len=2048,
              gpu_memory_utilization=0.82, max_num_seqs=32, enforce_eager=True,
              enable_prefix_caching=False, moe_backend='cutlass')
    merger = FusedAttentionUpdates(llm, args.model, pop)
    gen = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=args.seed)
    refs, starts = anchors(llm, tokenizer, cal, SamplingParams)
    anchor_base = fixed_logps(llm, refs, starts, SamplingParams)
    merger.apply(pop.zero)
    zero_drift = drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams))
    merger.apply()
    if not math.isfinite(zero_drift) or zero_drift > 1e-4:
        raise RuntimeError(f'Zero LoRA drift violates sanity bound: {zero_drift}')
    print(f'Anchor replay: {len(anchor_base)} aligned tokens; zero control k3={zero_drift:.6g}', flush=True)
    rows = []

    def measure(name, split, data, update, anchor_k3, generation, promoted=False):
        merger.apply(update)
        try:
            result = solve(llm, tokenizer, data, gen)
        finally:
            merger.apply()
        record_details(root, name, result)
        row = dict(name=name, split=split, generation=generation, n=len(result),
                   solved=sum(r['passed'] for r in result),
                   completion_tokens=sum(r['completion_tokens'] for r in result), anchor_k3=float(anchor_k3),
                   promoted=promoted)
        rows.append(row)
        return result, row

    _, baseline = measure('cold-base-selection', 'selection', training, None, 0.0, -1)
    print(baseline, flush=True)
    sent = 0

    def publish_new():
        nonlocal sent
        if args.capture and len(rows) > sent:
            asyncio.run(capture(rows[sent:], root.name, args.table_name))
            sent = len(rows)

    publish_new()
    best_b, best_adapter, best_row = pop.zero, None, baseline
    for step in range(args.generations):
        if monotonic() - started > args.seconds - 240:
            break
        winners = []
        for i, b in enumerate(pop.mutants(best_b, 0.020 * 0.75**step)):
            if monotonic() - started > args.seconds - 240:
                break
            name = f'g{step}-candidate-{i}'
            adapter = pop.save(name, b)
            merger.apply(adapter)
            try:
                k3 = drift(anchor_base, fixed_logps(llm, refs, starts, SamplingParams))
            finally:
                merger.apply()
            if not math.isfinite(k3):
                raise RuntimeError('Non-finite anchor estimate')
            _, score = measure(name, 'selection', training, adapter, k3, step)
            if k3 <= TRUST and score['solved'] > best_row['solved']:
                winners.append((score, b, adapter))
            print(score, flush=True)
        if winners:
            best_row, best_b, best_adapter = max(winners, key=lambda pair: (pair[0]['solved'], -pair[0]['anchor_k3']))
            best_row['promoted'] = True
        (root / 'selection_checkpoint.json').write_text(json.dumps(dict(selected=best_row['name'], rows=rows), indent=2) + '\n')
        publish_new()
    before, base_eval = measure('heldout-frozen', 'holdout', holdout, None, 0.0, -1)
    candidate_eval = None
    if best_adapter is None:
        wins = losses = 0
    else:
        after, candidate_eval = measure('heldout-selected', 'holdout', holdout, best_adapter,
                                        best_row['anchor_k3'], best_row['generation'])
        wins = sum(a['passed'] and not b['passed'] for b, a in zip(before, after, strict=True))
        losses = sum(b['passed'] and not a['passed'] for b, a in zip(before, after, strict=True))
    summary = dict(selected=best_row['name'], zero_anchor_k3=zero_drift, anchor_tokens=len(anchor_base),
                   heldout_wins=wins, heldout_losses=losses, paired_exact_p=exact_p(wins, losses) if candidate_eval else None,
                   heldout_promote=bool(candidate_eval and wins > losses and exact_p(wins, losses) < 0.05),
                   max_completion_tokens=args.max_tokens, elapsed_seconds=monotonic()-started, records=rows)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2), flush=True)
    publish_new()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'output'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--generations', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=384)
    parser.add_argument('--seconds', type=int, default=1500)
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    parser.add_argument('--selection-size', type=int, default=24)
    parser.add_argument('--holdout-size', type=int, default=48)
    parser.add_argument('--table-name', default=TABLE)
    args = parser.parse_args()
    if min(args.selection_size, args.holdout_size, args.max_tokens, args.generations) < 1:
        parser.error('Size, completion budget and generation count must be positive')
    main(args)
