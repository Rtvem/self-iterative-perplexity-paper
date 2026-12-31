"""Real PyTorch backpropagated STaR + SimPO/DPO LoRA training on Qwen4-35B-A3B-NVFP4 (96 GB RTX PRO 6000)."""

import argparse
import asyncio
import json
import math
import os
import random
from pathlib import Path
from time import monotonic

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.bfloat16,
)

LORA_TARGETS = (
    'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
    'linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.out_proj',
    'mlp.shared_expert.gate_proj', 'mlp.shared_expert.up_proj', 'mlp.shared_expert.down_proj',
    'mlp.gate',
)


def dequant_nvfp4_expert(packed: torch.Tensor, scale: torch.Tensor, gscale: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Decompress one packed NVFP4 expert matrix to bfloat16 (exact to compressed_tensors)."""
    m, n2 = packed.shape
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    unp = torch.stack([lo, hi], dim=-1).reshape(m, -1, 16).float()
    w = (unp * scale.float().unsqueeze(-1)).reshape(m, n2 * 2) / gscale.float()
    return w.to(torch.bfloat16)


class NVFP4FrozenExperts(nn.Module):
    """Stores 256 routed experts per layer in packed NVFP4 (~450 MB/layer) and dequantizes active experts on-the-fly."""

    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, act_fn):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim
        self.act_fn = act_fn
        # Registered as buffers (frozen, moved with .to(device), zero grad memory)
        self.register_buffer('gate_p', torch.empty((num_experts, inter_dim, hidden_dim // 2), dtype=torch.uint8))
        self.register_buffer('gate_s', torch.empty((num_experts, inter_dim, hidden_dim // 16), dtype=torch.float8_e4m3fn))
        self.register_buffer('gate_g', torch.empty((num_experts, 1), dtype=torch.float32))
        self.register_buffer('up_p', torch.empty((num_experts, inter_dim, hidden_dim // 2), dtype=torch.uint8))
        self.register_buffer('up_s', torch.empty((num_experts, inter_dim, hidden_dim // 16), dtype=torch.float8_e4m3fn))
        self.register_buffer('up_g', torch.empty((num_experts, 1), dtype=torch.float32))
        self.register_buffer('down_p', torch.empty((num_experts, hidden_dim, inter_dim // 2), dtype=torch.uint8))
        self.register_buffer('down_s', torch.empty((num_experts, hidden_dim, inter_dim // 16), dtype=torch.float8_e4m3fn))
        self.register_buffer('down_g', torch.empty((num_experts, 1), dtype=torch.float32))
        self.register_buffer('lut', FP4_LUT.clone())

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for hit in expert_hit:
            idx = int(hit[0].item())
            if idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[idx])
            x = hidden_states[token_idx]
            with torch.no_grad():
                wg = dequant_nvfp4_expert(self.gate_p[idx], self.gate_s[idx], self.gate_g[idx], self.lut)
                wu = dequant_nvfp4_expert(self.up_p[idx], self.up_s[idx], self.up_g[idx], self.lut)
                wd = dequant_nvfp4_expert(self.down_p[idx], self.down_s[idx], self.down_g[idx], self.lut)
            h = self.act_fn(F.linear(x, wg)) * F.linear(x, wu)
            y = F.linear(h, wd) * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, y.to(final.dtype))
        return final


class LoRALinear(nn.Module):
    """Wraps a frozen BF16 nn.Linear with trainable LoRA A/B adapters (rank r, scaling alpha/r)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.bfloat16, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.bfloat16, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_delta(self) -> torch.Tensor:
        return (self.lora_B.float() @ self.lora_A.float()) * self.scaling


def load_qwen4_nvfp4_for_training(model_dir: Path, device: str = 'cuda', lora_r: int = 16, lora_alpha: float = 32.0):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    t0 = monotonic()
    raw_cfg = json.loads((model_dir / 'config.json').read_text())
    text_cfg = Qwen4ExpTextConfig(**raw_cfg['text_config'])
    text_cfg.use_cache = False

    torch.set_default_dtype(torch.bfloat16)
    with torch.device('meta'):
        model = Qwen4ExpForCausalLM(text_cfg)

    # Replace Qwen4ExpTextExperts with NVFP4FrozenExperts on meta first
    for layer in model.model.layers:
        exp = layer.mlp.experts
        layer.mlp.experts = NVFP4FrozenExperts(exp.num_experts, exp.hidden_dim, exp.intermediate_dim, exp.act_fn)

    # Materialize empty tensors on target device
    model = model.to_empty(device=device)
    # Re-initialize lut buffer cleanly
    for layer in model.model.layers:
        layer.mlp.experts.lut.copy_(FP4_LUT.to(device))

    index = json.loads((model_dir / 'model.safetensors.index.json').read_text())['weight_map']
    by_shard = {}
    for k, shard in index.items():
        by_shard.setdefault(shard, []).append(k)

    sd = model.state_dict()
    loaded_bf16, loaded_exp = 0, 0
    for shard, keys in tqdm(sorted(by_shard.items()), desc='load-nvfp4-shards'):
        with safe_open(model_dir / shard, framework='pt', device='cpu') as f:
            for k in keys:
                if not k.startswith('model.language_model.') and k != 'lm_head.weight':
                    continue
                if '.mlp.experts.' in k:
                    # e.g. model.language_model.layers.0.mlp.experts.5.gate_proj.weight_packed
                    parts = k.split('.')
                    l_idx = int(parts[3])
                    e_idx = int(parts[6])
                    proj = parts[7]  # gate_proj / up_proj / down_proj
                    suf = parts[8]   # weight_packed / weight_scale / weight_global_scale / input_global_scale
                    if suf == 'input_global_scale':
                        continue
                    exp_mod = model.model.layers[l_idx].mlp.experts
                    short_p = {'gate_proj': 'gate', 'up_proj': 'up', 'down_proj': 'down'}[proj]
                    short_s = {'weight_packed': 'p', 'weight_scale': 's', 'weight_global_scale': 'g'}[suf]
                    buf = getattr(exp_mod, f'{short_p}_{short_s}')
                    buf[e_idx].copy_(f.get_tensor(k).to(device))
                    loaded_exp += 1
                else:
                    mk = k.replace('model.language_model.', 'model.')
                    if mk in sd:
                        sd[mk].copy_(f.get_tensor(k).to(device=device, dtype=sd[mk].dtype))
                        loaded_bf16 += 1

    # Tie lm_head if needed and freeze all base weights
    for p in model.parameters():
        p.requires_grad = False

    # Attach LoRA to all target BF16 Linear modules
    lora_modules = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(t) for t in LORA_TARGETS):
            parent_name, attr = name.rsplit('.', 1)
            parent = model.get_submodule(parent_name)
            wrapped = LoRALinear(mod, r=lora_r, alpha=lora_alpha)
            setattr(parent, attr, wrapped)
            lora_modules[name] = wrapped

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f'Loaded Qwen4ExpForCausalLM+NVFP4 in {monotonic() - t0:.1f}s: '
        f'bf16={loaded_bf16}, exp_tensors={loaded_exp}, lora_layers={len(lora_modules)}, '
        f'trainable={n_train:,}, vram={mem_gb:.2f} GiB',
        flush=True,
    )
    return model, lora_modules


def completion_logp(model, prompt_ids: list[int], comp_ids: list[int], device: str):
    """Return mean log-prob and NLL loss strictly over completion tokens."""
    ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
    out = model(input_ids=ids)
    logits = out.logits[:, :-1, :].float()
    targets = ids[:, 1:]
    p_len = len(prompt_ids)
    comp_logits = logits[:, p_len - 1:, :]
    comp_targets = targets[:, p_len - 1:]
    log_probs = F.log_softmax(comp_logits, dim=-1)
    tok_lp = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
    mean_lp = tok_lp.mean()
    return mean_lp, -mean_lp


def export_fused_checkpoint(base_model_dir: Path, lora_state: dict, out_dir: Path):
    """Write a vLLM-loadable NVFP4 checkpoint by symlinking untouched shards and fusing LoRA deltas into BF16 shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = base_model_dir / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    wmap = index['weight_map']

    # Map model.layers.X... -> model.language_model.layers.X...weight
    deltas_by_shard = {}
    for mod_name, entry in lora_state.items():
        ckpt_key = mod_name.replace('model.', 'model.language_model.', 1) + '.weight'
        if ckpt_key not in wmap:
            raise KeyError(f'Missing key in base checkpoint: {ckpt_key}')
        shard = wmap[ckpt_key]
        delta = (entry['B'].float() @ entry['A'].float()) * float(entry['scaling'])
        deltas_by_shard.setdefault(shard, {})[ckpt_key] = delta

    # Symlink all non-modified files, rewrite only shards containing modified BF16 weights
    for item in base_model_dir.iterdir():
        if item.name.startswith('.'):
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if item.name in deltas_by_shard:
            tensors = {}
            with safe_open(item, framework='pt', device='cpu') as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    if k in deltas_by_shard[item.name]:
                        t = (t.float() + deltas_by_shard[item.name][k]).to(t.dtype)
                    tensors[k] = t.contiguous()
            save_file(tensors, str(dst))
        else:
            os.symlink(item.resolve(), dst)
    print(f'Exported fused vLLM checkpoint to {out_dir} (rewrote {len(deltas_by_shard)} BF16 shards)', flush=True)


async def log_metrics(rows, table_name, run_id):
    import qualia

    table = qualia.table(table_name, title='Qwen4-35B-A3B-NVFP4 real-gradient STaR+SimPO LoRA training')
    await table.write(rows, row_ids=[f'{run_id}:step-{r["step"]}' for r in rows])


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_encoder(model_dir: Path):
    """Load exact tokenizer from model_dir/tokenizer-compat (transformers or tokenizers), returning (encode_fn, eos_id, source)."""
    tok_dir = model_dir / 'tokenizer-compat'
    if (tok_dir / 'tokenizer.json').exists():
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            return (lambda s: tok.encode(s, add_special_tokens=False)), int(tok.eos_token_id), 'transformers_AutoTokenizer'
        except (ImportError, ValueError):
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tok_dir / 'tokenizer.json'))
            cfg = json.loads((tok_dir / 'tokenizer_config.json').read_text()) if (tok_dir / 'tokenizer_config.json').exists() else {}
            eos_tok = cfg.get('eos_token', '<|endoftext|>')
            if isinstance(eos_tok, dict):
                eos_tok = eos_tok.get('content', '<|endoftext|>')
            eos_id = tok.token_to_id(eos_tok)
            if eos_id is None:
                eos_id = 248044
            return (lambda s: tok.encode(s, add_special_tokens=False).ids), int(eos_id), 'tokenizers_json'
    return (lambda s: list(range(max(1, len(s.split()))))), 0, 'whitespace_miniature_fallback'


def filter_and_plan_sft(sft_rows, encode_fn, eos_id: int, max_seq_len: int, max_comp_tokens: int | None):
    """Apply exact length/cap filtering identically in --dry-run and live GPU training.

    Separates archived_tokens (used for the <=max_comp_tokens filter) from
    supervised_tokens_incl_eos (len(c_ids), the exact NLL-supervised token count).
    """
    kept, dropped_cap, dropped_seq = [], 0, 0
    for r in sft_rows:
        arch_tok = int(r['completion_tokens']) if r.get('completion_tokens') is not None else None
        if max_comp_tokens is not None and arch_tok is not None and arch_tok > int(max_comp_tokens):
            dropped_cap += 1
            continue
        p_ids = encode_fn(r['prompt'])
        c_ids = encode_fn(r['completion']) + [int(eos_id)]
        sup_tok = len(c_ids)
        if arch_tok is None:
            arch_tok = sup_tok
        if max_comp_tokens is not None and arch_tok > int(max_comp_tokens):
            dropped_cap += 1
            continue
        if len(p_ids) + sup_tok <= max_seq_len:
            kept.append((r.get('problem_id', ''), p_ids, c_ids, float(r.get('difficulty_weight', 1.0)), arch_tok, sup_tok))
        else:
            dropped_seq += 1
    return kept, dropped_cap, dropped_seq


def plan_batches(sft_tok, seed: int, max_steps: int, grad_accum: int, token_budget: int | None):
    """Build deterministic training batches under a strict stop-before-exceeding supervised-token budget."""
    rng = random.Random(seed)
    batches, cum_sup, cum_arch = [], 0, 0
    stop_reason = 'max_steps'
    for step in range(1, max_steps + 1):
        batch = []
        hit_budget = False
        for _ in range(grad_accum):
            item = rng.choice(sft_tok)
            sup_tok, arch_tok = int(item[5]), int(item[4])
            if token_budget is not None and cum_sup + sup_tok > token_budget:
                hit_budget = True
                stop_reason = 'token_budget_stop_before_exceeding'
                break
            batch.append(item)
            cum_sup += sup_tok
            cum_arch += arch_tok
        if batch:
            batches.append((step, batch))
        if hit_budget:
            break
    return batches, cum_sup, cum_arch, stop_reason


def run_training_loop(model, opt, trainable, batches, args, device='cuda', dpo_tok=(), log_fn=None, save_ckpt_fn=None):
    """Shared training loop executed identically on GPU and in CPU miniature parity tests."""
    rng = random.Random(args.seed)
    total_steps = len(batches)
    t0 = monotonic()
    trained_sup_tokens, trained_arch_tokens = 0, 0
    executed_batch_ids = []

    for step, batch in batches:
        warmup = max(2, int(0.1 * max(1, total_steps)))
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr_now = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        opt.zero_grad(set_to_none=True)
        step_sft, step_dpo, step_margin = 0.0, 0.0, 0.0
        denom = len(batch)
        executed_batch_ids.append([item[0] for item in batch])

        for _, p_ids, c_ids, w_diff, arch_tok, sup_tok in batch:
            _, sft_loss = completion_logp(model, p_ids, c_ids, device)
            loss = (w_diff * sft_loss) / denom
            step_sft += float(sft_loss.detach().item()) / denom
            trained_sup_tokens += int(sup_tok)
            trained_arch_tokens += int(arch_tok)

            if args.dpo_weight > 0.0 and dpo_tok:
                dp_ids, ch_ids, rj_ids = rng.choice(dpo_tok)
                lp_ch, _ = completion_logp(model, dp_ids, ch_ids, device)
                lp_rj, _ = completion_logp(model, dp_ids, rj_ids, device)
                margin = lp_ch - lp_rj
                simpo_loss = -F.logsigmoid(args.simpo_beta * margin - args.simpo_gamma)
                loss = loss + (args.dpo_weight * simpo_loss) / denom
                step_dpo += float(simpo_loss.detach().item()) / denom
                step_margin += float(margin.detach().item()) / denom

            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        row = dict(
            step=step, mode=args.mode, lr=round(lr_now, 7),
            sft_loss=round(step_sft, 4), simpo_loss=round(step_dpo, 4),
            margin=round(step_margin, 4), grad_norm=round(grad_norm, 4),
            trained_supervised_tokens=trained_sup_tokens,
            trained_archived_tokens=trained_arch_tokens,
            elapsed_s=round(monotonic() - t0, 1),
        )
        if log_fn is not None:
            log_fn(step, total_steps, row)
        if save_ckpt_fn is not None and step % 15 == 0 and step < total_steps:
            save_ckpt_fn(step)

    return dict(
        optimizer_updates=len(executed_batch_ids),
        trained_examples=sum(len(b) for b in executed_batch_ids),
        trained_supervised_tokens_incl_eos=trained_sup_tokens,
        trained_archived_tokens=trained_arch_tokens,
        executed_batch_ids=executed_batch_ids,
        elapsed_s=round(monotonic() - t0, 2),
    )


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    sft_rows = [json.loads(l) for l in args.sft.read_text().splitlines() if l.strip()]
    dpo_rows = [json.loads(l) for l in args.dpo.read_text().splitlines() if l.strip()] if args.dpo and args.dpo.exists() else []
    print(f'Loaded sft={len(sft_rows)}, dpo_pairs={len(dpo_rows)}, mode={args.mode}', flush=True)

    encode_fn, eos_id, tok_source = load_encoder(args.model)
    init_sha = file_sha256(args.init_lora) if args.init_lora else None
    sft_tok, dropped_cap, dropped_seq = filter_and_plan_sft(
        sft_rows, encode_fn, eos_id, args.max_seq_len, args.max_comp_tokens
    )
    batches, cum_sup, cum_arch, stop_reason = plan_batches(
        sft_tok, args.seed, args.steps, args.grad_accum, args.token_budget
    )

    if args.dry_run:
        init_layers = len(torch.load(args.init_lora, map_location='cpu', weights_only=True)) if args.init_lora else 0
        plan = dict(
            mode=args.mode, dry_run=True, seed=args.seed, rank=args.rank, alpha=args.alpha,
            tokenizer_source=tok_source, eos_token_id=eos_id,
            init_lora=str(args.init_lora) if args.init_lora else None,
            init_lora_sha256=init_sha, init_lora_layers=init_layers,
            max_comp_tokens=args.max_comp_tokens,
            token_budget=args.token_budget,
            budget_rule='stop_before_exceeding_supervised_tokens_incl_eos',
            stop_reason=stop_reason,
            eval_caps=args.eval_caps,
            input_sft_count=len(sft_rows), retained_sft_count=len(sft_tok),
            dropped_by_comp_cap=dropped_cap, dropped_by_seq_len=dropped_seq,
            optimizer_updates=len(batches),
            planned_examples=sum(len(b) for _, b in batches),
            planned_supervised_tokens_incl_eos=cum_sup,
            planned_archived_tokens=cum_arch,
            max_retained_archived_tokens=max((x[4] for x in sft_tok), default=0),
            max_retained_supervised_tokens=max((x[5] for x in sft_tok), default=0),
            batch_problem_ids=[[x[0] for x in b] for _, b in batches],
        )
        (out / 'dry_run_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        print(json.dumps({k: v for k, v in plan.items() if k != 'batch_problem_ids'}, indent=2), flush=True)
        return

    model, lora_modules = load_qwen4_nvfp4_for_training(args.model, device='cuda', lora_r=args.rank, lora_alpha=args.alpha)
    if args.init_lora:
        init_state = torch.load(args.init_lora, map_location='cpu', weights_only=True)
        with torch.no_grad():
            for name, m in lora_modules.items():
                m.lora_A.copy_(init_state[name]['A'].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                m.lora_B.copy_(init_state[name]['B'].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
        print(f'Loaded --init-lora {args.init_lora} (sha256={init_sha[:16]}, layers={len(lora_modules)})', flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    dpo_tok = []
    for r in dpo_rows:
        p_ids = encode_fn(r['prompt'])
        ch_ids = encode_fn(r['chosen']) + [eos_id]
        rj_ids = encode_fn(r['rejected']) + [eos_id]
        if len(p_ids) + max(len(ch_ids), len(rj_ids)) <= args.max_seq_len:
            dpo_tok.append((p_ids, ch_ids, rj_ids))
    print(f'Tokenized ({tok_source}) within {args.max_seq_len}: sft={len(sft_tok)} (dropped_cap={dropped_cap}), updates={len(batches)}, sup_tokens={cum_sup}', flush=True)

    metrics_buf = []
    def log_fn(step, total_steps, row):
        metrics_buf.append(row)
        if step % 5 == 0 or step == total_steps:
            print(row, flush=True)
            if args.capture:
                asyncio.run(log_metrics(metrics_buf, args.table_name, out.name))
                metrics_buf.clear()

    def save_ckpt_fn(step):
        ckpt = {
            name: {'A': m.lora_A.detach().cpu(), 'B': m.lora_B.detach().cpu(), 'scaling': m.scaling}
            for name, m in lora_modules.items()
        }
        torch.save(ckpt, out / f'lora_step{step}.pt')

    run_res = run_training_loop(
        model, opt, trainable, tqdm(batches, desc=f'train-{args.mode}'), args,
        device='cuda', dpo_tok=dpo_tok, log_fn=log_fn, save_ckpt_fn=save_ckpt_fn,
    )
    lora_state = {
        name: {'A': m.lora_A.detach().cpu(), 'B': m.lora_B.detach().cpu(), 'scaling': m.scaling}
        for name, m in lora_modules.items()
    }
    torch.save(lora_state, out / 'lora_state.pt')
    if args.fused_out:
        export_fused_checkpoint(args.model, lora_state, args.fused_out)
    (out / 'train_summary.json').write_text(json.dumps(dict(
        mode=args.mode, seed=args.seed, rank=args.rank, alpha=args.alpha,
        tokenizer_source=tok_source, init_lora_sha256=init_sha,
        max_comp_tokens=args.max_comp_tokens, token_budget=args.token_budget,
        stop_reason=stop_reason, eval_caps=args.eval_caps,
        **{k: v for k, v in run_res.items() if k != 'executed_batch_ids'},
    ), indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--sft', type=Path, required=True)
    p.add_argument('--dpo', type=Path, default=None)
    p.add_argument('--init-lora', type=Path, default=None)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fused-out', type=Path, default=None)
    p.add_argument('--mode', default='star_simpo')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=float, default=32.0)
    p.add_argument('--steps', type=int, default=45)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--dpo-weight', type=float, default=0.25)
    p.add_argument('--simpo-beta', type=float, default=2.0)
    p.add_argument('--simpo-gamma', type=float, default=0.5)
    p.add_argument('--max-seq-len', type=int, default=1536)
    p.add_argument('--max-comp-tokens', type=int, default=None)
    p.add_argument('--token-budget', type=int, default=None)
    p.add_argument('--eval-caps', type=int, nargs='+', default=[768, 1024])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--table-name', default='qwen4-star-simpo-train-v1')
    p.add_argument('--capture', action='store_true')
    main(p.parse_args())
