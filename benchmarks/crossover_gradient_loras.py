"""Darwin coupled rank-block crossover (and linear merge) across gradient-trained LoRA lineages, exporting fused vLLM checkpoints."""

import argparse
from pathlib import Path
import torch

from train_qwen4_star_dpo_lora import export_fused_checkpoint


def combine_gradient_loras(state_a: dict, state_b: dict, mode: str, seed: int = 42, scale: float = 1.0) -> dict:
    """Combine two gradient-trained LoRA state dicts while preserving coupled rank-1 (A[r,:], B[:,r]) factors."""
    gen = torch.Generator().manual_seed(int(seed))
    out = {}
    for name in sorted(state_a.keys()):
        aa, ba = state_a[name]['A'].float(), state_a[name]['B'].float()
        ab, bb = state_b[name]['A'].float(), state_b[name]['B'].float()
        scaling = float(state_a[name]['scaling']) * float(scale)
        if mode == 'block_choice':
            # Pick each coupled rank-1 factor (A[r, :], B[:, r]) intact from parent A or parent B
            r = aa.shape[0]
            mask = (torch.rand((r,), generator=gen) < 0.5)
            a_new = torch.where(mask[:, None], aa, ab)
            b_new = torch.where(mask[None, :], ba, bb)
            out[name] = {'A': a_new.to(torch.bfloat16), 'B': b_new.to(torch.bfloat16), 'scaling': scaling}
        elif mode == 'concat_avg':
            # Exact 0.5*(B_a A_a + B_b A_b) represented cleanly by concatenating ranks with 0.5 scaling
            a_new = torch.cat([aa, ab], dim=0)
            b_new = torch.cat([ba, bb], dim=1)
            out[name] = {'A': a_new.to(torch.bfloat16), 'B': b_new.to(torch.bfloat16), 'scaling': 0.5 * scaling}
        else:
            raise ValueError(f'Unknown mode: {mode}')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--lora-a', type=Path, required=True)
    p.add_argument('--lora-b', type=Path, required=True)
    p.add_argument('--mode', choices=('block_choice', 'concat_avg'), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--out-lora', type=Path, required=True)
    p.add_argument('--fused-out', type=Path, required=True)
    args = p.parse_args()

    sa = torch.load(args.lora_a, map_location='cpu', weights_only=True)
    sb = torch.load(args.lora_b, map_location='cpu', weights_only=True)
    child = combine_gradient_loras(sa, sb, args.mode, seed=args.seed, scale=args.scale)
    args.out_lora.parent.mkdir(parents=True, exist_ok=True)
    torch.save(child, args.out_lora)
    export_fused_checkpoint(args.base_model, child, args.fused_out)


if __name__ == '__main__':
    main()
