"""CPU parity test verifying bit-for-bit match between --dry-run and real PyTorch backward run_training_loop."""

from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'benchmarks'), *sys.path]):
    from train_qwen4_star_dpo_lora import LoRALinear, filter_and_plan_sft, plan_batches, run_training_loop


class TinyCausalLM(nn.Module):
    def __init__(self, vocab=64, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = LoRALinear(nn.Linear(dim, dim, bias=False).to(torch.bfloat16), r=4, alpha=8.0)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids):
        h = self.emb(input_ids).to(torch.bfloat16)
        h = self.proj(h).float()
        return SimpleNamespace(logits=self.head(h))


class R4TrainerParityTests(unittest.TestCase):
    def test_dry_run_matches_real_pytorch_backward_loop_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sft_path = tmp / 'sft.jsonl'
            rows = [
                dict(problem_id=f'p{i}', prompt='solve x y', completion=' '.join(['t'] * (8 + i)), completion_tokens=300 + 20 * i)
                for i in range(6)
            ] + [
                dict(problem_id='p_long', prompt='hard x y', completion=' '.join(['t'] * 15), completion_tokens=900)
            ]
            sft_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')

            out_dir = tmp / 'dry'
            subprocess.run([
                sys.executable, str(ROOT / 'benchmarks/train_qwen4_star_dpo_lora.py'),
                '--model', str(tmp / 'absent'), '--sft', str(sft_path),
                '--output', str(out_dir), '--mode', 'parity_test',
                '--seed', '123', '--steps', '20', '--grad-accum', '2',
                '--max-comp-tokens', '768', '--token-budget', '95', '--dry-run',
            ], check=True)
            plan = json.loads((out_dir / 'dry_run_plan.json').read_text())

            # Execute real PyTorch forward + backward + AdamW on TinyCausalLM using the exact same helper path
            enc = lambda s: [1 + (i % 50) for i in range(max(1, len(s.split())))]
            sft_tok, dropped_cap, _ = filter_and_plan_sft(rows, enc, eos_id=0, max_seq_len=1536, max_comp_tokens=768)
            batches, _, _, _ = plan_batches(sft_tok, seed=123, max_steps=20, grad_accum=2, token_budget=95)
            model = TinyCausalLM()
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=1e-3)
            args = Namespace(seed=123, lr=1e-3, dpo_weight=0.0, mode='parity_test', simpo_beta=2.0, simpo_gamma=0.5)
            run_res = run_training_loop(model, opt, trainable, batches, args, device='cpu')

            # Bit-for-bit parity assertions
            self.assertEqual(dropped_cap, 1)
            self.assertLessEqual(plan['planned_supervised_tokens_incl_eos'], 95)
            self.assertEqual(run_res['executed_batch_ids'], plan['batch_problem_ids'])
            self.assertEqual(run_res['optimizer_updates'], plan['optimizer_updates'])
            self.assertEqual(run_res['trained_examples'], plan['planned_examples'])
            self.assertEqual(run_res['trained_supervised_tokens_incl_eos'], plan['planned_supervised_tokens_incl_eos'])
            self.assertEqual(run_res['trained_archived_tokens'], plan['planned_archived_tokens'])
            # Confirm real gradient update moved lora_B away from zero
            self.assertGreater(float(model.proj.lora_B.abs().sum().item()), 0.0)


if __name__ == '__main__':
    unittest.main()
