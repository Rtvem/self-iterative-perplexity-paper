"""End-to-end CPU integration tests for the two-arm R4 continued-training protocol."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / 'benchmarks/train_qwen4_star_dpo_lora.py'


class R4TwoArmIntegrationTests(unittest.TestCase):
    def test_miniature_two_arm_dry_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Miniature synthetic dataset: 6 short (<=768) + 2 long (>768) traces
            sft_path = tmp / 'mini_sft.jsonl'
            rows = []
            for i in range(6):
                rows.append(dict(
                    problem_id=f'short_{i}', prompt=f'Solve problem {i}',
                    completion=' '.join(['step'] * 20), completion_tokens=300, difficulty_weight=1.2,
                ))
            for i in range(2):
                rows.append(dict(
                    problem_id=f'long_{i}', prompt=f'Solve hard problem {i}',
                    completion=' '.join(['step'] * 40), completion_tokens=900, difficulty_weight=1.8,
                ))
            sft_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')

            # Shared miniature initial LoRA checkpoint
            init_ckpt = tmp / 'init_lora.pt'
            torch.save({'m': {'A': torch.zeros((4, 8)), 'B': torch.zeros((8, 4)), 'scaling': 2.0}}, init_ckpt)

            base_cmd = [
                sys.executable, str(TRAINER),
                '--model', str(tmp / 'no_model_needed_in_dry_run'),
                '--sft', str(sft_path),
                '--init-lora', str(init_ckpt),
                '--seed', '77', '--rank', '4', '--alpha', '8',
                '--steps', '50', '--grad-accum', '2',
                '--token-budget', '3000',
                '--eval-caps', '768', '1024',
                '--dry-run',
            ]
            out_ctrl = tmp / 'arm_unfiltered'
            out_filt = tmp / 'arm_filtered768'
            subprocess.run([*base_cmd, '--mode', 'R4_unfiltered_cont', '--output', str(out_ctrl)], check=True)
            subprocess.run([*base_cmd, '--mode', 'R4_filtered768_cont', '--max-comp-tokens', '768', '--output', str(out_filt)], check=True)

            p_ctrl = json.loads((out_ctrl / 'dry_run_plan.json').read_text())
            p_filt = json.loads((out_filt / 'dry_run_plan.json').read_text())

            # 1) Exact same initial checkpoint loaded by both arms
            self.assertEqual(p_ctrl['init_lora_sha256'], p_filt['init_lora_sha256'])
            self.assertEqual(p_ctrl['init_lora_layers'], 1)
            # 2) Only the filtered arm drops >768-token traces
            self.assertEqual(p_ctrl['retained_sft_count'], 8)
            self.assertEqual(p_ctrl['dropped_by_comp_cap'], 0)
            self.assertEqual(p_ctrl['max_retained_archived_tokens'], 900)
            self.assertEqual(p_filt['retained_sft_count'], 6)
            self.assertEqual(p_filt['dropped_by_comp_cap'], 2)
            self.assertLessEqual(p_filt['max_retained_archived_tokens'], 768)
            # 3) Strict stop-before-exceeding supervised-token budget and identical eval caps
            self.assertEqual(p_ctrl['token_budget'], p_filt['token_budget'])
            self.assertLessEqual(p_ctrl['planned_supervised_tokens_incl_eos'], 3000)
            self.assertLessEqual(p_filt['planned_supervised_tokens_incl_eos'], 3000)
            self.assertEqual(p_ctrl['eval_caps'], [768, 1024])
            self.assertEqual(p_filt['eval_caps'], [768, 1024])


if __name__ == '__main__':
    unittest.main()
