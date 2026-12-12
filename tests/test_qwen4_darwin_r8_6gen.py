"""Unit tests for rank-8 token-penalized Darwin script and mutation_only control."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from train_qwen4_darwin_r8_6gen import mutate_only, token_penalized_key


class Rank8DarwinTests(unittest.TestCase):
    def test_token_penalized_key_penalizes_bloat_above_baseline(self):
        lean = dict(n=32, solved=18, completion_tokens=32 * 440, anchor_k3=0.03)
        bloated = dict(n=32, solved=18, completion_tokens=32 * 640, anchor_k3=0.03)
        self.assertGreater(token_penalized_key(lean, 450.0), token_penalized_key(bloated, 450.0))

    def test_mutate_only_respects_row_norm_clip(self):
        parent = {'k': torch.zeros((16, 8))}
        m = mutate_only(parent, seed=7, sigma_mut=0.5)
        self.assertLessEqual(float(m['k'].norm(dim=1).max()), 0.1201)


if __name__ == '__main__':
    unittest.main()
