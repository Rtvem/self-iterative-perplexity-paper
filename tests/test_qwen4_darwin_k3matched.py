"""Unit tests for k3-controlled block/elementwise crossover and statistical helpers."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from train_qwen4_darwin_k3matched import crossover_b_mode, damp_to_trust, paired_diff_ci, wilson_ci


class K3MatchedDarwinTests(unittest.TestCase):
    def test_block_choice_keeps_each_rank_column_from_one_parent(self):
        gen = torch.Generator().manual_seed(4)
        pa = {'k': 0.02 * torch.randn((32, 4), generator=gen)}
        pb = {'k': 0.02 * torch.randn((32, 4), generator=gen)}
        c = crossover_b_mode(pa, pb, 'block_choice', seed=9, sigma_mut=0.0)
        for r in range(4):
            same_a = torch.allclose(c['k'][:, r], pa['k'][:, r], atol=1e-6)
            same_b = torch.allclose(c['k'][:, r], pb['k'][:, r], atol=1e-6)
            self.assertTrue(same_a or same_b)

    def test_damp_to_trust_brings_quadratic_drift_under_ceiling(self):
        b = {'k': torch.ones((8, 4))}
        # Simulate quadratic k3 ~ 0.24 * ||B||^2 / ||B0||^2
        damped, k3, scale = damp_to_trust(b, lambda x: 0.24 * float(x['k'].pow(2).mean()), target=0.045, ceiling=0.06)
        self.assertLessEqual(k3, 0.06)
        self.assertLess(scale, 1.0)
        self.assertAlmostEqual(float(damped['k'].mean()), scale, places=5)

    def test_wilson_and_paired_ci_bounds(self):
        lo, hi = wilson_ci(48, 96)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        diff, d_lo, d_hi = paired_diff_ci(12, 4, 96)
        self.assertAlmostEqual(diff, 8 / 96, places=4)
        self.assertLess(d_lo, diff)
        self.assertGreater(d_hi, diff)


if __name__ == '__main__':
    unittest.main()
