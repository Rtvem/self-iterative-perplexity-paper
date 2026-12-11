"""Unit tests for Qwen4 Darwin crossover operators and cost-aware ranking."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from train_qwen4_darwin_crossover import cost_aware_key, crossover_b


class Qwen4DarwinCrossoverTests(unittest.TestCase):
    def test_random_choice_without_mutation_picks_exact_parent_entries(self):
        gen = torch.Generator().manual_seed(1)
        pa = {'k': 0.02 * torch.randn((32, 4), generator=gen)}
        pb = {'k': 0.02 * torch.randn((32, 4), generator=gen)}
        child = crossover_b(pa, pb, 'random_choice', seed=7, sigma_mut=0.0)
        from_a = torch.isclose(child['k'], pa['k'], atol=1e-6)
        from_b = torch.isclose(child['k'], pb['k'], atol=1e-6)
        self.assertTrue(bool((from_a | from_b).all().item()))
        self.assertTrue(bool(from_a.any().item()) and bool(from_b.any().item()))

    def test_random_mean_lies_inside_parent_interval_and_shrinks_variance(self):
        gen = torch.Generator().manual_seed(2)
        pa = {'k': 0.02 * torch.randn((256, 4), generator=gen)}
        pb = {'k': 0.02 * torch.randn((256, 4), generator=gen)}
        child = crossover_b(pa, pb, 'random_mean', seed=7, sigma_mut=0.0)
        lo = torch.minimum(pa['k'], pb['k']) - 1e-6
        hi = torch.maximum(pa['k'], pb['k']) + 1e-6
        self.assertTrue(bool(((child['k'] >= lo) & (child['k'] <= hi)).all().item()))
        parent_var = 0.5 * (pa['k'].pow(2).mean() + pb['k'].pow(2).mean())
        self.assertLess(float(child['k'].pow(2).mean() / parent_var), 0.80)

    def test_cost_aware_key_prefers_fewer_tokens_on_tied_solves(self):
        a = {'solved': 10, 'completion_tokens': 5000, 'anchor_k3': 0.03}
        b = {'solved': 10, 'completion_tokens': 4500, 'anchor_k3': 0.04}
        c = {'solved': 11, 'completion_tokens': 6000, 'anchor_k3': 0.05}
        self.assertGreater(cost_aware_key(b), cost_aware_key(a))
        self.assertGreater(cost_aware_key(c), cost_aware_key(b))


if __name__ == '__main__':
    unittest.main()
