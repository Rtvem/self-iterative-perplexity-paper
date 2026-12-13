"""Unit tests for random-choice, random-mean, and block-choice LoRA crossover."""

import unittest
import torch

from darwin_code_evo.crossover import (
    merge_lora,
    merge_lora_block_choice,
    merge_lora_linear,
    merge_lora_random_choice,
    merge_lora_random_mean,
)


def _pair(seed=0, shape_a=(4, 32), shape_b=(32, 4), scale=0.1):
    gen = torch.Generator().manual_seed(seed)
    t_a = {
        "m.lora_A.weight": scale * torch.randn(shape_a, generator=gen),
        "m.lora_B.weight": scale * torch.randn(shape_b, generator=gen),
    }
    t_b = {
        "m.lora_A.weight": scale * torch.randn(shape_a, generator=gen),
        "m.lora_B.weight": scale * torch.randn(shape_b, generator=gen),
    }
    return t_a, t_b


class DarwinCrossoverTests(unittest.TestCase):
    def test_random_choice_selects_exact_parent_values_without_blending(self):
        t_a, t_b = _pair(seed=11)
        child = merge_lora_random_choice(t_a, t_b, 1.0, 1.0, seed=42)
        for k in t_a:
            from_a = torch.isclose(child[k], t_a[k], atol=1e-6)
            from_b = torch.isclose(child[k], t_b[k], atol=1e-6)
            self.assertTrue(bool((from_a | from_b).all().item()))
            self.assertTrue(bool(from_a.any().item()) and bool(from_b.any().item()))

    def test_random_choice_preserves_variance_unlike_random_mean_and_linear(self):
        t_a, t_b = _pair(seed=7, shape_a=(4, 512), shape_b=(512, 4), scale=0.05)
        parent_e = 0.5 * (t_a["m.lora_B.weight"].pow(2).mean() + t_b["m.lora_B.weight"].pow(2).mean())
        rc = merge_lora_random_choice(t_a, t_b, 1.0, 1.0, seed=99)["m.lora_B.weight"].pow(2).mean() / parent_e
        rm = merge_lora_random_mean(t_a, t_b, 1.0, 1.0, seed=99)["m.lora_B.weight"].pow(2).mean() / parent_e
        lin = merge_lora_linear(t_a, t_b, 1.0, 1.0)["m.lora_B.weight"].pow(2).mean() / parent_e
        # Exact theoretical expectations for independent zero-mean parents: 1.0, 2/3, 1/2
        self.assertGreater(float(rc), 0.90)
        self.assertAlmostEqual(float(rm), 2.0 / 3.0, delta=0.08)
        self.assertAlmostEqual(float(lin), 0.5, delta=0.06)

    def test_block_choice_keeps_rank_factors_coupled(self):
        t_a, t_b = _pair(seed=3, shape_a=(8, 32), shape_b=(32, 8), scale=0.1)
        child = merge_lora_block_choice(t_a, t_b, 1.0, 1.0, seed=123)
        for r in range(8):
            a_from_a = torch.allclose(child["m.lora_A.weight"][r, :], t_a["m.lora_A.weight"][r, :], atol=1e-6)
            b_from_a = torch.allclose(child["m.lora_B.weight"][:, r], t_a["m.lora_B.weight"][:, r], atol=1e-6)
            a_from_b = torch.allclose(child["m.lora_A.weight"][r, :], t_b["m.lora_A.weight"][r, :], atol=1e-6)
            b_from_b = torch.allclose(child["m.lora_B.weight"][:, r], t_b["m.lora_B.weight"][:, r], atol=1e-6)
            self.assertTrue((a_from_a and b_from_a) or (a_from_b and b_from_b))

    def test_dispatch_is_deterministic_with_seed(self):
        t_a, t_b = _pair(seed=5)
        for strategy in ("random_choice", "random_mean", "block_choice", "svd_block_choice"):
            c1 = merge_lora(strategy, t_a, t_b, 0.7, 0.3, seed=2026)
            c2 = merge_lora(strategy, t_a, t_b, 0.7, 0.3, seed=2026)
            for k in t_a:
                self.assertTrue(torch.equal(c1[k], c2[k]))

    def test_svd_block_choice_preserves_dominant_orthogonal_modes_of_both_parents(self):
        gen = torch.Generator().manual_seed(17)
        u, _ = torch.linalg.qr(torch.randn((64, 8), generator=gen))
        v, _ = torch.linalg.qr(torch.randn((64, 8), generator=gen))
        s = torch.tensor([1.0, 0.8, 0.6, 0.5])
        t_a = {"m.lora_A.weight": s.sqrt()[:, None] * v[:, :4].T, "m.lora_B.weight": u[:, :4] * s.sqrt()[None, :]}
        t_b = {"m.lora_A.weight": s.sqrt()[:, None] * v[:, 4:].T, "m.lora_B.weight": u[:, 4:] * s.sqrt()[None, :]}
        child = merge_lora("svd_block_choice", t_a, t_b, 1.0, 1.0, seed=1)
        dw = child["m.lora_B.weight"].float() @ child["m.lora_A.weight"].float()
        # Top-2 singular values from BOTH orthogonal parents are preserved with zero dilution!
        self.assertGreater(float((u[:, 0] @ dw @ v[:, 0]).item()), 0.95)
        self.assertGreater(float((u[:, 4] @ dw @ v[:, 4]).item()), 0.95)


if __name__ == "__main__":
    unittest.main()
