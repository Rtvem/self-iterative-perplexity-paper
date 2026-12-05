#!/usr/bin/env python3
"""Unit tests for controlled 2-arm PyTorch backprop QLoRA RLVR harness."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.train_qwen4_gradient_rlvr import (  # noqa: E402
    ArmConfig,
    TinyLoRACausalLM,
    accumulate_group_gradients,
    compute_completion_logprobs_and_k3_kl,
    run_experiment,
    trainable_lora_parameters,
)


class TestQwen4GradientRLVR(unittest.TestCase):
    def test_lora_zero_init_kl_and_base_weights_frozen(self) -> None:
        model = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=4, seed=2026)
        frozen_before = {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if not v.requires_grad
        }
        lora_before = {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        self.assertGreater(len(frozen_before), 0)
        self.assertGreater(len(lora_before), 0)

        rng = torch.Generator(device="cpu").manual_seed(7)
        prompt_ids = torch.tensor([[1, 10, 4, 17]], dtype=torch.long)
        seq_ids, comp_mask, _ = model.generate_group(
            prompt_ids, group_size=4, max_new_tokens=8, temperature=0.9, rng=rng
        )
        mean_lp, per_seq_k3, batch_k3 = compute_completion_logprobs_and_k3_kl(
            model, seq_ids, prompt_len=prompt_ids.shape[1], completion_mask=comp_mask, with_grad=True
        )
        self.assertAlmostEqual(float(batch_k3.item()), 0.0, places=7)
        self.assertAlmostEqual(float(per_seq_k3.max().item()), 0.0, places=7)

        opt = torch.optim.AdamW(trainable_lora_parameters(model), lr=1e-2)
        opt.zero_grad(set_to_none=True)
        loss = -mean_lp.mean()
        loss.backward()
        opt.step()

        for k, v0 in frozen_before.items():
            v1 = dict(model.named_parameters())[k]
            self.assertTrue(torch.equal(v0, v1.detach()), f"Frozen weight {k} mutated")

        changed_lora = [
            k for k, v0 in lora_before.items()
            if not torch.allclose(v0, dict(model.named_parameters())[k].detach(), atol=1e-8)
        ]
        self.assertGreater(len(changed_lora), 0, "Expected AdamW to update LoRA parameters")

    def test_homogeneous_groups_vanilla_hijack_vs_dop_zero_grad(self) -> None:
        torch.manual_seed(11)
        prompt_ids = torch.tensor([[1, 12, 5, 19]], dtype=torch.long)
        rng = torch.Generator(device="cpu").manual_seed(99)
        base_model = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=4, seed=2026)
        seq_ids, comp_mask, _ = base_model.generate_group(
            prompt_ids, group_size=8, max_new_tokens=8, temperature=0.9, rng=rng
        )
        aux_scores = [-1.0 + 0.1 * idx for idx in range(8)]

        arm_vanilla = ArmConfig(
            name="vanilla_grpo",
            use_dop_grpo=False,
            use_mixed_filter=False,
            w_aux=1e-3,
            kl_coef=0.0,
        )
        arm_dop = ArmConfig(
            name="dop_grpo_anchored",
            use_dop_grpo=True,
            use_mixed_filter=True,
            w_aux=1e-3,
            kl_coef=0.06,
        )

        for label, verdicts in [("all_fail", [0] * 8), ("all_pass", [1] * 8)]:
            grp = [
                {
                    "task_id": f"hom_{label}",
                    "seq_ids": seq_ids,
                    "prompt_len": prompt_ids.shape[1],
                    "comp_mask": comp_mask,
                    "verdicts": verdicts,
                    "aux_scores": aux_scores,
                }
            ]
            m_van = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=4, seed=2026)
            stats_van = accumulate_group_gradients(m_van, grp, arm_vanilla, scale_denom=1)
            self.assertGreater(
                stats_van["grad_norm_pre_clip"],
                1e-5,
                f"Expected nonzero vanilla GRPO hijacking gradient on {label} homogeneous group",
            )

            m_dop = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=4, seed=2026)
            stats_dop = accumulate_group_gradients(m_dop, grp, arm_dop, scale_denom=1)
            self.assertEqual(stats_dop["active_prompts"], 0)
            self.assertEqual(stats_dop["grad_norm_pre_clip"], 0.0)

        # Mixed group must still produce nonzero gradient under DOP-GRPO + Bang-per-FLOP
        grp_mixed = [
            {
                "task_id": "mixed_contrastive",
                "seq_ids": seq_ids,
                "prompt_len": prompt_ids.shape[1],
                "comp_mask": comp_mask,
                "verdicts": [1, 0, 1, 0, 0, 1, 0, 0],
                "aux_scores": aux_scores,
            }
        ]
        m_mix = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=4, seed=2026)
        stats_mix = accumulate_group_gradients(m_mix, grp_mixed, arm_dop, scale_denom=1)
        self.assertEqual(stats_mix["active_prompts"], 1)
        self.assertGreater(stats_mix["grad_norm_pre_clip"], 1e-5)

    def test_smoke_cpu_end_to_end_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_json = Path(tmp_dir) / "smoke_rlvr.json"
            summary = run_experiment(
                mode="smoke-cpu",
                dataset="builtin",
                steps=3,
                group_size=8,
                prompts_per_step=4,
                lora_rank=4,
                max_new_tokens=10,
                seed=2026,
                json_out=str(out_json),
            )
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(loaded["mode"], "smoke-cpu")
        self.assertEqual(loaded["model"], "synthetic_tiny_lora_lm")
        self.assertGreater(loaded["n_trainable_lora_params"], 0)
        self.assertGreater(loaded["n_total_params"], loaded["n_trainable_lora_params"])

        for arm_name in ("vanilla_grpo", "dop_grpo_anchored"):
            self.assertIn(arm_name, loaded["arms"])
            arm = loaded["arms"][arm_name]
            self.assertGreaterEqual(arm["steps_executed"], 1)
            self.assertGreaterEqual(arm["final_kl_k3_per_tok"], 0.0)
            self.assertIn("pass_at_1", arm["heldout_before"])
            self.assertIn("pass_at_1", arm["heldout_after"])
            for row in arm["step_logs"]:
                self.assertGreaterEqual(row["kl_k3_per_tok"], 0.0)


if __name__ == "__main__":
    unittest.main()
