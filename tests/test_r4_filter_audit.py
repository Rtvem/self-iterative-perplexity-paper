"""Unit tests verifying R4 manifest integrity, zero test overlap, and paired metric computation."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'benchmarks'), *sys.path]):
    from train_qwen4_darwin_k3matched import paired_diff_ci, wilson_ci


class R4ProtocolAuditTests(unittest.TestCase):
    def test_r4_manifest_has_zero_test_overlap_and_two_arm_control(self):
        r4 = json.loads((ROOT / 'audit/qwen4-star-compression-r4/curriculum_manifest.json').read_text())
        ho = json.loads((ROOT / 'audit/qwen4-darwin-confirm200-rtx/manifest.json').read_text())
        ho_ids = set(ho['splits']['holdout']) | set(ho['splits']['anchor'])
        r4_ids = set(r4['r4_problem_ids'])
        self.assertEqual(len(r4_ids), 751)
        self.assertTrue(r4_ids.isdisjoint(ho_ids))
        proto = r4['controlled_two_arm_protocol']
        self.assertEqual(proto['arm_control']['name'], 'R4_unfiltered_cont')
        self.assertEqual(proto['arm_treatment']['name'], 'R4_filtered768_cont')
        self.assertEqual(proto['shared_init_checkpoint'], 'audit/qwen4-star-sft-r3b-rtx/lora_state.pt')

    def test_paired_metrics_helpers(self):
        diff, lo, hi = paired_diff_ci(18, 6, 200)
        self.assertAlmostEqual(diff, 0.06, places=4)
        self.assertLess(lo, diff)
        self.assertGreater(hi, diff)
        w_lo, w_hi = wilson_ci(172, 200)
        self.assertLess(w_lo, 0.86)
        self.assertGreater(w_hi, 0.86)


if __name__ == '__main__':
    unittest.main()
