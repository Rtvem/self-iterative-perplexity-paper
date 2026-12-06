"""Checks for dense reward and independent paired scoring."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from train_qwen4_darwin_dense import checked_solution, grouped_nll, paired


class DenseRewardTests(unittest.TestCase):
    def test_requires_the_last_box_to_match_the_key(self):
        self.assertEqual(checked_solution(r'Work gives $\boxed{5}$.', 5), r'Work gives $\boxed{5}')
        self.assertIsNone(checked_solution(r'\boxed{5} but finally \boxed{0}', 5))
        self.assertIsNone(checked_solution(r'\boxed{5} but finally \boxed{1/2}', 5))
        self.assertIsNone(checked_solution('answer 5', 5))

    def test_nll_weights_prompts_equally(self):
        self.assertEqual(grouped_nll([-1, -4, -2, -3], [1, 3]), 2.0)
        with self.assertRaises(ValueError):
            grouped_nll([-1, -2], [1])
        with self.assertRaises(ValueError):
            grouped_nll([-1], [1, 0])

    def test_pairing_counts_wins_and_losses(self):
        base = [{'passed': False}, {'passed': True}, {'passed': True}]
        other = [{'passed': True}, {'passed': False}, {'passed': True}]
        self.assertEqual(paired(base, other), {'wins': 1, 'losses': 1, 'exact_p': 1.0})


if __name__ == '__main__':
    unittest.main()
