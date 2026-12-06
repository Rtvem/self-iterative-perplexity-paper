"""Unit checks for the exact-answer, anchor and promotion rules."""

import math
import unittest

from benchmarks.train_qwen4_darwin_math import drift, exact_p, grade


class DarwinMathTests(unittest.TestCase):
    def test_grade_requires_the_last_box_to_be_an_integer(self):
        self.assertTrue(grade(r'We obtain \boxed{-12}.', -12))
        self.assertFalse(grade(r'\boxed{-12}, then \boxed{1/2}', -12))
        self.assertFalse(grade('The answer is -12.', -12))
        self.assertFalse(grade(r'\boxed{12} is an intermediate result.', 12))

    def test_anchor_uses_matched_tokens_and_zero_for_identical_logps(self):
        self.assertEqual(drift([-0.4, -1], [-0.4, -1]), 0)
        self.assertAlmostEqual(drift([-1], [-2]), math.exp(-1))
        with self.assertRaises(ValueError):
            drift([-1, -2], [-2])

    def test_exact_p_is_two_sided_and_treats_no_discordance_as_no_signal(self):
        self.assertEqual(exact_p(0, 0), 1)
        self.assertEqual(exact_p(6, 0), 0.03125)
        self.assertEqual(exact_p(0, 6), exact_p(6, 0))
        self.assertEqual(exact_p(2, 2), 1)


if __name__ == '__main__':
    unittest.main()
