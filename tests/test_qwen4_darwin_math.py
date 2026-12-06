"""Unit checks for the exact-answer, anchor and promotion rules."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.train_qwen4_darwin_math import drift, exact_p, fresh_partitions, grade, split_math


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

    def test_fresh_partitions_exclude_all_prior_manifest_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data.jsonl'
            data.write_text('\n'.join(json.dumps(dict(problem=f'Question {i}', answer='1', level=1))
                                      for i in range(12)))
            pool, = split_math(data, 17, (12,))
            old = [p[0] for p in pool[:3]]
            sha = hashlib.sha256(data.read_bytes()).hexdigest()
            specs = [{'splits': {'selection': old[:1]}}, {'partitions': {'holdout': old[1:2]}},
                     {'problem_ids': old[2:]}]
            manifests = [root / f'{i}.json' for i in range(len(specs))]
            for path, fields in zip(manifests, specs, strict=True):
                path.write_text(json.dumps(dict(dataset_sha256=sha, **fields)))
            one, two = fresh_partitions(data, 17, (2, 3), manifests)
            ids = {p[0] for p in one + two}
            self.assertEqual(len(ids), 5)
            self.assertFalse(ids.intersection(old))

    def test_exact_p_is_two_sided_and_treats_no_discordance_as_no_signal(self):
        self.assertEqual(exact_p(0, 0), 1)
        self.assertEqual(exact_p(6, 0), 0.03125)
        self.assertEqual(exact_p(0, 6), exact_p(6, 0))
        self.assertEqual(exact_p(2, 2), 1)


if __name__ == '__main__':
    unittest.main()
