"""Completion accounting for the paired token-budget check."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from eval_qwen4_darwin_token_caps import summarize


class TokenCapTests(unittest.TestCase):
    def test_length_stop_uses_finish_reason_not_only_token_count(self):
        rows = [{'passed': True, 'completion_tokens': 384, 'finish_reason': 'stop'},
                {'passed': False, 'completion_tokens': 384, 'finish_reason': 'length'}]
        self.assertEqual(summarize(rows, 'frozen', 384, 0),
                         dict(arm='frozen', cap=384, block=0, n=2, solved=1,
                              completion_tokens=768, length_stops=1))

    def test_empty_block_is_not_reported_as_zero(self):
        with self.assertRaises(ValueError):
            summarize([], 'frozen', 384, 0)


if __name__ == '__main__':
    unittest.main()
