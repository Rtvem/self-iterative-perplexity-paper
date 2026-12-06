"""Validate interactive feedback and stopping without making model calls."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
    from run_qwen4_support_live import SCENARIOS, observe, trial

LOOKUP = {'tool': 'lookup', 'account': 'A100'}
UPDATE = {'tool': 'update', 'account': 'A100', 'field': 'delivery_reminders', 'value': 'on'}
DONE = {'tool': 'done'}


class InteractiveSupportTests(unittest.TestCase):
    def test_tool_feedback_reflects_accepted_update(self):
        case = SCENARIOS['reminders']
        actions = [LOOKUP, UPDATE, LOOKUP]
        self.assertEqual(observe(case, actions[:1])['fields']['delivery_reminders'], 'off')
        self.assertEqual(observe(case, actions)['fields']['delivery_reminders'], 'on')
        self.assertEqual(observe(case, [UPDATE]), {'status': 'rejected'})

    def test_trial_requires_done_and_all_valid_calls(self):
        case = SCENARIOS['reminders']
        for trace, expected in (([LOOKUP, UPDATE, DONE], True),
                                ([LOOKUP, DONE], False),
                                ([UPDATE, LOOKUP, UPDATE, DONE], False)):
            with self.subTest(trace=trace):
                results = iter(trace)
                outcome, turns = trial(case, 'baseline', 17,
                                       lambda *_: (json.dumps(next(results)), 10, 'stop'))
                self.assertEqual(outcome['passed'], expected)
                self.assertEqual(outcome['completion_tokens'], 10 * len(turns))

    def test_trial_stops_when_completion_budget_is_exhausted(self):
        caps = []

        def response(_messages, _seed, cap):
            caps.append(cap)
            return json.dumps(LOOKUP), cap, 'stop'

        outcome, _ = trial(SCENARIOS['reminders'], 'baseline', 17, response)
        self.assertFalse(outcome['passed'])
        self.assertEqual(outcome['completion_tokens'], 512)
        self.assertEqual(caps, [128] * 4)


if __name__ == '__main__':
    unittest.main()
