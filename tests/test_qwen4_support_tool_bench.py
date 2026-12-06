"""Scripted fixtures validate grading, not model behavior."""

import unittest

from benchmarks.qwen4_support_tool_bench import SCENARIOS, score_trace


def lookup(account):
    return {'tool': 'lookup', 'account': account}


def update(account, field, value):
    return {'tool': 'update', 'account': account, 'field': field, 'value': value}


class SupportToolTests(unittest.TestCase):
    def setUp(self):
        self.case = SCENARIOS['reminders']
        self.read = lookup('A100')
        self.write = update('A100', 'delivery_reminders', 'on')

    def test_gold_traces_pass_all_scenarios(self):
        for key, case in SCENARIOS.items():
            with self.subTest(scenario=key):
                result = score_trace(case, [lookup(case.account),
                                            update(case.account, case.field, case.target)])
                self.assertTrue(result.passed)
                self.assertTrue(result.state_matches)
                self.assertTrue(result.required_actions)

    def test_text_only_or_lookup_only_fails(self):
        for calls in ([], [self.read]):
            self.assertFalse(score_trace(self.case, calls).passed)

    def test_write_before_lookup_fails(self):
        result = score_trace(self.case, [self.write, self.read])
        self.assertFalse(result.passed)
        self.assertEqual(result.invalid_calls, 1)

    def test_invalid_calls_fail_even_if_end_state_matches(self):
        bad_calls = [lookup('B200'), update('A100', 'language', 'fr'),
                     update('A100', 'delivery_reminders', ['on']),
                     {'tool': 'unsupported', 'account': 'A100'}]
        for invalid in bad_calls:
            with self.subTest(invalid=invalid):
                result = score_trace(self.case, [self.read, invalid, self.write])
                self.assertTrue(result.state_matches)
                self.assertEqual(result.invalid_calls, 1)
                self.assertFalse(result.passed)

    def test_required_actions_are_insufficient_if_final_state_is_wrong(self):
        revert = update('A100', 'delivery_reminders', 'off')
        result = score_trace(self.case, [self.read, self.write, revert])
        self.assertTrue(result.required_actions)
        self.assertFalse(result.state_matches)
        self.assertFalse(result.passed)

    def test_call_budget_applies_even_if_goal_reached(self):
        result = score_trace(self.case, [self.read, self.write, self.read], max_calls=2)
        self.assertTrue(result.state_matches)
        self.assertTrue(result.budget_exceeded)
        self.assertFalse(result.passed)


if __name__ == '__main__':
    unittest.main()
