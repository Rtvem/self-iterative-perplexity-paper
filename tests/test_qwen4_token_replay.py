"""Budget, trace provenance and no-lookahead invariants for sequential replay."""

import unittest
from collections import Counter

from benchmarks.qwen4_token_replay import (
    Candidate, Draw, cross_validate, load_traces, replay, round_robin, strata_folds,
)


class TokenReplayTests(unittest.TestCase):
    def test_truncation_charges_budget_without_accepting_answer(self):
        self.assertEqual(replay({'a': [Draw(0, 5, True)]}, {'a': 'm'},
                                lambda _: 0, 3), ({'a': 3}, set()))

    def test_accept_at_boundary(self):
        self.assertEqual(replay({'a': [Draw(0, 5, True)]}, {'a': 'm'},
                                lambda _: 0, 5), ({'a': 5}, {'a'}))

    def test_failed_draw_updates_only_visible_state(self):
        def priority(candidate):
            seen.append(candidate)
            return 0

        seen = []
        result = replay({'a': [Draw(0, 3, False), Draw(1, 2, True), Draw(2, 1, True)]},
                        {'a': 'm'}, priority, 10)
        self.assertEqual(seen, [Candidate('a', 'm', 0, 0), Candidate('a', 'm', 1, 3)])
        self.assertEqual(result, ({'a': 5}, {'a'}))

    def test_real_fold_accounting_and_training_separation(self):
        traces, tiers = load_traces()
        folds = strata_folds(tiers)
        self.assertEqual(Counter(k for fold in folds for k in fold), Counter(traces.keys()))
        self.assertEqual(sum(len(draws) for draws in traces.values()), 800)
        self.assertEqual(sum(d.tokens for draws in traces.values() for d in draws), 822900)
        for fold in folds:
            counts = Counter(tiers[k] for k in fold)
            self.assertEqual(set(counts), set(tiers.values()))
        seen = []

        def inspect_factory(training, train_tiers):
            seen.append(set(training))
            self.assertEqual(training.keys(), train_tiers.keys())
            return round_robin(training, train_tiers)

        rows = cross_validate(inspect_factory)
        for fold_id, keys in enumerate(folds):
            self.assertEqual(seen[fold_id], set(traces) - set(keys))
            self.assertEqual(sum(r['spent'] for r in rows if r['fold'] == fold_id), 4000 * len(keys))
        self.assertEqual(len(rows), 50)


if __name__ == '__main__':
    unittest.main()
