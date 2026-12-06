"""Evaluate typed support-tool traces against in-memory simulated accounts."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    instruction: str
    account: str
    field: str
    target: str


SCENARIOS = {
    'reminders': Scenario('Enable delivery reminders for account A100.',
                          'A100', 'delivery_reminders', 'on'),
    'language': Scenario('Change the display language for account B200 to French.',
                         'B200', 'language', 'fr'),
}

ALLOWED_VALUES = {'delivery_reminders': {'on', 'off'}, 'language': {'en', 'fr'}}


@dataclass(frozen=True)
class Outcome:
    passed: bool
    state_matches: bool
    required_actions: bool
    invalid_calls: int
    calls: int
    budget_exceeded: bool


def score_trace(scenario, calls, max_calls=4):
    """Require lookup then update, exact end state and no invalid calls."""
    if max_calls < 1:
        raise ValueError('max_calls must be positive')
    initial = {'A100': {'delivery_reminders': 'off', 'language': 'en'},
               'B200': {'delivery_reminders': 'off', 'language': 'en'}}
    state = {key: dict(values) for key, values in initial.items()}
    expected = {key: dict(values) for key, values in initial.items()}
    expected[scenario.account][scenario.field] = scenario.target
    looked_up = False
    target_write_seen = False
    errors = 0
    for call in calls[:max_calls]:
        if not isinstance(call, dict) or call.get('account') != scenario.account:
            errors += 1
            continue
        if call.get('tool') == 'lookup' and call.keys() == {'tool', 'account'}:
            looked_up = True
            continue
        if (call.get('tool') == 'update' and looked_up
                and call.keys() == {'tool', 'account', 'field', 'value'}
                and isinstance(call['field'], str) and isinstance(call['value'], str)
                and call['field'] == scenario.field
                and call['value'] in ALLOWED_VALUES[call['field']]):
            state[scenario.account][call['field']] = call['value']
            target_write_seen |= (call['field'], call['value']) == (scenario.field, scenario.target)
            continue
        errors += 1
    budget_exceeded = len(calls) > max_calls
    state_matches = state == expected
    required_actions = looked_up and target_write_seen
    return Outcome(state_matches and required_actions and errors == 0 and not budget_exceeded,
                   state_matches, required_actions, errors, len(calls), budget_exceeded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', choices=SCENARIOS)
    parser.add_argument('trace', type=Path, help='JSON array of typed calls')
    args = parser.parse_args()
    calls = json.loads(args.trace.read_text(encoding='utf-8'))
    if not isinstance(calls, list):
        parser.error('trace must be a JSON array')
    outcome = score_trace(SCENARIOS[args.scenario], calls)
    print(json.dumps(asdict(outcome), sort_keys=True))
    return 0 if outcome.passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
