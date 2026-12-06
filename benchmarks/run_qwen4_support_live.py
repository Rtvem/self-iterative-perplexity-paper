"""Live Qwen4 smoke test on the two simulated support scenarios."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from qwen4_support_tool_bench import SCENARIOS, score_trace

BASE = '''You are a customer-support assistant using simulated tools. In each turn,
respond with just one JSON object, without markdown. Available actions:
{"tool":"lookup","account":"..."}
{"tool":"update","account":"...","field":"...","value":"..."}
{"tool":"done"}
The fields are delivery_reminders (on/off) and language (en/fr).
After each action other than done, a tool observation will be returned.
Use only the account and field requested by the customer.'''
CHECKLIST = '\nLook up the account before updating it. Finish only after the update succeeds.'
TABLE = 'qwen4-live-support-smoke-v1'
SEEDS = (17, 31, 67, 113)


def ask_model(url, model, messages, seed, cap):
    body = {'model': model, 'messages': messages, 'max_tokens': cap,
            'seed': seed, 'temperature': 0.35, 'top_p': 0.9,
            'chat_template_kwargs': {'enable_thinking': False}}
    request = Request(f'{url}/v1/chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    choice = result['choices'][0]
    return choice['message'].get('content') or '', result['usage']['completion_tokens'], choice['finish_reason']


def observe(case, calls):
    """Use the strict scorer to determine whether the latest action was accepted."""
    if score_trace(case, calls).invalid_calls > score_trace(case, calls[:-1]).invalid_calls:
        return {'status': 'rejected'}
    if calls[-1]['tool'] == 'lookup':
        fields = {'delivery_reminders': 'off', 'language': 'en'}
        for index, call in enumerate(calls[:-1], 1):
            if isinstance(call, dict) and call.get('tool') == 'update':
                if score_trace(case, calls[:index]).invalid_calls == score_trace(case, calls[:index-1]).invalid_calls:
                    fields[call['field']] = call['value']
        return {'status': 'ok', 'account': case.account, 'fields': fields}
    return {'status': 'ok', 'account': case.account, 'field': calls[-1]['field'],
            'value': calls[-1]['value']}


def trial(case, arm, seed, generate):
    system = BASE + (CHECKLIST if arm == 'checklist' else '')
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': case.instruction}]
    calls, turns = [], []
    started, spent, done = perf_counter(), 0, False
    for _ in range(5):
        remaining = 512 - spent
        if remaining <= 0:
            break
        content, tokens, finish = generate(messages, seed, min(remaining, 128))
        spent += tokens
        try:
            action = json.loads(content)
        except json.JSONDecodeError:
            action = None
        turns.append({'action': action, 'tokens': tokens, 'finish': finish})
        if action == {'tool': 'done'} and finish != 'length':
            done = True
            break
        if len(calls) == 4:
            break
        calls.append(action if finish != 'length' else None)
        response = observe(case, calls)
        messages.extend([{'role': 'assistant', 'content': content},
                         {'role': 'user', 'content': 'Tool observation: ' + json.dumps(response)}])
    outcome = asdict(score_trace(case, calls))
    outcome['passed'] = outcome['passed'] and done
    return dict(**outcome, done=done, turns=len(turns), completion_tokens=spent,
                wall_seconds=perf_counter() - started), turns


async def main(args):
    model = args.model
    def generate(messages, seed, cap):
        return ask_model(args.url, model, messages, seed, cap)

    jobs = [(case, seed, arm) for case in SCENARIOS for i, seed in enumerate(SEEDS)
            for arm in (('baseline', 'checklist') if i % 2 == 0 else ('checklist', 'baseline'))]
    if args.smoke:
        jobs = jobs[:1]
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        for case, seed, arm in jobs:
            metrics, trace = trial(SCENARIOS[case], arm, seed, generate)
            row = dict(model=model, scenario=case, seed=seed, arm=arm, **metrics)
            rows.append(row)
            stream.write(json.dumps(dict(row, trace=trace), sort_keys=True) + '\n')
            stream.flush()
            print(json.dumps(row, sort_keys=True), flush=True)
    if args.capture:
        import qualia

        table = qualia.table(TABLE, title='Live Qwen4 simulated support results')
        print(await table.write(rows, row_ids=[f'{args.output.stem}:{r["scenario"]}:{r["seed"]}:{r["arm"]}' for r in rows]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8017')
    parser.add_argument('--model', default='qwen4-support')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--capture', action='store_true')
    asyncio.run(main(parser.parse_args()))
