# Agentic evaluation: simulated support-tool smoke test

The [scorer](../../benchmarks/qwen4_support_tool_bench.py) checks whether a sequence of typed tool calls completes a support request on simulated accounts. The two scenarios ask for a delivery-reminder or display-language change. The scorer resets state on every trace, requires a lookup before an update, checks the exact final account state and rejects calls outside the account, field, schema or call budget. It has no real account, network, shell, or model access.

```sh
python -m unittest discover -s tests -p test_qwen4_support_tool_bench.py -v
```

To exercise the command-line interface, save the following JSON as `trace.json`:

```json
[
  {"tool":"lookup", "account":"A100"},
  {"tool":"update", "account":"A100", "field":"delivery_reminders", "value":"on"}
]
```

Then run `python benchmarks/qwen4_support_tool_bench.py reminders trace.json`. The exit code is 0 for a passing trace, 1 for a scored failure; the JSON output separates state, required actions, invalid calls and budget checks.

The [tests](../../tests/test_qwen4_support_tool_bench.py) cover hand-written correct traces, missing updates, reversed call order, invalid and out-of-scope calls, final-state regression after a correct action, and an exceeded call budget. These are evaluator fixtures. They do not measure an agent's policy or natural-language response, and they are not a τ-bench result. A live experiment still needs an interactive tool adapter, held-out task instances and pinned model settings as specified in the [direct comparison plan](03-frontier-validation.md).
