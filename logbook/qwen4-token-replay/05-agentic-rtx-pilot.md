# RTX pilot: live Qwen4 on simulated support tools

This pilot tests the full inference-to-scoring path from the [CPU smoke test](04-agentic-smoke.md). It uses `primitive-ai/Qwen4-35B-A3B-NVFP4` (revision `5e97d1942e826550f81f3b22035fa66c219897c4`) on one preemptible RTX PRO 6000, served locally by vLLM `0.35.0rc1.dev352+ge634a0db6` with the FP8 KV cache and eager execution. Only the two existing simulated scenarios are used: change delivery reminders and change display language. These are development fixtures, not a held-out benchmark or an Opus comparison.

Each scenario is paired at four generation seeds between a minimal system prompt and the same prompt plus an explicit lookup-before-update checklist. The scorer requires an accepted lookup, the correct final state, no invalid calls, and an explicit `done`. The model sees an observation after each call but does not see the score. Each trial allows four calls, at most five model turns, and at most 512 completion tokens, with at most 128 in a turn. The two arms use temperature 0.35, top-p 0.9, and disabled extended thinking. The test uses JSON actions in chat messages, not provider-native function calling.

Run `sh benchmarks/serve_qwen4_support_spot.sh` with a local model directory (`QWEN4_MODEL_DIR`) and a vLLM environment (`QWEN4_VENV`). Once the local endpoint is ready, run `python benchmarks/run_qwen4_support_live.py --output /tmp/qwen4-support-trials.jsonl`. Use a new path to prevent overwriting prior observations. Each record contains scenario, seed, arm, score components, output tokens, latency and parsed actions. `--smoke` runs the first job only; `--capture` additionally writes results to Qualia. The serving script selects the bundled `tokenizer-compat` and its Jinja template: automatic tokenizer selection loaded the weights but returned HTTP 400 because the selected tokenizer did not implement the required native chat encoding.

## Results

| Scenario | Minimal prompt, strict passes | Checklist, strict passes |
| --- | ---: | ---: |
| Delivery reminders | 0/4 | 4/4 |
| Display language | 0/4 | 0/4 |
| Total | 0/8 | 4/8 |

For delivery reminders, all four minimal-prompt trials first tried a write, which the tool rejected. They recovered the intended final state, but the earlier rejected call made them fail the strict score. The four checklist trials used the correct order without a rejection. Neither prompt reached the intended final state in the language scenario. Across both scenarios, median completion tokens per trial were 89 for the minimal prompt and 64 for the checklist. These are descriptive measurements on two repeated fixtures; seeds do not count as independent scenarios.

The [per-trial ledger](qwen4-support-rtx-trials.jsonl) excludes the initial warm-up request. The checklist is worth keeping as a candidate for a larger evaluation, but this run does not show that it improves state completion or generalizes to new tasks. A follow-up should separately measure accepted state completion and invalid calls, use a broader scenario set, and verify whether structured action output helps with schema adherence. No Opus endpoint was used.
