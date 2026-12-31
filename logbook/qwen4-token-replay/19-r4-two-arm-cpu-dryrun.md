# CPU dry-run and integration verification of the two-arm R4 continued-training protocol

> **Correction du 31 décembre 2026.** Les scores de cette entrée utilisent un correcteur qui rejetait les réponses justes suivies de `$`. Ils ne mesurent pas la justesse. Voir le [carnet 23](23-correction-notation-et-vote.md).

## Implementation

Both matched arms (`R4_unfiltered_cont` and `R4_filtered768_cont`) are wired directly into [train_qwen4_star_dpo_lora.py](../../benchmarks/train_qwen4_star_dpo_lora.py) via four flags shared identically between `--dry-run` (CPU) and live GPU training:

- `--init-lora`: loads the exact shared `R3B` LoRA checkpoint (`250` layers) and records its SHA-256 checksum.
- `--max-comp-tokens`: optional completion-token filter (`None` for control, `768` for treatment).
- `--token-budget`: stops batch planning/training once cumulative completion tokens reach the target budget (`40,000`).
- `--dry-run`: executes the exact filtering, checkpoint verification, batch construction, and completion-token accounting on CPU and writes `dry_run_plan.json`.

## Verification results (CPU, $0 GPU spend)

1. **End-to-end miniature integration test** ([test_r4_two_arm_integration.py](../../tests/test_r4_two_arm_integration.py) + [test_r4_filter_audit.py](../../tests/test_r4_filter_audit.py)): `3/3` tests pass, confirming identical `--init-lora` SHA-256, selective exclusion of `>768`-token traces only in `R4_filtered768_cont`, matched completion-token budget, and identical `[768, 1024]` evaluation caps.
2. **Real-data CPU dry-run** (`DRY_RUN=1 sh benchmarks/run_r4_two_arm_rtx.sh`) against `audit/qwen4-star-r3-combined/sft_794.jsonl` and `audit/qwen4-star-sft-r3b-rtx/lora_state.pt`:

| Arm | Initial checkpoint SHA-256 (250 layers) | Retained /794 | Dropped (`>768`) | Max retained tok | Planned steps / examples | Planned completion tokens | Eval caps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R4_unfiltered_cont` | `d623f4c9eff76a3f...` | 794 | 0 | 1,024 | 76 / 151 | 40,017 | `[768, 1024]` |
| `R4_filtered768_cont` | `d623f4c9eff76a3f...` | 751 | 43 | 768 | 72 / 144 | 40,214 | `[768, 1024]` |

## Resume command (when GPU credits are available)

```sh
cd self-iterative-perplexity-paper-main
PYTHON_BIN="$HOME/qwen4-live/bin/python" sh benchmarks/run_r4_two_arm_rtx.sh
```

*Scope*: this log records offline CPU pipeline verification only and makes no claim of live Qwen4 accuracy gain.
