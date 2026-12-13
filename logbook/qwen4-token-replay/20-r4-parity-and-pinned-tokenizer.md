# Pinned Qwen4 tokenizer accounting, strict budget stop rule, and CPU trainer/dry-run parity

## Changes verified on CPU ($0 GPU spend)

1. **Separated archived filter length from exact supervised tokens (incl. EOS)** in [train_qwen4_star_dpo_lora.py](../../benchmarks/train_qwen4_star_dpo_lora.py): `archived_tokens` (`r['completion_tokens']`) governs only the `<= 768` filter, while `supervised_tokens_incl_eos` (`len(encode(completion)) + 1`) counts exact NLL-supervised tokens using the pinned `primitive-ai/Qwen4-35B-A3B-NVFP4` tokenizer (`revision = 5e97d1942e826550f81f3b22035fa66c219897c4`, `eos_token_id = 248046`).
2. **Strict stop-before-exceeding budget rule**: `plan_batches` halts before adding any example that would push cumulative `supervised_tokens_incl_eos` above `40,000` (`stop_reason = token_budget_stop_before_exceeding`).
3. **Bit-for-bit trainer/dry-run parity test** ([test_r4_trainer_parity.py](../../tests/test_r4_trainer_parity.py)): runs the shared `run_training_loop` with real PyTorch `LoRALinear` + `loss.backward()` + `AdamW` on a miniature CPU model and asserts exact equality with `--dry-run` on `batch_problem_ids`, `optimizer_updates`, `trained_examples`, `trained_supervised_tokens_incl_eos`, and `trained_archived_tokens` (`4/4` tests pass across all R4 test suites).

## Recalculated dry-run plans (pinned Qwen4 tokenizer, `eos_token_id = 248046`)

| Arm | Initial checkpoint SHA-256 | Retained /794 | Max archived / supervised tok | Optimizer updates (examples) | Supervised tokens (incl. EOS) | Archived tokens | Budget rule |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R4_unfiltered_cont` | `d623f4c9eff76a3f...` | 794 | 1,024 / 1,025 | 75 (150) | **39,866** (`<= 40,000`) | 39,866 | `stop_before_exceeding` |
| `R4_filtered768_cont` | `d623f4c9eff76a3f...` | 751 | 768 / 768 | 72 (143) | **39,906** (`<= 40,000`) | 39,906 | `stop_before_exceeding` |

**Interpretation note on optimizer-update gap (75 vs. 72)**: matching supervised tokens (`39,866` vs `39,906`, 0.10% difference) leaves a 3-update (`4.0%`) difference between the two arms because of stochastic draw order across pools of different size (794 vs 751). Both arms share identical cosine LR decay over their own planned update count, and any future GPU result must note this 3-update difference alongside the matched supervised-token budget. No live Qwen4 accuracy gain is claimed from this CPU verification.
