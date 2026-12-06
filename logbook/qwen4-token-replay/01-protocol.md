# Qwen4: sequential math replay protocol

**Question.** Does prioritizing some unsolved prompts improve the number solved at a fixed completion-token budget? The previous run matched 200 attempts, but adaptive early stopping used 245,875 completion tokens and fixed Best-of-4 used 208,539. This replay fixes tokens and uses verifier-guided round robin as the control. See [the original summary](../../audit/qwen4_nvfp4_live_summary.json).

**Inputs.** The [recorded traces](../../audit/qwen4_nvfp4_rollouts.jsonl) come from `primitive-ai/Qwen4-35B-A3B-NVFP4`: 50 AIME 2024 / MATH-500 prompts and 16 completions per prompt. The file SHA-256 is `18ea0769d07a3d5d4bf809aaf3298abe104be0df664bd7cd68c99b9d262bafa2`. Each prompt's draws are replayed in ascending generation-seed order. These traces were already studied, so the experiment is retrospective even though each prior is fitted without its evaluation fold.

**Allocation.** Partition the prompts into five deterministic folds stratified by benchmark tier. Each fold shares a budget of 4,000 completion tokens per prompt in the fold. Reuse only other folds for fitting and reveal a completion's recorded cost and correctness only when it is executed in replay. If the remaining budget is shorter than a draw, charge the remaining tokens without awarding a solve. Remove solved prompts from the queue. Never replay beyond the 16 available draws for a prompt. Primary outcome: the fraction of prompts with at least one accepted full completion. Cost check: charged completion tokens per prompt, averaged across the 50 prompts.

**Control.** Always schedule the unsolved prompt with the fewest attempted draws; break ties by prompt identifier, as for all policies. This control already stops a prompt after an accepted completion and reallocates the saved budget.

**Interpretation.** The acceptance signal uses reference answers. This measures allocation with an exact-answer oracle; it does not measure how a deployed system without an oracle selects a final answer. Replay does not model input tokens, batching, end-to-end time, or responses to a revised prompt. The scheduler sees the benchmark tier, so live use requires a tier label available before generation or a separately validated tier-free alternative.

**Reproduce from the repository root (Python standard library):**

```sh
python -m unittest discover -s tests -p 'test_qwen4_token_replay.py' -v
python benchmarks/qwen4_token_replay.py --output /tmp/round-robin.csv
python benchmarks/qwen4_priority_beta.py --output /tmp/beta.csv
python benchmarks/qwen4_priority_fair.py --output /tmp/fair.csv
python benchmarks/qwen4_priority_yield.py --output /tmp/yield.csv
```

The CSVs record fold, prompt ID, benchmark tier, token spend and solve indicator for paired comparisons. The Qualia-only `--task-id` option is not required to reproduce the results.
