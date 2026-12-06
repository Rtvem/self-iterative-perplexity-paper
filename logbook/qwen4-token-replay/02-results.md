# Math replay: one extra solve at a fixed token budget

All policies spent 200,000 completion tokens on the same 50 archived problems under the [same fold budgets and oracle](01-protocol.md). The two follow-up policies were designed after observing the initial comparison, so their scores are exploratory.

| Policy | Solved / 50 | Wins / losses vs round robin | Per-prompt ledger |
| --- | ---: | ---: | --- |
| Verifier round robin | 39 | — | [round-robin.csv](round-robin.csv) |
| Tier Beta–Bernoulli priority | 40 | 1 / 0 | [beta.csv](beta.csv) |
| Least cumulative token spend | 38 | 0 / 1 | [fair.csv](fair.csv) |
| Conditional success per token | 37 | 2 / 4 | [yield.csv](yield.csv) |
| Beta priority with first-attempt coverage | 40 | 1 / 0 | [coverage.csv](coverage.csv) |
| Conditional retry-block success per token | 40 | 1 / 0 | [block.csv](block.csv) |

The three policies scoring 40 solved the same problems. The Beta policy estimates next-attempt success from the prompt's tier and past failed attempts. Giving all prompts a first attempt before any retry changed no solve outcome. The block policy estimates the expected successes and token cost of up to four attempts, weighted by the probability of reaching each attempt. It recovered three net solves relative to the one-attempt success-per-token policy without exceeding the Beta score.

## Sensitivity to draw order

Keeping the folds and Beta priors fixed, shuffle each prompt's 16 completions 100 times, with the same order applied to both policies for each replicate. The Beta-minus-round-robin mean difference was +0.74 percentage points (33 positive, 65 tied, 2 negative), compared with +2 points in generation-seed order. The [permutation ledger](order-sensitivity.csv) describes sensitivity on these same prompts. Its rows are not independent samples from a population of math problems.

```sh
python benchmarks/qwen4_priority_coverage.py --output /tmp/coverage.csv
python benchmarks/qwen4_priority_block.py --output /tmp/block.csv
python benchmarks/qwen4_replay_sensitivity.py --orders 100 --seed 1729 --output /tmp/order-sensitivity.csv
```

The sensitivity script uses `tqdm` for progress. It checks the seed-ordered replay against the committed ledgers before reshuffling.

**Decision.** Keep verifier round robin as the baseline and carry Beta priority into one independent, preregistered trial. The replay does not justify a production scheduler change, a training run, or a claim of parity with Opus. The [frontier validation plan](03-frontier-validation.md) separates fresh math, functional code, and benign tool-use evaluation. This round used CPU only; no new completions were generated.
