"""Rank by the best survival-weighted success yield over up to four retries."""

from qwen4_priority_yield import risk_set_estimates
from qwen4_token_replay import main

APPROACH = 'Conditional retry-block success per token'
MAX_DRAWS = 16
MAX_BLOCK = 4


def block_score(conditional_draws):
    """Maximize expected hits per expected token over nonempty block prefixes."""
    survival = 1.0
    hits = spend = best = 0.0
    for success, tokens in conditional_draws:
        hits += survival * success
        spend += survival * tokens
        best = max(best, hits / spend)
        survival *= 1.0 - success
    return best


def conditional_block(training, tiers):
    at = risk_set_estimates(training, tiers)

    def priority(candidate):
        start = candidate.failures
        stop = min(start + MAX_BLOCK, MAX_DRAWS)
        return block_score(at(candidate.tier, depth) for depth in range(start, stop))

    return priority


if __name__ == '__main__':
    main(conditional_block, APPROACH, layer=2)
