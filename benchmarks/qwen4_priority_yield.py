"""Rank retry candidates by shrinkage-smoothed expected solves per token."""

from collections import defaultdict
from statistics import mean

from qwen4_token_replay import main

PRIOR_WEIGHT = 8  # Fixed prior strength at each pooling level.
APPROACH = 'Conditional success per token'


def estimate(draws, prior_success, prior_tokens):
    weight = len(draws) + PRIOR_WEIGHT
    success = (sum(draw.correct for draw in draws) + PRIOR_WEIGHT * prior_success) / weight
    tokens = (sum(draw.tokens for draw in draws) + PRIOR_WEIGHT * prior_tokens) / weight
    return success, tokens


def risk_set_estimates(training, tiers):
    """Estimate conditional success and cost by tier and depth of retry."""
    by_depth = defaultdict(list)
    by_stratum = defaultdict(list)
    for key, draws in training.items():
        for depth, draw in enumerate(draws):
            by_depth[depth].append(draw)
            by_stratum[tiers[key], depth].append(draw)
            if draw.correct:
                break

    risk_set = [draw for draws in by_depth.values() for draw in draws]
    # Beta(1, 1) at the root; token cost averages success and failure costs.
    root = ((sum(draw.correct for draw in risk_set) + 1) / (len(risk_set) + 2),
            mean(draw.tokens for draw in risk_set))
    depth_estimates = {depth: estimate(draws, *root) for depth, draws in by_depth.items()}
    stratum_estimates = {
        (tier, depth): estimate(draws, *depth_estimates[depth])
        for (tier, depth), draws in by_stratum.items()
    }

    def at(tier, depth):
        return stratum_estimates.get((tier, depth), depth_estimates.get(depth, root))

    return at


def conditional_yield(training, tiers):
    at = risk_set_estimates(training, tiers)

    def priority(candidate):
        success, tokens = at(candidate.tier, candidate.failures)
        return success / tokens

    return priority


if __name__ == '__main__':
    main(conditional_yield, APPROACH, layer=1)
