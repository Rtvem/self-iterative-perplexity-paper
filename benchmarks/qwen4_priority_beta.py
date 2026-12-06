"""Rank unsolved math prompts by posterior success probability on the next draw."""

from collections import defaultdict
from statistics import mean

from qwen4_token_replay import main


SHRINKAGE_PROMPTS = 5
MOMENT_EPSILON = 1e-4


def draw_moments(draws):
    """Use distinct within-prompt draws to estimate the second latent moment."""
    n = len(draws)
    successes = sum(draw.correct for draw in draws)
    return successes / n, successes * (successes - 1) / (n * (n - 1))


def fit_prior(moments, pooled):
    weight = len(moments) + SHRINKAGE_PROMPTS
    p, p2 = (
        (sum(pair[i] for pair in moments) + SHRINKAGE_PROMPTS * pooled[i]) / weight
        for i in range(2)
    )
    p = min(1 - MOMENT_EPSILON, max(MOMENT_EPSILON, p))
    rho = (p2 - p**2) / (p * (1 - p))
    rho = min(1 - MOMENT_EPSILON, max(MOMENT_EPSILON, rho))
    concentration = (1 - rho) / rho
    return p * concentration, concentration


def beta_priority(training, tiers):
    by_tier = defaultdict(list)
    for key, draws in training.items():
        by_tier[tiers[key]].append(draw_moments(draws))
    all_moments = [pair for group in by_tier.values() for pair in group]
    pooled = tuple(mean(values) for values in zip(*all_moments))
    priors = {tier: fit_prior(group, pooled) for tier, group in by_tier.items()}
    fallback = fit_prior((), pooled)

    def priority(candidate):
        alpha, concentration = priors.get(candidate.tier, fallback)
        return alpha / (concentration + candidate.failures)

    return priority


if __name__ == '__main__':
    main(beta_priority, 'Tier Beta–Bernoulli priority', layer=1)
