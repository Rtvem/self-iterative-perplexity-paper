"""Try every unsolved math prompt once before allowing Beta-priority retries."""

from qwen4_priority_beta import beta_priority
from qwen4_token_replay import main


def coverage_priority(training, tiers):
    posterior_priority = beta_priority(training, tiers)

    def priority(candidate):
        return candidate.failures == 0, posterior_priority(candidate)

    return priority


if __name__ == '__main__':
    main(coverage_priority, 'Tier Beta–Bernoulli with first-attempt coverage', layer=2)
