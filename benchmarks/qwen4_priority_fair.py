"""Replay policy that gives priority to the least-served unsolved prompt."""

from qwen4_token_replay import main


def least_token_spend(_training, _tiers):
    """Rank candidates by past completion-token spend, lowest first."""
    return lambda candidate: -candidate.spent


if __name__ == '__main__':
    main(least_token_spend, approach='Least cumulative token spend', layer=1)
